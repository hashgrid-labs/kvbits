"""Why: one decode step's attention over the shared code's cache, never decoding a key or value. Layer l's score for a cached token is
q . k_t = z_t . q~ + const + q . R_p mu, with q~ = W_K,l (Li q) / w: the query is taken into code space through the layer's folded key
columns of W, and pass 1 scans every token's int4 code against it. The output is sum_t p_t v_t = ((sum_t p_t z_t) W_V,l + c l) / w Li:
pass 2 scans the codes for the probability-weighted sum of codes, which goes back through the folded value columns of W. The first
sinks tokens and the recent window stay exact bf16 and join by log-sum-exp. Codes are stored two variables a byte, a level index
(z + 15) / 2 in each nibble, low nibble for the even variable."""

import ctypes
from dataclasses import dataclass
import hashlib
import os
import shutil
import subprocess

import torch
try:
    import triton
    import triton.language as tl
except ImportError:  # CPU-only environments (e.g. macOS) without Triton installed
    class _TritonStub:
        constexpr = int

        @staticmethod
        def jit(fn):  # type: ignore[no-untyped-def]
            return fn

        @staticmethod
        def cdiv(a: int, b: int) -> int:
            return (a + b - 1) // b

    triton = tl = _TritonStub()  # type: ignore[assignment]

LOG2E = 1.4426950408889634
SUB = 32  # sub-block size (tokens) for Pass-2 block selection and exact reductions

_ONLINE_CUDA_CACHE: dict[str, tuple[ctypes.CDLL, str]] = {}


def _load_online_cuda(device: torch.device) -> tuple[ctypes.CDLL, str] | None:
    """Compile (once per arch + source hash) and load the cooperative head-tiled CUDA online softmax library."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    major, minor = torch.cuda.get_device_capability(device)
    if major < 8:
        return None
    arch = f"sm_{major}{minor}"
    cu_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_online_cuda.cu")
    if not os.path.isfile(cu_path):
        return None
    with open(cu_path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()[:12]
    key = f"{arch}_{digest}"
    if key in _ONLINE_CUDA_CACHE:
        return _ONLINE_CUDA_CACHE[key]
    nvcc = shutil.which("nvcc") or ("/usr/local/cuda/bin/nvcc" if os.path.isfile("/usr/local/cuda/bin/nvcc") else None)
    if nvcc is None:
        return None
    cache_dir = os.environ.get("KVBITS_CUDA_CACHE_DIR", "/tmp")
    os.makedirs(cache_dir, exist_ok=True)
    so_path = os.path.join(cache_dir, f"libkvbits_online_{key}.so")
    meta_path = os.path.join(cache_dir, f"libkvbits_online_{key}.ptxas.txt")
    ptxas_log = ""
    if not os.path.isfile(so_path):
        tmp_so = f"{so_path}.tmp.{os.getpid()}"
        res = subprocess.run(
            [nvcc, "-O3", f"-arch={arch}", "--cudart", "shared", "--ptxas-options=-v",
             "-shared", "-Xcompiler", "-fPIC", cu_path, "-o", tmp_so],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            if os.path.exists(tmp_so):
                os.remove(tmp_so)
            raise RuntimeError(f"nvcc compilation of _online_cuda.cu failed:\n{res.stdout}\n{res.stderr}")
        ptxas_log = res.stderr
        try:
            with open(meta_path, "w") as mf:
                mf.write(ptxas_log)
        except OSError:
            pass
        os.replace(tmp_so, so_path)
    elif os.path.isfile(meta_path):
        with open(meta_path) as mf:
            ptxas_log = mf.read()

    lib = ctypes.CDLL(so_path)
    vp, ci, cl = ctypes.c_void_p, ctypes.c_int, ctypes.c_int64
    lib.launch_fused_online.argtypes = [
        ci, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp, vp,
        ci, ci, ci, ci, ci, cl, ci, ci, ci, ci, vp,
    ]
    lib.launch_fused_online.restype = ci
    lib.launch_finalize_u.argtypes = [vp, vp, vp, vp, vp, vp, ci, ci, ci, ci, ci, ci, vp]
    lib.launch_finalize_u.restype = ci
    _ONLINE_CUDA_CACHE[key] = (lib, ptxas_log)
    return lib, ptxas_log


def _choose_online_splits(B: int, Hq: int, device: torch.device) -> int:
    """Choose split count maximizing SM wave utilization while keeping partial U small at high batch capacity."""
    sms = torch.cuda.get_device_properties(device).multi_processor_count if device.type == "cuda" else 58
    nhg = max(1, Hq // 16)
    if nhg * B < sms:
        return max(1, sms // (nhg * B))
    if B > 96:
        return 1
    max_s = max(1, 256 // B)
    best_s, best_eff = 1, 0.0
    for s in range(1, max_s + 1):
        ctas = nhg * B * s
        waves = triton.cdiv(ctas, sms)
        eff = ctas / (waves * sms)
        if eff > best_eff + 1e-6:
            best_eff = eff
            best_s = s
    return best_s


def pack(Z: torch.Tensor) -> torch.Tensor:
    # why: [tokens, r] odd levels -15..15 -> [tokens, r / 2] uint8, the even variable in the low nibble
    idx = ((Z.round().to(torch.int16) + 15) // 2).to(torch.uint8)
    return (idx[:, 0::2] | (idx[:, 1::2] << 4)).contiguous()


@triton.jit
def _nibbles(zp):
    # why: a nibble v as the fp16 number 1024 + v (exponent of 1024, v in the mantissa), minus 1032: v - 8 exactly, no int-to-float conversion
    c = tl.full((), 1032.0, tl.float16)
    lo = ((zp & 15).to(tl.int16) | 0x6400).to(tl.float16, bitcast=True) - c
    hi = ((zp >> 4).to(tl.int16) | 0x6400).to(tl.float16, bitcast=True) - c
    return lo, hi


@triton.jit
def _tile(Zp, QT, A, Bs, Cst, Inv, CosT, SinT, pid, t_lo, n_tok, R2_STRIDE, G2, S2,
          R2: tl.constexpr, H: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, NF: tl.constexpr, STAGES: tl.constexpr):
    i = pid * BT + tl.arange(0, BT)
    valid = i < n_tok
    t = t_lo + i
    h = tl.arange(0, H)
    j = tl.arange(0, BK)
    acc = tl.zeros((BT, H), tl.float32)
    for k0 in tl.range(0, R2, BK, num_stages=STAGES):
        col_raw = tl.where(k0 < G2, k0, S2 + k0 - G2) + j
        col = tl.where(col_raw < R2_STRIDE, col_raw, col_raw - (R2_STRIDE - G2))
        zp = tl.load(Zp + t[:, None].to(tl.int64) * R2_STRIDE + col[None, :], mask=valid[:, None], other=0)
        lo, hi = _nibbles(zp)
        q_lo = tl.load(QT + (k0 + j)[:, None] * H + h[None, :])
        q_hi = tl.load(QT + (R2 + k0 + j)[:, None] * H + h[None, :])
        acc = tl.dot(lo, q_lo, acc)
        acc = tl.dot(hi, q_hi, acc)
    # why: q . R_p mu = sum_f A_f cos(p f) + B_f sin(p f), the keys' rotated mean; angle addition takes NF sines/cosines per block
    f = tl.arange(0, NF)
    base = (t_lo + pid * BT).to(tl.float32) * tl.load(Inv + f)
    cb, sb = tl.cos(base)[:, None], tl.sin(base)[:, None]
    a = tl.load(A + f[:, None] * H + h[None, :])
    b = tl.load(Bs + f[:, None] * H + h[None, :])
    oi = tl.arange(0, BT)
    acc = tl.dot(tl.load(CosT + oi[:, None] * NF + f[None, :]), a * cb + b * sb, acc, input_precision="ieee")
    acc = tl.dot(tl.load(SinT + oi[:, None] * NF + f[None, :]), b * cb - a * sb, acc, input_precision="ieee")
    s = acc + tl.load(Cst + h)[None, :]
    s = tl.where(valid[:, None], s, float("-inf"))
    return s


@triton.jit
def _online(Zp, QT, A, Bs, Cst, Inv, CosT, SinT, U, M, L, t_lo, n_tok, stride, batch_stride, g, start,
            R: tl.constexpr, H: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, BV: tl.constexpr, NS: tl.constexpr):
    # Retained from 1e2203f strictly for 3-way benchmark comparison (cfg={"ONLINE_MODE": "triton_stripe", "ONLINE_BV": 256}).
    stripe, split, batch = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    Zp += batch.to(tl.int64) * batch_stride
    h = tl.arange(0, H)
    j = stripe * BV + tl.arange(0, BV)
    raw = tl.where(j < g, j, start + j - g)
    col = tl.where(raw < stride, raw, raw - (stride - g))
    m = tl.full((H,), -float("inf"), tl.float32)
    l = tl.zeros((H,), tl.float32)
    u = tl.zeros((H, BV), tl.float32)
    v = tl.zeros((H, BV), tl.float32)
    for pid in tl.range(split, tl.cdiv(n_tok, BT), NS, num_stages=1):
        s = _tile(Zp, QT + batch * R * H, A + batch * 64 * H, Bs + batch * 64 * H, Cst + batch * H,
                  Inv, CosT, SinT, pid, t_lo, n_tok, stride, g, start, R // 2, H, BT, BK, 64, 2)
        new = tl.maximum(m, tl.max(s, 0))
        scale = tl.exp2(m - new)
        prob = tl.exp2(s - new[None, :])
        l = l * scale + tl.sum(prob, 0)
        m = new
        i = pid * BT + tl.arange(0, BT)
        z = tl.load(Zp + (t_lo + i)[:, None].to(tl.int64) * stride + col[None, :], i[:, None] < n_tok, 0)
        lo, hi = _nibbles(z)
        w = tl.trans(prob.to(tl.float16))
        u = tl.dot(w, lo, u * scale[:, None])
        v = tl.dot(w, hi, v * scale[:, None])
    idx = (batch * NS + split) * H + h
    if stripe == 0:
        tl.store(M + idx, m)
        tl.store(L + idx, l)
    out = U + idx[:, None] * R + j[None, :]
    tl.store(out, u)
    tl.store(out + R // 2, v)


@triton.jit
def _merge(U, M, Mt, Out, NS: tl.constexpr, R: tl.constexpr, H: tl.constexpr):
    bh = tl.program_id(1)
    j = tl.program_id(0) * 256 + tl.arange(0, 256)
    m = tl.load(Mt + bh)
    acc = tl.zeros((256,), tl.float32)
    for split in range(NS):
        idx = (bh // H * NS + split) * H + bh % H
        acc += tl.load(U + idx * R + j) * tl.exp2(tl.load(M + idx) - m)
    tl.store(Out + bh * R + j, acc)


@triton.jit
def _scores(Zp, QT, A, Bs, Cst, Inv, CosT, SinT, S_out, M_out, L_out, t_lo, n_tok, NP, NB_SUB, R2_STRIDE, ZP_B_STRIDE, G2, S2,
            R2: tl.constexpr, H: tl.constexpr, BT: tl.constexpr, BK: tl.constexpr, NF: tl.constexpr, STAGES: tl.constexpr):
    # why: pass 1: scores (log2 units) of tokens t_lo + [pid BT, pid BT + BT) for all H query heads, plus per-32-token sub-block max and
    # sum of exp2. Zp is loaded (BT, BK) contiguous along BK for coalesced 128-bit vector loads; QT holds 2 q~ transposed as [B, 2 R2, H].
    # For global+band sharded codes (R2 < R2_STRIDE), k0 < G2 reads global bytes [0, G2) and k0 >= G2 reads local bytes [S2, S2 + R2 - G2).
    pid = tl.program_id(0)
    pb = tl.program_id(1)
    Zp = Zp + pb.to(tl.int64) * ZP_B_STRIDE
    QT = QT + pb.to(tl.int64) * (2 * R2) * H
    A = A + pb * NF * H
    Bs = Bs + pb * NF * H
    Cst = Cst + pb * H
    S_out = S_out + pb.to(tl.int64) * H * NP
    M_out = M_out + pb.to(tl.int64) * NB_SUB * H
    L_out = L_out + pb.to(tl.int64) * NB_SUB * H
    s = _tile(Zp, QT, A, Bs, Cst, Inv, CosT, SinT, pid, t_lo, n_tok, R2_STRIDE, G2, S2, R2, H, BT, BK, NF, STAGES)
    i = pid * BT + tl.arange(0, BT)
    valid = i < n_tok
    h = tl.arange(0, H)
    tl.store(S_out + h[:, None] * NP + i[None, :], tl.trans(s), mask=valid[None, :])
    # why: emit per-32-token sub-block stats so Pass 2 gets fine block-skipping granularity while Pass 1 keeps BT=64 bandwidth
    NSUB: tl.constexpr = BT // 32
    s_sub = tl.reshape(s, (NSUB, 32, H))
    m_sub = tl.max(s_sub, 1)  # [NSUB, H]
    safe_m = tl.where(m_sub == float("-inf"), 0.0, m_sub)
    l_sub = tl.sum(tl.exp2(s_sub - safe_m[:, None, :]), 1)  # [NSUB, H]
    sb_idx = pid * NSUB + tl.arange(0, NSUB)
    tl.store(M_out + sb_idx[:, None] * H + h[None, :], m_sub)
    tl.store(L_out + sb_idx[:, None] * H + h[None, :], l_sub)


@triton.jit
def _select_blocks(M_in, L_in, Me, Le, Mt_out, InvLt_out, Lcoded_out, Lkept_out, ActIdx, ActCount,
                   nb_sub, NB_SUB, skip_eps, H: tl.constexpr, BLK: tl.constexpr, SKIP: tl.constexpr):
    # why: per-batch single-block GPU reduction of sub-block stats + merge with exact sinks/window (Me, Le) + optional stream compaction
    # of active 32-token blocks (max_h normalized block mass >= skip_eps). Zero CPU sync, 100% CUDA-graph compatible.
    pb = tl.program_id(0)
    M_in = M_in + pb.to(tl.int64) * NB_SUB * H
    L_in = L_in + pb.to(tl.int64) * NB_SUB * H
    Me = Me + pb * H
    Le = Le + pb * H
    Mt_out = Mt_out + pb * H
    InvLt_out = InvLt_out + pb * H
    Lcoded_out = Lcoded_out + pb * H
    Lkept_out = Lkept_out + pb * H
    ActIdx = ActIdx + pb.to(tl.int64) * NB_SUB
    ActCount = ActCount + pb
    h = tl.arange(0, H)
    me = tl.load(Me + h)
    le = tl.load(Le + h)
    mc = tl.full((H,), float("-inf"), tl.float32)
    for b0 in range(0, nb_sub, BLK):
        b = b0 + tl.arange(0, BLK)
        valid = b < nb_sub
        mb = tl.load(M_in + b[:, None] * H + h[None, :], mask=valid[:, None], other=float("-inf"))
        mc = tl.maximum(mc, tl.max(mb, 0))
    mt = tl.maximum(mc, me)
    safe_mt = tl.where(mt == float("-inf"), 0.0, mt)
    lc = tl.zeros((H,), tl.float32)
    for b0 in range(0, nb_sub, BLK):
        b = b0 + tl.arange(0, BLK)
        valid = b < nb_sub
        mb = tl.load(M_in + b[:, None] * H + h[None, :], mask=valid[:, None], other=float("-inf"))
        lb = tl.load(L_in + b[:, None] * H + h[None, :], mask=valid[:, None], other=0.0)
        lc += tl.sum(lb * tl.exp2(mb - safe_mt[None, :]), 0)
    lt = lc + le * tl.exp2(me - safe_mt)
    inv_lt = tl.where(lt > 0.0, 1.0 / lt, 0.0)
    tl.store(Mt_out + h, mt)
    tl.store(InvLt_out + h, inv_lt)
    tl.store(Lcoded_out + h, lc)
    if SKIP:
        offset = tl.zeros((), tl.int32)
        lkept = tl.zeros((H,), tl.float32)
        for b0 in range(0, nb_sub, BLK):
            b = b0 + tl.arange(0, BLK)
            valid = b < nb_sub
            mb = tl.load(M_in + b[:, None] * H + h[None, :], mask=valid[:, None], other=float("-inf"))
            lb = tl.load(L_in + b[:, None] * H + h[None, :], mask=valid[:, None], other=0.0)
            w = lb * tl.exp2(mb - safe_mt[None, :])
            keep = valid & (tl.max(w * inv_lt[None, :], 1) >= skip_eps)
            keep_i = keep.to(tl.int32)
            pos = offset + tl.cumsum(keep_i, 0) - 1
            tl.store(ActIdx + pos, b, mask=keep)
            offset += tl.sum(keep_i, 0)
            lkept += tl.sum(tl.where(keep[:, None], w, 0.0), 0)
        tl.store(ActCount, offset)
        tl.store(Lkept_out + h, lkept)
    else:
        tl.store(Lkept_out + h, lc)


@triton.jit
def _values(Zp, S_in, Mg, U, t_lo, n_tok, NP, per_split, splits, R2_STRIDE, ZP_B_STRIDE, G2, S2,
            R2: tl.constexpr, H: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, STAGES: tl.constexpr):
    # why: exact pass 2: sum_t exp2(s_t - mt) (idx_t - 8) over this split's tokens for bytes [BV pk, BV pk + BV), stored [even | odd]
    pk = tl.program_id(0)
    ps = tl.program_id(1)
    pb = tl.program_id(2)
    Zp = Zp + pb.to(tl.int64) * ZP_B_STRIDE
    S_in = S_in + pb.to(tl.int64) * H * NP
    Mg = Mg + pb * H
    h = tl.arange(0, H)
    k_off = pk * BV
    j_out = k_off + tl.arange(0, BV)
    j_raw = tl.where(k_off < G2, k_off, S2 + k_off - G2) + tl.arange(0, BV)
    j_in = tl.where(j_raw < R2_STRIDE, j_raw, j_raw - (R2_STRIDE - G2))
    m = tl.load(Mg + h)
    acc_lo = tl.zeros((H, BV), tl.float32)
    acc_hi = tl.zeros((H, BV), tl.float32)
    start = ps * per_split
    stop = tl.minimum(start + per_split, n_tok)
    for t0 in tl.range(start, stop, BT, num_stages=STAGES):
        i = t0 + tl.arange(0, BT)
        valid = i < stop
        s = tl.load(S_in + h[:, None] * NP + i[None, :], mask=valid[None, :], other=float("-inf"))
        p = tl.exp2(s - m[:, None]).to(tl.float16)
        zp = tl.load(Zp + (t_lo + i)[:, None].to(tl.int64) * R2_STRIDE + j_in[None, :], mask=valid[:, None], other=0)
        lo, hi = _nibbles(zp)
        acc_lo = tl.dot(p, lo, acc_lo)
        acc_hi = tl.dot(p, hi, acc_hi)
    base = U + (pb.to(tl.int64) * splits + ps) * H * (2 * R2) + h[:, None] * (2 * R2) + j_out[None, :]
    tl.store(base, acc_lo)
    tl.store(base + R2, acc_hi)


@triton.jit
def _values_sparse(Zp, S_in, Mg, ActIdx, ActCount, U, t_lo, n_tok, NP, NB_SUB, splits, R2_STRIDE, ZP_B_STRIDE, G2, S2,
                   R2: tl.constexpr, H: tl.constexpr, BT: tl.constexpr, BV: tl.constexpr, STAGES: tl.constexpr):
    # why: sparse pass 2 over only the compacted active 32-token blocks ActIdx[0..ActCount), evenly split across splits on GPU
    pk = tl.program_id(0)
    ps = tl.program_id(1)
    pb = tl.program_id(2)
    Zp = Zp + pb.to(tl.int64) * ZP_B_STRIDE
    S_in = S_in + pb.to(tl.int64) * H * NP
    Mg = Mg + pb * H
    ActIdx = ActIdx + pb.to(tl.int64) * NB_SUB
    ActCount = ActCount + pb
    h = tl.arange(0, H)
    k_off = pk * BV
    j_out = k_off + tl.arange(0, BV)
    j_raw = tl.where(k_off < G2, k_off, S2 + k_off - G2) + tl.arange(0, BV)
    j_in = tl.where(j_raw < R2_STRIDE, j_raw, j_raw - (R2_STRIDE - G2))
    m = tl.load(Mg + h)
    n_act = tl.load(ActCount)
    per = (n_act + splits - 1) // splits
    start = ps * per
    stop = tl.minimum(start + per, n_act)
    acc_lo = tl.zeros((H, BV), tl.float32)
    acc_hi = tl.zeros((H, BV), tl.float32)
    for a_i in tl.range(start, stop, 1, num_stages=STAGES):
        b = tl.load(ActIdx + a_i)
        i = b * BT + tl.arange(0, BT)
        valid = i < n_tok
        s = tl.load(S_in + h[:, None] * NP + i[None, :], mask=valid[None, :], other=float("-inf"))
        p = tl.exp2(s - m[:, None]).to(tl.float16)
        zp = tl.load(Zp + (t_lo + i)[:, None].to(tl.int64) * R2_STRIDE + j_in[None, :], mask=valid[:, None], other=0)
        lo, hi = _nibbles(zp)
        acc_lo = tl.dot(p, lo, acc_lo)
        acc_hi = tl.dot(p, hi, acc_hi)
    base = U + (pb.to(tl.int64) * splits + ps) * H * (2 * R2) + h[:, None] * (2 * R2) + j_out[None, :]
    tl.store(base, acc_lo)
    tl.store(base + R2, acc_hi)


@dataclass
class Layer:
    """Why: what one layer's decode reads of the shared code, with whitening inverses (Li) and block scales (w, LOG2E / sqrt(d)) folded into
    per-KV-head fp16 matrices WK [H_kv, d, r] and WV [H_kv, r, d] (code axis reordered [even | odd]) so decode uses grouped bmm with 8x fewer
    FLOPs and no per-step einsums. Per-head fp32 scales sK/sV preserve full fp16 dynamic range."""

    WK: torch.Tensor
    WV: torch.Tensor
    sK: torch.Tensor
    sV: torch.Tensor
    cK_f: torch.Tensor
    cV_f: torch.Tensor
    cK: torch.Tensor
    cV: torch.Tensor
    mu: torch.Tensor
    g2: int = -1
    s2: int = 0


def halves(Wb: torch.Tensor) -> torch.Tensor:
    return torch.cat([Wb[0::2], Wb[1::2]]).half().contiguous()


def layers(sh, D_list: list[torch.Tensor] | None = None, slices: list[tuple[int, int, int]] | None = None) -> list[Layer]:  # type: ignore[no-untyped-def]
    H, d = sh.H, sh.d
    D = H * d
    scale = LOG2E / d ** 0.5
    out = []
    for l in range(len(sh.L)):
        kc, vc = slice(2 * l * D, (2 * l + 1) * D), slice((2 * l + 1) * D, (2 * l + 2) * D)
        if D_list is not None:
            Wk_raw, Wv_raw = D_list[l][:, :D].float(), D_list[l][:, D:].float()
        else:
            Wk_raw, Wv_raw = sh.W[:, kc].float(), sh.W[:, vc].float()
        Wk_ord = torch.cat([Wk_raw[0::2], Wk_raw[1::2]]).view(-1, H, d)  # [r_layer, H, d]
        Wv_ord = torch.cat([Wv_raw[0::2], Wv_raw[1::2]]).view(-1, H, d)  # [r_layer, H, d]
        LiK, LiV = sh.Li[l][0].float(), sh.Li[l][1].float()  # [H, e, d]
        wK, wV = float(sh.w[2 * l]), float(sh.w[2 * l + 1])
        # why: fold LiK * (scale / wK) into WK [H, d, r_layer], and LiV / wV into WV [H, r_layer, d]; normalize each head to fp16 peak
        MK = torch.einsum("hed,rhe->hdr", LiK, Wk_ord) * (scale / wK)
        MV = torch.einsum("rhe,hed->hrd", Wv_ord, LiV) / wV
        sK = MK.abs().amax((1, 2)).clamp_min(1e-8)
        sV = MV.abs().amax((1, 2)).clamp_min(1e-8)
        WK = (MK / sK[:, None, None]).half().contiguous()
        WV = (MV / sV[:, None, None]).half().contiguous()
        cK, cV = sh.c[kc].float(), sh.c[vc].float()
        cK_f = torch.einsum("hed,he->hd", LiK, cK.view(H, d)) * (scale / wK)
        cV_f = torch.einsum("he,hed->hd", cV.view(H, d), LiV) / wV
        g2, s2 = (slices[l][0] // 2, slices[l][1] // 2) if slices is not None else (Wk_raw.shape[0] // 2, Wk_raw.shape[0] // 2)
        out.append(Layer(WK, WV, sK.contiguous(), sV.contiguous(), cK_f.contiguous(), cV_f.contiguous(), cK, cV, sh.mu[l].float(), g2, s2))
    return out


# why: the fastest block shapes from sweeps on the L4 (coalesced BT1=64 Pass 1 at 219 GB/s; Pass-2 occupancy scaled by r so all 58 SMs stay busy)
def _default_cfg(r: int, S_max: int, Hq: int = 16) -> dict[str, int]:
    bv_max = 128 if Hq >= 32 else 256
    w2_max = 4 if bv_max <= 128 else 8
    if S_max < 16384:
        return {"BT1": 64, "BK": 256, "W1": 4, "ST1": 2, "BT2": 32, "BV": 128, "W2": 4, "ST2": 2, "SPLITS": 8}
    if r <= 1024:
        return {"BT1": 64, "BK": 256, "W1": 4, "ST1": 3, "BT2": 32, "BV": 128, "W2": 4, "ST2": 3, "SPLITS": 32}
    if r <= 1536:
        return {"BT1": 64, "BK": 256, "W1": 4, "ST1": 3, "BT2": 32, "BV": bv_max, "W2": w2_max, "ST2": 3, "SPLITS": 32}
    if r <= 2048:
        bv = bv_max if S_max <= 65536 else 128
        return {"BT1": 64, "BK": 256, "W1": 4, "ST1": 3, "BT2": 32, "BV": bv, "W2": 4 if bv <= 128 else 8, "ST2": 3, "SPLITS": 32 if S_max <= 65536 else 16}
    return {"BT1": 64, "BK": 256, "W1": 4, "ST1": 3, "BT2": 32, "BV": 128, "W2": 4, "ST2": 3, "SPLITS": 8}


class Decoder:
    """Why: a decode step's attention for one layer: query heads q [Hq, d] or [B, Hq, d] at RoPE already applied, over codes Zp [S, r / 2]
    or [B, S, r / 2] whose tokens [t_lo, t_hi) are coded, plus exact keys and values kx, vx [H_kv, n, d] or [B, H_kv, n, d] (the sinks and
    the recent window). skip_eps > 0 enables sparse Pass 2 skipping 32-token blocks whose max-head normalized probability mass is below
    skip_eps (0.0 = 100% exact). Opt-in fused online softmax (cfg={'ONLINE': 1} or {'ONLINE_BV': 256}) eliminates the [B, Hq, S] score buffer."""

    def __init__(self, r: int, Hq: int, Hkv: int, d: int, theta: float, S_max: int, device: torch.device,
                 cfg: dict[str, int | str] | None = None, skip_eps: float = 0.0, B: int = 1,
                 inv_freq: torch.Tensor | None = None) -> None:
        self.r, self.Hq, self.Hkv, self.d, self.B = r, Hq, Hkv, d, B
        self.g = Hq // Hkv
        self.skip_eps = float(skip_eps)
        self.inv = (inv_freq.to(device=device, dtype=torch.float32) if inv_freq is not None else (1.0 / (theta ** (torch.arange(0, d, 2, device=device, dtype=torch.float32) / d)))).contiguous()
        self.scale = LOG2E / d ** 0.5
        self.cfg: dict[str, int | str] = dict(_default_cfg(r, S_max, Hq))
        if cfg:
            self.cfg.update(cfg)
        self.BT = int(self.cfg["BT1"])
        nb = triton.cdiv(S_max, self.BT)
        self.nb_sub = nb * (self.BT // SUB)
        off = torch.arange(self.BT, device=device, dtype=torch.float64)[:, None] * self.inv.double()[None, :]
        self.cosT, self.sinT = off.cos().float().contiguous(), off.sin().float().contiguous()

        want_online = bool(self.cfg.get("ONLINE", 0) or self.cfg.get("ONLINE_BV", 0))
        mode = str(self.cfg.get("ONLINE_MODE", "cuda"))
        self.online_mode = "none"
        self._cuda_lib: ctypes.CDLL | None = None
        self.ptxas_log = ""
        self.cosB: torch.Tensor | None = None
        self.sinB: torch.Tensor | None = None

        if want_online and self.skip_eps == 0.0 and device.type == "cuda":
            if mode == "triton_stripe":
                if int(self.cfg.get("ONLINE_BV", 0)) in (64, 128, 256) and (r, Hq, d) == (1536, 32, 128) and self.BT == 64:
                    self.online_mode = "triton_stripe"
            elif r in (1024, 1536, 2048) and Hq % 16 == 0 and d == 128 and self.BT >= 32:
                loaded = _load_online_cuda(device)
                if loaded is not None:
                    self._cuda_lib, self.ptxas_log = loaded
                    self.online_mode = "cuda"

        self.online = self.online_mode != "none"
        if self.online_mode == "cuda":
            self.splits = int(self.cfg["ONLINE_SPLITS"]) if "ONLINE_SPLITS" in self.cfg else _choose_online_splits(B, Hq, device)
            max_tiles32 = triton.cdiv(S_max + 64, 32)
            blk_off = (torch.arange(max_tiles32, device=device, dtype=torch.float64) * 32.0)[:, None] * self.inv.double()[None, :]
            self.cosB = blk_off.cos().float().contiguous()
            self.sinB = blk_off.sin().float().contiguous()
        else:
            self.splits = max(1, triton.cdiv(int(self.cfg["SPLITS"]), B))

        if self.online:
            self.nb_sub = self.splits
        self.S = None if self.online else torch.empty(B, Hq, nb * self.BT, device=device)
        self.M = torch.empty(B, self.nb_sub, Hq, device=device)
        self.Lsum = torch.empty(B, self.nb_sub, Hq, device=device)
        self.L16 = torch.empty(B, self.splits, Hq, device=device) if self.online_mode == "cuda" else None
        self.Mt = torch.empty(B, Hq, device=device)
        self.InvLt = torch.empty(B, Hq, device=device)
        self.Lcoded = torch.empty(B, Hq, device=device)
        self.Lkept = torch.empty(B, Hq, device=device)
        self.ActIdx = torch.empty(B, 1 if self.online else self.nb_sub, dtype=torch.int32, device=device)
        self.ActCount = torch.empty(B, dtype=torch.int32, device=device)
        self.zero_m = torch.full((B, Hq), float("-inf"), device=device)
        self.zero_l = torch.zeros(B, Hq, device=device)
        self.U = torch.empty(B, self.splits, Hq, r, device=device)
        self.heads = torch.arange(Hq, device=device) // self.g

    def prep(self, q: torch.Tensor, ly: Layer) -> tuple[torch.Tensor, ...]:
        # why: grouped query projection directly through folded WK [Hkv, d, r] (reading WK once for all B sequences), plus RoPE-mean A, B
        qf = q.float()
        half = self.d // 2
        mu = ly.mu[self.heads]
        qs = qf * self.scale
        if q.ndim == 2:
            q_hkv = qf.view(self.Hkv, self.g, self.d)
            qh = torch.bmm((q_hkv * ly.sK[:, None, None]).half(), ly.WK).view(self.Hq, self.r)
            QT = (2 * qh).T.contiguous()
            cst = (q_hkv * ly.cK_f[:, None, :]).sum(-1).view(self.Hq) + qh.float().sum(1)
            A = (qs[:, :half] * mu[:, :half] + qs[:, half:] * mu[:, half:]).T.contiguous()
            B = (qs[:, half:] * mu[:, :half] - qs[:, :half] * mu[:, half:]).T.contiguous()
            return QT, A, B, cst, qs
        Bsz = q.shape[0]
        q_hkv = qf.view(Bsz, self.Hkv, self.g, self.d).transpose(0, 1).reshape(self.Hkv, Bsz * self.g, self.d)
        qh_hkv = torch.bmm((q_hkv * ly.sK[:, None, None]).half(), ly.WK)
        qh = qh_hkv.view(self.Hkv, Bsz, self.g, self.r).transpose(0, 1).reshape(Bsz, self.Hq, self.r)
        QT = (2 * qh).transpose(1, 2).contiguous()
        cst = (qf.view(Bsz, self.Hkv, self.g, self.d) * ly.cK_f[None, :, None, :]).sum(-1).view(Bsz, self.Hq) + qh.float().sum(2)
        A = (qs[:, :, :half] * mu[None, :, :half] + qs[:, :, half:] * mu[None, :, half:]).transpose(1, 2).contiguous()
        Bs = (qs[:, :, half:] * mu[None, :, :half] - qs[:, :, :half] * mu[None, :, half:]).transpose(1, 2).contiguous()
        return QT, A, Bs, cst, qs

    def passes(self, QT: torch.Tensor, A: torch.Tensor, B: torch.Tensor, cst: torch.Tensor, ly: Layer, Zp: torch.Tensor,
               t_lo: int, t_hi: int, me: torch.Tensor | None = None, le: torch.Tensor | None = None,
               z_bar: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        # why: the work that reads the cache and WV: fused online single-pass (if self.online) or two-pass scores + values, then folded WV bmm
        Hq, r, c = self.Hq, self.r, self.cfg
        batched = QT.ndim == 3
        Bsz = QT.shape[0] if batched else 1
        assert Bsz <= self.B, f"batch size {Bsz} exceeds Decoder capacity B={self.B}"
        n = max(0, t_hi - t_lo)
        R2 = r // 2
        R2_stride = Zp.shape[-1]
        zp_b_stride = Zp.stride(0) if Zp.ndim == 3 else 0
        g2 = R2 if ly.g2 < 0 else ly.g2
        s2 = 0 if ly.g2 < 0 else ly.s2
        me_in = self.zero_m[:Bsz] if me is None else me
        le_in = self.zero_l[:Bsz] if le is None else le

        if self.online_mode == "cuda":
            assert self._cuda_lib is not None and self.L16 is not None and self.cosB is not None and self.sinB is not None
            need_tiles = triton.cdiv(max(1, t_hi) + 32, 32)
            if need_tiles > self.cosB.shape[0]:
                blk_off = (torch.arange(need_tiles, device=QT.device, dtype=torch.float64) * 32.0)[:, None] * self.inv.double()[None, :]
                self.cosB = blk_off.cos().float().contiguous()
                self.sinB = blk_off.sin().float().contiguous()
            stream = torch.cuda.current_stream(QT.device).cuda_stream
            rc = self._cuda_lib.launch_fused_online(
                R2, Zp.data_ptr(), QT.data_ptr(), A.data_ptr(), B.data_ptr(),
                cst.data_ptr(), self.cosT.data_ptr(), self.sinT.data_ptr(),
                self.cosB.data_ptr(), self.sinB.data_ptr(),
                me_in.data_ptr(), self.U.data_ptr(), self.M.data_ptr(),
                self.Lsum.data_ptr(), self.L16.data_ptr(),
                Bsz, Hq, t_lo, n, R2_stride, zp_b_stride, g2, s2, self.splits, self.splits, stream,
            )
            if rc != 0:
                raise RuntimeError(f"launch_fused_online failed with error code {rc}")
            _select_blocks[(Bsz,)](self.M, self.Lsum, me_in, le_in,
                                   self.Mt, self.InvLt, self.Lcoded, self.Lkept, self.ActIdx, self.ActCount,
                                   self.splits, self.nb_sub, 0.0, H=Hq, BLK=256, SKIP=False, num_warps=4)
            u_hkv = torch.empty((self.Hkv, Bsz * self.g, r), dtype=torch.float16, device=QT.device)
            rc2 = self._cuda_lib.launch_finalize_u(
                self.U.data_ptr(), self.M.data_ptr(), self.L16.data_ptr(),
                self.Mt.data_ptr(), self.InvLt.data_ptr(), u_hkv.data_ptr(),
                Bsz, self.splits, self.splits, Hq, self.Hkv, r, stream,
            )
            if rc2 != 0:
                raise RuntimeError(f"launch_finalize_u failed with error code {rc2}")
            mt, inv_lt, lcoded = self.Mt[:Bsz], self.InvLt[:Bsz], self.Lcoded[:Bsz]
            coded_mass = lcoded * inv_lt
            if not batched:
                oc = (torch.bmm(u_hkv, ly.WV, out_dtype=torch.float32) * ly.sV[:, None, None]).view(Hq, self.d)
                oc = oc + coded_mass[0, :, None] * ly.cV_f[self.heads]
                return oc, mt[0], inv_lt[0], coded_mass[0]
            oc_hkv = torch.bmm(u_hkv, ly.WV, out_dtype=torch.float32) * ly.sV[:, None, None]
            oc = oc_hkv.view(self.Hkv, Bsz, self.g, self.d).transpose(0, 1).reshape(Bsz, Hq, self.d)
            oc = oc + coded_mass[:, :, None] * ly.cV_f[self.heads][None, :, :]
            return oc, mt, inv_lt, coded_mass

        # why: BK and BV must divide g2 and (R2 - g2) so each tile stays cleanly inside either the global or local band slice
        bk_c, bv_c, w2_c = int(c["BK"]), int(c["BV"]), int(c["W2"])
        bk = bk_c if (g2 % bk_c == 0 and (R2 - g2) % bk_c == 0) else 128
        bv = bv_c if (g2 % bv_c == 0 and (R2 - g2) % bv_c == 0) else 128
        w2 = w2_c if bv == bv_c else 4
        use_skip = self.skip_eps > 0.0

        if self.online_mode == "triton_stripe":
            bv_on = int(c["ONLINE_BV"])
            nb_sub = self.splits
            _online[(R2 // bv_on, self.splits, Bsz)](
                Zp, QT, A, B, cst, self.inv, self.cosT, self.sinT, self.U, self.M, self.Lsum,
                t_lo, n, R2_stride, zp_b_stride, g2, s2, r, Hq, self.BT, bk, bv_on, self.splits,
                num_warps=int(c.get("ONLINE_WARPS", 8)), num_stages=1)
        else:
            assert self.S is not None
            nb = triton.cdiv(n, self.BT)
            nb_sub = triton.cdiv(n, SUB)
            NP = self.S.shape[2]
            _scores[(nb, Bsz)](Zp, QT, A, B, cst, self.inv, self.cosT, self.sinT, self.S, self.M, self.Lsum,
                               t_lo, n, NP, self.nb_sub, R2_stride, zp_b_stride, g2, s2,
                               R2=R2, H=Hq, BT=self.BT, BK=bk, NF=self.d // 2, STAGES=int(c["ST1"]), num_warps=int(c["W1"]))

        _select_blocks[(Bsz,)](self.M, self.Lsum, me_in, le_in,
                               self.Mt, self.InvLt, self.Lcoded, self.Lkept, self.ActIdx, self.ActCount,
                               nb_sub, self.nb_sub, self.skip_eps, H=Hq, BLK=256, SKIP=use_skip, num_warps=4)
        if self.online_mode == "triton_stripe":
            u_sum = torch.empty_like(self.U[:Bsz, 0], memory_format=torch.contiguous_format)
            _merge[(r // 256, Bsz * Hq)](self.U, self.M, self.Mt, u_sum, self.splits, r, Hq)
        else:
            assert self.S is not None
            NP = self.S.shape[2]
            if use_skip:
                _values_sparse[(R2 // bv, self.splits, Bsz)](Zp, self.S, self.Mt, self.ActIdx, self.ActCount, self.U,
                                                             t_lo, n, NP, self.nb_sub, self.splits, R2_stride, zp_b_stride, g2, s2,
                                                             R2=R2, H=Hq, BT=SUB, BV=bv, STAGES=int(c["ST2"]), num_warps=w2)
            else:
                bt2 = int(c["BT2"])
                per = triton.cdiv(triton.cdiv(n, self.splits), bt2) * bt2
                _values[(R2 // bv, self.splits, Bsz)](Zp, self.S, self.Mt, self.U, t_lo, n, NP, per, self.splits, R2_stride, zp_b_stride,
                                                      g2, s2, R2=R2, H=Hq, BT=bt2, BV=bv, STAGES=int(c["ST2"]), num_warps=w2)
            u_sum = self.U[:Bsz, 0] if self.splits == 1 else self.U[:Bsz].sum(1)
        mt, inv_lt, lcoded, lkept = self.Mt[:Bsz], self.InvLt[:Bsz], self.Lcoded[:Bsz], self.Lkept[:Bsz]
        u_norm = (2 * u_sum + lkept[:, :, None]) * inv_lt[:, :, None]
        if use_skip and z_bar is not None:
            p_tail = (lcoded - lkept) * inv_lt
            u_norm = u_norm + p_tail[:, :, None] * z_bar[None, None, :]
        coded_mass = lcoded * inv_lt
        if not batched:
            oc = (torch.bmm(u_norm[0].view(self.Hkv, self.g, r).half(), ly.WV, out_dtype=torch.float32) * ly.sV[:, None, None]).view(Hq, self.d)
            oc = oc + coded_mass[0, :, None] * ly.cV_f[self.heads]
            return oc, mt[0], inv_lt[0], coded_mass[0]
        u_hkv = u_norm.view(Bsz, self.Hkv, self.g, r).transpose(0, 1).reshape(self.Hkv, Bsz * self.g, r)
        oc_hkv = torch.bmm(u_hkv.half(), ly.WV, out_dtype=torch.float32) * ly.sV[:, None, None]
        oc = oc_hkv.view(self.Hkv, Bsz, self.g, self.d).transpose(0, 1).reshape(Bsz, Hq, self.d)
        oc = oc + coded_mass[:, :, None] * ly.cV_f[self.heads][None, :, :]
        return oc, mt, inv_lt, coded_mass

    def __call__(self, q: torch.Tensor, ly: Layer, Zp: torch.Tensor, t_lo: int, t_hi: int, kx: torch.Tensor, vx: torch.Tensor,
                 z_bar: torch.Tensor | None = None) -> torch.Tensor:
        QT, A, B, cst, qs = self.prep(q, ly)
        # why: exact sinks + window (~132 tokens) via grouped fp32 bmm (no Hkv->Hq duplication), BEFORE Pass 2 so _select_blocks sees total max
        if q.ndim == 2:
            se = torch.bmm(qs.view(self.Hkv, self.g, self.d), kx.float().transpose(1, 2)).view(self.Hq, -1)
            me = se.max(1).values
            pe = torch.exp2(se - me[:, None])
            le = pe.sum(1)
            oe = torch.bmm(pe.view(self.Hkv, self.g, -1), vx.float()).view(self.Hq, self.d)
            oc, mt, inv_lt, _ = self.passes(QT, A, B, cst, ly, Zp, t_lo, t_hi, me=me, le=le, z_bar=z_bar)
            return oc + oe * (torch.exp2(me - mt) * inv_lt)[:, None]
        Bsz = q.shape[0]
        kxf = kx.float().reshape(Bsz * self.Hkv, -1, self.d)
        vxf = vx.float().reshape(Bsz * self.Hkv, -1, self.d)
        se = torch.bmm(qs.view(Bsz * self.Hkv, self.g, self.d), kxf.transpose(1, 2)).view(Bsz, self.Hq, -1)
        me = se.max(2).values
        pe = torch.exp2(se - me[:, :, None])
        le = pe.sum(2)
        oe = torch.bmm(pe.view(Bsz * self.Hkv, self.g, -1), vxf).view(Bsz, self.Hq, self.d)
        oc, mt, inv_lt, _ = self.passes(QT, A, B, cst, ly, Zp, t_lo, t_hi, me=me, le=le, z_bar=z_bar)
        return oc + oe * (torch.exp2(me - mt) * inv_lt)[:, :, None]


def reference(q: torch.Tensor, sh, l: int, Z: torch.Tensor, t_lo: int, kx: torch.Tensor, vx: torch.Tensor,
              D_l: torch.Tensor | None = None, idx: torch.Tensor | None = None) -> torch.Tensor:  # type: ignore[no-untyped-def]
    # why: the same step by decoding every coded token's key and value (Shared.decode's layer l, fp32) and plain softmax attention
    pos = torch.arange(t_lo, t_lo + len(Z), device=Z.device)
    D = sh.H * sh.d
    Zl = Z.float() if idx is None else Z[:, idx].float()
    kv = []
    for b in range(2):
        cols = slice((2 * l + b) * D, (2 * l + b + 1) * D)
        Wblk = sh.W[:, cols].float() if D_l is None else D_l[:, b * D : (b + 1) * D].float()
        blk = (sh.c[cols] + Zl @ Wblk) / sh.w[2 * l + b]
        kv.append(torch.einsum("nhe,hed->nhd", blk.view(len(blk), sh.H, sh.d), sh.Li[l][b].float()))
    from kvbits import codes as cd
    k = kv[0] + cd.rope_offset(sh.mu[l].float(), pos, sh.theta, sh.d).transpose(0, 1)
    K = torch.cat([k.transpose(0, 1), kx.float()], 1)
    V = torch.cat([kv[1].transpose(0, 1), vx.float()], 1)
    g = q.shape[0] // sh.H
    K, V = K.repeat_interleave(g, 0), V.repeat_interleave(g, 0)
    s = torch.einsum("hd,hnd->hn", q.float(), K) / sh.d ** 0.5
    return torch.einsum("hn,hnd->hd", s.softmax(1), V)
