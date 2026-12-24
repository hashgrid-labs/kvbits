"""Why: the decode kernel's step must equal attention over the decoded cache (Shared.decode's keys and values) up to fp16 rounding of q~,
W and the probabilities (~0.5% with random queries at 4x, peakier than the model's, against the code's own 15-20%). The flat case is
attention spread evenly over tokens with the same extreme code: the code sum then reaches 15 x the tokens, past fp16's 65,504."""

import math
import os
import sys

import torch

os.environ.setdefault("KVBITS_MODEL", "Qwen3-0.6B-Base")
from kvbits.common import CACHE, DEV, gpu_lock  # noqa: E402
from kvbits.decode_kernel import Decoder, layers, pack, reference  # noqa: E402
from kvbits.shared import Shared  # noqa: E402

NAME = sys.argv[1] if len(sys.argv) > 1 else "online_v4096_calib425984x32768p2_doc8192_decay1_frozen426k_warm"


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    with gpu_lock():
        _run()


def _run() -> None:
    sh = Shared.load(os.path.join(CACHE, "shared", f"{NAME}.pt"))
    lys = layers(sh)
    r = sh.W.shape[0]
    g = torch.Generator(device=DEV).manual_seed(0)
    worst = 0.0
    for S in (300, 4096, 40000):
        dec = Decoder(r, 16, sh.H, sh.d, sh.theta, S, DEV)
        t_lo, t_hi = 4, S - 128
        Z = (torch.randint(0, 16, (S, r), device=DEV, generator=g) * 2 - 15).float()
        Zp = pack(Z)
        for l in (0, 13, 27):
            q = torch.randn(16, sh.d, device=DEV, generator=g) * 4
            kx = torch.randn(sh.H, 132, sh.d, device=DEV, generator=g).bfloat16() * 3
            vx = torch.randn(sh.H, 132, sh.d, device=DEV, generator=g).bfloat16()
            out = dec(q, lys[l], Zp, t_lo, t_hi, kx, vx)
            ref = reference(q, sh, l, Z[t_lo:t_hi], t_lo, kx, vx)
            err = ((out - ref).norm() / ref.norm()).item()
            worst = max(worst, err if math.isfinite(err) else math.inf)
            print(f"S {S:6d} layer {l:2d} rel err {err:.2e}")
        Zf = torch.full((S, r), 15.0, device=DEV)
        Zf[:, 1::2] = -15.0
        q = torch.randn(16, sh.d, device=DEV, generator=g) * 1e-4
        out = dec(q, lys[13], pack(Zf), t_lo, t_hi, kx, vx)
        ref = reference(q, sh, 13, Zf[t_lo:t_hi], t_lo, kx, vx)
        err = ((out - ref).norm() / ref.norm()).item()
        worst = max(worst, err if math.isfinite(err) else math.inf)
        print(f"S {S:6d} flat     rel err {err:.2e}")
    # why: also verify global + layer-band sharded decode (r_layer=1536, g=256 out of r=4096) against reference()
    from kvbits.heal import band_indices, band_slices

    S_b = 4096
    slices = band_slices(len(sh.L), r, 1536, 256)
    idxs = band_indices(slices, DEV)
    D_list = [sh.W[idxs[l], sh.cols(l)].contiguous() for l in range(len(sh.L))]
    lys_b = layers(sh, D_list, slices)
    dec_b = Decoder(1536, 16, sh.H, sh.d, sh.theta, S_b, DEV)
    Z = (torch.randint(0, 16, (S_b, r), device=DEV, generator=g) * 2 - 15).float()
    Zp = pack(Z)
    for l in (0, 13, 27):
        q = torch.randn(16, sh.d, device=DEV, generator=g) * 4
        kx = torch.randn(sh.H, 132, sh.d, device=DEV, generator=g).bfloat16() * 3
        vx = torch.randn(sh.H, 132, sh.d, device=DEV, generator=g).bfloat16()
        out = dec_b(q, lys_b[l], Zp, 4, S_b - 128, kx, vx)
        ref = reference(q, sh, l, Z[4 : S_b - 128], 4, kx, vx, D_l=D_list[l], idx=idxs[l])
        err = ((out - ref).norm() / ref.norm()).item()
        worst = max(worst, err if math.isfinite(err) else math.inf)
        print(f"S {S_b:6d} band l{l:2d} rel err {err:.2e}")
    # why: verify batched (B=4) band-sharded decode matches per-item reference()
    B_t = 4
    dec_bt = Decoder(1536, 16, sh.H, sh.d, sh.theta, S_b, DEV, B=B_t)
    Zb = (torch.randint(0, 16, (B_t, S_b, r), device=DEV, generator=g) * 2 - 15).float()
    Zpb = torch.stack([pack(Zb[b]) for b in range(B_t)]).contiguous()
    qb = torch.randn(B_t, 16, sh.d, device=DEV, generator=g) * 4
    kxb = torch.randn(B_t, sh.H, 132, sh.d, device=DEV, generator=g).bfloat16() * 3
    vxb = torch.randn(B_t, sh.H, 132, sh.d, device=DEV, generator=g).bfloat16()
    out_b = dec_bt(qb, lys_b[13], Zpb, 4, S_b - 128, kxb, vxb)
    refs_b = torch.stack([reference(qb[b], sh, 13, Zb[b, 4 : S_b - 128], 4, kxb[b], vxb[b], D_l=D_list[13], idx=idxs[13]) for b in range(B_t)])
    err = ((out_b - refs_b).norm() / refs_b.norm()).item()
    worst = max(worst, err if math.isfinite(err) else math.inf)
    print(f"S {S_b:6d} B={B_t} l13 rel err {err:.2e}")
    # why: verify cyclic ring-buffer sector decode (both non-wrapping and wrapping layers, B=1 and B=4, r_layer=1024 and 1536)
    for r_sec in (1024, 1536):
        slices_c = band_slices(len(sh.L), r, r_sec, 256, cyclic=True)
        idxs_c = band_indices(slices_c, DEV, r=r)
        D_c = [sh.W[idxs_c[l], sh.cols(l)].contiguous() for l in range(len(sh.L))]
        lys_c = layers(sh, D_c, slices_c)
        dec_c = Decoder(r_sec, 16, sh.H, sh.d, sh.theta, S_b, DEV)
        for l in (0, 13, 24, 27):
            q = torch.randn(16, sh.d, device=DEV, generator=g) * 4
            kx = torch.randn(sh.H, 132, sh.d, device=DEV, generator=g).bfloat16() * 3
            vx = torch.randn(sh.H, 132, sh.d, device=DEV, generator=g).bfloat16()
            out = dec_c(q, lys_c[l], Zp, 4, S_b - 128, kx, vx)
            ref = reference(q, sh, l, Z[4 : S_b - 128], 4, kx, vx, D_l=D_c[l], idx=idxs_c[l])
            err = ((out - ref).norm() / ref.norm()).item()
            worst = max(worst, err if math.isfinite(err) else math.inf)
            wraps = slices_c[l][1] + slices_c[l][2] > r
            print(f"S {S_b:6d} sector{r_sec} l{l:2d} (wrap={int(wraps)}) rel err {err:.2e}")
    print("worst", f"{worst:.2e}")
    sys.exit(0 if worst < 1e-2 else 1)


if __name__ == "__main__":
    main()
