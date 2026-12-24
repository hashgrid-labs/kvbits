"""Why: trains the shared code on what it is for. Two matrices, nothing else: E writes a token's code, z = round((y - c) E), and D reads it,
y_hat = z D + c (decode_kernel attends to the codes through D exactly as it did through W). Both start at the frozen W (E its pseudo-inverse) and
are trained so that the frozen model, reading the codes, predicts the same next words as with its full cache: KL(full || codes) on ordinary text,
the rounding passing its gradient straight through. No write-time search.
Commands: check (gradients, memory, step time); train; slip (copy slips on DEV, against the frozen W and bf16)."""

import argparse
import glob
import hashlib
import json
import os
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager

if "--model" in sys.argv:
    os.environ["KVBITS_MODEL"] = sys.argv[sys.argv.index("--model") + 1]
os.environ.setdefault("KVBITS_MODEL", "Qwen3-0.6B-Base")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import numpy as np
import torch
from torch.utils.checkpoint import checkpoint

from kvbits import codes as cd
from kvbits.common import CACHE, DEV, RESULTS, gpu_lock, load_model, save, states, wiki_tokens
from kvbits.common import HERE as _REPO
import sys as _sys
if os.path.join(_REPO, 'scripts') not in _sys.path:
    _sys.path.insert(0, os.path.join(_REPO, 'scripts'))
from genrun import CUE, INIT, SEG, SINKS, WINDOW, P, prompts
from kvbits.shared import Fixed, Run, Shared

T, S_POS, LOCK_STEPS, HELD, REPEAT = 8192, 32_768, 40, 100_000, 2048
OUT = os.path.join(CACHE, "heal")


def band_slices(L: int, r: int, r_layer: int, g: int = 0, cyclic: bool = False) -> list[tuple[int, int, int]]:
    """Why: per-layer code slice (g, start_l, b): layer l reads global [0, g) and local [start_l, start_l + b) (wrapping mod r - g if cyclic),
    total r_layer. Aligned to multiples of 64 (32 bytes) for coalesced Triton loads."""
    if r_layer >= r:
        return [(r, r, 0)] * L
    b = r_layer - g
    local_len = r - g
    span = local_len - b
    assert g >= 0 and b >= 0 and g % 64 == 0 and b % 64 == 0 and span >= 0
    if cyclic:
        return [(g, g + (round(l * local_len / max(1, L) / 64) * 64) % local_len, b) for l in range(L)]
    return [(g, g + round(l * span / max(1, L - 1) / 64) * 64, b) for l in range(L)]


def band_indices(slices: list[tuple[int, int, int]], device: torch.device, r: int = 0) -> list[torch.Tensor]:
    out = []
    for g, s, b in slices:
        parts = []
        if g:
            parts.append(torch.arange(0, g, device=device, dtype=torch.long))
        if b:
            if r > 0 and s + b > r:
                local_len = r - g
                parts.append(g + (torch.arange(s - g, s - g + b, device=device, dtype=torch.long) % local_len))
            else:
                parts.append(torch.arange(s, s + b, device=device, dtype=torch.long))
        out.append(torch.cat(parts))
    return out


def _build_frame(model, tok) -> Shared:  # type: ignore[no-untyped-def]
    """Why: build the whitening frame (L, Li, w, mu, c) directly from the model in ~10s when no shared.py checkpoint exists (e.g., Qwen3-4B)."""
    from kvbits import calib as cb
    from kvbits.codes import remove_rope_mean

    init_path = os.path.join(CACHE, "shared", f"{INIT}.pt")
    if os.path.exists(init_path):
        sh = Shared.load(init_path)
        sh.W = sh.Gk = torch.empty(0, device=DEV)
        return sh
    frame_path = os.path.join(OUT, "frame.pt")
    if os.path.exists(frame_path):
        sh = Shared.load(frame_path)
        sh.W = sh.Gk = torch.empty(0, device=DEV)
        return sh
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    H, g_q, d = cb.head_dims(model)
    n_layers = model.config.num_hidden_layers
    theta = float(getattr(model.config, "rope_theta", None) or model.config.rope_parameters["rope_theta"])
    inv_freq = model.model.rotary_emb.inv_freq.detach().float().to(DEV)
    wiki = wiki_tokens("train", tok)
    chunk = 4096
    offs = [0, (S_POS - chunk) // 3, 2 * (S_POS - chunk) // 3, S_POS - chunk]
    Sq = [torch.zeros(H, d, d, dtype=torch.float64, device=DEV) for _ in range(n_layers)]
    K_all: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    V_all: list[list[torch.Tensor]] = [[] for _ in range(n_layers)]
    pos_all: list[torch.Tensor] = []
    st = states(model)
    for ci, off in enumerate(offs):
        ids = wiki[ci * chunk : (ci + 1) * chunk].to(DEV)[None]
        pos = torch.arange(chunk, device=DEV)
        pos[SINKS:] += off
        pos_all.append(pos[SINKS:])

        def cap(l: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
            qf = heads(q)[SINKS:].float().view(-1, H, g_q, d)  # [n, H, g, d]
            Sq[l] += torch.einsum("nhgd,nhge->hde", qf, qf).double()
            K_all[l].append(heads(k)[SINKS:].half().cpu())
            V_all[l].append(heads(v)[SINKS:].half().cpu())

        for s in st:
            s.codec, s.capture = None, cap
        try:
            hidden(model, ids, pos)
        finally:
            for s in st:
                s.capture = None
    pos_cat = torch.cat(pos_all)
    n_tot = len(pos_cat)
    L_list, Li_list, mus = [], [], []
    w = torch.ones(2 * n_layers, device=DEV)
    c_parts = []
    for l in range(n_layers):
        kl = torch.cat(K_all[l], 0).to(DEV)
        vl = torch.cat(V_all[l], 0).to(DEV)
        K_all[l] = V_all[l] = []
        _, mu = remove_rope_mean(kl, pos_cat, theta, inv_freq=inv_freq)
        Ak = (Sq[l] / (n_tot * g_q)).float()
        Av = cb.value_metric(model, l)
        Lk = [cd.sqrt_metric(Ak[h]) for h in range(H)]
        Lv = [cd.sqrt_metric(Av[h]) for h in range(H)]
        L_pair = (torch.stack([x[0] for x in Lk]), torch.stack([x[0] for x in Lv]))
        Li_pair = (torch.stack([x[1] for x in Lk]), torch.stack([x[1] for x in Lv]))
        L_list.append(L_pair)
        Li_list.append(Li_pair)
        mus.append(mu)
        k0 = kl.float() - cd.rope_offset(mu, pos_cat, theta, d, inv_freq=inv_freq).transpose(0, 1)
        yk = torch.einsum("nhd,hde->nhe", k0, L_pair[0]).reshape(n_tot, -1)
        yv = torch.einsum("nhd,hde->nhe", vl.float(), L_pair[1]).reshape(n_tot, -1)
        wk = float(1.0 / (yk - yk.mean(0)).pow(2).sum(1).mean().sqrt())
        wv = float(1.0 / (yv - yv.mean(0)).pow(2).sum(1).mean().sqrt())
        w[2 * l], w[2 * l + 1] = wk, wv
        c_parts += [yk.mean(0) * wk, yv.mean(0) * wv]
        del kl, vl, k0, yk, yv
    sh = Shared(torch.empty(0, device=DEV), torch.empty(0, device=DEV), torch.cat(c_parts), L_list, Li_list, w, mus, 16, 0, theta, H, d, inv_freq=inv_freq)
    torch.save(sh.__dict__, frame_path)
    print(f"built whitening frame for {os.environ['KVBITS_MODEL']} ({n_layers}L, H={H}, d={d}) in {time.time() - t0:.1f}s", flush=True)
    return sh


class Pair:
    """Why: the code's two matrices, kept per layer (E[l] [2 H d, r_layer], D[l] [r_layer, 2 H d]) so one layer's gradient is one layer's size.
    When r_layer < r, each layer reads/writes only its global + local-band slice of the r-variable code."""

    def __init__(self, sh: Shared, E: list[torch.Tensor], D: list[torch.Tensor], r: int = 0, g: int = 0, levels: int = 0, cyclic: bool = False) -> None:
        self.sh, self.E, self.D = sh, E, D
        self.r_layer = D[0].shape[0]
        self.r = r or self.r_layer
        self.g = g if self.r_layer < self.r else self.r
        self.levels = levels or sh.levels
        self.cyclic = cyclic
        self.slices = band_slices(len(D), self.r, self.r_layer, self.g, cyclic=cyclic)
        self.idx = band_indices(self.slices, D[0].device, r=self.r)

    @classmethod
    def start(cls) -> "Pair":
        sh = Shared.load(os.path.join(CACHE, "shared", f"{INIT}.pt"))
        W = sh.W.float()
        G = (W.double() @ W.double().T)
        G += cd.RIDGE * G.diagonal().mean() * torch.eye(len(G), device=DEV, dtype=torch.float64)
        E = (W.double().T @ torch.cholesky_inverse(torch.linalg.cholesky(G))).float()
        L = len(sh.L)
        out = cls(sh, [E[sh.cols(l)].clone() for l in range(L)], [W[:, sh.cols(l)].clone() for l in range(L)])
        sh.W = sh.Gk = torch.empty(0, device=DEV)
        return out

    @classmethod
    @torch.no_grad()
    def start_band(cls, model, tok, r: int, r_layer: int, g: int, levels: int = 16, cyclic: bool = False) -> "Pair":  # type: ignore[no-untyped-def]
        """Why: fast (~15s) residual-PCA + exact ridge initializer for smaller-r or global+layer-band codes, spanning positions 0..S_POS."""
        t0 = time.time()
        sh = _build_frame(model, tok)
        L, D2 = len(sh.L), 2 * sh.H * sh.d
        slices = band_slices(L, r, r_layer, g, cyclic=cyclic)
        idx = band_indices(slices, DEV, r=r)
        # why: 4 x 4096 tokens spanning [0, S_POS) uniformly so RoPE angles across the full 32k range are initialized
        wiki = wiki_tokens("train", tok)
        chunk = 4096
        offs = [0, (S_POS - chunk) // 3, 2 * (S_POS - chunk) // 3, S_POS - chunk]
        Y_orig: list[list[torch.Tensor]] = [[] for _ in range(L)]
        for ci, off in enumerate(offs):
            ids = wiki[ci * chunk : (ci + 1) * chunk].to(DEV)[None]
            pos = torch.arange(chunk, device=DEV)
            pos[SINKS:] += off
            keep = slice(SINKS, None)
            full(model, ids, pos, lambda l, k, v: Y_orig[l].append((sh.layer_target(l, k, v, pos)[keep] - sh.c[sh.cols(l)]).half()))
        Y0 = [torch.cat(ys, 0) for ys in Y_orig]
        del Y_orig
        Yres = [y.clone() for y in Y0]
        N = len(Y0[0])
        Z = torch.zeros(N, r, device=DEV)
        gen = torch.Generator(device=DEV).manual_seed(0)
        buckets: list[tuple[int, int, list[int]]] = []
        if g > 0:
            buckets.append((0, g, list(range(L))))
        step_b = 128 if r_layer < r else 256
        for c0 in range(g if r_layer < r else 0, r if r_layer < r else 0, step_b):
            k = min(step_b, r - c0)
            act = [l for l in range(L) if bool((idx[l] == c0).any())]
            buckets.append((c0, k, act))
        if r_layer >= r:
            buckets = [(0, r, list(range(L)))]
        for c0, k, act in buckets:
            qdim = min(N, k + 32)
            Q = torch.zeros(N, qdim, device=DEV)
            for l in act:
                Om = torch.randn(D2, qdim, device=DEV, generator=gen)
                Q.add_(Yres[l].float() @ Om)
            Q = torch.linalg.qr(Q)[0]
            for _ in range(2):
                Qn = torch.zeros_like(Q)
                for l in act:
                    Bl = Yres[l].float().T @ Q
                    Qn.add_(Yres[l].float() @ Bl)
                Q = torch.linalg.qr(Qn)[0]
            B_cat = torch.cat([Yres[l].float().T @ Q for l in act], 0)
            _, Sval, Vh = torch.linalg.svd(B_cat, full_matrices=False)
            u = Q @ (Vh[:k].T * Sval[:k])
            step = cd.UNIFORM_STEP[levels] * u.std(0).clamp_min(1e-12)
            zb = 2 * torch.floor(u / step + levels / 2).clamp(0, levels - 1) - (levels - 1)
            Z[:, c0 : c0 + k] = zb
            Gsub = (zb.T @ zb).double()
            for l in act:
                Dl = cd.solve_spd(Gsub, zb.T @ Yres[l].float())
                Yres[l] = (Yres[l].float() - zb @ Dl).half()
            del B_cat, Q, u
        del Yres
        # why: final exact joint least-squares D[l] on each layer's slice idx[l], and scaled banded pseudo-inverse E[l]
        D_list: list[torch.Tensor] = []
        G_all = torch.zeros(r, r, dtype=torch.float64, device=DEV)
        for l in range(L):
            Zl = Z[:, idx[l]]
            Dl = cd.solve_spd((Zl.T @ Zl).double(), Zl.T @ Y0[l].float())
            D_list.append(Dl)
            G_all[idx[l][:, None], idx[l]] += (Dl @ Dl.T).double()
        G_all += cd.RIDGE * G_all.diagonal().mean() * torch.eye(r, dtype=torch.float64, device=DEV)
        G_inv = torch.cholesky_inverse(torch.linalg.cholesky(G_all))
        E_list = [(D_list[l].double().T @ G_inv[idx[l][:, None], idx[l]]).float().contiguous() for l in range(L)]
        # why: match Z's std (keeps full int4 range instead of shrinking toward 0), then refit D[l] once on the actual quantized E codes
        H_hat = torch.zeros(N, r, device=DEV)
        for l in range(L):
            H_hat.index_add_(1, idx[l], Y0[l].float() @ E_list[l])
        sign = torch.where((Z * H_hat).sum(0) >= 0, 1.0, -1.0)
        alpha = sign * Z.std(0) / H_hat.std(0).clamp_min(1e-8)
        for l in range(L):
            E_list[l].mul_(alpha[idx[l]][None, :])
        Z_dep = cd.quantize(H_hat * alpha[None, :], levels)
        D_list = [cd.solve_spd((Z_dep[:, idx[l]].T @ Z_dep[:, idx[l]]).double(), Z_dep[:, idx[l]].T @ Y0[l].float()) for l in range(L)]
        num = den = 0.0
        for l in range(L):
            y = Y0[l].float()
            num += float((y - Z_dep[:, idx[l]] @ D_list[l]).pow(2).sum())
            den += float(y.pow(2).sum())
        print(f"start_band r={r} r_layer={r_layer} g={g} L={levels} cyclic={cyclic}: init rel_err={(num / den) ** 0.5:.4f} at_limit={float((Z_dep.abs() == levels - 1).float().mean()):.4f} ({time.time() - t0:.1f}s)", flush=True)
        del Y0, Z, G_all, G_inv, H_hat, Z_dep
        torch.cuda.empty_cache()
        return cls(sh, E_list, D_list, r=r, g=g, levels=levels, cyclic=cyclic)

    @classmethod
    def load(cls, name: str) -> "Pair":
        f = torch.load(os.path.join(OUT, f"{name}.pt"), map_location=DEV)
        init_path = os.path.join(CACHE, "shared", f"{INIT}.pt")
        frame_path = os.path.join(OUT, "frame.pt")
        sh = Shared.load(frame_path if os.path.exists(frame_path) and not os.path.exists(init_path) else init_path)
        sh.W = sh.Gk = torch.empty(0, device=DEV)
        return cls(sh, [x.float() for x in f["E"]], [x.float() for x in f["D"]], r=int(f.get("r", 0)), g=int(f.get("g", 0)), levels=int(f.get("levels", 0)), cyclic=bool(f.get("cyclic", False)))

    def encode_layers(self, ys: list[torch.Tensor]) -> torch.Tensor:
        if self.r_layer == self.r:
            return sum(y @ E for y, E in zip(ys, self.E))  # type: ignore[return-value]
        h = ys[0].new_zeros(len(ys[0]), self.r)
        for y, E, ix in zip(ys, self.E, self.idx):
            h = h.index_add(1, ix, y @ E)
        return h

    def centred(self, l: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        return self.sh.layer_target(l, k, v, pos) - self.sh.c[self.sh.cols(l)]

    def round(self, h: torch.Tensor) -> torch.Tensor:
        # why: the stored code; bounded STE when levels <= 4 (1-bit / 2-bit) prevents saturating weights from diverging
        q = cd.quantize(h.detach(), self.levels)
        if self.levels <= 4:
            top = float(self.levels - 1)
            soft = h.clamp(-top, top)
            return soft + (q - soft.detach())
        return h + (q - h.detach())

    def read(self, l: int, zb: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # why: layer l's keys and values [n, H, d] (bf16) from its slice of the codes in bf16
        D = self.sh.H * self.sh.d
        zl = zb if self.r_layer == self.r else zb[:, self.idx[l]]
        y = (zl @ self.D[l].bfloat16()).float() + self.sh.c[self.sh.cols(l)]
        k, v = self.sh.untarget(l, y[:, :D], y[:, D:], pos)
        return k.bfloat16(), v.bfloat16()


def heads(x: torch.Tensor) -> torch.Tensor:
    return x[0].transpose(0, 1)


def hidden(model, ids: torch.Tensor, pos: torch.Tensor, train: bool = False) -> torch.Tensor:  # type: ignore[no-untyped-def]
    # why: the model body over positions pos; when training, each layer is recomputed in the backward pass instead of kept
    m = model.model
    x = m.embed_tokens(ids)
    pe = m.rotary_emb(x, pos[None])
    for layer in m.layers:
        f = lambda x, layer=layer: (lambda o: o if isinstance(o, torch.Tensor) else o[0])(layer(x, position_embeddings=pe))  # noqa: E731
        x = checkpoint(f, x, use_reentrant=False) if train else f(x)
    return m.norm(x)


@torch.no_grad()
def full(model, ids: torch.Tensor, pos: torch.Tensor, fn) -> torch.Tensor:  # type: ignore[no-untyped-def]
    # why: the pass with the exact cache: fn(l, k, v) gets each layer's keys and values [n, H, d]; returns the last hidden states
    st = states(model)
    for s in st:
        s.codec, s.capture = None, lambda l, q, k, v: fn(l, heads(k), heads(v))
    try:
        return hidden(model, ids, pos)
    finally:
        for s in st:
            s.capture = None


def reading(model, ids: torch.Tensor, pos: torch.Tensor, kv: list[tuple[torch.Tensor, torch.Tensor]], train: bool = False) -> torch.Tensor:  # type: ignore[no-untyped-def]
    # why: the pass that reads the codes: old tokens decoded, the first SINKS and the last WINDOW exact
    st = states(model)
    for s, (k, v) in zip(st, kv):
        s.codec = Fixed(k.transpose(0, 1)[None], v.transpose(0, 1)[None], SINKS, WINDOW)
    try:
        return hidden(model, ids, pos, train)
    finally:
        if not train:
            for s in st:
                s.codec = None


def kl_grad(model, ht: torch.Tensor, hs: torch.Tensor, chunk: int = 512) -> tuple[float, torch.Tensor]:  # type: ignore[no-untyped-def]
    # why: mean KL(full || codes) over the positions and its gradient at hs, by chunks (all positions' logits would be 10 GB)
    tot, g = 0.0, torch.empty_like(hs)
    for i in range(0, len(hs), chunk):
        x = hs[i : i + chunk].detach().requires_grad_(True)
        with torch.no_grad():
            lt = model.lm_head(ht[i : i + chunk]).float().log_softmax(-1)
        with torch.enable_grad():
            loss = torch.nn.functional.kl_div(model.lm_head(x).float().log_softmax(-1), lt, log_target=True, reduction="sum") / len(hs)
        (g[i : i + chunk],) = torch.autograd.grad(loss, x)
        tot += float(loss)
    return tot, g


def step_grads(model, pair: Pair, ids: torch.Tensor, pos: torch.Tensor) -> float:  # type: ignore[no-untyped-def]
    ys: list[torch.Tensor] = []
    ht = full(model, ids, pos, lambda l, k, v: ys.append(pair.centred(l, k, v, pos)))
    h = pair.encode_layers(ys)
    zb = pair.round(h).bfloat16()
    hs = reading(model, ids, pos, [pair.read(l, zb, pos) for l in range(len(pair.D))], True)
    # why: the first WINDOW positions read no code
    loss, g = kl_grad(model, ht[0, WINDOW:], hs[0, WINDOW:])
    hs.backward(torch.cat([torch.zeros_like(hs[:, :WINDOW]), g[None]], 1))
    for s in states(model):
        s.codec = None
    return loss


@torch.no_grad()
def loss_only(model, pair: Pair, ids: torch.Tensor, pos: torch.Tensor, lo: int = WINDOW) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    h = torch.zeros(ids.shape[1], pair.r, device=DEV)
    ht = full(model, ids, pos, lambda l, k, v: h.index_add_(1, pair.idx[l], pair.centred(l, k, v, pos) @ pair.E[l]) if pair.r_layer < pair.r else h.add_(pair.centred(l, k, v, pos) @ pair.E[l]))
    z = pair.round(h)
    zb = z.bfloat16()
    hs = reading(model, ids, pos, [pair.read(l, zb, pos) for l in range(len(pair.D))])
    return kl_grad(model, ht[0, lo:], hs[0, lo:])[0], float((z.abs() == pair.levels - 1).float().mean())


def python_tokens(tok, n: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    # why: the installed packages' own source files, at most 4,096 tokens of each, in the order of their paths' hashes
    path = os.path.join(CACHE, f"python_{n}.npy")
    if not os.path.exists(path):
        root = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".venv", "lib")
        files = sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True), key=lambda f: hashlib.sha1(os.path.relpath(f, root).encode()).hexdigest())
        ids: list[int] = []
        seen: set[str] = set()
        for f in files:
            t = open(f, errors="ignore").read()
            key = hashlib.sha1(t.encode(errors="ignore")).hexdigest()
            if len(t) < 500 or key in seen:
                continue
            seen.add(key)
            ids += tok(t[:40_000])["input_ids"][:4096]
            if len(ids) >= n:
                break
        np.save(path, np.array(ids[:n], dtype=np.int32))
    return torch.from_numpy(np.load(path).astype(np.int64))


def sources(tok) -> dict[str, torch.Tensor]:  # type: ignore[no-untyped-def]
    out = {"wikitext-train": wiki_tokens("train", tok), "python": python_tokens(tok, 2_000_000)}
    own_path = os.path.join(CACHE, "selfgen_512.npy")
    if os.path.exists(own_path):
        out["own samples"] = torch.from_numpy(np.load(own_path).reshape(-1).astype(np.int64))
    return out


def positions(rng: np.random.Generator, jump: bool = False) -> torch.Tensor:
    # why: the first tokens at 0, the rest up to 32k; with jump=True, half contiguous (clamped for uniform tail coverage) and half with a gap
    # before the repeat tail so queries near 32k attend back across full 32k distances
    p = torch.arange(T, device=DEV)
    if not jump:
        p[SINKS:] += int(rng.integers(0, S_POS - T + 1))
        return p
    if rng.random() < 0.5:
        off = int(np.clip(rng.integers(-T // 2, S_POS - T // 2 + 1), 0, S_POS - T))
        p[SINKS:] += off
    else:
        split = T - REPEAT
        hi_off = int(rng.integers(0, S_POS - T + 1))
        lo_off = int(rng.integers(0, hi_off + 1))
        p[SINKS:split] += lo_off
        p[split:] += hi_off
    return p


def sample(src: dict[str, torch.Tensor], i: int, rng: np.random.Generator, held: bool = False, jump: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    # why: T tokens of one source, the sources in turn; each source's last HELD tokens are never trained on
    x = list(src.values())[i % len(src)]
    lo, hi = (len(x) - HELD, len(x) - T) if held else (0, len(x) - HELD - T)
    o = int(rng.integers(lo, hi + 1))
    return x[o : o + T].to(DEV)[None], positions(rng, jump=jump and not held)


def repeat(ids: torch.Tensor, n: int, rng: np.random.Generator) -> torch.Tensor:
    """Why: the last n tokens become passages of the sequence's own earlier text, each 32 to 256 tokens from anywhere in it, so predicting them
    means copying from the codes. No labels: the loss is still the distance to the full cache's predictions."""
    x, at = ids.clone(), T - n
    while at < T:
        m = int(rng.integers(32, 257))
        o = int(rng.integers(0, T - n - m + 1))
        k = min(m, T - at)
        x[0, at : at + k] = ids[0, o : o + k]
        at += k
    return x


def held_out(model, pair: Pair, src: dict[str, torch.Tensor], n: int = 12) -> dict[str, object]:  # type: ignore[no-untyped-def]
    # why: ordinary text, the same sequences for every run; "repeats" is the KL on the repeated part alone of six other sequences
    rng = np.random.default_rng(1)
    r = [loss_only(model, pair, *sample(src, i, rng, True)) for i in range(n)]
    names = list(src)
    rng, copy = np.random.default_rng(2), []
    for i in range(6):
        ids, pos = sample(src, i, rng, True)
        copy.append(loss_only(model, pair, repeat(ids, REPEAT, rng), pos, T - REPEAT)[0])
    return {"repeats": round(float(np.mean(copy)), 4), "kl": float(np.mean([x[0] for x in r])), "by_source": {s: round(float(np.mean([r[i][0] for i in range(j, n, len(names))])), 4) for j, s in enumerate(names)}, "at_limit": round(float(np.mean([x[1] for x in r])), 4)}


def train(steps: int, lr: float, total: int, name: str, rep: int, r: int = 4096, r_layer: int = 4096, g_vars: int = 0, pos_jump: bool = False, resume: str = "", levels: int = 16, cyclic: bool = False) -> None:
    """Why: Adam, one sequence a step. Each of the code's numbers has its own scale (its row of D, its column of E; they differ about 100x), so
    its step is lr times its own mean size: every number learns at the same relative speed. Warm-up, then cosine to 10% over total steps."""
    os.makedirs(OUT, exist_ok=True)
    with gpu_lock():
        model, tok = load_model()
        src = sources(tok)
        pair = Pair.load(resume) if resume else (Pair.start() if (r == 4096 and r_layer == 4096 and levels == 16) else Pair.start_band(model, tok, r, r_layer, g_vars, levels=levels, cyclic=cyclic))
        params = pair.E + pair.D
        # why: per-coordinate mean scale across the layers that touch each coordinate
        se, sd, cnt = torch.zeros(pair.r, device=DEV), torch.zeros(pair.r, device=DEV), torch.zeros(pair.r, device=DEV)
        for E, D, ix in zip(pair.E, pair.D, pair.idx):
            se.index_add_(0, ix, E.abs().mean(0))
            sd.index_add_(0, ix, D.abs().mean(1))
            cnt.index_add_(0, ix, torch.ones_like(ix, dtype=torch.float32))
        se, sd = (se / cnt.clamp_min(1)).clamp_min(1e-8), (sd / cnt.clamp_min(1)).clamp_min(1e-8)
        rel = [se[ix][None] for ix in pair.idx] + [sd[ix][:, None] for ix in pair.idx]
        for p in params:
            p.requires_grad_(True)
        m, s2 = [torch.zeros_like(p) for p in params], [torch.zeros_like(p) for p in params]
        log = [{"step": 0, **held_out(model, pair, src)}]
        print(log[-1], flush=True)
    # why: a generator of its own, so runs with and without repeats see the same text at the same positions
    rng, rng2 = np.random.default_rng(0), np.random.default_rng(3)
    b1, b2 = 0.9, 0.999
    step, curve, t0 = 0, [], time.time()
    while step < steps:
        with gpu_lock():
            for _ in range(min(LOCK_STEPS, steps - step)):
                ids, pos = sample(src, step, rng, jump=pos_jump)
                curve.append(step_grads(model, pair, repeat(ids, rep, rng2) if rep else ids, pos))
                step += 1
                a = lr * min(1.0, step / 20) * (0.1 + 0.45 * (1 + np.cos(np.pi * step / total)))
                with torch.no_grad():
                    for p, mi, si, ri in zip(params, m, s2, rel):
                        g = p.grad
                        assert g is not None
                        mi.lerp_(g, 1 - b1)
                        si.mul_(b2).addcmul_(g, g, value=1 - b2)
                        p.sub_(ri * mi / ((si / (1 - b2**step)).sqrt() + 1e-20), alpha=a / (1 - b1**step))
                        p.grad = None
            log.append({"step": step, "train_kl": round(float(np.mean(curve[-LOCK_STEPS:])), 4), **held_out(model, pair, src), "seconds": round(time.time() - t0)})
            print(log[-1], flush=True)
            if step % 200 == 0 or step == steps:
                torch.save({"E": [p.detach().cpu() for p in pair.E], "D": [p.detach().cpu() for p in pair.D], "step": step, "lr": lr, "r": pair.r, "r_layer": pair.r_layer, "g": pair.g, "levels": pair.levels, "cyclic": pair.cyclic}, os.path.join(OUT, f"{name}.pt"))
    save(f"heal_{name}", {"steps": steps, "total": total, "lr": lr, "r": pair.r, "r_layer": pair.r_layer, "g": pair.g, "levels": pair.levels, "cyclic": pair.cyclic, "pos_jump": pos_jump, "tokens": steps * T, "text": list(src), "repeat": rep, "start": INIT, "log": log, "curve": [round(x, 4) for x in curve]})


def check() -> None:
    """Why: before training: the untrained pair gives what the frozen W's rounded codes give; grouped-head block-sparse attention has the right
    gradient (against a dense mask); the loss falls along its gradient by the predicted amount; one step's memory and time."""
    from kvbits import common

    with gpu_lock():
        model, tok = load_model()
        pair = Pair.start()
        L, H, d = len(pair.D), pair.sh.H, pair.sh.d
        g = torch.Generator(device=DEV).manual_seed(0)
        Hq = model.config.num_attention_heads
        s = 2048
        q, k, v, kh, vh = [torch.randn(1, h, s, d, device=DEV, generator=g) for h in (Hq, H, H, H, H)]
        kh.requires_grad_(True), vh.requires_grad_(True)
        i = torch.arange(s, device=DEV)
        old = i[None] <= i[:, None] - WINDOW
        mask = torch.cat([old, ~old & (i[None] <= i[:, None])], 1)
        o1 = common.window_attention(q, kh, vh, k, v, WINDOW)
        o2 = torch.nn.functional.scaled_dot_product_attention(q, torch.cat([kh, k], 2), torch.cat([vh, v], 2), attn_mask=mask, enable_gqa=True)
        t = torch.randn_like(o1)
        g1, g2 = [torch.autograd.grad((o * t).sum(), (kh, vh)) for o in (o1, o2)]
        print("attention gradient, relative error to a dense mask", [f"{float((a - b).norm() / b.norm()):.1e}" for a, b in zip(g1, g2)], flush=True)
        ids = wiki_tokens("train", tok)[:T].to(DEV)[None]
        rng = np.random.default_rng(0)
        pos = positions(rng)
        sh = Shared.load(os.path.join(CACHE, "shared", f"{INIT}.pt"))
        h, hw = torch.zeros(T, 4096, device=DEV), torch.zeros(T, 4096, device=DEV)

        def add(l: int, k: torch.Tensor, v: torch.Tensor) -> None:
            y = pair.centred(l, k, v, pos)
            h.add_(y @ pair.E[l])
            hw.add_(y @ sh.W[:, sh.cols(l)].T)

        full(model, ids, pos, add)
        a, b = cd.quantize(h, 16), cd.quantize(hw @ sh.Gk, 16)
        print("codes equal to the frozen W's rounded seed", round(float((a == b).float().mean()), 5), "half-precision E", round(float((cd.quantize(sum_half(model, pair, ids, pos), 16) == a).float().mean()), 5), flush=True)
        del sh, h, hw
        for p in pair.E + pair.D:
            p.requires_grad_(True)
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            torch.cuda.synchronize()
            t0 = time.time()
            for p in pair.E + pair.D:
                p.grad = None
            l0 = step_grads(model, pair, ids, pos)
            torch.cuda.synchronize()
            print("loss", round(l0, 5), "step seconds", round(time.time() - t0, 2), "peak GB without Adam", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
        # why: a step along D's gradient: the codes do not move, so the loss is smooth in D and must fall by eps |g|^2 at first order
        with torch.no_grad():
            gd = [p.grad.clone() for p in pair.D]  # type: ignore[union-attr]
            n2 = float(sum((x**2).sum() for x in gd))
            for want in (0.02, 0.05):
                eps = want * l0 / n2
                r = []
                for sign in (1, -1):
                    for p, x in zip(pair.D, gd):
                        p.add_(x, alpha=sign * eps)
                    r.append(loss_only(model, pair, ids, pos)[0])
                    for p, x in zip(pair.D, gd):
                        p.sub_(x, alpha=sign * eps)
                print("gradient of D: predicted change", round(2 * want * l0, 5), "measured", round(r[0] - r[1], 5), flush=True)


@torch.no_grad()
def sum_half(model, pair: Pair, ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:  # type: ignore[no-untyped-def]
    # why: E as deployment would keep it (fp16)
    h = torch.zeros(ids.shape[1], pair.D[0].shape[0], device=DEV)
    scale = [E.abs().max() for E in pair.E]
    full(model, ids, pos, lambda l, k, v: h.add_(pair.centred(l, k, v, pos) @ ((pair.E[l] / scale[l]).half().float() * scale[l])))
    return h


@contextmanager
def patient_lock() -> Iterator[None]:
    # why: a job outside the lock can hold most of the card; wait until a pass fits (about 7 GB beyond what this process holds)
    while True:
        with gpu_lock():
            torch.cuda.empty_cache()
            if torch.cuda.mem_get_info()[0] > 9e9:
                yield
                return
        time.sleep(15)


@torch.no_grad()
def slip(names: list[str], n: int, alone: bool = False) -> None:
    """Why: the first wrong token of each copy, as in ropeform.py: greedy output equals the source up to its first miss, so one pass over the
    prompt and its three repeated spans gives it. The frozen W's arm is the deployed one (with its search). alone: a pass per span, each straight
    after the prompt as in genrun.py's phase A (after an earlier copy the next one is easier)."""
    import genrun

    genrun.SPLITS["dev"]["n"] = n
    with gpu_lock():
        model, tok = load_model()
    per = 1 if alone else 3
    S = P + per * SEG
    pos = torch.arange(S, device=DEV)
    at = torch.cat([torch.arange(P + j * SEG + CUE, P + (j + 1) * SEG, device=DEV) for j in range(per)])
    first: dict[str, list[list[int]]] = {}
    kls: dict[str, list[float]] = {}
    rows = prompts(tok, "dev")
    allids = [torch.cat([row["ids"], *x])[None] for row in rows for x in ([[s] for s in row["S"]] if alone else [row["S"]])]  # type: ignore
    exact: list[torch.Tensor] = []
    # why: an arm takes up to an hour; finished prompts are kept as they come, so a crash costs one prompt
    part = os.path.join(RESULTS, f"heal_slip_{'alone_' if alone else ''}{'_'.join(names)}_{n}.part.json")
    if os.path.exists(part):
        with open(part) as fh:
            old = json.load(fh)
        first, kls = old["first_error"], old["kl_filler"]

    def score(name: str, i: int, ids: torch.Tensor, h: torch.Tensor) -> None:
        ok = (model.lm_head(h[0, at - 1]).float().argmax(-1) == ids[0, at]).view(per, -1).cpu()
        miss = [int(x.int().argmin()) if not x.all() else ok.shape[1] for x in ok]
        if alone and i % 3:
            first[name][-1] += miss
            return
        first.setdefault(name, []).append(miss)
        if name != "bf16":
            kls.setdefault(name, []).append(kl_grad(model, exact[i // (3 // per)].to(DEV), h[0, P - 4096 : P])[0])

    for name in ["bf16", "frozen W", *names]:
        with gpu_lock():
            if name == "frozen W":
                run = Run(model, Shared.load(os.path.join(CACHE, "shared", f"{INIT}.pt")), SINKS, WINDOW)
            elif name != "bf16":
                pair = Pair.start() if name == "untrained" else Pair.load(name)
        have = len(first.get(name, []))
        for i, x in enumerate(allids):
            # why: a finished prompt is skipped, except that bf16's hidden states are needed by every later arm's KL
            if i // (3 // per) < have and (name != "bf16" or (alone and i % 3)):
                continue
            with patient_lock():
                ids = x.to(DEV)
                if name == "bf16":
                    h = full(model, ids, pos, lambda l, k, v: None)
                    if not (alone and i % 3):
                        exact.append(h[0, P - 4096 : P].cpu())
                elif name == "frozen W":
                    h = run.hidden(ids)
                else:
                    f = torch.zeros(S, pair.r, device=DEV)
                    full(model, ids, pos, lambda l, k, v: f.index_add_(1, pair.idx[l], pair.centred(l, k, v, pos) @ pair.E[l]) if pair.r_layer < pair.r else f.add_(pair.centred(l, k, v, pos) @ pair.E[l]))
                    zb = pair.round(f).bfloat16()
                    h = reading(model, ids, pos, [pair.read(l, zb, pos) for l in range(len(pair.D))])
                if i // (3 // per) >= have:
                    score(name, i, ids, h)
            if not alone or i % 3 == 2:
                with open(part + ".tmp", "w") as fh:
                    json.dump({"first_error": first, "kl_filler": kls}, fh)
                os.replace(part + ".tmp", part)
        run = pair = None  # type: ignore[assignment]
        torch.cuda.empty_cache()
        print(name, "done", flush=True)
    free = SEG - CUE
    ix = np.random.default_rng(0).integers(0, n, (4000, n))
    F = {k: np.array(v) for k, v in first.items()}
    rate = {k: (100 * (v < free).sum(1)[ix].sum(1) / np.minimum(v + 1, free).sum(1)[ix].sum(1)) for k, v in F.items()}
    out = {}
    for k, v in F.items():
        ci, dif = np.percentile(rate[k], [2.5, 97.5]), np.percentile(rate[k] - rate["frozen W"], [2.5, 97.5])
        out[k] = {"slips_per_100": float(100 * (v < free).sum() / np.minimum(v + 1, free).sum()), "ci": ci.tolist(), "minus_frozen_ci": dif.tolist(), "prefix": float(v.mean()), "perfect": float((v == free).mean()), "kl_filler": float(np.mean(kls[k])) if k in kls else 0.0}
        print(f"{k:22s} slips/100 {out[k]['slips_per_100']:5.2f} [{ci[0]:.2f}, {ci[1]:.2f}]  minus frozen W [{dif[0]:+.2f}, {dif[1]:+.2f}]  prefix {v.mean():.1f}/{free}  perfect {out[k]['perfect']:.2f}  KL on filler {out[k]['kl_filler']:.4f}")
    save(f"heal_slip_{'alone_' if alone else ''}{'_'.join(names)}_{n}", {"n": n, "first_error": first, "kl_filler": kls, "summary": out})


def main() -> None:
    global S_POS, T, REPEAT
    torch.backends.cuda.matmul.allow_tf32 = False
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["check", "train", "slip"])
    a.add_argument("--model", default="", help="KVBITS_MODEL name under ~/kvbits-downloads")
    a.add_argument("--seq-len", type=int, default=T, help="training sequence length T")
    a.add_argument("--steps", type=int, default=600)
    a.add_argument("--total", type=int, default=0, help="length of the learning-rate schedule (default: steps)")
    a.add_argument("--lr", type=float, default=1e-3)
    a.add_argument("--name", default="")
    a.add_argument("--repeat", type=int, default=0, help="how many of a sequence's last tokens repeat its earlier passages")
    a.add_argument("--r", type=int, default=4096, help="total int4 code variables per token")
    a.add_argument("--r-layer", type=int, default=4096, help="variables read/written per layer (< r enables global+band sharding)")
    a.add_argument("--global-vars", type=int, default=256, help="global variables shared by all layers when r_layer < r")
    a.add_argument("--levels", type=int, default=16, help="quantization levels per variable (16=int4, 4=int2, 2=1-bit)")
    a.add_argument("--cyclic", action="store_true", help="wrap local band around as a cyclic ring buffer over [g, r)")
    a.add_argument("--pos-jump", action="store_true", help="uniform tail positions + random gap before repeat passages")
    a.add_argument("--s-pos", type=int, default=S_POS, help="max training position (add margin past eval length so tail tokens train as sources)")
    a.add_argument("--resume", default="", help="resume training from an existing heal checkpoint name")
    a.add_argument("--names", nargs="*", default=[])
    a.add_argument("--n", type=int, default=20)
    a.add_argument("--alone", action="store_true", help="slip: every copy straight after the prompt")
    o = a.parse_args()
    S_POS = o.s_pos
    T = o.seq_len
    if o.repeat:
        REPEAT = o.repeat
    if o.cmd == "check":
        check()
    elif o.cmd == "train":
        train(o.steps, o.lr, o.total or o.steps, o.name or f"lr{o.lr:g}_st{o.steps}", o.repeat, o.r, o.r_layer, o.global_vars, o.pos_jump, o.resume, o.levels, o.cyclic)
    else:
        slip(o.names, o.n, o.alone)


if __name__ == "__main__":
    main()
