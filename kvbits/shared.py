import argparse
import math
import os
import sys
import time

# why: wide targets allocate and free multi-GB blocks; expandable segments keep them from fragmenting the L4's memory
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
# why: common reads the model at import; --model sets it first, so one queue can run both models
if "--model" in sys.argv:
    os.environ["KVBITS_MODEL"] = sys.argv[sys.argv.index("--model") + 1]
from dataclasses import dataclass, fields

import numpy as np
import torch
import torch.nn.functional as F

from kvbits import calib as cb
from kvbits import codes as cd
from kvbits.common import CACHE, DEV, gpu_lock, load_model, needle_batch, recall_rows, save, states, wiki_tokens
from kvbits.codes import remove_rope_mean


def parse() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--vars", type=int, default=768, help="variables of the one code per token (all layers' keys and values)")
    p.add_argument("--levels", type=int, default=16, help="levels per variable: 2 is a +-1 bit, 16 is int4")
    p.add_argument("--n", type=int, default=131_072, help="calibration tokens")
    p.add_argument("--length", type=int, default=512, help="calibration sequence length (positions the fit sees run up to it)")
    p.add_argument("--search", type=int, default=2, help="greedy sweeps of the write-time search")
    p.add_argument("--sinks", type=int, default=4)
    p.add_argument("--window", type=int, default=128)
    p.add_argument("--windows", type=int, default=64, help="perplexity windows of 2048 tokens, 0 for none")
    p.add_argument("--needle", type=int, default=4096, help="passkey context (digits scored), 0 for none")
    p.add_argument("--recall", type=int, default=4096, help="copy-test context, 0 for none")
    p.add_argument("--recall-per-depth", type=int, default=8, help="copy-test prompts per depth (10 depths)")
    p.add_argument("--metric", default="base", choices=["base", "mse"], help="base: query second moment for keys, W_O for values; mse: plain squared error (each layer at unit energy either way)")
    p.add_argument("--kweight", type=float, default=1.0, help="loss weight of the keys against the values")
    p.add_argument("--model", default="", help="the KVBITS_MODEL to use (read before common is imported)")
    p.add_argument("--tag", default="")
    return p.parse_args()


@dataclass
class Shared:
    """Why: one code per token for every layer's keys and values. The target y is all layers side by side: each key (its rotated bias
    R_p mu removed) and value whitened in its own metric per kv head, each (layer, K/V) block scaled to unit energy so every layer's
    relative error counts the same. y_hat = z W + c decodes them all; each layer reads its own columns of W. A token's code is the
    least-squares code (y - c) W^T (W W^T)^-1, rounded, refined by greedy sweeps under W; Gk holds (W W^T)^-1."""

    Gk: torch.Tensor
    W: torch.Tensor
    c: torch.Tensor
    L: list[tuple[torch.Tensor, torch.Tensor]]
    Li: list[tuple[torch.Tensor, torch.Tensor]]
    w: torch.Tensor
    mu: list[torch.Tensor]
    levels: int
    search: int
    theta: float
    H: int
    d: int
    inv_freq: torch.Tensor | None = None

    @classmethod
    def load(cls, path: str) -> "Shared":
        # why: codes saved by earlier versions carry fields since removed (per-token scale, seed spread, write-time temperature, shards)
        d = torch.load(path, map_location=DEV, weights_only=False)
        return cls(**{f.name: d[f.name] for f in fields(cls) if f.name in d})

    def cols(self, l: int) -> slice:
        # why: layer l's columns of the target and of W: its key block, then its value block
        D = self.H * self.d
        return slice(2 * l * D, (2 * l + 2) * D)

    def layer_target(self, l: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # why: layer l's part of the target [tokens, 2 H d] from its post-RoPE keys and values [tokens, H, d] at positions pos
        k = k.float() - cd.rope_offset(self.mu[l], pos, self.theta, self.d, inv_freq=self.inv_freq).transpose(0, 1)
        parts = [torch.einsum("nhd,hde->nhe", x, Lm).reshape(len(x), -1) * self.w[2 * l + b] for b, (x, Lm) in enumerate(((k, self.L[l][0]), (v.float(), self.L[l][1])))]
        return torch.cat(parts, 1)

    def target(self, kv: dict[int, tuple[torch.Tensor, torch.Tensor]], pos: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.layer_target(l, *kv[l], pos) for l in range(len(self.L))], 1)

    def encode_h(self, h: torch.Tensor) -> torch.Tensor:
        # why: a token's code from its field h = (y - c) W^T alone (summed layer by layer as its keys and values are produced)
        Z = cd.quantize(h @ self.Gk, self.levels)
        return cd.search_codes(Z, None, self.W, None, False, torch.zeros(self.search), self.levels, h=h)

    def encode(self, Y: torch.Tensor) -> torch.Tensor:
        return self.encode_h(torch.cat([(Y[r].float() - self.c) @ self.W.T for r in row_steps(len(Y), Y.shape[1])]))

    def untarget(self, l: int, blk_k: torch.Tensor, blk_v: torch.Tensor, pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # why: the inverse of layer_target: layer l's post-RoPE keys and values [tokens, H, d] (fp32) from its key and value blocks [tokens, H d]
        kv = [torch.einsum("nhe,hed->nhd", (blk / self.w[2 * l + b]).view(len(blk), self.H, self.d), self.Li[l][b]) for b, blk in enumerate((blk_k, blk_v))]
        return kv[0] + cd.rope_offset(self.mu[l], pos, self.theta, self.d, inv_freq=self.inv_freq).transpose(0, 1), kv[1]

    def decode_layer(self, l: int, Zb: torch.Tensor, pos: torch.Tensor, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
        # why: z is a small integer (exact in bf16) and W in bf16 adds 0.2% to a decoded number, against the code's own ~15-20%
        D = self.H * self.d
        cols = [slice((2 * l + b) * D, (2 * l + b + 1) * D) for b in range(2)]
        blk = [self.c[c] + torch.mm(Zb.bfloat16(), self.W[:, c].bfloat16(), out_dtype=torch.float32) for c in cols]
        k, v = self.untarget(l, blk[0], blk[1], pos)
        return k.to(dtype), v.to(dtype)

    def decode(self, Z: torch.Tensor, pos: torch.Tensor, dtype: torch.dtype = torch.float32) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        # why: layer by layer, each from its own columns of W, so the whole [tokens, all layers] reconstruction never exists at once
        Zb = Z.bfloat16()
        return {l: self.decode_layer(l, Zb, pos, dtype) for l in range(len(self.L))}


def row_steps(n: int, D: int) -> list[slice]:
    step = cd.row_chunk(D)
    return [slice(i, min(n, i + step)) for i in range(0, n, step)]


def centred_mul(Y: torch.Tensor, mu: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # why: (Y - mu) B for an fp16 target [n, D], by row chunks (no fp32 copy of Y)
    return torch.cat([Y[r].float() @ B for r in row_steps(len(Y), Y.shape[1])]) - mu @ B


def centred_tmul(Y: torch.Tensor, mu: torch.Tensor, M: torch.Tensor) -> torch.Tensor:
    # why: (Y - mu)^T M by row chunks
    acc = torch.zeros(Y.shape[1], M.shape[1], device=DEV)
    for r in row_steps(len(Y), Y.shape[1]):
        acc += Y[r].float().T @ M[r]
    return acc - mu[:, None] * M.sum(0)[None]


def pca_rows(Y: torch.Tensor, mu: torch.Tensor, k: int, iters: int = 2, seed: int = 0) -> torch.Tensor:
    # why: the top-k principal directions [D, k] of the centred target by a randomized range finder (Halko et al. 2011), every product by
    # why: row chunks; a D x D covariance of every layer's keys and values would be tens of GB
    q = min(Y.shape[1], k + 32)
    Om = torch.randn(Y.shape[1], q, device=DEV, generator=torch.Generator(device=DEV).manual_seed(seed))
    Yq = centred_mul(Y, mu, Om)
    for _ in range(iters):
        Yq = centred_mul(Y, mu, centred_tmul(Y, mu, torch.linalg.qr(Yq)[0]))
    U, _, _ = torch.linalg.svd(centred_tmul(Y, mu, torch.linalg.qr(Yq)[0]), full_matrices=False)
    return U[:, :k].contiguous()


def decoder(Z: torch.Tensor, Y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # why: least squares y ~ z W + c from row-chunked normal equations
    n, m = Z.shape
    G = torch.zeros(m + 1, m + 1, dtype=torch.float64, device=DEV)
    rhs = torch.zeros(m + 1, Y.shape[1], device=DEV)
    for r in row_steps(n, Y.shape[1]):
        X = torch.cat([Z[r], torch.ones(len(Z[r]), 1, device=DEV)], 1)
        G += (X.T @ X).double()
        rhs += X.T @ Y[r].float()
    W = cd.solve_spd(G, rhs)
    return W[:m].contiguous(), W[m].contiguous()


def lean_fit(Y: torch.Tensor, m: int, levels: int, search: int) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Why: the shared code's fit, which the ablations reduced to: the top-m principal coordinates rounded to the levels' grid (the scalar
    quantizer's start), least squares for W and c, the write-time search from those codes and a refit, then the deployed codes (seed and
    search, exactly as at write time) and a last refit. Y is the fp16 target [n, D]; nothing [n, D] is formed in fp32. Returns W, c and
    the deployed relative error."""
    n, D = Y.shape
    mu = torch.zeros(D, device=DEV)
    for r in row_steps(n, D):
        mu += Y[r].float().sum(0)
    mu /= n
    P = pca_rows(Y, mu, min(m, D))
    if m > D:
        P = P @ cd.random_frame(D, m, torch.Generator().manual_seed(0)).to(DEV)
    u = centred_mul(Y, mu, P)
    step = cd.UNIFORM_STEP[levels] * u.std(0).clamp_min(1e-12)
    Z = 2 * torch.floor(u / step + levels / 2).clamp(0, levels - 1) - (levels - 1)
    del u
    W, c = decoder(Z, Y)
    Z = cd.search_codes(Z, Y, W, None, False, torch.zeros(search), levels, c=c)
    W, c = decoder(Z, Y)
    Gi = cd.seed_map(W)
    Zd = torch.cat([cd.quantize(((Y[r].float() - c) @ W.T) @ Gi, levels) for r in row_steps(n, D)])
    Zd = cd.search_codes(Zd, Y, W, None, False, torch.zeros(search), levels, c=c)
    W, c = decoder(Zd, Y)
    num = den = 0.0
    for r in row_steps(n, D):
        Yr = Y[r].float()
        num += float((Yr - c - Zd[r] @ W).pow(2).sum())
        den += float((Yr - mu).pow(2).sum())
    return W, c, (num / den) ** 0.5


@torch.no_grad()
def fit(model, tok, a: argparse.Namespace) -> tuple[Shared, dict[str, object]]:  # type: ignore[no-untyped-def]
    H, _, d = cb.head_dims(model)
    n_layers = model.config.num_hidden_layers
    theta = float(model.config.rope_theta)
    seqs = cb.real_tokens(wiki_tokens("train", tok), a.n, a.length)
    stats: dict[str, object] = {}
    t = time.time()
    with gpu_lock():
        moms = cb.collect(model, seqs, list(range(n_layers)), a.sinks)
    stats["collect_seconds"] = time.time() - t
    t = time.time()
    L, Li, mus, kv = [], [], [], {}
    pos = moms[0].pos
    for l in range(n_layers):
        m = moms.pop(l)
        _, mu = remove_rope_mean(m.K, pos, theta)
        Ak, Av = (torch.eye(d, device=DEV).expand(H, d, d),) * 2 if a.metric == "mse" else (m.Sq, cb.value_metric(model, l))
        Lk = [cd.sqrt_metric(Ak[h]) for h in range(H)]
        Lv = [cd.sqrt_metric(Av[h]) for h in range(H)]
        L.append((torch.stack([x[0] for x in Lk]), torch.stack([x[0] for x in Lv])))
        Li.append((torch.stack([x[1] for x in Lk]), torch.stack([x[1] for x in Lv])))
        mus.append(mu)
        kv[l] = (m.K, m.V)
    sh = Shared(torch.empty(0), torch.empty(0), torch.empty(0), L, Li, torch.ones(2 * n_layers, device=DEV), mus, a.levels, a.search, theta, H, d)
    # why: unit energy per (layer, K/V) block, from the first tokens' whitened, centred blocks; a loss weight on keys is the root of it on their blocks
    Y0 = sh.target({l: (kv[l][0][:16384], kv[l][1][:16384]) for l in kv}, pos[:16384])
    D = H * d
    blocks = Y0.view(len(Y0), 2 * n_layers, D)
    energy = (blocks - blocks.mean(0)).pow(2).sum(2).mean(0)
    sh.w = 1.0 / energy.sqrt()
    sh.w[0::2] *= a.kweight**0.5
    del Y0, blocks
    Y = torch.cat([sh.target({l: (kv[l][0][i : i + 16384], kv[l][1][i : i + 16384]) for l in kv}, pos[i : i + 16384]).half() for i in range(0, len(pos), 16384)])
    del kv
    with gpu_lock():
        sh.W, sh.c, stats["rel_err"] = lean_fit(Y, a.vars, a.levels, a.search)
    sh.Gk = cd.seed_map(sh.W)
    stats["fit_seconds"] = time.time() - t
    # why: the deployed error per (layer, K/V) block on the last calibration rows (fitted on: in-sample)
    Yt = Y[-4096:].float()
    del Y
    Z = sh.encode(Yt)
    mean = Yt.mean(0)
    num = torch.zeros(2 * n_layers, device=DEV)
    den = torch.zeros(2 * n_layers, device=DEV)
    for r in row_steps(len(Yt), Yt.shape[1]):
        num += (Yt[r] - sh.c - Z[r] @ sh.W).view(-1, 2 * n_layers, D).pow(2).sum((0, 2))
        den += (Yt[r] - mean).view(-1, 2 * n_layers, D).pow(2).sum((0, 2))
    per = (num / den).sqrt()
    stats["rel_err_k_by_layer"] = [round(float(x), 3) for x in per[0::2]]
    stats["rel_err_v_by_layer"] = [round(float(x), 3) for x in per[1::2]]
    return sh, stats


class Run:
    """Why: evaluation with every layer's cache from one code per token: an exact pass gives every layer's keys and values (as a prefill
    does) and each token's code is built from them as the pass goes; then the forward runs again with every layer attending to the
    decoded keys and values (the first sinks tokens and the recent window exact)."""

    def __init__(self, model, sh: Shared, sinks: int, window: int) -> None:  # type: ignore[no-untyped-def]
        self.model, self.sh, self.sinks, self.window = model, sh, sinks, window
        self.fwd = model.model.forward

    @torch.no_grad()
    def codes(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, int, int, int], torch.Tensor]:
        # why: each token's field h summed layer by layer as the exact pass produces its keys and values (no layer's are kept), then its code;
        # the pass's own output is the exact cache's hidden states, returned too
        sh = self.sh
        b, S = ids.shape
        pos = torch.arange(S, device=DEV).repeat(b)
        h = torch.zeros(b * S, sh.W.shape[0], device=DEV)

        def add(l: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
            flat = lambda x: x.transpose(1, 2).reshape(-1, x.shape[1], x.shape[3])  # noqa: E731
            cols = sh.cols(l)
            h.add_((sh.layer_target(l, flat(k), flat(v), pos) - sh.c[cols]) @ sh.W[:, cols].T)

        st = states(self.model)
        for s in st:
            s.codec, s.capture = None, add
        try:
            exact = self.fwd(input_ids=ids, use_cache=False).last_hidden_state
        finally:
            for s in st:
                s.capture = None
        return sh.encode_h(h), pos, (b, sh.H, S, sh.d), exact

    @torch.no_grad()
    def decoded(self, ids: torch.Tensor, Z: torch.Tensor, pos: torch.Tensor, shape: tuple[int, int, int, int]) -> torch.Tensor:
        b, Hh, S, d = shape
        dec = self.sh.decode(Z, pos, torch.bfloat16)
        st = states(self.model)
        for l, s in enumerate(st):
            s.codec = Fixed(dec[l][0].view(b, S, Hh, d).transpose(1, 2), dec[l][1].view(b, S, Hh, d).transpose(1, 2), self.sinks, self.window)
        try:
            return self.fwd(input_ids=ids, use_cache=False).last_hidden_state
        finally:
            for s in st:
                s.codec = None

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        return self.both(ids)[1]

    def both(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # why: the exact cache's hidden states and the code's, from one exact pass (the encode pass) and one decoded pass
        Z, pos, shape, exact = self.codes(ids)
        return exact, self.decoded(ids, Z, pos, shape)


class Fixed:
    """Why: a layer's decoded cache for this batch, with the first sinks positions exact; window is read by common.attn_forward. For
    diagnostics, keep_k / keep_v ([S] bool, sinks included by the caller) choose instead which positions' keys or values stay exact
    (the pass's own, as for the sinks)."""

    def __init__(self, kh: torch.Tensor, vh: torch.Tensor, sinks: int, window: int, keep_k: torch.Tensor | None = None, keep_v: torch.Tensor | None = None) -> None:
        self.kh, self.vh, self.sinks, self.window, self.keep_k, self.keep_v = kh, vh, sinks, window, keep_k, keep_v

    def pick(self, x: torch.Tensor, xh: torch.Tensor, keep: torch.Tensor | None) -> torch.Tensor:
        if keep is None:
            return torch.cat([x[:, :, : self.sinks], xh[:, :, self.sinks :]], 2)
        return torch.where(keep[None, None, :, None], x, xh)

    def __call__(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pick(k, self.kh, self.keep_k), self.pick(v, self.vh, self.keep_v)


def copy_scores(model, h: torch.Tensor, ids: torch.Tensor, ctx: int, seg: int = 32, cue: int = 4) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    # why: a copy prompt's argmax accuracy and mean target NLL on the repeat after its cue (NLL is far less noisy than 0/1 accuracy)
    logits = model.lm_head(h[:, ctx - seg + cue - 1 : ctx - 1]).float()
    tgt = ids[:, ctx - seg + cue :]
    return float((logits.argmax(-1) == tgt).float().mean()), float(F.cross_entropy(logits.flatten(0, 1), tgt.flatten()))


@torch.no_grad()
def copy_eval(runs: dict[str, Run], tok, ctx: int, per_depth: int, seg: int = 32, cue: int = 4) -> dict[str, dict[str, object]]:  # type: ignore[no-untyped-def]
    # why: the copy test (common.recall's sequences and scoring), one sequence at a time so any context fits, with the exact cache and each run
    # why: per-prompt accuracy and target NLL are kept, so runs on the same prompts (seed 0) compare paired
    rows, depths = recall_rows(wiki_tokens("validation", tok), ctx, seg, per_depth)
    out: dict[str, list[tuple[float, float]]] = {"exact": [], **{k: [] for k in runs}}
    model = next(iter(runs.values())).model
    for i in range(len(rows)):
        with gpu_lock():
            ids = rows[i : i + 1].to(DEV)
            for k, r in runs.items():
                exact, code = r.both(ids)
                out[k].append(copy_scores(model, code, ids, ctx, seg, cue))
            out["exact"].append(copy_scores(model, exact, ids, ctx, seg, cue))
    res = {}
    for k, v in out.items():
        acc, nll = np.array([x[0] for x in v]), np.array([x[1] for x in v])
        res[k] = {"acc": float(acc.mean()), "nll": float(nll.mean()), "by_depth": [round(float(x), 2) for x in acc.reshape(len(depths), -1).mean(1)],
                  "per_prompt_acc": [round(float(x), 4) for x in acc], "per_prompt_nll": [round(float(x), 4) for x in nll]}
    return res


@torch.no_grad()
def evaluate(r: Run, tok, a: argparse.Namespace) -> dict[str, object]:  # type: ignore[no-untyped-def]
    out: dict[str, object] = {}
    if a.windows:
        test = wiki_tokens("test", tok)[: 2048 * a.windows].view(a.windows, 2048)
        tot = 0.0
        for i in range(0, a.windows, 4):
            with gpu_lock():
                ids = test[i : i + 4].to(DEV)
                h = r.hidden(ids)
                for j in range(0, 2047, 512):
                    e = min(2047, j + 512)
                    tot += float(F.cross_entropy(r.model.lm_head(h[:, j:e]).float().flatten(0, 1), ids[:, j + 1 : e + 1].flatten(), reduction="sum"))
        out["ppl"] = math.exp(tot / (a.windows * 2047))
    if a.needle:
        rows, _ = needle_batch(tok, wiki_tokens("validation", tok), a.needle, [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95], 8)
        nd = len(tok("12345")["input_ids"])
        ok = []
        for i in range(0, len(rows), 2):
            with gpu_lock():
                ids = rows[i : i + 2].to(DEV)
                ok += (r.model.lm_head(r.hidden(ids)[:, -nd - 1 : -1]).argmax(-1) == ids[:, -nd:]).all(1).tolist()
        out["needle"] = {"acc": float(np.mean(ok)), "by_depth": [round(float(x), 2) for x in np.array(ok, dtype=float).reshape(10, 8).mean(1)]}
    if a.recall:
        res = copy_eval({"code": r}, tok, a.recall, a.recall_per_depth)
        out["recall"], out["recall_exact"] = res["code"], res["exact"]
    return out


def main() -> None:
    a = parse()
    # why: the seed applies (W W^T)^-1 to h; TF32's 10-bit inputs, amplified by its conditioning (about 1e4 after a refit), made garbage
    # why: seeds: codes saturated and the error doubled pass after pass. Every product here stays fp32
    torch.backends.cuda.matmul.allow_tf32 = False
    with gpu_lock():
        model, tok = load_model()
    n_layers = model.config.num_hidden_layers
    H, _, d = cb.head_dims(model)
    numbers = n_layers * 2 * H * d
    bits = a.vars * math.log2(a.levels)
    name = f"shared_v{a.vars}_L{a.levels}_n{a.n}" + (f"_len{a.length}" if a.length != 512 else "") + f"_lean_sink{a.sinks}_w{a.window}" + ("_mse" if a.metric == "mse" else "") + (f"_kw{a.kweight:g}" if a.kweight != 1 else "") + (f"_search{a.search}" if a.search != 2 else "") + (f"_rec{a.recall}x{a.recall_per_depth}" if a.recall and a.recall_per_depth != 8 else "") + (f"_{a.tag}" if a.tag else "")
    row: dict[str, object] = {"name": name, **vars(a), "bits_per_token": bits, "numbers_per_token": numbers, "bits_per_dim": bits / numbers}
    sh, stats = fit(model, tok, a)
    row.update(stats)
    os.makedirs(os.path.join(CACHE, "shared"), exist_ok=True)
    torch.save(sh.__dict__, os.path.join(CACHE, "shared", f"{name}.pt"))
    t = time.time()
    row.update(evaluate(Run(model, sh, a.sinks, a.window), tok, a))
    row["eval_seconds"] = time.time() - t
    save(name, row)


if __name__ == "__main__":
    main()
