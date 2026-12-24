"""Why: the first free-running generation that reads only the codes. Qwen3-0.6B-Base reads a P-token prompt once with exact attention, every
token's int4 code is written from that pass, and from then on each layer attends to the codes (decode_kernel.Decoder: no key or value
of a coded token is ever rebuilt) plus the exact sinks and last WINDOW tokens. Tokens leaving the window are encoded inside the loop, from
the keys and values the compressed model itself produced. Arms, all in this same loop: codes; bf16 (an exact preallocated cache);
window (sinks and window only, the floor). Phases, each restarted from the same prefill:
  A  recall from the prompt: a 16-token cue of a planted span, then 48 free greedy tokens
  B  recall of self-made codes: new spans are read token by token, leave the window, and are then recalled the same way
  C  open text: codes samples 384 tokens, the other arms are fed the same tokens; KL of the next-token distribution to bf16's
Commands: gate (kernel, encoder and loop checks), room (does bf16 solve the task and the floor not), quality, perf, readout."""

import argparse
import dataclasses
import functools
import glob
import hashlib
import json
import math
import os
import subprocess
import sys
import time

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("KVBITS_MODEL", "Qwen3-0.6B-Base")
import numpy as np
import torch
import torch.nn.functional as F

from kvbits import codes as cd
from kvbits.common import CACHE, HERE, RESULTS, gpu_lock, load_model, save, states, wiki_tokens

INIT = "online_v4096_calib425984x32768p2_doc8192_decay1_frozen426k_warm"
W_FIT = ("frozen W " + INIT + ": 2 warm passes over wikitext-train [0, 425,984), never updated, never saw arXiv; rounded once to fp16")
SINKS, WINDOW, BLOCK = 4, 128, 16
P, S_MAX = 32_000, 32_768
SEG, CUE, FREE, OPEN = 64, 16, 48, 384
# why: a trained pair's name (heal.py) in place of the frozen W, set by --pair; each scored split is read once: gen by the frozen W, gen2 by a pair
PAIR = ""
SKIP_EPS = 0.0
SCORED = ("gen", "gen2")
SPLITS = {"gen": dict(seed=30, lo=2_600_000, hi=2_800_000, n=20), "gen2": dict(seed=40, lo=2_800_000, hi=3_200_000, n=40), "dev": dict(seed=10, lo=1_400_000, hi=1_600_000, n=10)}
DEPTHS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
PASS_KEPT, PASS_LOW, KILL_KEPT, PASS_NLL, KILL_NLL, PASS_KL, VOID = 0.80, 0.65, 0.50, 0.10, 0.25, 0.5, 0.60
ROOM_BF16, ROOM_WINDOW = 0.70, 0.35
REPLACED = ("P3 blocks match batch >= 99.9% FAILED (95%): rounding moves near-ties and greedy search settles elsewhere, even from the same h. Replaced, with the "
            "owner's OK and before the gen split was touched, by: blocks decode within 1% of batch")


class Ring:
    """Why: the state every arm but bf16 shares: the sinks and the last WINDOW tokens exact, slot SINKS + p % WINDOW for token p. begin(p)
    runs before the token at position p goes in: at every BLOCK-th position the oldest BLOCK tokens of the ring are handed to write(),
    and by the time p + BLOCK - 1 has overwritten them each has been readable outside the ring. At position p, tokens j <= p - WINDOW are
    old and the rest exact, the rule of common.window_block_mask. This class drops old tokens (the window arm)."""

    def __init__(self, L: int, H: int, d: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        self.kx = torch.zeros(L, H, SINKS + WINDOW, d, device=device, dtype=dtype)
        self.vx = torch.zeros_like(self.kx)
        self.p = 0

    def fill(self, l: int, k: torch.Tensor, v: torch.Tensor, n: int) -> None:
        # why: a layer's sinks and window after an n-token prefill, from its keys and values [1, H, n, d]
        t = torch.arange(n - WINDOW, n, device=k.device)
        for buf, x in ((self.kx, k), (self.vx, v)):
            buf[l, :, :SINKS] = x[0, :, :SINKS]
            buf[l, :, SINKS + t % WINDOW] = x[0, :, n - WINDOW : n]

    def begin(self, p: int) -> None:
        self.p = p
        if p % BLOCK == 0:
            self.write(p - WINDOW)

    def oldest(self, l: int, t: int) -> tuple[torch.Tensor, torch.Tensor]:
        # why: tokens t .. t + BLOCK - 1 of the ring, [BLOCK, H, d]
        a = SINKS + t % WINDOW
        return self.kx[l, :, a : a + BLOCK].transpose(0, 1), self.vx[l, :, a : a + BLOCK].transpose(0, 1)

    def write(self, t: int) -> None:
        pass

    def step(self, l: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        slot = SINKS + self.p % WINDOW
        self.kx[l, :, slot] = k[0, :, 0]
        self.vx[l, :, slot] = v[0, :, 0]
        return self.attend(l, q)

    def attend(self, l: int, q: torch.Tensor) -> torch.Tensor:
        return F.scaled_dot_product_attention(q, self.kx[l][None], self.vx[l][None], enable_gqa=True).transpose(1, 2)

    def snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        # why: old tokens' rows need no copy: a rewind re-writes every one from its restart block on before it can be read
        return self.kx.clone(), self.vx.clone()

    def restore(self, snap: tuple[torch.Tensor, torch.Tensor]) -> None:
        self.kx.copy_(snap[0])
        self.vx.copy_(snap[1])


def pair_path() -> str:
    return os.path.join(CACHE, "heal", f"{PAIR}.pt")


def tag() -> str:
    return f"_{PAIR}" if PAIR else ""


class Codebook:
    """Why: what deployment keeps of the code: each layer's columns of the decoder in fp16 (decode_kernel.Layer) and the small per-layer maps.
    The frozen W's encoder is G = W W^T, its inverse and a search; W is rounded once, so it inverts the decoder that is actually read. A
    trained pair's encoder is its E, in fp16 with one scale per layer, and a rounding."""

    def __init__(self, device: torch.device) -> None:
        from kvbits.decode_kernel import Layer, layers
        from kvbits.shared import Shared

        raw = torch.load(os.path.join(CACHE, "shared", f"{INIT}.pt"), map_location="cpu", weights_only=False)
        sh = Shared(**{f.name: raw[f.name] for f in dataclasses.fields(Shared) if f.name in raw})
        to = lambda x: x.to(device) if isinstance(x, torch.Tensor) else x  # noqa: E731
        self.r = sh.W.shape[0]
        self.r_layer = self.r
        self.g = self.r
        self.idx: list[torch.Tensor] = []
        self.E: list[tuple[torch.Tensor, float]] = []
        self.W_enc: list[tuple[torch.Tensor, torch.Tensor]] = []
        D_list, slices = None, None
        if PAIR:
            from kvbits import heal

            f = torch.load(pair_path(), map_location="cpu")
            D_list = f["D"]
            self.r_layer = D_list[0].shape[0]
            self.r = int(f.get("r", self.r_layer))
            self.g = int(f.get("g", self.r)) if self.r_layer < self.r else self.r
            cyclic = bool(f.get("cyclic", False))
            slices = heal.band_slices(len(sh.L), self.r, self.r_layer, self.g, cyclic=cyclic)
            self.idx = heal.band_indices(slices, device, r=self.r)
            self.E = [((x / x.abs().max()).half().to(device), float(x.abs().max())) for x in f["E"]]
        else:
            from kvbits.decode_kernel import halves
            D = sh.H * sh.d
            self.W_enc = [(halves(sh.W[:, slice(2 * l * D, (2 * l + 1) * D)]).to(device),
                           halves(sh.W[:, slice((2 * l + 1) * D, (2 * l + 2) * D)]).to(device)) for l in range(len(sh.L))]
        self.layers = [Layer(**{f.name: to(getattr(y, f.name)) for f in dataclasses.fields(Layer)}) for y in layers(sh, D_list, slices)]
        sh.W = sh.Gk = torch.empty(self.r, 0, device=device)
        sh.c, sh.w = to(sh.c), to(sh.w)
        sh.L, sh.Li, sh.mu = [tuple(map(to, x)) for x in sh.L], [tuple(map(to, x)) for x in sh.Li], [to(x) for x in sh.mu]  # type: ignore[misc]
        self.sh = sh
        self.order = torch.cat([torch.arange(0, self.r, 2), torch.arange(1, self.r, 2)]).to(device)
        if PAIR:
            return
        import anneal_cuda
        G = torch.zeros(self.r, self.r, device=device)
        for wk, wv in self.W_enc:
            for Wb in (wk, wv):
                G.addmm_(Wb.float(), Wb.float().T)
        Gm = torch.empty_like(G)
        Gm[self.order[:, None], self.order] = G
        self.pre = anneal_cuda.split_couplings(Gm)
        ridge = Gm + cd.RIDGE * float(Gm.diagonal().mean()) * torch.eye(self.r, device=device)
        self.Gk = torch.cholesky_inverse(torch.linalg.cholesky(ridge))

    def field(self, l: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # why: layer l's term of h for tokens [n, H, d] at pos: (y - c) W^T in the even-odd order of the stored columns, or a pair's (y - c) E
        y = self.sh.layer_target(l, k, v, pos)
        D = y.shape[1] // 2
        ly = self.layers[l]
        if self.E:
            E, scale = self.E[l]
            yc = y - torch.cat([ly.cK, ly.cV])
            return torch.mm(yc.half(), E, out_dtype=torch.float32) * scale
        wk, wv = self.W_enc[l]
        return torch.mm((y[:, :D] - ly.cK).half(), wk.T, out_dtype=torch.float32) + torch.mm((y[:, D:] - ly.cV).half(), wv.T, out_dtype=torch.float32)

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        # why: the codes [n, r] of fields h, as Shared.encode_h writes them (h in the even-odd order), or a pair's by rounding alone
        if self.E:
            return cd.quantize(h, self.sh.levels)
        import anneal_cuda

        hn = torch.empty_like(h)
        hn[:, self.order] = h
        out = []
        for i in range(0, len(hn), 8192):
            x = hn[i : i + 8192]
            Z = cd.quantize(x @ self.Gk, self.sh.levels)
            out.append(anneal_cuda.search_split(Z, None, None, None, False, torch.zeros(self.sh.search), self.sh.levels, 0, None, h=x, pre=self.pre))  # type: ignore[arg-type]
        return torch.cat(out)


class Codes(Ring):
    """Why: the codes arm: old tokens live only as int4 codes, read by the decode kernel; frozen_codes (gate only) leaves codes given from
    outside untouched, which isolates the loop from the closed loop."""

    def __init__(self, book: Codebook, H: int, d: int, Hq: int, device: torch.device) -> None:
        from kvbits.decode_kernel import Decoder

        super().__init__(len(book.layers), H, d, device)
        self.book = book
        self.Zp = torch.zeros(S_MAX, book.r // 2, dtype=torch.uint8, device=device)
        self.dec = Decoder(book.r_layer, Hq, H, d, book.sh.theta, S_MAX, device, skip_eps=SKIP_EPS)
        self.frozen_codes = False

    def write(self, t: int) -> None:
        from kvbits.decode_kernel import pack

        if self.frozen_codes:
            return
        pos = torch.arange(t, t + BLOCK, device=self.Zp.device)
        h = torch.zeros(BLOCK, self.book.r, device=self.Zp.device)
        for l in range(len(self.book.layers)):
            fl = self.book.field(l, *self.oldest(l, t), pos)
            if self.book.r_layer < self.book.r:
                h.index_add_(1, self.book.idx[l], fl)
            else:
                h += fl
        self.Zp[t : t + BLOCK] = pack(self.book.encode(h))

    def attend(self, l: int, q: torch.Tensor) -> torch.Tensor:
        return self.dec(q[0, :, 0], self.book.layers[l], self.Zp, SINKS, self.p - WINDOW + 1, self.kx[l], self.vx[l])


class Static:
    """Why: the bf16 arm: every key and value in one preallocated cache, read by SDPA; a rewind needs only the position, since a step
    reads nothing past it."""

    def __init__(self, L: int, H: int, d: int, device: torch.device, dtype: torch.dtype = torch.bfloat16) -> None:
        self.K = torch.zeros(L, 1, H, S_MAX, d, device=device, dtype=dtype)
        self.V = torch.zeros_like(self.K)
        self.p = 0

    def fill(self, l: int, k: torch.Tensor, v: torch.Tensor, n: int) -> None:
        self.K[l, :, :, :n] = k
        self.V[l, :, :, :n] = v

    def begin(self, p: int) -> None:
        self.p = p

    def step(self, l: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        p = self.p
        self.K[l, :, :, p : p + 1] = k
        self.V[l, :, :, p : p + 1] = v
        return F.scaled_dot_product_attention(q, self.K[l, :, :, : p + 1], self.V[l, :, :, : p + 1], enable_gqa=True).transpose(1, 2)

    def snapshot(self) -> None:
        return None

    def restore(self, snap: None) -> None:
        pass


Arm = Ring | Static


@torch.no_grad()
def prefill(model, ids: torch.Tensor, arms: list[Arm], book: Codebook | None) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Why: the prompt read once with exact attention; each layer's keys and values go into every arm's state (the codes' field h summed layer
    by layer) and are dropped. Returns the last token's hidden state."""
    n = ids.shape[1]
    coded = [a for a in arms if isinstance(a, Codes)]
    h = torch.zeros(n, book.r, device=ids.device) if coded and book else None

    def cap(l: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        for a in arms:
            a.fill(l, k, v, n)
        if h is not None and book is not None:
            for i in range(0, n, 4096):
                pos = torch.arange(i, min(n, i + 4096), device=ids.device)
                fl = book.field(l, k[0, :, i : i + 4096].transpose(0, 1), v[0, :, i : i + 4096].transpose(0, 1), pos)
                if book.r_layer < book.r:
                    h[i : i + 4096].index_add_(1, book.idx[l], fl)
                else:
                    h[i : i + 4096] += fl

    st = states(model)
    for s in st:
        s.capture = cap
    try:
        last = model.model(input_ids=ids, use_cache=False).last_hidden_state[0, -1].clone()
    finally:
        for s in st:
            s.capture = None
    if h is not None and book is not None:
        from kvbits.decode_kernel import pack

        for i in range(0, n, 4096):
            Zp = pack(book.encode(h[i : i + 4096]))
            for a in coded:
                a.Zp[i : i + len(Zp)] = Zp
    return last


@torch.no_grad()
def feed(model, arm: Arm, tok: torch.Tensor, p: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    # why: one token at position p through the model with this arm's cache; its final hidden state
    arm.begin(p)
    st = states(model)
    for s in st:
        s.step = arm.step
    try:
        return model.model(input_ids=tok.view(1, 1), position_ids=torch.full((1, 1), p, device=tok.device), use_cache=False).last_hidden_state[0, -1]
    finally:
        for s in st:
            s.step = None


def logits(model, h: torch.Tensor) -> torch.Tensor:  # type: ignore[no-untyped-def]
    # why: fp32 logits (bf16 ones are 1/8 apart between 16 and 32, so near-ties would tie) without an fp32 copy of the 311 MB head
    return torch.mm(h.view(-1, h.shape[-1]), model.lm_head.weight.T, out_dtype=torch.float32).view(*h.shape[:-1], -1)


@torch.no_grad()
def forced(model, arm: Arm, toks: torch.Tensor, p: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    return torch.stack([feed(model, arm, t, p + i) for i, t in enumerate(toks)])


@torch.no_grad()
def recall(model, arm: Arm, span: torch.Tensor, p: int) -> list[int]:  # type: ignore[no-untyped-def]
    # why: the cue forced, then free greedy tokens, each fed back
    h = forced(model, arm, span[:CUE], p)[-1]
    out = []
    for i in range(FREE):
        t = logits(model, h).argmax()
        out.append(t)
        if i < FREE - 1:
            h = feed(model, arm, t, p + CUE + i)
    return torch.stack(out).tolist()


def edit(a: list[int], b: list[int]) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (x != y))
    return row[-1]


def similarity(out: list[int], gold: list[int]) -> float:
    return 1 - edit(out, gold) / len(gold)


def prompts(tok, split: str) -> list[dict[str, object]]:  # type: ignore[no-untyped-def]
    """Why: wikitext-validation filler with three arXiv spans planted at three of the ten depths, three more spans to read afterwards, and the
    filler's next tokens. Spans have no newline (each lies inside one title or abstract) and never overlap within a prompt."""
    from kvbits.common import arxiv_tokens

    sp = SPLITS[split]
    src, filler = arxiv_tokens(tok, max(2_800_000, sp["hi"])), wiki_tokens("validation", tok)
    nl = torch.tensor(["\n" in s for s in tok.batch_decode([[i] for i in range(int(src.max()) + 1)])])[src]
    bad = torch.cat([torch.zeros(1, dtype=torch.long), nl.long().cumsum(0)])
    rng = np.random.default_rng(sp["seed"])
    n_fill, used = P - 3 * SEG, []
    rows = []
    for i in range(sp["n"]):
        at: list[int] = []
        while len(at) < 6:
            o = int(rng.integers(sp["lo"], sp["hi"] - SEG))
            if bad[o + SEG] == bad[o] and all(abs(o - x) >= SEG for x in at + used):
                at.append(o)
        used += at
        s = [src[o : o + SEG] for o in at]
        start = int(rng.integers(0, len(filler) - n_fill - WINDOW))
        f = filler[start : start + n_fill + WINDOW]
        dep = [(i + 3 * j) % 10 for j in range(3)]
        cuts = [int(DEPTHS[x] * n_fill) for x in dep]
        parts, last = [], 0
        for j in sorted(range(3), key=lambda j: cuts[j]):
            parts += [f[last : cuts[j]], s[j]]
            last = cuts[j]
        ids = torch.cat(parts + [f[last:n_fill]])
        assert len(ids) == P
        rows.append({"ids": ids, "S": s[:3], "U": s[3:], "next": f[n_fill:], "depth": dep, "src": at, "filler": start})
    return rows


@torch.no_grad()
def phases_ab(model, arm: Arm, row: dict[str, object], snap: object) -> dict[str, object]:  # type: ignore[no-untyped-def]
    dev = model.device
    S, U = [x.to(dev) for x in row["S"]], [x.to(dev) for x in row["U"]]  # type: ignore[attr-defined]
    A = []
    for s in S:
        arm.restore(snap)  # type: ignore[arg-type]
        A.append(recall(model, arm, s, P))
    arm.restore(snap)  # type: ignore[arg-type]
    new = torch.cat(U)
    h = forced(model, arm, new, P)
    # why: the first new token is predicted by the prefill, the same for every arm
    nll = F.cross_entropy(logits(model, h[:-1]), new[1:], reduction="none")
    forced(model, arm, row["next"].to(dev), P + len(new))  # type: ignore[attr-defined]
    q = P + len(new) + WINDOW
    snap2 = arm.snapshot()
    B = []
    for u in U:
        arm.restore(snap2)  # type: ignore[arg-type]
        B.append(recall(model, arm, u, q))
    return {"A": A, "B": B, "nll": nll.tolist()}


@torch.no_grad()
def phase_c(model, arms: dict[str, Arm], snaps: dict[str, object], last: torch.Tensor, seed: int) -> dict[str, object]:  # type: ignore[no-untyped-def]
    # why: codes writes the text (plain sampling), the others read it; every arm's distribution after each of its tokens
    g = torch.Generator(device=last.device).manual_seed(seed)
    draw = lambda h: torch.multinomial(logits(model, h).softmax(-1), 1, generator=g)[0]  # noqa: E731
    toks, hs = [draw(last)], {}
    arm = arms["codes"]
    arm.restore(snaps["codes"])  # type: ignore[arg-type]
    out = []
    for i in range(OPEN):
        out.append(feed(model, arm, toks[-1], P + i))
        if i < OPEN - 1:
            toks.append(draw(out[-1]))
    hs["codes"] = torch.stack(out)
    text = torch.stack(toks)
    for k in arms:
        if k != "codes":
            arms[k].restore(snaps[k])  # type: ignore[arg-type]
            hs[k] = forced(model, arms[k], text, P)
    kl = {}
    for k in ("codes", "window"):
        v = []
        for i in range(0, OPEN, 32):
            a, b = logits(model, hs[k][i : i + 32]).log_softmax(-1), logits(model, hs["bf16"][i : i + 32]).log_softmax(-1)
            v.append((a.exp() * (a - b)).sum(-1))
        kl[k] = torch.cat(v).tolist()
    return {"text": text.tolist(), "kl": kl}


def make(names: list[str], model, book: Codebook | None) -> dict[str, Arm]:  # type: ignore[no-untyped-def]
    c = model.config
    L, H, d, dev = c.num_hidden_layers, c.num_key_value_heads, c.head_dim, model.device
    out: dict[str, Arm] = {}
    for n in names:
        if n == "codes":
            assert book is not None
            out[n] = Codes(book, H, d, c.num_attention_heads, dev)
        else:
            out[n] = Static(L, H, d, dev) if n == "bf16" else Ring(L, H, d, dev)
    return out


def sha(path: str) -> str:
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


@functools.lru_cache
def fit_of() -> str:
    if not PAIR:
        return W_FIT
    f = json.load(open(os.path.join(RESULTS, f"heal_{PAIR}.json")))
    return (f"trained pair {PAIR} (sha {sha(pair_path())}): E and D trained by KL to the exact cache, {f['steps']} steps, {f['tokens']:,} tokens of {', '.join(f['text'])}, "
            f"the last {f.get('repeat', 0)} of each {f['tokens'] // f['steps']:,} repeating earlier passages; from {f['start']}; never updated, never saw arXiv; no write-time search")


def meta(split: str) -> dict[str, object]:
    return {"W": fit_of(), "split": split, **SPLITS[split], "P": P, "sinks": SINKS, "window": WINDOW, "block": BLOCK, "seg": SEG, "cue": CUE, "free": FREE, "open": OPEN,
            "sha": {f: sha(os.path.join(HERE, f)) for f in ("genrun.py", "decode_kernel.py", "common.py", "shared.py", "codes.py")}}


def quality(split: str, names: list[str], open_text: bool, limit: int | None, shard: int = 0, shards: int = 1) -> None:
    out: list[dict[str, object]] = []
    path = os.path.join(RESULTS, f"genrun_{split}{tag()}_{'-'.join(names)}_{shard}of{shards}.json")
    if split in SCORED:
        # why: one look at the scored prompts: only whole, only once, only after every check has passed
        same = os.path.join(RESULTS, f"genrun_{split}{tag()}_{'-'.join(names)}_")
        others = [p for p in glob.glob(os.path.join(RESULTS, f"genrun_{split}_*of*.json")) if not (p.startswith(same) and p.endswith(f"of{shards}.json"))]
        assert limit is None and not others, "a scored split runs once, all prompts, by one code"
        assert (split == "gen2") == bool(PAIR), "gen is the frozen W's, gen2 the pair's"
        g = json.load(open(os.path.join(RESULTS, f"genrun_gate{tag()}.json")))
        assert all(g["checks"].values()) and (not PAIR or (g["W"], g["sha"]) == (fit_of(), meta(split)["sha"])), "the gate has not passed for this code"
    with gpu_lock(shared=True):
        model, tok = load_model()
        book = Codebook(model.device) if "codes" in names else None
        arms = make(names, model, book)
        if split in SCORED and os.path.exists(path):
            # why: an interrupted scored run goes on after its finished prompts, and only with the same code
            d = json.load(open(path))
            assert {k: d[k] for k in ("W", "sha")} == {k: meta(split)[k] for k in ("W", "sha")}, "started by other code"
            out = d["rows"]
    rows = prompts(tok, split)[:limit]
    for i, row in enumerate(rows):
        # why: a step waits on Python launching kernels, not on the GPU, so two processes take half the time; pairs, since only even prompts have phase C
        if i // 2 % shards != shard or any(x["i"] == i for x in out):
            continue
        t = time.time()
        with gpu_lock(shared=True):
            last = prefill(model, row["ids"][None].to(model.device), list(arms.values()), book)  # type: ignore[index]
            snaps: dict[str, object] = {k: a.snapshot() for k, a in arms.items()}
            rec: dict[str, object] = {"i": i} | {k: row[k] for k in ("depth", "src", "filler")}
            for k, a in arms.items():
                rec[k] = phases_ab(model, a, row, snaps[k])
            if open_text and i % 2 == 0:
                rec["C"] = phase_c(model, arms, snaps, last, 1000 + i)
        gold = {"A": [x[CUE:].tolist() for x in row["S"]], "B": [x[CUE:].tolist() for x in row["U"]]}  # type: ignore[attr-defined]
        rec["gold"] = gold
        for k in arms:
            r = rec[k]
            r["sim"] = {x: [similarity(o, g) for o, g in zip(r[x], gold[x])] for x in "AB"}  # type: ignore[index]
        out.append(rec)
        print(i, f"{time.time() - t:.0f}s", {k: {x: round(float(np.mean(rec[k]["sim"][x])), 2) for x in "AB"} | {"nll": round(float(np.mean(rec[k]["nll"])), 3)} for k in arms},  # type: ignore[index]
              {k: round(float(np.mean(v)), 3) for k, v in rec["C"]["kl"].items()} if "C" in rec else "", flush=True)  # type: ignore[index]
        # why: rewritten after every prompt, so an interrupted run loses at most one
        with open(path, "w") as f:
            json.dump({**meta(split), "arms": names, "rows": out}, f)


def boot(num: np.ndarray, den: np.ndarray, reps: int = 2000) -> tuple[float, float, float]:
    # why: a ratio of means over prompts, resampled by prompt
    ix = np.random.default_rng(0).integers(0, len(num), (reps, len(num)))
    r = num[ix].mean(1) / den[ix].mean(1)
    return float(num.mean() / den.mean()), float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def readout(split: str, names: list[str], tail: int) -> dict[str, object]:
    ds = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(RESULTS, f"genrun_{split}{tag()}_{'-'.join(names)}_*of*.json")))]
    d = ds[0]
    assert all(x["sha"] == d["sha"] for x in ds), "shards ran different code"
    rows = sorted((r for x in ds for r in x["rows"]), key=lambda r: r["i"])
    assert len({r["i"] for r in rows}) == len(rows)
    res: dict[str, object] = {"n": len(rows)}
    sim = {k: {x: np.array([[similarity(o[:tail], g[:tail]) for o, g in zip(r[k][x], r["gold"][x])] for r in rows]) for x in "AB"} for k in names}
    print(d["W"])
    for x in "AB":
        for k in names:
            exact = np.mean([[o[:tail] == g[:tail] for o, g in zip(r[k][x], r["gold"][x])] for r in rows])
            first = np.median([[next((i for i, (a, b) in enumerate(zip(o[:tail], g[:tail])) if a != b), tail) for o, g in zip(r[k][x], r["gold"][x])] for r in rows])
            print(f"{x} {k:7s} similarity {sim[k][x].mean():.3f}  perfect {exact:.2f}  median tokens before the first error {first:.0f}")
    if "codes" not in names:
        ok = all(sim["bf16"][x].mean() >= ROOM_BF16 and sim["window"][x].mean() <= ROOM_WINDOW for x in "AB")
        print("room:", "PASS" if ok else "FAIL", f"(bf16 >= {ROOM_BF16}, window <= {ROOM_WINDOW}, first {tail} tokens)")
        return res
    kept = {}
    for x in "AB":
        m = {k: sim[k][x].mean(1) for k in names}
        kept[x] = boot(m["codes"] - m["window"], m["bf16"] - m["window"])
        print(f"Kept_{x} {kept[x][0]:.3f} [{kept[x][1]:.3f}, {kept[x][2]:.3f}]")
    dep = np.array([r["depth"] for r in rows])
    for lo, hi in ((0, 3), (3, 7), (7, 10)):
        w = (dep >= lo) & (dep < hi)
        s = {k: sim[k]["A"][w].mean() for k in names}
        print(f"  Kept_A at depth {DEPTHS[lo]}-{DEPTHS[hi - 1]}: {(s['codes'] - s['window']) / (s['bf16'] - s['window']):.3f} ({w.sum()} spans)")
    nll = {k: np.array([np.mean(r[k]["nll"]) for r in rows]) for k in names}
    ex = nll["codes"] - nll["bf16"]
    ix = np.random.default_rng(0).integers(0, len(ex), (2000, len(ex)))
    print(f"extra NLL on new text {ex.mean():+.4f} [{np.percentile(ex[ix].mean(1), 2.5):+.4f}, {np.percentile(ex[ix].mean(1), 97.5):+.4f}]  (window {(nll['window'] - nll['bf16']).mean():+.4f})")
    C = [r["C"]["kl"] for r in rows if "C" in r]
    kl = {k: np.array([c[k] for c in C]) for k in ("codes", "window")}
    ratio = boot(kl["codes"].mean(1), kl["window"].mean(1))
    blocks = [float(kl["codes"][:, i : i + 128].mean()) for i in range(0, OPEN, 128)]
    print(f"open text ({len(C)} prompts): KL to bf16 codes {kl['codes'].mean():.4f}, window {kl['window'].mean():.4f}, ratio {ratio[0]:.3f} [{ratio[1]:.3f}, {ratio[2]:.3f}]; codes by 128 steps {[round(b, 4) for b in blocks]}, window {[round(float(kl['window'][:, i : i + 128].mean()), 4) for i in range(0, OPEN, 128)]}")
    void = [x for x in "AB" if sim["bf16"][x].mean() < VOID]
    kill = any(kept[x][0] < KILL_KEPT for x in "AB" if x not in void) or ex.mean() > KILL_NLL
    ok = not void and all(kept[x][0] >= PASS_KEPT and kept[x][1] >= PASS_LOW for x in "AB") and ex.mean() <= PASS_NLL and ratio[0] <= PASS_KL
    verdict = "KILL" if kill else "PASS" if ok else "QUALIFIED"
    print("VERDICT:" if len(rows) == SPLITS[split]["n"] else "PARTIAL, no verdict; so far:", verdict, f"(void: {void})" if void else "")
    print("follow-up triggers:", {"B more than 0.15 below A": kept["A"][0] - kept["B"][0] > 0.15, "codes KL grows by more than 0.05": blocks[2] - blocks[0] > 0.05})
    memory()
    if split in SCORED:
        from transformers import AutoTokenizer

        from kvbits.common import MODEL

        tok = AutoTokenizer.from_pretrained(MODEL)
        with open(os.path.join(RESULTS, f"genrun_texts{tag()}.md"), "w") as f:
            f.write(f"{d['W']}\n")
            for i in (0, 5, 10, 15):
                for x in "AB":
                    for j, gold in enumerate(rows[i]["gold"][x]):
                        f.write(f"\n## prompt {i}, {x}{j + 1}\n\n**source**: {tok.decode(gold)!r}\n")
                        f.writelines(f"\n**{k}**: {tok.decode(rows[i][k][x][j])!r}\n" for k in names)
                if "C" in rows[i]:
                    f.write(f"\n## prompt {i}, open text written by codes\n\n{tok.decode(rows[i]['C']['text'])!r}\n")
    return res


def memory() -> None:
    # why: bytes per token are per slot of the S_MAX-token cache, as for every number in the README; a slot in the exact window or sinks needs no code
    paths = {k: os.path.join(RESULTS, f"genrun_perf_{k}{tag() if k == 'codes' else ''}.json") for k in ("codes", "bf16")}
    if not all(map(os.path.exists, paths.values())):
        print("no perf results yet")
        return
    q = {k: json.load(open(x)) for k, x in paths.items()}
    m = {k: v["mem_bytes"] for k, v in q.items()}
    per = (m["codes"]["codes"] + m["codes"]["window"]) / S_MAX
    full = m["bf16"]["cache"] / S_MAX
    fixed = m["codes"]["W and encoder"] + m["codes"]["window"]
    ratio = m["bf16"]["generation peak"] / m["codes"]["generation peak"]
    print(f"cache {per:.0f} B/token against {full:.0f}: {full / per:.1f}x smaller; whole process while generating {m['codes']['generation peak'] / 1e9:.2f} GB against {m['bf16']['generation peak'] / 1e9:.2f}: {ratio:.2f}x")
    print(f"prefill peak {m['codes']['prefill peak'] / 1e9:.2f} GB against {m['bf16']['prefill peak'] / 1e9:.2f}; our fixed state {fixed / 1e9:.2f} GB, paid back after {fixed / (full - m['codes']['codes'] / S_MAX):.0f} tokens")
    print("memory claim:", "ALLOWED" if abs(per / 2502 - 1) <= 0.02 and ratio >= 2 else "NOT ALLOWED")
    print(f"speed at {P} tokens, eager PyTorch, encoding included: codes {q['codes']['ms_per_token']:.1f} ms/token (encoding a block of {BLOCK}: {q['codes']['encode_ms_per_block']:.1f} ms), bf16 {q['bf16']['ms_per_token']:.1f}: "
          f"{q['codes']['ms_per_token'] / q['bf16']['ms_per_token']:.2f}x slower; prefill {q['codes']['prefill_s']:.1f} s against {q['bf16']['prefill_s']:.1f}")
    g = {k: v["graph_ms"] for k, v in q.items()}
    e = g["codes"] + q["codes"]["encode_ms_per_block"] / BLOCK
    print(f"  GPU time of one real step (CUDA graph): codes {g['codes']:.1f} ms, {e:.1f} with its share of encoding; bf16 {g['bf16']:.1f}: {e / g['bf16']:.2f}x slower")
    print("  (bench_decode at 32k, CUDA graphs, synthetic data, no encoding: codes 27.7 ms, bf16 19.5 ms)")


@torch.no_grad()
def perf(name: str) -> None:
    """Why: one arm alone in a fresh process, greedy from one DEV prompt: 32 warm-up steps (the kernels recompile for some argument values),
    then 256 timed tokens, three times from the same prefill. The clock is read only at block edges; encoding is inside it."""
    with gpu_lock():
        torch.cuda.reset_peak_memory_stats()
        model, tok = load_model()
        mem = {"weights": torch.cuda.memory_allocated()}
        book = Codebook(model.device) if name == "codes" else None
        mem["W and encoder"] = torch.cuda.memory_allocated() - mem["weights"]
        arm = make([name], model, book)[name]
        torch.cuda.empty_cache()
        ids = prompts(tok, "dev")[0]["ids"][None].to(model.device)  # type: ignore[index]
        mem["cache and buffers"] = torch.cuda.memory_allocated() - mem["weights"] - mem["W and encoder"]
        if isinstance(arm, Codes) and book is not None:
            y = book.layers
            mem["W alone"] = sum(t.nbytes for a in y for t in (a.WK, a.WV))
            mem["codes"], mem["window"] = arm.Zp.nbytes, arm.kx.nbytes + arm.vx.nbytes
        elif isinstance(arm, Static):
            mem["cache"] = arm.K.nbytes + arm.V.nbytes
        prefill(model, ids, [arm], book)
        times = []
        for rep in range(2):
            torch.cuda.synchronize()
            t = time.time()
            last = prefill(model, ids, [arm], book)
            torch.cuda.synchronize()
            times.append(time.time() - t)
        mem["prefill peak"] = torch.cuda.max_memory_allocated()
        snap = arm.snapshot()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        ms: list[list[float]] = []
        for rep in range(4):
            arm.restore(snap)  # type: ignore[arg-type]
            t0 = logits(model, last).argmax()
            edges = []
            for i in range(288):
                if i % BLOCK == 0:
                    torch.cuda.synchronize()
                    edges.append(time.time())
                t0 = logits(model, feed(model, arm, t0, P + i)).argmax()
            torch.cuda.synchronize()
            edges.append(time.time())
            ms.append([(b - a) / BLOCK * 1e3 for a, b in zip(edges[2:-1], edges[3:])])
        mem["generation peak"] = torch.cuda.max_memory_allocated()
        # why: the eager loop times Python launching ~1,500 kernels a step; one step (not a block edge) captured as a CUDA graph is the GPU's own
        # time on the real model and cache, with L2 flushed before it as between a real step's layers and requests
        arm.restore(snap)  # type: ignore[arg-type]
        from bench_decode import graphed, timed

        tok0 = ids[0, 0].clone()
        graph_ms = timed(graphed(lambda: logits(model, feed(model, arm, tok0, P + 8))))
        enc = []
        if isinstance(arm, Codes):
            for _ in range(20):
                torch.cuda.synchronize()
                t = time.time()
                arm.write(P - WINDOW)
                torch.cuda.synchronize()
                enc.append((time.time() - t) * 1e3)
        smi = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
        torch.cuda.empty_cache()
        smi2 = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    # why: the first repeat still compiles kernels
    med = float(np.median(ms[1:]))
    save(f"genrun_perf_{name}{tag() if name == 'codes' else ''}", {**meta("dev"), "arm": name, "ms_per_token": med, "ms_by_repeat": [float(np.median(m)) for m in ms], "graph_ms": graph_ms, "encode_ms_per_block": float(np.median(enc)) if enc else 0.0,
                                 "prefill_s": min(times), "mem_bytes": mem, "nvidia_smi_MiB": smi.strip(), "nvidia_smi_after_empty_MiB": smi2.strip()})


@torch.no_grad()
def gate() -> None:
    """Why: the checks between the kernel test and the scored run, on DEV prompts only. P3 the encoder (blocks of 16 against the batch; the
    fp16 W against the original), P4 the kernel inside the model (real queries and codes against attention over decoded keys and values),
    P5 the loop against the existing one-pass simulation, with codes given from outside, then the closed loop's extra loss (written down only)."""
    from kvbits.decode_kernel import pack, reference
    from kvbits.shared import Run, Shared

    res: dict[str, object] = {"W": fit_of()}
    with gpu_lock():
        model, tok = load_model()
        dev = model.device
        book = Codebook(dev)
        full = Shared.load(os.path.join(CACHE, "shared", f"{INIT}.pt"))
        if PAIR:
            # why: the same one-pass simulation, from the unrounded pair: E writes (Shared's own field and search replaced), D is read as W
            from kvbits import heal

            pair = heal.Pair.load(PAIR)
            if pair.r_layer < pair.r:
                W_full = torch.zeros(pair.r, full.c.numel(), device=dev)
                for l in range(len(pair.D)):
                    W_full[pair.idx[l], full.cols(l)] = pair.D[l]
                full.W = W_full
            else:
                full.W = torch.cat(pair.D, 1)
            full.Gk = torch.empty(0, device=dev)
            pair.D = []
        run = Run(model, full, SINKS, WINDOW)
        arms = make(["codes", "bf16"], model, book)
        codes, exact = arms["codes"], arms["bf16"]
        assert isinstance(codes, Codes)
    n = 256
    p3, p4, p5 = [], [], []
    for i, row in enumerate(prompts(tok, "dev")[:2]):
        with gpu_lock():
            t = time.time()
            ids = row["ids"].to(dev)  # type: ignore[attr-defined]
            more = torch.cat([*row["U"], row["next"]])[:n].to(dev)  # type: ignore[misc]
            seq = torch.cat([ids, more])[None]
            prefill(model, ids[None], [codes, exact], book)
            snap = codes.snapshot()
            batch = codes.Zp[P - WINDOW : P].clone()
            for b in range(P - WINDOW, P, BLOCK):
                codes.write(b)
            same = torch.stack([(batch & 15) == (codes.Zp[P - WINDOW : P] & 15), (batch >> 4) == (codes.Zp[P - WINDOW : P] >> 4)]).float().mean()
            # why: rounding moves near-ties, and greedy search then settles elsewhere (5% of the values, even from the same h), so what must
            # agree is how well the two sets of codes decode
            two = {"batch": 0.0, "blocks": 0.0, "den": 0.0}
            unp = lambda zp: torch.stack([zp & 15, zp >> 4], 2).reshape(len(zp), -1).float() * 2 - 15  # noqa: E731
            zz = {"batch": unp(batch), "blocks": unp(codes.Zp[P - WINDOW : P])}
            wp = torch.arange(P - WINDOW, P, device=dev)
            for l in range(len(book.layers)):
                kv = [torch.cat(x) for x in zip(*(codes.oldest(l, b) for b in range(P - WINDOW, P, BLOCK)))]
                y, c = full.layer_target(l, kv[0], kv[1], wp), full.cols(l)
                for k, z in zz.items():
                    two[k] += float((y - full.c[c] - z @ full.W[:, c]).pow(2).sum())
                two["den"] += float((y - y.mean(0)).pow(2).sum())
            two = {k: (two[k] / two["den"]) ** 0.5 for k in zz}
            if PAIR:
                pos, shape = torch.arange(seq.shape[1], device=dev), (1, full.H, seq.shape[1], full.d)
                f = torch.zeros(seq.shape[1], book.r, device=dev)
                h_exact = heal.full(model, seq, pos, lambda l, k, v: f.index_add_(1, pair.idx[l], pair.centred(l, k, v, pos) @ pair.E[l]) if pair.r_layer < pair.r else f.add_(pair.centred(l, k, v, pos) @ pair.E[l]))
                Zfull = cd.quantize(f, full.levels)
            else:
                Zfull, pos, shape, h_exact = run.codes(seq)
            Yk: dict[int, torch.Tensor] = {}
            sel = torch.arange(1000, 32000, 31, device=dev)
            st = states(model)
            for s in st:
                s.capture = lambda l, q, k, v: Yk.__setitem__(l, full.layer_target(l, k[0, :, sel].transpose(0, 1), v[0, :, sel].transpose(0, 1), sel))
            model.model(input_ids=seq, use_cache=False)
            for s in st:
                s.capture = None
            zb = codes.Zp[sel]
            Z16 = torch.stack([zb & 15, zb >> 4], 2).reshape(len(sel), -1).float() * 2 - 15
            e = {"fp32": 0.0, "fp16": 0.0, "den": 0.0}
            for l, y in Yk.items():
                c = full.cols(l)
                e["fp32"] += float((y - full.c[c] - Zfull[sel].float() @ full.W[:, c]).pow(2).sum())
                e["fp16"] += float((y - full.c[c] - Z16 @ full.W[:, c].half().float()).pow(2).sum())
                e["den"] += float((y - y.mean(0)).pow(2).sum())
            del Yk
            err = {k: (e[k] / e["den"]) ** 0.5 for k in ("fp32", "fp16")}
            p3.append({"block_vs_batch": float(same), "err_batch": two["batch"], "err_blocks": two["blocks"], **err})
            print("P3", p3[-1], flush=True)

            # why: P4 compares inside the running model: the same step's output from decoded keys and values
            codes.restore(snap)
            errs = []
            orig = codes.attend

            def both(l: int, q: torch.Tensor) -> torch.Tensor:
                o = orig(l, q)
                hi = codes.p - WINDOW + 1
                zz = codes.Zp[SINKS:hi]
                Z = torch.stack([zz & 15, zz >> 4], 2).reshape(hi - SINKS, -1).to(torch.int8) * 2 - 15
                ref = reference(q[0, :, 0], full, l, Z, SINKS, codes.kx[l], codes.vx[l])
                errs.append((l, float((o - ref).norm() / ref.norm()), bool(o.isfinite().all())))
                return o

            codes.attend = both  # type: ignore[method-assign]
            forced(model, codes, more[:4], P)
            codes.attend = orig  # type: ignore[method-assign]
            worst = {l: max(x[1] for x in errs if x[0] == l) for l in range(len(book.layers))}
            p4.append({"worst_by_layer": worst, "finite": all(x[2] for x in errs)})
            print("P4 worst", max(worst.values()), "finite", p4[-1]["finite"], flush=True)

            # why: P5: one pass over the whole sequence with every layer on decoded codes, against the loop fed the same codes and started
            # from that pass's own window (a prefill's window comes from an exact pass, which the simulation's does not)
            ring = Ring(len(book.layers), full.H, full.d, dev)
            for s in st:
                s.capture = lambda l, q, k, v: ring.fill(l, k[:, :, :P], v[:, :, :P], P)
            h_sim = run.decoded(seq, Zfull, pos, shape)[0, P : P + n - 1]
            for s in st:
                s.capture = None
            h_one = h_exact[0, P : P + n - 1].clone()
            codes.Zp[: P + n] = pack(Zfull)
            codes.frozen_codes = True
            codes.restore((ring.kx, ring.vx))
            h_loop = forced(model, codes, more[: n - 1], P)
            codes.frozen_codes = False
            h_bf = forced(model, exact, more[: n - 1], P)
            prefill(model, ids[None], [codes], book)
            h_closed = forced(model, codes, more[: n - 1], P)
            nll = {k: float(F.cross_entropy(logits(model, x), more[1:])) for k, x in dict(sim=h_sim, loop=h_loop, onepass=h_one, bf16=h_bf, closed=h_closed).items()}
            p5.append(nll)
            print("P5", {k: round(v, 4) for k, v in nll.items()}, f"{time.time() - t:.0f}s", flush=True)
            del Zfull, h_exact
            torch.cuda.empty_cache()
    d = lambda a, b: float(np.mean([x[a] - x[b] for x in p5]))  # noqa: E731
    checks = {
        "P3 blocks decode within 1% of batch": all(abs(x["err_blocks"] / x["err_batch"] - 1) <= 0.01 for x in p3),
        "P3 fp16 W error within 1% of fp32's": all(x["fp16"] <= 1.01 * x["fp32"] for x in p3),
        "P4 worst layer <= 2%": max(max(x["worst_by_layer"].values()) for x in p4) <= 0.02 and all(x["finite"] for x in p4),
        "P5 loop vs simulation <= 0.03 nats": abs(d("loop", "sim")) <= 0.03,
        "P5 bf16 loop vs one pass <= 0.03 nats": abs(d("bf16", "onepass")) <= 0.03,
    }
    if PAIR:
        checks["P3 blocks match batch >= 99% of values (no search)"] = all(x["block_vs_batch"] >= 0.99 for x in p3)
    save(f"genrun_gate{tag()}", {**res, "P3": p3, "P4": p4, "P5": p5, "closed loop extra NLL over bf16 (not a gate)": d("closed", "bf16"), "checks": checks,
                         "sha": meta("dev")["sha"], **({} if PAIR else {"replaced check": REPLACED})})
    sys.exit(0 if all(checks.values()) else 1)


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("cmd", choices=["gate", "room", "quality", "perf", "readout"])
    a.add_argument("--arm", default="codes", choices=["codes", "bf16"])
    a.add_argument("--split", default="dev", choices=list(SPLITS))
    a.add_argument("--limit", type=int, default=None)
    a.add_argument("--shard", default="0/1", help="k/n: this process takes every n-th pair of prompts")
    a.add_argument("--tail", type=int, default=FREE, help="score only the first this many free tokens")
    a.add_argument("--no-codes", action="store_true", help="readout of the room check")
    a.add_argument("--pair", default="", help="a trained pair (heal.py) in place of the frozen W")
    a.add_argument("--skip-eps", type=float, default=0.0, help="Pass-2 block skipping threshold (0 = exact)")
    o = a.parse_args()
    global PAIR, SKIP_EPS
    PAIR, SKIP_EPS = o.pair, o.skip_eps
    all3 = ["codes", "bf16", "window"]
    if o.cmd == "gate":
        gate()
    elif o.cmd == "room":
        quality("dev", ["bf16", "window"], False, o.limit, *map(int, o.shard.split("/")))
    elif o.cmd == "quality":
        quality(o.split, all3, True, o.limit, *map(int, o.shard.split("/")))
    elif o.cmd == "perf":
        perf(o.arm)
    else:
        readout(o.split, ["bf16", "window"] if o.no_codes else all3, o.tail)


if __name__ == "__main__":
    main()
