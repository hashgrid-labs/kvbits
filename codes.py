import math
from dataclasses import dataclass

import torch

RIDGE = 1e-5


def sign(x: torch.Tensor) -> torch.Tensor:
    return torch.where(x >= 0, 1.0, -1.0).to(x.dtype)


def ste_sign(z: torch.Tensor) -> torch.Tensor:
    # why: straight-through sign with the gradient of hardtanh(z / sd), sd each head's bit's spread in the batch [B, H, S, m], so the pass-through window fits the bit's scale
    soft = (z / z.detach().std(dim=(0, 2), keepdim=True).clamp_min(1e-6)).clamp(-1, 1)
    return soft + (sign(z) - soft).detach()


def rope_offset(mu: torch.Tensor, pos: torch.Tensor, theta: float, d: int = 64, inv_freq: torch.Tensor | None = None) -> torch.Tensor:
    # why: R_p mu at positions pos [s] for mu [H, D], HF's rotate_half convention on each d-dim block of D (one block per kv head's key, zeros where a code holds values); returns [H, s, D]
    if mu.shape[-1] != d:
        H, D = mu.shape
        return rope_offset(mu.reshape(H * D // d, d), pos, theta, d, inv_freq=inv_freq).view(H, D // d, -1, d).transpose(1, 2).reshape(H, -1, D)
    inv = inv_freq.to(device=mu.device, dtype=torch.float32) if inv_freq is not None else (1.0 / (theta ** (torch.arange(0, d, 2, device=mu.device, dtype=torch.float32) / d)))
    f = pos.float()[:, None] * inv[None]
    cos, sin = torch.cat([f, f], -1).cos(), torch.cat([f, f], -1).sin()
    m = mu.float()[:, None, :]
    rot = torch.cat([-m[..., d // 2 :], m[..., : d // 2]], -1)
    return m * cos[None] + rot * sin[None]


@dataclass
class Code:
    W1: torch.Tensor
    a1: torch.Tensor
    W2: torch.Tensor
    c: torch.Tensor
    scale: str
    A: torch.Tensor
    search: int = 0
    mu: torch.Tensor | None = None
    theta: float = 1e6
    levels: int = 2
    t0: float = 0.0
    d: int = 64
    groups: int = 1

    def offset(self, x: torch.Tensor, pos: torch.Tensor | None) -> torch.Tensor | None:
        """Why: post-RoPE keys carry R_p mu, a pre-RoPE constant (mostly the k_proj bias) turned by position: up to 98% of a head's key
        energy in the query metric. It is a known function of the position, so it is subtracted before coding and added back after,
        and no bits are spent on it. In attention it is q . R_p mu, a per-position term computed from the position, not stored."""
        if self.mu is None:
            return None
        if pos is None:
            pos = torch.arange(x.shape[2], device=x.device)
        return rope_offset(self.mu, pos, self.theta, self.d)[None]

    def __call__(self, x: torch.Tensor, pos: torch.Tensor | None = None) -> torch.Tensor:
        off = self.offset(x, pos)
        if off is not None:
            return (self.decode(x.float() - off) + off).to(x.dtype)
        return self.decode(x.float()).to(x.dtype)

    def decode(self, xf: torch.Tensor) -> torch.Tensor:
        z = torch.einsum("bhsd,hdm->bhsm", xf, self.W1) + self.a1[None, :, None]
        if self.search:
            b = self.searched(xf, quantize(z.detach(), self.levels))
        elif self.levels == 2:
            b = ste_sign(z) if z.requires_grad else sign(z)
        else:
            b = quantize(z.detach(), self.levels)
        y = torch.einsum("bhsm,hmd->bhsd", b, self.W2)
        if self.scale in ("ls2", "lsg"):
            return self.c[None, :, None] + self.split_scaled(xf, y)
        if self.scale == "ls":
            s = ls_scale(xf - self.c[None, :, None], y, self.A)
        elif self.scale == "rabitq":
            s = (xf * xf).sum(-1) / (y * xf).sum(-1).clamp_min(1e-12)
        else:
            s = None
        if s is not None:
            # why: the per-token scale is stored as fp16 next to the bits
            y = s.half().float()[..., None] * y
        return self.c[None, :, None] + y

    def split_scaled(self, xf: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        # why: one fp16 scale per equal block of the coded vector: per half for a joint K|V code ("ls2"), per kv head (and K/V) for
        # "lsg", since the norms of a token's keys and values in different heads are unrelated
        r = xf - self.c[None, :, None]
        n = 2 if self.scale == "ls2" else self.groups
        w = y.shape[-1] // n
        out = []
        for g in range(n):
            part = slice(g * w, (g + 1) * w)
            s = ls_scale(r[..., part], y[..., part], self.A[:, part, part])
            out.append(s.half().float()[..., None] * y[..., part])
        return torch.cat(out, -1)

    @torch.no_grad()
    def searched(self, xf: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # why: the encoder runs once per token at cache-write time, outside the kernel, so it can refine sign(x W1 + a1) by greedy flips against the fixed decoder
        out = torch.empty_like(b)
        T = enc_schedule(self.search, self.t0)
        for h in range(b.shape[1]):
            R = (xf[:, h] - self.c[h].detach()).flatten(0, 1)
            B = search_codes(b[:, h].flatten(0, 1), R, self.W2[h].detach(), self.A[h], self.scale in ("ls", "ls2", "lsg"), T, self.levels, seed=h)
            out[:, h] = B.view(b.shape[0], b.shape[2], -1)
        return out


def quantize(z: torch.Tensor, levels: int) -> torch.Tensor:
    # why: the nearest level in {-(L-1), ..., L-1} step 2; at L = 2 the sign
    if levels == 2:
        return sign(z)
    top = levels - 1
    return (2 * torch.round((z + top) / 2) - top).clamp(-top, top)


def enc_schedule(sweeps: int, t0: float) -> torch.Tensor:
    # why: the write-time search: greedy sweeps, or an annealed schedule from t0 ending in two greedy sweeps
    if sweeps <= 0:
        return torch.zeros(0)
    if t0 > 0:
        return torch.cat([torch.logspace(math.log10(t0), -2, sweeps), torch.zeros(2)])
    return torch.zeros(sweeps)


def ls_scale(r: torch.Tensor, y: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    yA = torch.einsum("bhsd,hde->bhse", y, A)
    return (yA * r).sum(-1) / (yA * y).sum(-1).clamp_min(1e-12)


@dataclass
class LayerCodec:
    k: Code | None
    v: Code | None
    sinks: int = 0
    joint: bool = False
    window: int = 0
    heads: bool = False
    hg: int = 0

    def __call__(self, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.joint and self.heads:
            assert self.k is not None
            g = self.hg or k.shape[1]
            gk, gv = self.k(torch.cat([group(k, g), group(v, g)], -1)).split(g * k.shape[-1], -1)
            kh, vh = ungroup(gk, k.shape[1]), ungroup(gv, v.shape[1])
        elif self.joint:
            assert self.k is not None
            kh, vh = self.k(torch.cat([k, v], -1)).split(k.shape[-1], -1)
        else:
            kh, vh = self.apply(self.k, k), self.apply(self.v, v)
        if self.sinks:
            n = self.sinks
            kh = torch.cat([k[:, :, :n], kh[:, :, n:]], 2)
            vh = torch.cat([v[:, :, :n], vh[:, :, n:]], 2)
        return kh, vh

    def apply(self, code: "Code | None", x: torch.Tensor) -> torch.Tensor:
        if code is None:
            return x
        return ungroup(code(group(x, self.hg or x.shape[1])), x.shape[1]) if self.heads else code(x)


def group(x: torch.Tensor, g: int) -> torch.Tensor:
    # why: one code per g adjacent kv heads: [b, H, s, d] -> [b, H / g, s, g d] (g = H: one code across the layer's heads)
    b, H, s, d = x.shape
    return x.view(b, H // g, g, s, d).permute(0, 1, 3, 2, 4).reshape(b, H // g, s, g * d)


def ungroup(x: torch.Tensor, H: int) -> torch.Tensor:
    b, n, s, gd = x.shape
    g = H // n
    return x.view(b, n, s, g, gd // g).permute(0, 1, 3, 2, 4).reshape(b, H, s, gd // g)


def to_dict(c: LayerCodec) -> dict[str, object]:
    code = lambda x: None if x is None else {"W1": x.W1, "a1": x.a1, "W2": x.W2, "c": x.c, "scale": x.scale, "A": x.A, "search": x.search, "mu": x.mu, "theta": x.theta, "levels": x.levels, "t0": x.t0, "d": x.d, "groups": x.groups}  # noqa: E731
    return {"k": code(c.k), "v": code(c.v), "sinks": c.sinks, "joint": c.joint, "window": c.window, "heads": c.heads, "hg": c.hg}


def from_dict(d: dict[str, object]) -> LayerCodec:
    code = lambda x: None if x is None else Code(**x)  # type: ignore[arg-type]  # noqa: E731
    return LayerCodec(code(d["k"]), code(d["v"]), int(d["sinks"]), bool(d.get("joint", False)), int(d.get("window", 0)), bool(d.get("heads", False)), int(d.get("hg", 0)))  # type: ignore[arg-type]


def stack(parts: list[tuple[torch.Tensor, ...]], scale: str, A: torch.Tensor, search: int = 0) -> Code:
    # why: the deployed search and scale use the floored metric the fit minimised (sqrt_metric's L squared)
    W1, a1, W2, c = (torch.stack(x) for x in zip(*parts))
    Af = torch.stack([sqrt_metric(a)[0] @ sqrt_metric(a)[0] for a in A])
    return Code(W1, a1, W2, c, scale, Af, search)


def random_frame(d: int, m: int, gen: torch.Generator) -> torch.Tensor:
    # why: a d x m block of a Haar orthogonal matrix: orthonormal rows (a tight frame) when m >= d, orthonormal columns when m < d
    n = max(d, m)
    q, r = torch.linalg.qr(torch.randn(n, n, generator=gen, dtype=torch.float64))
    return (q * torch.sign(torch.diagonal(r)))[:d, :m].float()


def random_code(H: int, d: int, m: int, seed: int, dev: torch.device) -> Code:
    gen = torch.Generator().manual_seed(seed)
    parts = []
    for _ in range(H):
        P = random_frame(d, m, gen).to(dev)
        parts.append((P, torch.zeros(m, device=dev), P.T.contiguous(), torch.zeros(d, device=dev)))
    return stack(parts, "rabitq", torch.eye(d, device=dev).expand(H, d, d).contiguous())


def small(n: int) -> torch.device:
    # why: fp64 factorisations of matrices up to about a thousand are milliseconds on the CPU and tens of milliseconds on the L4 (fp64 at
    # 1/64 rate, plus cuSOLVER's per-call overhead), which made them most of a layer's fit; larger ones stay on the GPU
    return torch.device("cpu") if n <= 4096 else torch.device("cuda")


def sqrt_metric(A: torch.Tensor, floor: float = 1e-4) -> tuple[torch.Tensor, torch.Tensor]:
    # why: ||r||_A^2 = ||r L||^2 with L the symmetric root, so every fit is plain least squares on X L; a floor keeps L invertible
    lam, U = torch.linalg.eigh(A.double().to(small(len(A))))
    lam = lam.clamp_min(floor * lam.mean())
    L = (U * lam.sqrt()) @ U.T
    Li = (U / lam.sqrt()) @ U.T
    return L.float().to(A.device), Li.float().to(A.device)


def solve_ls(X: torch.Tensor, T: torch.Tensor) -> torch.Tensor:
    # why: the products on the GPU, the (m + 1)-square fp64 solve where it is fast
    G = X.T @ X
    G += RIDGE * G.diagonal().mean() * torch.eye(len(G), device=G.device)
    dev = small(len(G))
    if T.shape[1] > 4 * len(G):
        # why: wide targets (a code shared across layers): the small Gram matrix inverted in fp64, the product in fp32 on the GPU, so no
        # [m + 1, D] fp64 copy is ever formed
        return torch.linalg.inv(G.double().to(dev)).float().to(X.device) @ (X.T @ T)
    return torch.linalg.solve(G.double().to(dev), (X.T @ T).double().to(dev)).float().to(X.device)


def solve_spd(G: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    # why: G^-1 rhs for a symmetric positive (m x m) normal matrix and many right-hand columns: a ridge, then the inverse from a Cholesky
    # why: factor in fp64 on rhs's device (on the L4 0.5 s at m = 4,097 against 0.8 s on the host's 4 CPU threads; fp32 or TF32 would not
    # why: do: the seed applies this inverse at condition ~1e4), the product with rhs in fp32 (D columns, e.g. every layer's)
    G = G.double().to(rhs.device)
    G += RIDGE * float(G.diagonal().mean()) * torch.eye(len(G), dtype=torch.float64, device=G.device)
    return torch.cholesky_inverse(torch.linalg.cholesky(G)).float() @ rhs


def seed_map(W: torch.Tensor) -> torch.Tensor:
    # why: the write-time search's seed is the decoder's least-squares inverse, z0 = h (W W^T)^-1 with h = (y - c) W^T (the field the search
    # why: computes anyway): only this r x r matrix is kept, no D x r encoder (D is every layer's keys and values for a code shared across
    # why: layers). An fp32 Cholesky suffices here (backward stable: 2e-4 of rounded seeds differ from fp64 at condition 7e5, before the search)
    G = (W @ W.T).float()
    G += RIDGE * float(G.diagonal().mean()) * torch.eye(len(G), device=G.device)
    return torch.cholesky_inverse(torch.linalg.cholesky(G))


def row_chunk(D: int) -> int:
    # why: rows per chunk so that an [rows, D] fp32 temporary stays near 512 MB (a whole model's keys and values are 57k columns)
    return max(256, 2**27 // max(D, 1))


def row_scale(B: torch.Tensor, W2: torch.Tensor, O: torch.Tensor, c: torch.Tensor | None = None) -> torch.Tensor:
    # why: each row's least-squares scale for targets O - c (c subtracted inside the reductions, not as an [n, D] copy), by row chunks
    out = []
    k = row_chunk(O.shape[1])
    for i in range(0, len(B), k):
        Y = B[i : i + k] @ W2
        num = (Y * O[i : i + k]).sum(1) - (Y @ c if c is not None else 0.0)
        out.append(num / (Y * Y).sum(1).clamp_min(1e-12))
    return torch.cat(out)


def resid_energy(Z: torch.Tensor, W2: torch.Tensor, c: torch.Tensor, S: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    # why: sum of squares of y - c - s z W2 over all rows, by row chunks (no [n, D] temporaries)
    tot = Y.new_zeros(())
    k = row_chunk(Y.shape[1])
    for i in range(0, len(Z), k):
        tot = tot + (Y[i : i + k] - c - scaled(S[i : i + k], Z[i : i + k] @ W2)).pow(2).sum()
    return tot


def fit_decoder(B: torch.Tensor, Y: torch.Tensor, scale: bool, rounds: int = 3, s0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Why: least squares for W2, c given the codes, alternated with each token's scale. The normal equations of [s B, 1] are assembled
    from s B alone (no [n, m + 1] copy); s0 warm-starts the scales (a refit during training, where one round then suffices)."""
    n, m = B.shape
    s = torch.ones(n, device=B.device) if s0 is None else s0
    for _ in range(rounds if scale else 1):
        Bs = B * s[:, None]
        u = Bs.sum(0)
        G = torch.empty(m + 1, m + 1, device=B.device)
        G[:m, :m] = Bs.T @ Bs
        G[:m, m] = G[m, :m] = u
        G[m, m] = n
        rhs = torch.cat([Bs.T @ Y, Y.sum(0)[None]])
        G += RIDGE * G.diagonal().mean() * torch.eye(m + 1, device=B.device)
        dev = small(m + 1)
        if rhs.shape[1] > 4 * (m + 1):
            # why: many target columns (a code shared across layers): invert the (m + 1)-square Gram matrix once, multiply on the GPU
            W = torch.linalg.inv(G.double().to(dev)).float().to(B.device) @ rhs
        else:
            W = torch.linalg.solve(G.double().to(dev), rhs.double().to(dev)).float().to(B.device)
        W2, c = W[:m], W[m]
        if scale:
            s = row_scale(B, W2, Y, c)
    return W2, c, s


def fit_decoder_g(B: torch.Tensor, Y: torch.Tensor, scale: bool, groups: int, rounds: int = 3, s0: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Why: with one scale per equal column block (a kv head's key or value; the metric is block-diagonal over them, so its whitened
    blocks are the heads'), the least-squares decoder separates into one fit per block on the shared bits. Returns the scales as
    [n, groups]; scaled() applies them."""
    w = Y.shape[1] // max(groups, 1)
    parts = [fit_decoder(B, Y[:, g * w : (g + 1) * w], scale, rounds, None if s0 is None else s0[:, g]) for g in range(max(groups, 1))]
    W2 = torch.cat([p[0] for p in parts], 1)
    c = torch.cat([p[1] for p in parts])
    return W2, c, torch.stack([p[2] for p in parts], 1)


def scaled(S: torch.Tensor, Yh: torch.Tensor) -> torch.Tensor:
    # why: per-block scales [n, groups] times a reconstruction [n, D] (equal blocks), without expanding the scales to [n, D]
    n, D = Yh.shape
    g = S.shape[1]
    return (Yh.view(n, g, D // g) * S[:, :, None]).view(n, D)


def group_scale(B: torch.Tensor, W2: torch.Tensor, O: torch.Tensor, groups: int) -> torch.Tensor:
    # why: the deployed per-block least-squares scales [n, groups] of codes B under W2 for targets O
    w = O.shape[1] // max(groups, 1)
    return torch.stack([row_scale(B, W2[:, g * w : (g + 1) * w], O[:, g * w : (g + 1) * w]) for g in range(max(groups, 1))], 1)


@torch.no_grad()
def flip_bits(B: torch.Tensor, Y: torch.Tensor, W2: torch.Tensor, c: torch.Tensor, s: torch.Tensor, block: int = 64) -> torch.Tensor:
    # why: per row min_b ||y - c - s b W2||^2 is b^T G b - 2 b^T h / s; flipping bit j helps iff G_jj - b_j ((G b)_j - h_j / s) < 0 (as in lab/bitquant)
    G = W2 @ W2.T
    H = ((Y - c) @ W2.T) / s[:, None]
    B = B.clone()
    m = B.shape[1]
    for j0 in range(0, m, block):
        blk = slice(j0, min(m, j0 + block))
        g = B @ G[:, blk]
        Gb = G[blk, blk]
        for k in range(g.shape[1]):
            j = j0 + k
            bj = B[:, j]
            flip = Gb[k, k] - bj * (g[:, k] - H[:, j]) < 0
            delta = torch.where(flip, -2.0 * bj, 0.0)
            B[:, j] += delta
            g += delta[:, None] * Gb[k][None, :]
    return B


@torch.no_grad()
def start_unit(Z: torch.Tensor, R: torch.Tensor, W2: torch.Tensor, A: torch.Tensor | None, scale: bool) -> torch.Tensor:
    # why: the temperature unit, each token's error at the start of a schedule per variable, under its least-squares scale (A None: identity)
    Y = Z @ W2
    YA = Y @ A if A is not None else Y
    s = ((YA * R).sum(1) / (YA * Y).sum(1).clamp_min(1e-12)).clamp_min(1e-6) if scale else torch.ones(len(Z), device=Z.device)
    E = R - s[:, None] * Y
    return (((E @ A) if A is not None else E) * E).sum(1).clamp_min(1e-12) / Z.shape[1]


def search_codes(
    Z: torch.Tensor, R: torch.Tensor, W2: torch.Tensor, A: torch.Tensor | None, scale: bool, T: torch.Tensor, levels: int = 2, seed: int = 0, unit: torch.Tensor | None = None,
    impl: str = "cuda", c: torch.Tensor | None = None, h: torch.Tensor | None = None,
) -> torch.Tensor:
    """Why: per token min_z ||r - s z W2||_A over the levels, s its least-squares scale (held per sweep), by annealed one-level moves
    under the schedule T (all zeros: greedy descent). Runs once per token at cache-write time, outside the attention kernel. One
    schedule split over several calls passes the unit of its start and seeds advanced by the sweeps already done. impl "cuda" is the
    blocked kernel (anneal_cuda, 3-23x faster, up to 1024 variables), "triton" the first kernel (kernels.anneal, any width)."""
    if len(T) == 0:
        return Z.float().clone()
    if Z.is_cuda and impl == "cuda":
        import anneal_cuda

        # why: the temperature unit is a product over every token; a greedy schedule never reads it
        if unit is None and bool((T > 0).any()):
            unit = start_unit(Z.float(), R if c is None else R - c, W2, A, scale)
        return anneal_cuda.search(Z, R, W2, A, scale, T, levels, seed, unit, c=c, h=h)
    if c is not None:
        R = R - c
    WA = W2 @ A if A is not None else W2
    G = WA @ W2.T
    Hh = R @ WA.T
    if unit is None:
        unit = start_unit(Z.float(), R, W2, A, scale)
    if Z.is_cuda:
        import kernels

        return kernels.anneal(Z, Hh, G, unit, T, scale, levels, seed)
    return anneal_reference(Z, Hh, G, unit, T, scale, levels, seed)


def anneal_reference(Z: torch.Tensor, Hh: torch.Tensor, G: torch.Tensor, unit: torch.Tensor, T: torch.Tensor, scale: bool, levels: int, seed: int = 0) -> torch.Tensor:
    # why: the kernel's algorithm in torch, for tests (its random draws differ, so it matches the kernel only at T = 0)
    Z = Z.clone().float()
    g = (Z.double() @ G.double()).float()
    top = levels - 1.0
    gen = torch.Generator(device=Z.device).manual_seed(seed)
    ls = lambda: ((Z * Hh).sum(1) / (g * Z).sum(1).clamp_min(1e-12)).clamp_min(1e-6) if scale else torch.ones(len(Z), device=Z.device)  # noqa: E731
    for t in T.tolist():
        s = ls()
        for j in range(Z.shape[1]):
            f = g[:, j] - Hh[:, j] / s
            if levels == 2:
                d = -2.0 * Z[:, j]
                dE = s * s * (4 * G[j, j] + 2 * d * f)
            else:
                up = torch.where(Z[:, j] < top, s * s * (4 * G[j, j] + 4 * f), torch.inf)
                dn = torch.where(Z[:, j] > -top, s * s * (4 * G[j, j] - 4 * f), torch.inf)
                d = torch.where(up < dn, 2.0, -2.0)
                dE = torch.minimum(up, dn)
            e = -torch.log(torch.rand(len(Z), generator=gen, device=Z.device).clamp_min(1e-7))
            delta = torch.where(dE < t * unit * e, d, 0.0)
            Z[:, j] += delta
            g += delta[:, None] * G[j][None, :]
    return Z


def refine_bits(B: torch.Tensor, R: torch.Tensor, W2: torch.Tensor, A: torch.Tensor, scale: bool, sweeps: int) -> torch.Tensor:
    return search_codes(B, R, W2, A, scale, torch.zeros(sweeps))


def pca(Z: torch.Tensor, k: int) -> torch.Tensor:
    # why: the top-k principal directions [d, k] of centred rows, by energy; fp64 on the CPU for small d, fp32 on the GPU for wide targets
    d = Z.shape[1]
    if d > 8192:
        # why: a d x d covariance of a whole model's keys and values (tens of thousands of dims) is too big to form; the top k suffice
        _, _, V = torch.svd_lowrank(Z, q=min(d, k + 32), niter=2)
        return V[:, :k].contiguous()
    C = Z.T @ Z / len(Z)
    if d <= 1024:
        _, U = torch.linalg.eigh(C.double().cpu())
    else:
        _, U = torch.linalg.eigh(C.float())
    return U.flip(1)[:, :k].float().to(Z.device)


def itq(Z: torch.Tensor, m: int, iters: int, gen: torch.Generator) -> torch.Tensor:
    # why: ITQ (Gong & Lazebnik 2011) on the PCA basis: the top min(m, d) directions, then an m-column Procrustes frame (m > d: a d x m
    # frame; m < d: a rotation of the top m, so no bit is spent on the low-energy directions)
    d = Z.shape[1]
    k = min(m, d)
    U = pca(Z, k)
    V = Z @ U
    R = random_frame(k, m, gen).to(Z.device)
    for _ in range(iters):
        B = sign(V @ R)
        u, _, wt = torch.linalg.svd((V.T @ B).to(small(d)), full_matrices=False)
        R = (u @ wt).to(Z.device)
    return U @ R


def fit_encoder(Z: torch.Tensor, B: torch.Tensor, steps: int = 300, lr: float = 1e-2, bias: bool = True, rows: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    # why: the deployed code is sign(x W1 + a1), so the optimised bits are only reachable through a linear encoder; per-bit logistic regression.
    # rows > 0 fits on that many of them: each step is a few memory-bound passes over [n, m], most of a fit's time at full size
    if 0 < rows < len(Z):
        pick = torch.randperm(len(Z), generator=torch.Generator().manual_seed(0))[:rows].to(Z.device)
        Z, B = Z[pick], B[pick]
    W = solve_ls(torch.cat([Z, torch.ones(len(Z), 1, device=Z.device)], 1), B)
    with torch.enable_grad():
        return logistic(Z, B, W, steps, lr, bias)


def logistic(Z: torch.Tensor, B: torch.Tensor, W: torch.Tensor, steps: int, lr: float, bias: bool) -> tuple[torch.Tensor, torch.Tensor]:
    W1 = W[:-1].clone().requires_grad_(True)
    a1 = W[-1].clone().requires_grad_(bias)
    if not bias:
        a1 = torch.zeros_like(a1)
    opt = torch.optim.Adam([W1, a1] if bias else [W1], lr=lr)
    for _ in range(steps):
        e = torch.nn.functional.softplus(-B * (Z @ W1 + a1)).mean()
        opt.zero_grad()
        e.backward()
        opt.step()
    return W1.detach(), a1.detach()


def fit_head(
    X: torch.Tensor, A: torch.Tensor, m: int, scale: bool, iters: int = 6, seed: int = 0, enc_steps: int = 300, enc_bias: bool = True, search: int = 0,
    B_init: torch.Tensor | None = None,
) -> tuple[tuple[torch.Tensor, ...], dict[str, float]]:
    """Why: the baseline fit ("ba"): greedy bit flips to a fixed point and least-squares decoders, alternated for a few rounds."""
    gen = torch.Generator().manual_seed(seed)
    L, Li = sqrt_metric(A)
    Y = X @ L
    mu = Y.mean(0)
    P = itq(Y - mu, m, 20, gen)
    # why: without an encoder bias every bit's hyperplane passes through the origin, so the encoder sees uncentred inputs
    Z = Y - mu if enc_bias else Y
    B = sign(Z @ P) if B_init is None else B_init.float()
    objective = []
    for _ in range(iters):
        W2, c, s = fit_decoder(B, Y, scale)
        B = flip_bits(B, Y, W2, c, s)
        W2, c, s = fit_decoder(B, Y, scale)
        R = Y - c - s[:, None] * (B @ W2)
        objective.append(round(float((R * R).sum() / ((Y - mu) ** 2).sum()) ** 0.5, 4))
    W1z, a1z = fit_encoder(Z, B, steps=enc_steps, bias=enc_bias)
    B0 = sign(Z @ W1z + a1z)
    B = B0
    W2, c, s = fit_decoder(B, Y, scale)
    if search:
        eye = torch.eye(Y.shape[1], device=Y.device)
        for _ in range(3):
            B = refine_bits(B0, Y - c, W2, eye, scale, search)
            W2, c, s = fit_decoder(B, Y, scale)
    R = Y - c - s[:, None] * (B @ W2)
    rel = float((R * R).sum() / ((Y - mu) ** 2).sum()) ** 0.5
    W1 = L @ W1z
    a1 = a1z - mu @ W1z if enc_bias else torch.zeros(m, device=X.device)
    return (W1, a1, W2 @ Li, c @ Li), {"rel_err": rel, "free_bits_rel_err": objective}


# why: optimal uniform quantizer steps for a unit normal coordinate (Max 1960), the grid start for L-level codes
UNIFORM_STEP = {2: 1.596, 4: 0.996, 8: 0.586, 16: 0.335, 32: 0.188, 64: 0.104, 128: 0.057, 256: 0.031}


def grid_init(Yc: torch.Tensor, m: int, levels: int, gen: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    # why: L-level codes start from the scalar quantizer of the whitened key's principal coordinates (as bitquant's grid start); m > d spreads them over a random frame
    d = Yc.shape[1]
    k = min(m, d)
    P = pca(Yc, k)
    if m != k or m > d:
        # why: m > d spreads the d directions over m variables; m < d keeps the top m (a random rotation among them)
        P = P @ random_frame(k, m, gen).to(Yc.device)
    u = Yc @ P
    step = UNIFORM_STEP[levels] * u.std(0).clamp_min(1e-12)
    k = torch.floor(u / step + levels / 2).clamp(0, levels - 1)
    return 2 * k - (levels - 1), P


def fit_anneal(
    X: torch.Tensor, A: torch.Tensor, m: int, scale: bool, levels: int = 2, seed: int = 0, sweeps: int = 300, refits: int = 20, t0: float = 4.0, t1: float = 0.01,
    enc_sweeps: int = 2, enc_t0: float = 0.0, B_init: torch.Tensor | None = None, fit_rows: int = 131_072, groups: int = 1, enc_rows: int = 32_768,
    enc_steps: int = 100,
) -> tuple[tuple[torch.Tensor, ...], dict[str, object]]:
    """Why: lab/bitquant's best training, per kv head: alternate exact least squares for the decoder (W2, c, per-token scale) with
    annealed one-level moves for the codes, the decoder refitted at equal steps of the temperature along one cooling schedule. The
    encoder W1 only starts the write-time search: it is regressed on the trained codes, and the deployed codes are W1's rounded
    output searched under the fixed decoder (enc_sweeps, from enc_t0). The decoder is refitted once on the deployed codes.
    groups > 1: one scale per equal column block in the decoder fits and the reported error; the bit search itself holds one
    scale per token (the kernel's), as the deployed write-time search does."""
    import kernels

    gen = torch.Generator().manual_seed(seed)
    # why: A None is the identity metric (a target already whitened, e.g. a code shared across layers), skipping a D x D root
    L, Li = sqrt_metric(A) if A is not None else (None, None)
    Y = X @ L if L is not None else X
    mu = Y.mean(0)
    Yc = Y - mu
    if fit_rows >= len(Y):
        # why: all rows fit; no [n, D] copies (a whole model's keys and values are tens of thousands of columns)
        Yf, Ycf = Y, Yc
    else:
        ft = torch.randperm(len(Y), generator=gen)[:fit_rows].to(Y.device)
        Yf, Ycf = Y[ft], Yc[ft]
    eye = None  # why: the search runs in the whitened space, where the metric is the identity
    if B_init is not None:
        Z = B_init.float()[ft]
    elif levels == 2:
        Z = sign(Ycf @ itq(Ycf, m, 20, gen))
    else:
        Z, _ = grid_init(Ycf, m, levels, gen)
    W2, c, S = fit_decoder_g(Z, Yf, scale, groups)
    T = kernels.schedule(sweeps, t0, t1, 0)
    curve = []
    unit = start_unit(Z, Yf - c, W2, eye, scale)
    done = 0
    segs = T.tensor_split(min(refits, len(T))) if sweeps else []
    for i, seg in enumerate(segs):
        Z = search_codes(Z, Yf - c, W2, eye, scale, seg, levels, seed=seed * 1_000_003 + done, unit=unit)
        done += len(seg)
        # why: between refits the codes move a little, so the last scales start one round of the alternation
        W2, c, S = fit_decoder_g(Z, Yf, scale, groups, rounds=1, s0=S)
        if i % 5 == 4 or i == len(segs) - 1:
            curve.append(round(float(resid_energy(Z, W2, c, S, Yf) / (Ycf**2).sum()) ** 0.5, 4))
    Z = search_codes(Z, Yf - c, W2, eye, scale, torch.zeros(2), levels)
    W2, c, S = fit_decoder_g(Z, Yf, scale, groups, s0=S)
    if levels == 2:
        W1z, a1z = fit_encoder(Ycf, Z, steps=enc_steps, rows=enc_rows)
    else:
        W = solve_ls(torch.cat([Ycf, torch.ones(len(Ycf), 1, device=Y.device)], 1), Z)
        W1z, a1z = W[:-1], W[-1]
    Te = enc_schedule(enc_sweeps, enc_t0)
    deployed = lambda Yr, Ycr, W2_, c_: search_codes(quantize(Ycr @ W1z + a1z, levels), Yr - c_, W2_, eye, scale, Te, levels, seed=seed)  # noqa: E731
    Zd = deployed(Yf, Ycf, W2, c)
    W2, c, _ = fit_decoder_g(Zd, Yf, scale, groups, s0=S)
    # why: the reported error is the deployed encoder's on every calibration row under the final decoder
    errs = []
    chunk = max(256, min(65536, 2**27 // Y.shape[1]))
    for i in range(0, len(Y), chunk):
        Zr = deployed(Y[i : i + chunk], Yc[i : i + chunk], W2, c)
        Yr = Y[i : i + chunk] - c
        S = group_scale(Zr, W2, Yr, groups) if scale else torch.ones(len(Zr), 1, device=Y.device)
        errs.append(resid_energy(Zr, W2, torch.zeros_like(c), S, Yr))
        del Yr
    rel = float(sum(errs) / (Yc**2).sum()) ** 0.5
    W1 = L @ W1z if L is not None else W1z
    a1 = a1z - mu @ W1z
    if Li is not None:
        W2, c = W2 @ Li, c @ Li
    return (W1, a1, W2, c), {"rel_err": rel, "train_curve": curve}


def analytic_head(S: torch.Tensor, mean: torch.Tensor, A: torch.Tensor, m: int, scale: bool, seed: int = 0) -> tuple[tuple[torch.Tensor, ...], dict[str, float]]:
    """Why: codes from the weights' closed-form Gaussian moments alone, no samples. The encoder weights eigendirection i of the
    A-whitened key by sqrt(R_i / lambda_i), R_i its reverse water-filling rate for m bits, and spreads it over m bits with a
    random frame; the decoder is a Gaussian's least-squares decoder under sign quantisation, E[x b^T] E[b b^T]^-1, by the
    arcsine law (Van Vleck)."""
    gen = torch.Generator().manual_seed(seed)
    L, Li = sqrt_metric(A)
    C = S - torch.outer(mean, mean)
    Cz = L.T @ C @ L
    lam, U = torch.linalg.eigh(Cz.double())
    lam, U = lam.flip(0).clamp_min(1e-12), U.flip(1)
    R = water_fill(lam, m)
    w = (R / lam).sqrt()
    W = (U * w).float() @ random_frame(len(lam), m, gen).to(S.device)
    Cu = W.T @ Cz @ W
    sd = Cu.diagonal().clamp_min(1e-12).sqrt()
    rho = (Cu / sd[:, None] / sd[None]).clamp(-1, 1)
    Ebb = (2 / math.pi) * torch.asin(rho)
    Ezb = math.sqrt(2 / math.pi) * (Cz @ W) / sd[None]
    W2z = torch.linalg.solve((Ebb + RIDGE * torch.eye(m, device=S.device)).double(), Ezb.T.double()).float()
    explained = float((Ezb @ W2z).trace() / Cz.trace())
    mz = mean @ L
    W1 = L @ W
    a1 = -mz @ W
    return (W1, a1, W2z @ Li, mz @ Li), {"rel_err": max(0.0, 1 - explained) ** 0.5, "dims": int((R > 0).sum())}


def water_fill(lam: torch.Tensor, m: int) -> torch.Tensor:
    # why: Gaussian reverse water-filling, R_i = max(0, log2(lambda_i / theta) / 2) with sum R_i = m, by bisection on log theta
    lo, hi = math.log(float(lam.min())) - 60, math.log(float(lam.max()))
    for _ in range(200):
        t = (lo + hi) / 2
        R = (0.5 * torch.log2(lam / math.exp(t))).clamp_min(0)
        if float(R.sum()) > m:
            lo = t
        else:
            hi = t
    return (0.5 * torch.log2(lam / math.exp(hi))).clamp_min(0)


def top_pairs(mu: torch.Tensor, A: torch.Tensor | None, r: int) -> torch.Tensor:
    d = mu.shape[-1]
    out = torch.zeros_like(mu)
    for h in range(len(mu)):
        Ah = torch.eye(d, device=mu.device) if A is None else A[h]
        e = torch.stack([mu[h, [i, i + d // 2]] @ Ah[[i, i + d // 2]][:, [i, i + d // 2]] @ mu[h, [i, i + d // 2]] for i in range(d // 2)])
        keep = e.topk(r).indices
        out[h, keep] = mu[h, keep]
        out[h, keep + d // 2] = mu[h, keep + d // 2]
    return out


def remove_rope_mean(K: torch.Tensor, pos: torch.Tensor, theta: float = 1e6, A: torch.Tensor | None = None, pairs: int = 0, inv_freq: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """Estimate each head's pre-RoPE mean key mu = mean_t(R_p^T k_t) and return (k - R_p mu, mu)."""
    H, d = K.shape[1], K.shape[2]
    eye = torch.eye(d, device=K.device)
    mu = torch.zeros(H, d, device=K.device)
    for i in range(0, len(K), 32_768):
        p = pos[i : i + 32_768]
        R = rope_offset(eye, p, theta, d, inv_freq=inv_freq)
        mu += torch.einsum("nhe,ine->hi", K[i : i + 32_768].float(), R)
    mu /= len(K)
    if 0 < pairs < d // 2:
        mu = top_pairs(mu, A, pairs)
    out = torch.empty_like(K)
    for i in range(0, len(K), 32_768):
        out[i : i + 32_768] = (K[i : i + 32_768].float() - rope_offset(mu, pos[i : i + 32_768], theta, d, inv_freq=inv_freq).transpose(0, 1)).to(K.dtype)
    return out, mu
