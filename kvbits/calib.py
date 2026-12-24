import os
from dataclasses import dataclass

import numpy as np
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from kvbits.common import CACHE, DEV, Stop, rope_at, states

MAX_POS = 2048


@dataclass
class Moments:
    K: torch.Tensor | None
    V: torch.Tensor | None
    Sq: torch.Tensor
    n: int
    pos: torch.Tensor | None = None


def head_dims(model: Qwen2ForCausalLM) -> tuple[int, int, int]:
    c = model.config
    # why: Qwen3 sets head_dim (128) apart from hidden_size / heads (64)
    d = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
    return c.num_key_value_heads, c.num_attention_heads // c.num_key_value_heads, d


def value_metric(model: Qwen2ForCausalLM, layer: int) -> torch.Tensor:
    # why: an error r in a value reaches the residual stream as r W_O_g^T for every query head g sharing that kv head
    H, G, d = head_dims(model)
    W = model.model.layers[layer].self_attn.o_proj.weight.float()
    blocks = W.view(W.shape[0], H, G, d)
    A = torch.einsum("ohgd,ohge->hde", blocks, blocks)
    return normalize(A)


def normalize(A: torch.Tensor) -> torch.Tensor:
    return A * A.shape[-1] / A.diagonal(dim1=-2, dim2=-1).sum(-1)[:, None, None]


def collect(model: Qwen2ForCausalLM, seqs: torch.Tensor, layers: list[int], drop: int, batch: int = 16) -> dict[int, Moments]:
    """Why: one forward pass gathers post-RoPE keys and values of several layers (fp16, on the GPU) and the pooled query second moment."""
    H, G, d = head_dims(model)
    want = set(layers)
    K: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    V: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    Sq = {l: torch.zeros(H, d, d, device=DEV) for l in layers}
    last = max(layers)
    P: list[torch.Tensor] = []

    def cap(l: int, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> None:
        if l not in want:
            return
        if l == last:
            P.append(torch.arange(drop, k.shape[2], device=DEV).repeat(k.shape[0]))
        K[l].append(k[:, :, drop:].transpose(1, 2).reshape(-1, H, d).half())
        V[l].append(v[:, :, drop:].transpose(1, 2).reshape(-1, H, d).half())
        qq = q[:, :, drop:].float().view(q.shape[0], H, G, -1, d)
        Sq[l] += torch.einsum("bhgsd,bhgse->hde", qq, qq)

    st = states(model)
    for l in range(len(st)):
        st[l].capture = cap if l in want else None
    st[last].stop = True
    with torch.no_grad():
        for i in range(0, len(seqs), batch):
            try:
                model.model(input_ids=seqs[i : i + batch].to(DEV), use_cache=False)
            except Stop:
                pass
    for s in st:
        s.capture, s.stop = None, False
    out = {}
    for l in layers:
        k = torch.cat(K[l])
        out[l] = Moments(k, torch.cat(V[l]), normalize(Sq[l]), len(k), torch.cat(P))
    return out


def attn_inputs(model: Qwen2ForCausalLM, layer: int) -> tuple[torch.Tensor, ...]:
    a = model.model.layers[layer].self_attn
    gamma = model.model.layers[layer].input_layernorm.weight.float()
    bias = lambda p: p.bias.float() if p.bias is not None else torch.zeros(p.weight.shape[0], device=p.weight.device)  # noqa: E731
    return gamma, a.q_proj.weight.float(), bias(a.q_proj), a.k_proj.weight.float(), bias(a.k_proj), a.v_proj.weight.float(), bias(a.v_proj)


def linear_keys(model: Qwen2ForCausalLM) -> None:
    # why: the Gaussian and analytic sources take keys as linear in the attention input; Qwen3's QK-norm makes them not
    if hasattr(model.model.layers[0].self_attn, "k_norm"):
        raise NotImplementedError("the gauss and analytic sources assume keys linear in the input (no QK-norm)")


@torch.no_grad()
def gaussian(model: Qwen2ForCausalLM, layer: int, n: int, seed: int, chunk: int = 200_000) -> Moments:
    """Why: x ~ N(0, diag(gamma^2)) is the attention input of a unit-RMS hidden state with no structure; RoPE at a uniform position."""
    linear_keys(model)
    H, G, d = head_dims(model)
    gamma, Wq, bq, Wk, bk, Wv, bv = attn_inputs(model, layer)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    K, V, P = [], [], []
    Sq = torch.zeros(H, d, d, device=DEV)
    for i in range(0, n, chunk):
        m = min(chunk, n - i)
        x = torch.randn(m, len(gamma), device=DEV, generator=gen) * gamma
        pos = torch.randint(0, MAX_POS, (m,), device=DEV, generator=gen)
        K.append(rope_at(model, (x @ Wk.T + bk).view(m, H, d), pos))
        P.append(pos)
        V.append((x @ Wv.T + bv).view(m, H, d))
        pq = torch.randint(0, MAX_POS, (m,), device=DEV, generator=gen)
        q = rope_at(model, (x @ Wq.T + bq).view(m, H * G, d), pq).view(m, H, G, d)
        Sq += torch.einsum("nhgd,nhge->hde", q, q)
    return Moments(torch.cat(K), torch.cat(V), normalize(Sq), n, torch.cat(P))


def rope_matrices(model: Qwen2ForCausalLM, d: int) -> torch.Tensor:
    eye = torch.eye(d, device=DEV)
    pos = torch.arange(MAX_POS, device=DEV)
    return rope_at(model, eye[None].expand(MAX_POS, d, d), pos)


@torch.no_grad()
def analytic(model: Qwen2ForCausalLM, layer: int) -> dict[str, torch.Tensor]:
    """Why: the same Gaussian, in closed form: pre-RoPE moments from the weights, averaged over the rotations of positions 0..MAX_POS-1."""
    linear_keys(model)
    H, G, d = head_dims(model)
    gamma, Wq, bq, Wk, bk, Wv, bv = attn_inputs(model, layer)
    R = rope_matrices(model, d)

    def moments(W: torch.Tensor, b: torch.Tensor, heads: int) -> tuple[torch.Tensor, torch.Tensor]:
        Wh = (W * gamma).view(heads, d, -1)
        bh = b.view(heads, d)
        M2 = Wh @ Wh.transpose(1, 2) + bh[:, :, None] * bh[:, None, :]
        return M2, bh

    M2k, bk_h = moments(Wk, bk, H)
    Sk = torch.einsum("pij,hik,pkl->hjl", R, M2k, R) / MAX_POS
    # why: with the pre-RoPE mean (the bias) taken out, the key residual R_p W x has second moment averaged over positions without the bias term
    M2k0 = M2k - bk_h[:, :, None] * bk_h[:, None, :]
    Sk0 = torch.einsum("pij,hik,pkl->hjl", R, M2k0, R) / MAX_POS
    mk = torch.einsum("hi,pij->hj", bk_h, R) / MAX_POS
    M2q, _ = moments(Wq, bq, H * G)
    Sq = torch.einsum("pij,hik,pkl->hjl", R, M2q, R).view(H, G, d, d).sum(1) / MAX_POS
    M2v, bv_h = moments(Wv, bv, H)
    return {"Sk": Sk, "mk": mk, "Sk0": Sk0, "muk": bk_h, "Sq": normalize(Sq), "Sv": M2v, "mv": bv_h}


def selfgen_tokens(n_tokens: int, length: int) -> torch.Tensor:
    z = np.load(os.path.join(CACHE, f"selfgen_{length}.npy"))
    need = -(-n_tokens // length)
    if need > len(z):
        raise ValueError(f"only {len(z) * length} self-generated tokens of length {length}")
    return torch.from_numpy(z[:need].astype(np.int64))


def real_tokens(train: torch.Tensor, n_tokens: int, length: int) -> torch.Tensor:
    need = -(-n_tokens // length)
    return train[: need * length].view(need, length)
