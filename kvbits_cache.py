"""Drop-in Hugging Face `Cache` and attention backend for kvbits.

Usage:
    import kvbits_cache as kvb
    from transformers import AutoModelForCausalLM

    codec = kvb.Codec.from_heal("band1536", shared_path=..., heal_path=..., device="cuda")
    # or: codec = kvb.Codec.load("codec.pt", device="cuda")
    kvb.register_attention()
    model = AutoModelForCausalLM.from_pretrained(..., dtype=torch.bfloat16, attn_implementation="kvbits").cuda()
    cache = kvb.KVBitsCache(codec, max_len=32768)
    out = model.generate(input_ids, max_new_tokens=128, past_key_values=cache)
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import codes as cd
from decode_kernel import Decoder, Layer, layers as build_layers, pack


def band_slices(L: int, r: int, r_layer: int, g: int = 0, cyclic: bool = False) -> list[tuple[int, int, int]]:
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


@dataclass
class Codec:
    """Self-contained, folded runtime codec for zero-materialization int4 KV cache inference.

    All whitening matrices (L, Li) and per-block scales (w) are pre-folded into fp16 per-layer
    encoder matrices E_f [2 H_kv d, r_layer] and decoder Layer objects (WK, WV), plus one global
    encoder bias vector e_bias [r].
    """

    layers: list[Layer]
    E_f: list[torch.Tensor]       # [2 H_kv d, r_layer] fp16 (L * w folded in)
    sE: list[float]               # per-layer fp32 scale for E_f
    e_bias: torch.Tensor          # [r] fp32 = -sum_l scatter(c_l @ E_l)
    r: int
    r_layer: int
    g: int
    levels: int
    theta: float
    H_kv: int
    H_q: int
    d: int
    sinks: int = 4
    window: int = 128
    block: int = 16
    slices: list[tuple[int, int, int]] = dataclasses.field(default_factory=list)
    idx: list[torch.Tensor] = dataclasses.field(default_factory=list)
    inv_freq: torch.Tensor | None = None
    cyclic: bool = False

    def __post_init__(self) -> None:
        if not self.slices:
            self.slices = band_slices(len(self.layers), self.r, self.r_layer, self.g, cyclic=self.cyclic)
        if not self.idx:
            self.idx = band_indices(self.slices, self.e_bias.device, r=self.r)

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    @property
    def device(self) -> torch.device:
        return self.e_bias.device

    @classmethod
    def from_heal(cls, shared_path: str | None, heal_path: str, H_q: int, device: torch.device | str = "cuda",
                  sinks: int = 4, window: int = 128, block: int = 16) -> "Codec":
        """Build a folded Codec directly from a shared.py/frame.pt base checkpoint + heal.py pair checkpoint."""
        import os
        from shared import Shared

        dev = torch.device(device)
        if shared_path is None:
            shared_path = os.path.join(os.path.dirname(heal_path), "frame.pt")
        raw = torch.load(shared_path, map_location="cpu", weights_only=False)
        sh = Shared(**{f.name: raw[f.name] for f in dataclasses.fields(Shared) if f.name in raw})
        f = torch.load(heal_path, map_location="cpu", weights_only=False)
        D_list = [x.float() for x in f["D"]]
        E_raw = [x.float() for x in f["E"]]
        L_n = len(sh.L)
        r_layer = D_list[0].shape[0]
        r = int(f.get("r", r_layer))
        g = int(f.get("g", r)) if r_layer < r else r
        cyclic = bool(f.get("cyclic", False))
        slices = band_slices(L_n, r, r_layer, g, cyclic=cyclic)
        idxs = band_indices(slices, torch.device("cpu"), r=r)
        dec_layers = [
            Layer(**{fld.name: (getattr(ly, fld.name).to(dev) if isinstance(getattr(ly, fld.name), torch.Tensor) else getattr(ly, fld.name))
                     for fld in dataclasses.fields(Layer)})
            for ly in build_layers(sh, D_list, slices)
        ]
        # Fold L_K * w_K and L_V * w_V into E_raw, and fold -c_l @ E_l into one global e_bias [r]
        H, d = sh.H, sh.d
        D_blk = H * d
        E_f: list[torch.Tensor] = []
        sE: list[float] = []
        e_bias = torch.zeros(r, dtype=torch.float32)
        for l in range(L_n):
            El = E_raw[l]  # [2 H d, r_layer]
            cols = sh.cols(l)
            e_bias.index_add_(0, idxs[l], -(sh.c[cols].float() @ El))
            LK, LV = sh.L[l][0].float(), sh.L[l][1].float()  # [H, d, e]
            wK, wV = float(sh.w[2 * l]), float(sh.w[2 * l + 1])
            EK = torch.einsum("hde,her->hdr", LK, El[:D_blk].view(H, d, r_layer)).reshape(D_blk, r_layer) * wK
            EV = torch.einsum("hde,her->hdr", LV, El[D_blk:].view(H, d, r_layer)).reshape(D_blk, r_layer) * wV
            Ef = torch.cat([EK, EV], 0)
            sc = float(Ef.abs().max().clamp_min(1e-8))
            E_f.append((Ef / sc).half().contiguous().to(dev))
            sE.append(sc)
        return cls(
            layers=dec_layers, E_f=E_f, sE=sE, e_bias=e_bias.to(dev),
            r=r, r_layer=r_layer, g=g, levels=int(f.get("levels", sh.levels)), theta=float(sh.theta),
            H_kv=H, H_q=H_q, d=d, sinks=sinks, window=window, block=block,
            slices=slices, idx=[ix.to(dev) for ix in idxs],
            inv_freq=None if sh.inv_freq is None else sh.inv_freq.float().to(dev),
            cyclic=cyclic,
        )

    def save(self, path: str) -> None:
        torch.save({
            "layers": [{f.name: (getattr(ly, f.name).cpu() if isinstance(getattr(ly, f.name), torch.Tensor) else getattr(ly, f.name))
                        for f in dataclasses.fields(Layer)} for ly in self.layers],
            "E_f": [x.cpu() for x in self.E_f],
            "sE": self.sE,
            "e_bias": self.e_bias.cpu(),
            "r": self.r, "r_layer": self.r_layer, "g": self.g, "levels": self.levels,
            "theta": self.theta, "H_kv": self.H_kv, "H_q": self.H_q, "d": self.d,
            "sinks": self.sinks, "window": self.window, "block": self.block, "slices": self.slices,
            "inv_freq": None if self.inv_freq is None else self.inv_freq.cpu(),
            "cyclic": self.cyclic,
        }, path)

    @classmethod
    def load(cls, path: str, device: torch.device | str = "cuda") -> "Codec":
        dev = torch.device(device)
        d = torch.load(path, map_location="cpu", weights_only=False)
        lys = [Layer(**{k: (v.to(dev) if isinstance(v, torch.Tensor) else v) for k, v in row.items()}) for row in d["layers"]]
        inv = d.get("inv_freq", None)
        return cls(
            layers=lys, E_f=[x.to(dev) for x in d["E_f"]], sE=d["sE"], e_bias=d["e_bias"].to(dev),
            r=d["r"], r_layer=d["r_layer"], g=d["g"], levels=d["levels"], theta=d["theta"],
            H_kv=d["H_kv"], H_q=d["H_q"], d=d["d"], sinks=d["sinks"], window=d["window"],
            block=d["block"], slices=d["slices"], inv_freq=None if inv is None else inv.to(dev),
            cyclic=bool(d.get("cyclic", False)),
        )

    def encode_layer_into(self, h: torch.Tensor, l: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        """Accumulate layer l's folded encoder projection for [n, H_kv, d] k, v at positions pos into h [n, r]."""
        ly = self.layers[l]
        k0 = k.float() - cd.rope_offset(ly.mu, pos, self.theta, self.d, inv_freq=self.inv_freq).transpose(0, 1)
        x = torch.cat([k0.reshape(len(k), -1), v.float().reshape(len(v), -1)], 1)
        if x.device.type == "cuda":
            fl = torch.mm(x.half(), self.E_f[l], out_dtype=torch.float32) * self.sE[l]
        else:
            fl = (x @ self.E_f[l].float()) * self.sE[l]
        if self.r_layer < self.r:
            h.index_add_(1, self.idx[l], fl)
        else:
            h.add_(fl)

    def quantize_pack(self, h: torch.Tensor) -> torch.Tensor:
        return pack(cd.quantize(h, self.levels))


class _Sentinel:
    """Marker returned from KVBitsCache.update during compressed decode so attention invokes zero-materialization decode."""

    def __init__(self, cache: "KVBitsCache", layer_idx: int) -> None:
        self.cache = cache
        self.layer_idx = layer_idx


class _KVBitsLayerProxy(CacheLayerMixin):
    """Minimal CacheLayerMixin adapter so Hugging Face Cache helpers (len, seq_length, crop) work cleanly."""

    def __init__(self, cache: "KVBitsCache", layer_idx: int) -> None:
        super().__init__()
        self.cache = cache
        self.layer_idx = layer_idx
        self.is_initialized = True

    def lazy_initialization(self, key_states: torch.Tensor) -> None:
        pass

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs: dict[str, Any] | None = None):
        return self.cache._update_layer(key_states, value_states, self.layer_idx, cache_kwargs)

    def get_seq_length(self, cache_position: torch.Tensor | None = None) -> int:
        return self.cache._seen

    def get_max_cache_shape(self) -> int:
        return self.cache.max_len

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        kv_length = self.cache._seen + cache_position.shape[0]
        return kv_length, 0


class KVBitsCache(Cache):
    """Drop-in Hugging Face Cache storing all layers' past KV cache as one int4 code per token + exact sinks/window."""

    def __init__(self, codec: Codec, max_len: int = 32_768, batch_size: int = 1,
                 dtype: torch.dtype = torch.bfloat16, skip_eps: float = 0.0) -> None:
        self.codec = codec
        self.max_len = max_len
        self.batch_size = batch_size
        self.dtype = dtype
        self.sinks = codec.sinks
        self.window = codec.window
        self.block = codec.block
        dev = codec.device
        L, H, d = codec.num_layers, codec.H_kv, codec.d
        self.kx = torch.zeros(L, batch_size, H, self.sinks + self.window, d, device=dev, dtype=dtype)
        self.vx = torch.zeros_like(self.kx)
        self.Zp = torch.zeros(batch_size, max_len, codec.r // 2, device=dev, dtype=torch.uint8)
        self.dec = Decoder(codec.r_layer, codec.H_q, H, d, codec.theta, max_len, dev, skip_eps=skip_eps, B=batch_size, inv_freq=codec.inv_freq) if dev.type == "cuda" else None
        self._seen = 0
        self._prefill_h: torch.Tensor | None = None
        self._prefill_n = 0
        self._cur_pos = 0
        super().__init__(layers=[_KVBitsLayerProxy(self, l) for l in range(L)])

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen

    def _flush_block(self, t: int) -> None:
        a = self.sinks + t % self.window
        B, blk = self.batch_size, self.block
        pos = torch.arange(t, t + blk, device=self.Zp.device).repeat(B)
        h = self.codec.e_bias.unsqueeze(0).expand(B * blk, -1).clone()
        for l in range(self.codec.num_layers):
            k_blk = self.kx[l, :, :, a : a + blk].transpose(1, 2).reshape(B * blk, self.codec.H_kv, self.codec.d)
            v_blk = self.vx[l, :, :, a : a + blk].transpose(1, 2).reshape(B * blk, self.codec.H_kv, self.codec.d)
            self.codec.encode_layer_into(h, l, k_blk, v_blk, pos)
        self.Zp[:, t : t + blk] = self.codec.quantize_pack(h).view(B, blk, -1)

    def _update_layer(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int,
                      cache_kwargs: dict[str, Any] | None = None) -> tuple[Any, Any]:
        # Expects [B, H_kv, q_len, d]
        b, _, q_len, _ = key_states.shape
        assert b == self.batch_size, f"Expected batch_size={self.batch_size}, got {b}"
        p0 = self._seen
        if q_len > 1:
            assert p0 == 0, "Chunked/multi-turn prefill after decode is not yet enabled; pass q_len=1 after initial prefill"
            assert q_len <= self.max_len, f"Prompt length {q_len} exceeds max_len={self.max_len}"
            if layer_idx == 0:
                self._prefill_n = q_len
                self._prefill_h = self.codec.e_bias.view(1, 1, -1).expand(b, q_len, -1).clone()
            # Fill exact sinks and recent window
            if q_len <= self.sinks + self.window:
                self.kx[layer_idx, :, :, :q_len] = key_states
                self.vx[layer_idx, :, :, :q_len] = value_states
            else:
                self.kx[layer_idx, :, :, : self.sinks] = key_states[:, :, : self.sinks]
                self.vx[layer_idx, :, :, : self.sinks] = value_states[:, :, : self.sinks]
                t = torch.arange(q_len - self.window, q_len, device=key_states.device)
                self.kx[layer_idx, :, :, self.sinks + t % self.window] = key_states[:, :, q_len - self.window : q_len]
                self.vx[layer_idx, :, :, self.sinks + t % self.window] = value_states[:, :, q_len - self.window : q_len]
            assert self._prefill_h is not None
            for bi in range(b):
                for i in range(0, q_len, 4096):
                    e = min(q_len, i + 4096)
                    pos = torch.arange(i, e, device=key_states.device)
                    self.codec.encode_layer_into(
                        self._prefill_h[bi, i:e], layer_idx,
                        key_states[bi, :, i:e].transpose(0, 1), value_states[bi, :, i:e].transpose(0, 1), pos,
                    )
            if layer_idx == self.codec.num_layers - 1:
                for bi in range(b):
                    for i in range(0, q_len, 4096):
                        e = min(q_len, i + 4096)
                        self.Zp[bi, i:e] = self.codec.quantize_pack(self._prefill_h[bi, i:e])
                self._prefill_h = None
                self._seen = q_len
            return key_states, value_states

        # Decode step (q_len == 1) at position p = p0
        p = p0
        if layer_idx == 0:
            self._cur_pos = p
            if p >= self.sinks + self.window and p % self.block == 0:
                self._flush_block(p - self.window)
        if p < self.sinks + self.window:
            self.kx[layer_idx, :, :, p] = key_states[:, :, 0]
            self.vx[layer_idx, :, :, p] = value_states[:, :, 0]
            if layer_idx == self.codec.num_layers - 1:
                self._seen = p + 1
            return self.kx[layer_idx, :, :, : p + 1], self.vx[layer_idx, :, :, : p + 1]
        slot = self.sinks + p % self.window
        self.kx[layer_idx, :, :, slot] = key_states[:, :, 0]
        self.vx[layer_idx, :, :, slot] = value_states[:, :, 0]
        if layer_idx == self.codec.num_layers - 1:
            self._seen = p + 1
        return _Sentinel(self, layer_idx), None

    def attend(self, layer_idx: int, q: torch.Tensor) -> torch.Tensor:
        """Zero-materialization decode attention for q [B, H_q, 1, d] -> [B, 1, H_q, d]."""
        p = self._cur_pos
        t_hi = p - self.window + 1
        ly = self.codec.layers[layer_idx]
        B = q.shape[0]
        if self.dec is not None:
            if B == 1:
                o = self.dec(q[0, :, 0], ly, self.Zp[0], self.sinks, t_hi, self.kx[layer_idx, 0], self.vx[layer_idx, 0])
                return o.to(q.dtype).view(1, 1, self.codec.H_q, self.codec.d)
            o = self.dec(q[:, :, 0], ly, self.Zp, self.sinks, t_hi, self.kx[layer_idx], self.vx[layer_idx])
            return o.to(q.dtype).view(B, 1, self.codec.H_q, self.codec.d)
        # CPU fallback using folded WK / WV directly (for unit tests without GPU)
        outs = [self._attend_cpu(layer_idx, bi, q[bi, :, 0], t_hi) for bi in range(B)]
        return torch.stack(outs, 0).to(q.dtype).view(B, 1, self.codec.H_q, self.codec.d)

    def _attend_cpu(self, layer_idx: int, bi: int, q: torch.Tensor, t_hi: int) -> torch.Tensor:
        c = self.codec
        ly = c.layers[layer_idx]
        g = c.H_q // c.H_kv
        qf = q.float()
        q_hkv = qf.view(c.H_kv, g, c.d)
        qh = torch.bmm(q_hkv * ly.sK[:, None, None], ly.WK.float()).view(c.H_q, c.r_layer)
        # Unpack layer's slice of Zp[bi, sinks:t_hi] in [even | odd] order
        g2 = c.r_layer // 2 if ly.g2 < 0 else ly.g2
        b2 = c.r_layer // 2 - g2
        zp_all = self.Zp[bi, self.sinks : t_hi]
        parts = []
        if g2:
            parts.append(zp_all[:, :g2])
        if b2:
            r2_stride = zp_all.shape[1]
            if ly.s2 + b2 > r2_stride:
                first = r2_stride - ly.s2
                parts.append(zp_all[:, ly.s2 : r2_stride])
                parts.append(zp_all[:, g2 : g2 + (b2 - first)])
            else:
                parts.append(zp_all[:, ly.s2 : ly.s2 + b2])
        zp = torch.cat(parts, 1)
        z_ord = torch.cat([(zp & 15).float() * 2 - 15, (zp >> 4).float() * 2 - 15], 1)  # [n, r_layer]
        pos = torch.arange(self.sinks, t_hi, device=q.device)
        rope_m = cd.rope_offset(ly.mu, pos, c.theta, c.d, inv_freq=c.inv_freq).transpose(0, 1)  # [n, H_kv, d]
        kvh = torch.arange(c.H_q, device=q.device) // g
        scale = 1.4426950408889634 / c.d ** 0.5
        s_code = qh @ z_ord.T + (q_hkv * ly.cK_f[:, None, :]).sum(-1).view(c.H_q, 1)
        s_code = s_code + torch.einsum("hd,nhd->hn", qf * scale, rope_m[:, kvh])
        s_ex = torch.bmm((qf * scale).view(c.H_kv, g, c.d), self.kx[layer_idx, bi].float().transpose(1, 2)).view(c.H_q, -1)
        s_all = torch.cat([s_code, s_ex], 1)
        p_all = torch.exp2(s_all - s_all.max(1, keepdim=True).values)
        p_all = p_all / p_all.sum(1, keepdim=True)
        n = t_hi - self.sinks
        p_c, p_e = p_all[:, :n], p_all[:, n:]
        u_norm = p_c @ z_ord
        oc = (torch.bmm(u_norm.view(c.H_kv, g, c.r_layer), ly.WV.float()) * ly.sV[:, None, None]).view(c.H_q, c.d)
        oc = oc + p_c.sum(1, keepdim=True) * ly.cV_f[kvh]
        oe = torch.bmm(p_e.view(c.H_kv, g, -1), self.vx[layer_idx, bi].float()).view(c.H_q, c.d)
        return oc + oe


def kvbits_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: Any,
    value: Any,
    attention_mask: torch.Tensor | None,
    scaling: float,
    dropout: float = 0.0,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    if isinstance(key, _Sentinel):
        return key.cache.attend(key.layer_idx, query), None
    is_causal = query.shape[2] > 1 and attention_mask is None
    o = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout,
        is_causal=is_causal, scale=scaling, enable_gqa=(query.shape[1] != key.shape[1]),
    )
    return o.transpose(1, 2).contiguous(), None


def register_attention(name: str = "kvbits") -> None:
    ALL_ATTENTION_FUNCTIONS[name] = kvbits_attention_forward
