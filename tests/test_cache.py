"""CPU unit test for kvbits.py: verifies drop-in Hugging Face model.generate() with KVBitsCache,
folded encoder/decoder equivalence, band-sharded codecs, and Checkpoint save/load roundtrip."""

from collections import Counter
import os
import tempfile
import weakref

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import kvbits as kvb
from kvbits.decode_kernel import Layer


def _rope_theta(cfg: Qwen3Config) -> float:
    theta = getattr(cfg, "rope_theta", None)
    if theta is not None:
        return float(theta)
    return float(cfg.rope_parameters["rope_theta"])


def _make_dummy_codec(cfg: Qwen3Config, r: int, r_layer: int, g: int,
                      sinks: int = 4, window: int = 32, block: int = 8) -> kvb.Codec:
    torch.manual_seed(0)
    L, H_kv, H_q, d = cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.num_attention_heads, cfg.head_dim
    slices = kvb.band_slices(L, r, r_layer, g)
    lys, E_f, sE = [], [], []
    for l in range(L):
        WK = torch.randn(H_kv, d, r_layer).half() * 0.05
        WV = torch.randn(H_kv, r_layer, d).half() * 0.05
        g2, s2 = slices[l][0] // 2, slices[l][1] // 2
        lys.append(Layer(
            WK, WV, torch.ones(H_kv), torch.ones(H_kv),
            torch.randn(H_kv, d) * 0.01, torch.randn(H_kv, d) * 0.01,
            torch.zeros(H_kv * d), torch.zeros(H_kv * d), torch.randn(H_kv, d) * 0.05,
            g2=g2, s2=s2,
        ))
        E_f.append((torch.randn(2 * H_kv * d, r_layer) * 0.1).half())
        sE.append(0.5)
    return kvb.Codec(
        layers=lys, E_f=E_f, sE=sE, e_bias=torch.zeros(r),
        r=r, r_layer=r_layer, g=g, levels=16, theta=_rope_theta(cfg),
        H_kv=H_kv, H_q=H_q, d=d, sinks=sinks, window=window, block=block, slices=slices,
    )


def test_cache_released_without_cyclic_gc() -> None:
    cfg = Qwen3Config(num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=16)
    codec = _make_dummy_codec(cfg, 256, 128, 64)
    cache = kvb.KVBitsCache(codec, max_len=256)
    refs = [weakref.ref(obj) for obj in (cache, cache.Zp, cache.kx, cache.vx)]
    assert cache.layers[0].get_seq_length() == 0
    del cache
    assert all(ref() is None for ref in refs)


def test_hf_generate_dense_and_band() -> None:
    kvb.register_attention()
    torch.manual_seed(42)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        attn_implementation="kvbits",
    )
    model = Qwen3ForCausalLM(cfg).float().eval().requires_grad_(False)
    prompt = torch.randint(0, 128, (1, 96))

    for r, rl, g in [(256, 256, 256), (256, 128, 64)]:
        codec = _make_dummy_codec(cfg, r, rl, g)
        # Roundtrip save/load
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "codec.pt")
            codec.save(p)
            codec2 = kvb.Codec.load(p, device="cpu")
        cache = kvb.KVBitsCache(codec2, max_len=256, dtype=torch.float32)
        with torch.no_grad():
            out = model.generate(prompt, max_new_tokens=20, do_sample=False, past_key_values=cache, use_cache=True)
        assert out.shape == (1, 116)
        assert cache.get_seq_length() == 115  # generate runs forward on tokens 0..114 to predict token 115
        # Verify codes were actually written for prefill + flushed block
        assert cache.Zp[0, : 96 - 32 + 16].abs().sum() > 0
        print(f"ok hf_generate r={r} r_layer={rl} g={g} -> shape {tuple(out.shape)}, seq_len={cache.get_seq_length()}")
    # Batched generation (B=2) must match B=1 token-for-token
    codec_b = _make_dummy_codec(cfg, 256, 128, 64)
    p2 = torch.cat([prompt, prompt], 0)
    c1 = kvb.KVBitsCache(codec_b, max_len=256, batch_size=1, dtype=torch.float32)
    c2 = kvb.KVBitsCache(codec_b, max_len=256, batch_size=2, dtype=torch.float32)
    with torch.no_grad():
        o1 = model.generate(prompt, max_new_tokens=20, do_sample=False, past_key_values=c1, use_cache=True)
        o2 = model.generate(p2, max_new_tokens=20, do_sample=False, past_key_values=c2, use_cache=True)
    assert torch.equal(o2[0], o1[0]) and torch.equal(o2[1], o1[0])
    print("ok hf_generate batched B=2 matches B=1 exactly")


def test_folded_encoder_exactness() -> None:
    """Verify folding L * w into E_f and -c @ E into e_bias equals unfolded (layer_target - c) @ E."""
    from kvbits import codes as cd
    from kvbits.shared import Shared

    torch.manual_seed(7)
    L, H, d, r, rl, g = 4, 2, 16, 256, 128, 64
    D = H * d
    slices = kvb.band_slices(L, r, rl, g)
    idxs = kvb.band_indices(slices, torch.device("cpu"))
    L_mats = [(torch.randn(H, d, d) * 0.5, torch.randn(H, d, d) * 0.5) for _ in range(L)]
    Li_mats = [(torch.linalg.inv(a), torch.linalg.inv(b)) for a, b in L_mats]
    sh = Shared(
        Gk=torch.empty(0), W=torch.empty(0), c=torch.randn(2 * L * D) * 0.2,
        L=L_mats, Li=Li_mats, w=torch.rand(2 * L) + 0.5, mu=[torch.randn(H, d) * 0.3 for _ in range(L)],
        levels=16, search=0, theta=1e6, H=H, d=d,
    )
    E_raw = [torch.randn(2 * D, rl) * 0.1 for _ in range(L)]
    D_raw = [torch.randn(rl, 2 * D) * 0.1 for _ in range(L)]
    with tempfile.TemporaryDirectory() as td:
        sp, hp = os.path.join(td, "sh.pt"), os.path.join(td, "hp.pt")
        torch.save(sh.__dict__, sp)
        torch.save({"E": E_raw, "D": D_raw, "r": r, "r_layer": rl, "g": g}, hp)
        codec = kvb.Codec.from_heal(sp, hp, H_q=4, device="cpu")
    n = 32
    pos = torch.arange(100, 100 + n)
    h_ref = torch.zeros(n, r)
    h_got = codec.e_bias.unsqueeze(0).expand(n, -1).clone()
    for l in range(L):
        k, v = torch.randn(n, H, d), torch.randn(n, H, d)
        y = sh.layer_target(l, k, v, pos) - sh.c[sh.cols(l)]
        h_ref.index_add_(1, idxs[l], y @ E_raw[l])
        codec.encode_layer_into(h_got, l, k, v, pos)
    rel = float((h_got - h_ref).norm() / h_ref.norm())
    assert rel < 2e-3, f"folded encoder mismatch: {rel}"
    print(f"ok folded_encoder_exactness rel_err={rel:.2e}")


class _TagRecordingCodec(kvb.Codec):
    """Records (source_token_tag, supplied_rope_pos) per encoded row to audit cache indexing invariants."""

    def encode_layer_into(self, h: torch.Tensor, l: int, k: torch.Tensor, v: torch.Tensor, pos: torch.Tensor) -> None:
        k_tags = k[:, 0, 0].round().long()
        v_tags = v[:, 0, 0].round().long()
        assert torch.equal(k_tags, v_tags), f"K/V tag mismatch at layer {l}: {k_tags} vs {v_tags}"
        if l == 0:
            h[:, 0] = k_tags.float()
            h[:, 1] = pos.float()
        else:
            assert torch.equal(h[:, 0].long(), k_tags), f"Cross-layer tag mismatch at layer {l}"
            assert torch.equal(h[:, 1].long(), pos.long()), f"Cross-layer pos mismatch at layer {l}"

    def quantize_pack(self, h: torch.Tensor) -> torch.Tensor:
        # Pack (tag + 1, pos + 1) as uint16 little-endian inside the first 4 bytes so unwritten zeros stay (0, 0)
        out = torch.zeros(h.shape[0], self.r // 2, dtype=torch.uint8, device=h.device)
        tags = (h[:, 0].round().long() + 1).clamp(0, 65535)
        poss = (h[:, 1].round().long() + 1).clamp(0, 65535)
        out[:, 0] = (tags & 0xFF).to(torch.uint8)
        out[:, 1] = ((tags >> 8) & 0xFF).to(torch.uint8)
        out[:, 2] = (poss & 0xFF).to(torch.uint8)
        out[:, 3] = ((poss >> 8) & 0xFF).to(torch.uint8)
        return out


def _unpack_recorded(zp_row: torch.Tensor) -> tuple[list[int], list[int]]:
    tags = (zp_row[:, 0].long() | (zp_row[:, 1].long() << 8)) - 1
    poss = (zp_row[:, 2].long() | (zp_row[:, 3].long() << 8)) - 1
    return tags.tolist(), poss.tolist()


def test_ring_eviction_and_short_prefill_regression() -> None:
    """Regression test for first-eviction ring-buffer overwrite (pos 4 duplicated / pos 8 lost) and short-prefill flushes."""
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        attn_implementation="kvbits",
    )
    # 1) Exact multiset + coded-position tag invariant across all boundary geometries
    schedules = [
        (4, 32, 8, [1, 4, 35, 36, 37, 96], 48),
        (4, 128, 16, [4, 131, 132, 133, 149], 160),
        (0, 32, 8, [1, 31, 32, 33, 96], 48),
        (8, 32, 8, [4, 39, 40, 41, 96], 48),
    ]
    for sinks, window, block, starts, extra_steps in schedules:
        base = _make_dummy_codec(cfg, r=64, r_layer=64, g=64, sinks=sinks, window=window, block=block)
        rec = _TagRecordingCodec(**base.__dict__)
        for n0 in starts:
            total = n0 + extra_steps
            seq = torch.arange(total, dtype=torch.float32).view(1, 1, total, 1).expand(1, rec.H_kv, total, rec.d).clone()
            cache = kvb.KVBitsCache(rec, max_len=total + block, dtype=torch.float32)
            for l in range(rec.num_layers):
                cache._update_layer(seq[:, :, :n0], seq[:, :, :n0], l)
            for p in range(n0, total):
                for l in range(rec.num_layers):
                    cache._update_layer(seq[:, :, p : p + 1], seq[:, :, p : p + 1], l)
                n_exact = min(p + 1, sinks + window)
                hi = max(sinks, p - window + 1)
                expected_exact = (
                    Counter(range(p + 1)) if p + 1 <= sinks + window
                    else Counter(range(sinks)) + Counter(range(hi, p + 1))
                )
                for l in range(rec.num_layers):
                    got_k = Counter(cache.kx[l, 0, 0, :n_exact, 0].round().long().tolist())
                    got_v = Counter(cache.vx[l, 0, 0, :n_exact, 0].round().long().tolist())
                    assert got_k == expected_exact, (
                        f"geom={sinks}/{window}/{block} start={n0} p={p} exact K mismatch: "
                        f"missing={list((expected_exact - got_k).elements())} extra={list((got_k - expected_exact).elements())}"
                    )
                    assert got_v == expected_exact
                if hi > sinks:
                    tags, poss = _unpack_recorded(cache.Zp[0, sinks:hi])
                    want = list(range(sinks, hi))
                    assert tags == want, f"geom={sinks}/{window}/{block} start={n0} p={p} coded tags {tags[:8]} != {want[:8]}"
                    assert poss == want, f"geom={sinks}/{window}/{block} start={n0} p={p} coded pos {poss[:8]} != {want[:8]}"

    # 2) Frozen-KV replay invariance across prefill/decode splits (including 132 vs 133 and 4 vs 133 on 4/128/16)
    torch.manual_seed(123)
    for sinks, window, block, pairs in [
        (4, 32, 8, [(36, 38), (4, 38), (35, 50)]),
        (4, 128, 16, [(132, 134), (4, 134), (131, 150)]),
    ]:
        codec = _make_dummy_codec(cfg, r=256, r_layer=128, g=64, sinks=sinks, window=window, block=block)
        max_end = max(end for _, end in pairs)
        kv_frozen = [
            (torch.randn(1, codec.H_kv, max_end, codec.d), torch.randn(1, codec.H_kv, max_end, codec.d))
            for _ in range(codec.num_layers)
        ]
        q = torch.randn(1, codec.H_q, 1, codec.d)

        def _replay(n_pre: int, end: int) -> kvb.KVBitsCache:
            c = kvb.KVBitsCache(codec, max_len=max_end + 32, dtype=torch.float32)
            for i, j in [(0, n_pre)] + [(t, t + 1) for t in range(n_pre, end)]:
                for l, (k, v) in enumerate(kv_frozen):
                    c._update_layer(k[:, :, i:j], v[:, :, i:j], l)
            assert c.get_seq_length() == end
            return c

        for n_pre, end in pairs:
            ca = _replay(n_pre, end)
            cb = _replay(end - 1, end)
            vis = slice(sinks, end - window)
            assert torch.equal(ca.Zp[:, vis], cb.Zp[:, vis]), f"Visible Zp mismatch for {n_pre} vs {end - 1} -> {end}"
            assert torch.equal(ca.kx, cb.kx), f"Exact kx mismatch for {n_pre} vs {end - 1} -> {end}"
            assert torch.equal(ca.vx, cb.vx), f"Exact vx mismatch for {n_pre} vs {end - 1} -> {end}"
            for l in range(codec.num_layers):
                diff = float((ca.attend(l, q) - cb.attend(l, q)).abs().max())
                assert diff < 1e-6, f"Attention output mismatch ({diff}) for {n_pre} vs {end - 1} -> {end} layer {l}"
    print("ok ring_eviction_and_short_prefill_regression")


def test_left_padded_batch_regression() -> None:
    """Regression test for left-padded batches: masked pad-ID invariance (2D & 4D masks) and unpadded B=1 parity."""
    kvb.register_attention()
    torch.manual_seed(99)
    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=1024,
        attn_implementation="kvbits",
    )
    model = Qwen3ForCausalLM(cfg).float().eval().requires_grad_(False)
    codec = _make_dummy_codec(cfg, r=256, r_layer=128, g=64, sinks=4, window=32, block=8)

    # 1) Changing ONLY masked left-pad token IDs (8 pads spanning 4 sinks + 4 coded slots) must change logits by 0.0
    pre_len, decode_steps = 44, 12
    full_a = torch.randint(10, 120, (2, pre_len + decode_steps))
    full_b = full_a.clone()
    full_a[0, :8] = 2
    full_b[0, :8] = 125
    full_mask = torch.ones(2, pre_len + decode_steps, dtype=torch.long)
    full_mask[0, :8] = 0

    def _step_inputs(ids: torch.Tensor, mask: torch.Tensor, offset: int, explicit_4d: bool) -> dict[str, object]:
        positions = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
        attn_mask: torch.Tensor = mask
        if explicit_4d:
            t = torch.arange(mask.size(1), device=mask.device)
            causal = t[None, :] <= t[offset:, None]
            attn_mask = causal[None, None] & mask[:, None, None, :].bool()
        return {
            "input_ids": ids[:, offset:],
            "position_ids": positions[:, offset:],
            "attention_mask": attn_mask,
            "use_cache": True,
        }

    for explicit_4d in (False, True):
        ca = kvb.KVBitsCache(codec, max_len=128, batch_size=2, dtype=torch.float32)
        cb = kvb.KVBitsCache(codec, max_len=128, batch_size=2, dtype=torch.float32)
        offsets = [(0, pre_len)] + [(pre_len + s, pre_len + s + 1) for s in range(decode_steps)]
        with torch.no_grad():
            for off, end in offsets:
                la = model(**_step_inputs(full_a[:, :end], full_mask[:, :end], off, explicit_4d), past_key_values=ca).logits[:, -1]
                lb = model(**_step_inputs(full_b[:, :end], full_mask[:, :end], off, explicit_4d), past_key_values=cb).logits[:, -1]
                max_diff = float((la - lb).abs().max())
                assert max_diff == 0.0, f"explicit_4d={explicit_4d} step {off}->{end} masked pad leak: max_diff={max_diff}"

    # 2) Left-padded B=2 batch (with mixed dense/compressed rows crossing eviction at different steps) matches standalone unpadded B=1
    len0, len1, pad0 = 28, 40, 12  # row 0 valid=28 (<36, dense at prefill, evicts mid-decode); row 1 valid=40 (>36, compressed at prefill)
    p0 = torch.randint(5, 120, (1, len0))
    p1 = torch.randint(5, 120, (1, len1))
    batched_ids = torch.cat([torch.cat([torch.full((1, pad0), 127, dtype=torch.long), p0], dim=1), p1], dim=0)
    batched_mask = torch.ones(2, len1, dtype=torch.long)
    batched_mask[0, :pad0] = 0

    c_row0 = kvb.KVBitsCache(codec, max_len=128, batch_size=1, dtype=torch.float32)
    c_row1 = kvb.KVBitsCache(codec, max_len=128, batch_size=1, dtype=torch.float32)
    c_batch = kvb.KVBitsCache(codec, max_len=128, batch_size=2, dtype=torch.float32)
    with torch.no_grad():
        out0 = model.generate(p0, max_new_tokens=20, do_sample=False, past_key_values=c_row0, use_cache=True)
        out1 = model.generate(p1, max_new_tokens=20, do_sample=False, past_key_values=c_row1, use_cache=True)
        out_b = model.generate(
            batched_ids, attention_mask=batched_mask, max_new_tokens=20,
            do_sample=False, past_key_values=c_batch, use_cache=True,
        )
    assert torch.equal(out_b[0, pad0:], out0[0]), f"Row 0 left-padded generate mismatch:\n{out_b[0, pad0:]}\nvs\n{out0[0]}"
    assert torch.equal(out_b[1], out1[0]), f"Row 1 batched generate mismatch:\n{out_b[1]}\nvs\n{out1[0]}"
    print("ok left_padded_batch_regression (2D/4D mask invariance + B=1 parity)")


def test_from_pretrained_local_and_hub() -> None:
    """Verify Codec.from_pretrained and Codec.load with local file, local directory + config.json, and HF Hub repo ID."""
    import json
    from unittest.mock import patch
    import huggingface_hub

    cfg = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512,
    )
    codec = _make_dummy_codec(cfg, r=256, r_layer=128, g=64)
    with tempfile.TemporaryDirectory() as td:
        pt_name = "kvbits_dummy_folded.pt"
        pt_path = os.path.join(td, pt_name)
        cfg_path = os.path.join(td, "config.json")
        codec.save(pt_path)
        with open(cfg_path, "w") as f:
            json.dump({"library_name": "kvbits", "codec_file": pt_name}, f)

        # 1) Direct file path and local directory
        c_file = kvb.Codec.from_pretrained(pt_path, device="cpu")
        c_dir = kvb.Codec.from_pretrained(td, device="cpu")
        assert torch.equal(c_file.E_f[0], codec.E_f[0]) and torch.equal(c_dir.E_f[0], codec.E_f[0])

        # 2) Mocked HF Hub repo_id via both Codec.from_pretrained and Codec.load
        calls: list[tuple[str, str]] = []

        def _fake_download(repo_id: str, filename: str, **kwargs: object) -> str:
            calls.append((repo_id, filename))
            if filename == "config.json":
                return cfg_path
            if filename == pt_name:
                return pt_path
            raise FileNotFoundError(filename)

        with patch.object(huggingface_hub, "hf_hub_download", side_effect=_fake_download):
            c_hub1 = kvb.Codec.from_pretrained("lucianbicsi/kvbits-dummy", device="cpu")
            c_hub2 = kvb.Codec.load("lucianbicsi/kvbits-dummy", device="cpu")
        assert torch.equal(c_hub1.E_f[0], codec.E_f[0]) and torch.equal(c_hub2.E_f[0], codec.E_f[0])
        assert calls == [
            ("lucianbicsi/kvbits-dummy", "config.json"),
            ("lucianbicsi/kvbits-dummy", pt_name),
            ("lucianbicsi/kvbits-dummy", "config.json"),
            ("lucianbicsi/kvbits-dummy", pt_name),
        ]
    print("ok from_pretrained_local_and_hub")


if __name__ == "__main__":
    test_cache_released_without_cyclic_gc()
    test_hf_generate_dense_and_band()
    test_folded_encoder_exactness()
    test_ring_eviction_and_short_prefill_regression()
    test_left_padded_batch_regression()
    test_from_pretrained_local_and_hub()
