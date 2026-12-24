"""CPU unit test for kvbits.py: verifies drop-in Hugging Face model.generate() with KVBitsCache,
folded encoder/decoder equivalence, band-sharded codecs, and Checkpoint save/load roundtrip."""

import os
import tempfile

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

import kvbits as kvb
from kvbits.decode_kernel import Layer


def _make_dummy_codec(cfg: Qwen3Config, r: int, r_layer: int, g: int) -> kvb.Codec:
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
        r=r, r_layer=r_layer, g=g, levels=16, theta=float(cfg.rope_theta),
        H_kv=H_kv, H_q=H_q, d=d, sinks=4, window=32, block=8, slices=slices,
    )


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


if __name__ == "__main__":
    test_hf_generate_dense_and_band()
    test_folded_encoder_exactness()
