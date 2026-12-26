"""L4 GPU verification suite for cooperative head-tiled CUDA fused online softmax."""

import os

import torch

import kvbits as kvb
from kvbits.common import CACHE, DEV, gpu_lock
from kvbits.decode_kernel import Decoder, Layer, pack


def _exact_fp32_folded(dec: Decoder, q: torch.Tensor, ly: Layer, Zp: torch.Tensor,
                       t_lo: int, t_hi: int, kx: torch.Tensor, vx: torch.Tensor) -> torch.Tensor:
    """Ground-truth FP32 folded-codec attention (no FP16 probability rounding)."""
    batched = q.ndim == 3
    if not batched:
        q, Zp, kx, vx = q[None], Zp[None], kx[None], vx[None]
    B = q.shape[0]
    QT, A, Bs, cst, qs = dec.prep(q, ly)
    R2 = dec.r // 2
    g2 = R2 if ly.g2 < 0 else ly.g2
    s2 = 0 if ly.g2 < 0 else ly.s2
    b2 = R2 - g2
    r2_stride = Zp.shape[-1]
    n = max(0, t_hi - t_lo)
    kxf = kx.float().reshape(B * dec.Hkv, -1, dec.d)
    vxf = vx.float().reshape(B * dec.Hkv, -1, dec.d)
    se = torch.bmm(qs.view(B * dec.Hkv, dec.g, dec.d), kxf.transpose(1, 2)).view(B, dec.Hq, -1)
    me = se.max(2).values
    if n == 0:
        pe = torch.exp2(se - me[:, :, None])
        inv_lt = 1.0 / pe.sum(2)
        oe = torch.bmm(pe.view(B * dec.Hkv, dec.g, -1), vxf).view(B, dec.Hq, dec.d)
        out = oe * inv_lt[:, :, None]
        return out[0] if not batched else out

    zp_slice = Zp[:, t_lo:t_hi]
    parts = []
    if g2:
        parts.append(zp_slice[:, :, :g2])
    if b2:
        if s2 + b2 > r2_stride:
            first = r2_stride - s2
            parts.append(zp_slice[:, :, s2:r2_stride])
            parts.append(zp_slice[:, :, g2 : g2 + (b2 - first)])
        else:
            parts.append(zp_slice[:, :, s2 : s2 + b2])
    zp = torch.cat(parts, 2)
    z_m8 = torch.cat([(zp & 15).float() - 8.0, (zp >> 4).float() - 8.0], 2)
    z_ord = 2.0 * z_m8 + 1.0
    s_code = torch.bmm(z_m8, QT.float())
    ang = torch.arange(t_lo, t_hi, device=q.device, dtype=torch.float64)[:, None] * dec.inv.double()[None, :]
    rope = torch.matmul(ang.cos().float(), A.float()) + torch.matmul(ang.sin().float(), Bs.float())
    s_code = (s_code + rope + cst[:, None, :]).transpose(1, 2)

    mt = torch.maximum(s_code.max(2).values, me)
    pc = torch.exp2(s_code - mt[:, :, None])
    pe = torch.exp2(se - mt[:, :, None])
    lc = pc.sum(2)
    inv_lt = 1.0 / (lc + pe.sum(2))
    u_norm = torch.bmm(pc, z_ord) * inv_lt[:, :, None]
    coded_mass = lc * inv_lt
    u_hkv = u_norm.view(B, dec.Hkv, dec.g, dec.r).transpose(0, 1).reshape(dec.Hkv, B * dec.g, dec.r)
    oc_hkv = torch.bmm(u_hkv.half(), ly.WV, out_dtype=torch.float32) * ly.sV[:, None, None]
    oc = oc_hkv.view(dec.Hkv, B, dec.g, dec.d).transpose(0, 1).reshape(B, dec.Hq, dec.d)
    oc = oc + coded_mass[:, :, None] * ly.cV_f[dec.heads][None, :, :]
    oe = torch.bmm(pe.view(B * dec.Hkv, dec.g, -1), vxf).view(B, dec.Hq, dec.d)
    out = oc + oe * inv_lt[:, :, None]
    return out[0] if not batched else out


@torch.no_grad()
def test_online() -> None:
    ckpt_path = os.path.join(CACHE, "heal/sector1536_long_folded.pt")
    if DEV.type != "cuda" or not os.path.exists(ckpt_path):
        import pytest
        pytest.skip("needs CUDA and sector1536_long")

    with gpu_lock():
        from scripts import bench_decode as bench

        torch.manual_seed(42)
        codec = kvb.Codec.load(ckpt_path, device=DEV)

        # 1. Explicit two-pass & sparse guards
        cache_stock = kvb.KVBitsCache(codec, max_len=32064, batch_size=2, online=False)
        assert not cache_stock.dec.online and cache_stock.dec.S is not None
        args = (1536, 32, 8, 128, codec.theta, 32064, DEV)
        assert not Decoder(*args, cfg={"ONLINE": 1}, skip_eps=0.01).online
        assert not Decoder(1536, 12, 4, 128, codec.theta, 1024, DEV, cfg={"ONLINE": 1}).online

        # 2. Default online=True initialization & zero-S-allocation check (default, online=True, and online_bv=256)
        cache_on = kvb.KVBitsCache(codec, max_len=32064, batch_size=2)
        assert cache_on.dec.online and cache_on.dec.online_mode == "cuda" and cache_on.dec.S is None
        dec_bv = Decoder(*args, B=2, inv_freq=codec.inv_freq, cfg={"ONLINE_BV": 256})
        assert dec_bv.online and dec_bv.online_mode == "cuda" and dec_bv.S is None
        print("ptxas:\n" + dec_bv.ptxas_log.strip())
        assert "0 bytes spill stores, 0 bytes spill loads" in dec_bv.ptxas_log

        # 3. Random histories across partial blocks, empty range, empty splits, cyclic wrap, B=1 & B=2 & sub-batch
        cache_stock.Zp.random_(256)
        cache_stock.kx.normal_()
        cache_stock.vx.normal_()
        q2 = torch.randn(2, 32, 128, device=DEV, dtype=torch.bfloat16)

        cases = [
            (0, 0),       # zero coded tokens (exact sinks/window only)
            (1, 0),       # 1 coded token (13 empty splits)
            (31, 0),      # partial single 32-token tile
            (32, 17),     # exact single 32-token tile
            (33, 17),     # 1 full + 1 partial 32-token tile
            (63, 17),     # partial 64-token block
            (65, 17),     # 2 tiles + 1 token
            (31868, 35),  # long cyclic wrap-around sector
            (31869, 35),  # S=32000 decode position (partial last block + cyclic wrap)
        ]
        for n, layer in cases:
            ly = codec.layers[layer]
            # Batched B=2 (and non-zero offset t_lo=37 to exercise arbitrary t_lo angle decomposition)
            for t_lo in (4, 37):
                if t_lo + n > 32064:
                    continue
                inp2 = (q2, ly, cache_stock.Zp, t_lo, t_lo + n, cache_stock.kx[layer], cache_stock.vx[layer])
                ref_st = cache_stock.dec(*inp2)
                ref_ex = _exact_fp32_folded(cache_stock.dec, *inp2)
                out2 = dec_bv(*inp2)
                err_st = ((out2 - ref_st).norm() / ref_st.norm()).item()
                err_ex = ((out2 - ref_ex).norm() / ref_ex.norm()).item()
                max_abs = (out2 - ref_st).abs().max().item()
                if t_lo == 4:
                    print(f"B=2 n={n:5d} l={layer:2d}: err_vs_stock={err_st:.3e} err_vs_fp32={err_ex:.3e} max_abs={max_abs:.3e}")
                assert torch.isfinite(out2).all()
                assert err_st < 5e-4, f"B=2 n={n} l={layer} t_lo={t_lo} err_vs_stock={err_st}"
                assert err_ex < 5e-4, f"B=2 n={n} l={layer} t_lo={t_lo} err_vs_fp32={err_ex}"

            # Unbatched B=1 on B=2 decoder (exercises left-padded sub-batch path) AND dedicated B=1 decoder
            dec_b1 = Decoder(*args, B=1, inv_freq=codec.inv_freq, cfg={"ONLINE": 1})
            inp1 = (q2[0], ly, cache_stock.Zp[0], 4, 4 + n, cache_stock.kx[layer, 0], cache_stock.vx[layer, 0])
            ref1 = cache_stock.dec(*inp1)
            out1_sub = dec_bv(*inp1)
            out1_ded = dec_b1(*inp1)
            assert ((out1_sub - ref1).norm() / ref1.norm()).item() < 5e-4
            assert ((out1_ded - ref1).norm() / ref1.norm()).item() < 5e-4

        # 4. Flat extreme-code uniform-attention stress test (31,869 tokens at p_t ~ 2^-15, subnormal in unshifted FP16)
        Zf = torch.full((32064, codec.r), 15.0, device=DEV)
        Zf[:, 1::2] = -15.0
        Zpf = pack(Zf)[None].expand(2, -1, -1).contiguous()
        qf = (torch.randn(2, 32, 128, device=DEV) * 1e-4).bfloat16()
        inpf = (qf, codec.layers[17], Zpf, 4, 31873, cache_stock.kx[17] * 1e-4, cache_stock.vx[17])
        ref_flat_fp32 = _exact_fp32_folded(cache_stock.dec, *inpf)
        out_flat_stock = cache_stock.dec(*inpf)
        out_flat_online = dec_bv(*inpf)
        err_flat_stock = ((out_flat_stock - ref_flat_fp32).norm() / ref_flat_fp32.norm()).item()
        err_flat_online = ((out_flat_online - ref_flat_fp32).norm() / ref_flat_fp32.norm()).item()
        print(f"FLAT 32k vs FP32: stock={err_flat_stock:.3e} | online_cuda={err_flat_online:.3e}")
        assert err_flat_online < 5e-4

        # 5. Multi-shape specializations: r_layer in {1024, 1536, 2048} and Hq in {16, 32}
        for r_test, hq_test, hkv_test in [(1024, 16, 8), (1024, 32, 8), (1536, 16, 8), (2048, 32, 8)]:
            WK = torch.randn(hkv_test, 128, r_test, device=DEV, dtype=torch.float16) * 0.05
            WV = torch.randn(hkv_test, r_test, 128, device=DEV, dtype=torch.float16) * 0.05
            ly_t = Layer(
                WK, WV, torch.ones(hkv_test, device=DEV), torch.ones(hkv_test, device=DEV),
                torch.randn(hkv_test, 128, device=DEV) * 0.01, torch.randn(hkv_test, 128, device=DEV) * 0.01,
                torch.zeros(hkv_test * 128, device=DEV), torch.zeros(hkv_test * 128, device=DEV),
                torch.randn(hkv_test, 128, device=DEV) * 0.05, g2=128, s2=1984,
            )
            qt = torch.randn(2, hq_test, 128, device=DEV, dtype=torch.bfloat16)
            d_st = Decoder(r_test, hq_test, hkv_test, 128, codec.theta, 4096, DEV, B=2)
            d_on = Decoder(r_test, hq_test, hkv_test, 128, codec.theta, 4096, DEV, B=2, cfg={"ONLINE": 1})
            assert d_on.online and d_on.S is None
            o_st = d_st(qt, ly_t, cache_stock.Zp[:, :4096], 4, 3901, cache_stock.kx[0, :, :hkv_test], cache_stock.vx[0, :, :hkv_test])
            o_on = d_on(qt, ly_t, cache_stock.Zp[:, :4096], 4, 3901, cache_stock.kx[0, :, :hkv_test], cache_stock.vx[0, :, :hkv_test])
            rel_t = ((o_on - o_st).norm() / o_st.norm()).item()
            print(f"SHAPE r={r_test} Hq={hq_test}: rel_err={rel_t:.3e}")
            assert rel_t < 5e-4

        # 6. CUDA Graph capture, replay determinism, and speed vs stock at B=2, n=31868
        inp_bench = (q2, codec.layers[35], cache_stock.Zp, 4, 31872, cache_stock.kx[35], cache_stock.vx[35])
        out_buf = torch.empty_like(q2, dtype=torch.float32)
        replay_on = bench.graphed(lambda: out_buf.copy_(dec_bv(*inp_bench)))
        replay_on()
        snap1 = out_buf.clone()
        replay_on()
        snap2 = out_buf.clone()
        assert torch.equal(snap1, snap2), "CUDA graph replay must be bitwise deterministic"
        assert ((snap1 - cache_stock.dec(*inp_bench)).norm() / snap1.norm()).item() < 5e-4

        ms_stock = bench.timed(bench.graphed(lambda: cache_stock.dec(*inp_bench)))
        ms_online = bench.timed(replay_on)
        print(f"B=2 n=31868 graph median: stock={ms_stock:.3f}ms | online_cuda={ms_online:.3f}ms | speedup={ms_stock/ms_online:.3f}x")
        assert ms_online < ms_stock * 1.05


if __name__ == "__main__":
    test_online()
