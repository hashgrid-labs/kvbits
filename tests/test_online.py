"""L4 integration test. Requires the Qwen3-4B folded checkpoint."""
import os

import torch

import kvbits as kvb
from kvbits.common import CACHE, DEV, gpu_lock
from kvbits.decode_kernel import Decoder, _online


@torch.no_grad()
def test_online():
    if DEV.type != "cuda" or not os.path.exists(os.path.join(CACHE, "heal/sector1536_long_folded.pt")):
        import pytest
        pytest.skip("needs CUDA and sector1536_long")
    with gpu_lock():
        from scripts import bench_decode as bench
        torch.manual_seed(42)
        codec = kvb.Codec.load(os.path.join(CACHE, "heal/sector1536_long_folded.pt"), device=DEV)
        cache = kvb.KVBitsCache(codec, max_len=32064, batch_size=2)
        cache.Zp.random_(256)
        cache.kx.normal_()
        cache.vx.normal_()
        q = torch.randn(2, 32, 128, device=DEV, dtype=torch.bfloat16)
        args = (1536, 32, 8, 128, codec.theta, 32064, DEV)
        assert not Decoder(*args, cfg={"ONLINE_BV": 256}, skip_eps=.01).online
        for width, warps in [(0, 4), (128, 4), (256, 8), (256, 4)]:
            dec = Decoder(*args, B=2, inv_freq=codec.inv_freq, cfg={"ONLINE_BV": width, "ONLINE_WARPS": warps})
            assert (dec.S is None) == bool(width)
            for n, layer in [(1, 0), (65, 17), (31868, 35)]:
                inputs = (q, codec.layers[layer], cache.Zp, 4, n + 4, cache.kx[layer], cache.vx[layer])
                ref = cache.dec(*inputs)
                out = dec(*inputs)
                err = (out - ref).norm() / ref.norm()
                print(width, warps, n, err.item(), (out - ref).abs().max().item())
                assert err < .003
            print("ms", bench.timed(bench.graphed(lambda: dec(*inputs))))
            if width:
                for kernel in _online.device_caches[0][0].values():
                    print(kernel.n_regs, kernel.n_spills, kernel.metadata.shared)


if __name__ == "__main__":
    test_online()
