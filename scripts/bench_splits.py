"""Measure the effect of token splits at fixed batch sizes on a single decode layer."""

import argparse
import json
import math
import os
from pathlib import Path

import torch

from kvbits import Codec
from kvbits.common import CACHE, DEV, gpu_lock
from kvbits.decode_kernel import Decoder, _choose_online_splits


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with gpu_lock():
        import bench_decode as bench

        codec = Codec.load(os.path.join(CACHE, "heal/sector1536_long_folded.pt"), device=DEV)
        sms = torch.cuda.get_device_properties(DEV).multi_processor_count
        rows = []
        for batch in (8, 16, 29, 30, 32, 64, 96, 128, 145, 150, 160, 169):
            torch.manual_seed(2026 + batch)
            codes = torch.randint(256, (batch, 32064, codec.r // 2), device=DEV, dtype=torch.uint8)
            keys = torch.randn(batch, codec.H_kv, 132, codec.d, device=DEV, dtype=torch.bfloat16)
            query = torch.randn(batch, codec.H_q, codec.d, device=DEV, dtype=torch.bfloat16)
            inputs = (query, codec.layers[-1], codes, 4, 31873, keys, torch.randn_like(keys))
            shape = (codec.r_layer, codec.H_q, codec.H_kv, codec.d, codec.theta, 32064, DEV)
            stock = Decoder(*shape, B=batch, inv_freq=codec.inv_freq)
            ref = stock(*inputs)
            del stock
            default = _choose_online_splits(batch, codec.H_q, DEV)
            candidates = {default, 1, 2, 3, 4, 8}
            if batch <= 32:
                candidates.update({7, 9})
            for splits in sorted(candidates):
                dec = Decoder(*shape, B=batch, inv_freq=codec.inv_freq,
                              cfg={"ONLINE": 1, "ONLINE_SPLITS": splits})
                assert dec.online_mode == "cuda"
                err = float((dec(*inputs) - ref).norm() / ref.norm())
                assert err < 5e-4, (batch, splits, err)
                ms = bench.timed(bench.graphed(lambda: dec(*inputs)))
                blocks = batch * splits * (codec.H_q // 16)
                row = dict(batch=batch, splits=splits, default=splits == default,
                           blocks=blocks, waves=math.ceil(blocks / sms), sms=sms,
                           ms=ms, rel_l2=err, partial_bytes=dec.U.nbytes)
                print(row, flush=True)
                rows.append(row)
                del dec
        args.output.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
