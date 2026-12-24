"""Why: one decode step at batch 1, all 28 layers of Qwen3-0.6B, bf16 KV cache against the shared code (4,096 int4 per token, the first
4 and last 128 tokens exact), each step captured in a CUDA graph and timed with L2 flushed before it. Two settings: attention alone, and
attention between per-layer weight reads the size of the model's (31 MB a layer, plus the 311 MB embedding for the logits), which also
evict the codes from L2 between layers as a real step does. code_core is the code path's essential kernels alone (both W products, both
scans, the reductions between them), without the small per-head torch ops a fused implementation would fold in."""

import json
import os
import sys
from collections.abc import Callable

import torch
import torch.nn.functional as F

os.environ.setdefault("KVBITS_MODEL", "Qwen3-0.6B-Base")
from kvbits.common import CACHE, DEV, RESULTS, gpu_lock  # noqa: E402
from kvbits.decode_kernel import Decoder, layers  # noqa: E402
from kvbits.shared import Shared  # noqa: E402

NAME = "shared_v4096_L16_n32768_len32768_lean_sink4_w128_ttrec32768x2"
LAYERS, HQ, HKV, HD, HIDDEN = 28, 16, 8, 128, 1024
LAYER_PARAMS = 15_728_640
VOCAB = 151_936
SINKS, WINDOW = 4, 128
REPS = 20
FLUSH = torch.empty(96 << 20, dtype=torch.uint8, device=DEV)


def graphed(step: Callable[[], object]) -> Callable[[], None]:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            step()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step()
    return g.replay


def timed(fn: Callable[[], None]) -> float:
    for _ in range(3):
        fn()
    times = []
    for _ in range(REPS):
        FLUSH.zero_()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        b.synchronize()
        times.append(a.elapsed_time(b))
    return sorted(times)[REPS // 2]


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    sizes = [int(x) for x in sys.argv[1:]] or [1024, 4096, 8192, 16384, 32768, 65536, 131072]
    sh = Shared.load(os.path.join(CACHE, "shared", f"{NAME}.pt"))
    lys = layers(sh)
    r = sh.W.shape[0]
    del sh.W, sh.Gk
    torch.cuda.empty_cache()
    weights = [torch.randn(LAYER_PARAMS // HIDDEN, HIDDEN, device=DEV).bfloat16() for _ in range(LAYERS)]
    embed = torch.randn(VOCAB, HIDDEN, device=DEV).bfloat16()
    x = torch.randn(HIDDEN, device=DEV).bfloat16()
    q = [torch.randn(HQ, HD, device=DEV) * 2 for _ in range(LAYERS)]
    kx = [torch.randn(HKV, SINKS + WINDOW, HD, device=DEV).bfloat16() for _ in range(LAYERS)]
    vx = [torch.randn(HKV, SINKS + WINDOW, HD, device=DEV).bfloat16() for _ in range(LAYERS)]
    rows = []
    for S in sizes:
        row: dict[str, float] = {"S": S}
        # why: distinct K/V per layer while they fit; beyond that they cycle, each set already past L2
        per_layer = 2 * HKV * S * HD * 2
        sets = max(2, min(LAYERS, (6 << 30) // per_layer))
        K = [torch.randn(1, HKV, S, HD, device=DEV).bfloat16() for _ in range(sets)]
        V = [torch.randn(1, HKV, S, HD, device=DEV).bfloat16() for _ in range(sets)]
        qb = [qq.bfloat16().view(1, HQ, 1, HD) for qq in q]
        Zp = torch.randint(0, 256, (S, r // 2), device=DEV, dtype=torch.uint8)
        dec = Decoder(r, HQ, HKV, HD, sh.theta, S, DEV)

        def bf16(with_weights: bool) -> None:
            for l in range(LAYERS):
                if with_weights:
                    torch.mv(weights[l], x)
                F.scaled_dot_product_attention(qb[l], K[l % sets], V[l % sets], enable_gqa=True)
            if with_weights:
                torch.mv(embed, x)

        def code(with_weights: bool) -> None:
            for l in range(LAYERS):
                if with_weights:
                    torch.mv(weights[l], x)
                dec(q[l], lys[l], Zp, SINKS, S - WINDOW, kx[l], vx[l])
            if with_weights:
                torch.mv(embed, x)

        prepped = [dec.prep(q[l], lys[l])[:4] for l in range(LAYERS)]

        def core() -> None:
            for l in range(LAYERS):
                dec.passes(*prepped[l], lys[l], Zp, SINKS, S - WINDOW)

        row["code_core_ms"] = timed(graphed(core))
        for w in (False, True):
            tag = "step" if w else "attn"
            row[f"bf16_{tag}_ms"] = timed(graphed(lambda: bf16(w)))
            row[f"code_{tag}_ms"] = timed(graphed(lambda: code(w)))
        row["bf16_attn_GBps"] = LAYERS * per_layer / row["bf16_attn_ms"] / 1e6
        rows.append(row)
        print(json.dumps(row), flush=True)
        del K, V, Zp, dec
        torch.cuda.empty_cache()
    with open(os.path.join(RESULTS, "bench_decode.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    print(f"{'S':>7} {'bf16 attn':>10} {'code attn':>10} {'code core':>10} {'x core':>7} {'bf16 step':>10} {'code step':>10} {'x':>6} {'bf16 GB/s':>9}")
    for r in rows:
        print(f"{r['S']:>7} {r['bf16_attn_ms']:10.2f} {r['code_attn_ms']:10.2f} {r['code_core_ms']:10.2f} {r['bf16_attn_ms'] / r['code_core_ms']:7.2f} "
              f"{r['bf16_step_ms']:10.2f} {r['code_step_ms']:10.2f} {r['bf16_step_ms'] / r['code_step_ms']:6.2f} {r['bf16_attn_GBps']:9.0f}")


if __name__ == "__main__":
    with gpu_lock():
        main()
