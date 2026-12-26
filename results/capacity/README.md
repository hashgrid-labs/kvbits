# Fused CUDA decode capacity on a 24 GB NVIDIA L4

Each request starts with 32,000 cached tokens. Both models use bf16 weights,
the sector1536_long codec and the fused CUDA decoder. Each probe builds a
synthetic cache, warms up the model, captures and replays one decode step
and encodes an evicted block. Prefilling an entire batch may need more memory.

| Model | Sweep | Isolated success | Isolated OOM | Before capture (GB) | Peak allocated (GB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 163–170 | 169 | 170 | 23.02 | 23.266 |
| Llama-3.1-8B-Instruct | 76–80 | 79 | 80 | 23.14 | 23.256 |

The sweep increments the batch by one. Separate processes repeat the last
success and the first failure. A third process times the successful endpoint
with the same 20-replay protocol as the main sweep, including amortized encode.
Both failures occurred during graph capture or replay.

Memory is measured in decimal GB. The pre-capture reading includes the benchmark's
96 MiB L2 flush buffer. Peak allocation includes graph capture, decode and
encoding. Both exclude allocations outside PyTorch's allocator.

Run with local models and folded codecs, using a fresh directory per run.

```sh
KVBITS_MODEL=Qwen3-4B PYTHONPATH=. python scripts/bench_capacity.py --online --start 163 --stop 174 --output-dir /tmp/qwen-capacity
KVBITS_MODEL=Llama-3.1-8B-Instruct PYTHONPATH=. python scripts/bench_capacity.py --online --start 76 --stop 84 --output-dir /tmp/llama-capacity
```

[Previous two-pass measurements](../two-pass/capacity/README.md) · [Throughput runs](../online/README.md)
