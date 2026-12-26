# L4 decode capacity

We used one NVIDIA L4 with 22,566 MiB available at startup. Both models used
bf16 weights, 32,000 tokens per sequence, the sector1536_long codec and the
same Triton settings as the original throughput sweep. The GPU held synthetic
cache contents. These tests establish steady-state decode capacity for this
setup. Prefilling the same number of prompts simultaneously may need more memory.

Run the following commands from the repository root with the model downloads
and folded codecs available. Each output directory must be new.

```sh
KVBITS_MODEL=Qwen3-4B PYTHONPATH=. python scripts/bench_capacity.py --start 149 --stop 166 --output-dir /tmp/qwen-capacity
KVBITS_MODEL=Llama-3.1-8B-Instruct PYTHONPATH=. python scripts/bench_capacity.py --start 65 --stop 80 --output-dir /tmp/llama-capacity
```

Each sweep increases batch size by one. A successful probe warms up the
model, captures a CUDA graph, replays a decode step, and encodes a block.
The isolated files repeat the last success and adjacent OOM in separate
processes. The timed file repeats the successful endpoint in another process
with the standard 20-replay timing protocol and amortized encode cost.

`mem_GB` measures live PyTorch allocations before graph capture.
`peak_allocated_GB` measures the PyTorch high-water mark over cache creation,
capture, replay and encoding. Both use decimal GB and exclude allocations
outside PyTorch's allocator.

| Model | Sweep | Isolated success | Isolated OOM | Pre-capture GB | Peak allocated GB |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 149–161 | 160 | 161 | 22.95 | 23.246 |
| Llama-3.1-8B-Instruct | 65–76 | 75 | 76 | 23.13 | 23.274 |

The first isolated Qwen failure surfaced as a CUDA graph instantiation
out-of-memory error. After extending the error handler to record it, we
repeated both isolated probes and the timed run with the same arguments.
