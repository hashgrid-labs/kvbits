# Fused CUDA online-softmax decode runs on a 24 GB NVIDIA L4

All runs evaluate `sector1536_long` at 32,000 cached tokens per request on one NVIDIA L4 (`g6.2xlarge`) using the standard 20-replay CUDA Graph median protocol (with 96 MiB L2 cache flush before each replay and amortized 16-token block encoding included).

- `*/fused_smoothed.json`: Default `KVBitsCache` (`online=True`) with the wave-quantized split scheduler (`_choose_online_splits`), eliminating both the `B < 29` single-wave SM underutilization cliff and the `B > 96` `splits = 1` 58-SM wave sawtooth while preserving maximum batch capacity (`B = 169` on Qwen3-4B, `B = 79` on Llama-3.1-8B-Instruct).
- `*/fused_unsmoothed.json`: Earlier online CUDA sweep prior to removing the `B < 29` and `B > 96` split clamps.
- `*/control.json`: Matched reference two-pass Triton decoder (`--two-pass`) control points.
- `*/endpoint-repeat.json`: Independent fresh-process timing repeat at the verified capacity limit (`B = 169` on Qwen3-4B: 97.1 tok/s; `B = 79` on Llama-3.1-8B-Instruct: 101.2 tok/s).
- `Qwen3-4B/splits.json`: Single-layer CUDA-graphed split-count sweep across `B in {8, 16, 29, 30, 32, 64, 96, 128, 145, 150, 160, 169}` isolating 58-SM wave quantization.
