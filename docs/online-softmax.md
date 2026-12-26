# Dense online softmax on L4

Base 7ed49cc0a7143b6e837bf9ae9ee37e386c360bf5. Pass `online_bv=256` to KVBitsCache to opt in on CUDA at r_layer 1536, Hq 32, d 128. Default, sparse and unsupported shapes retain the two-pass algorithm. This prototype targets the sector1536_long folded codec.

Each CTA handles one batch row, one interleaved token split and one stripe of packed bytes. It computes all heads' scores for 64 tokens at a time with the same nibble, band and RoPE math as stock. It rescales the running FP32 denominator and both FP32 value accumulators by exp2(old max − new max) before adding the tile. Empty splits emit −∞ and zeros. Stripe zero writes split statistics. The existing reduction joins them with exact sink/window statistics, then a small kernel rescales partial numerators to the joint maximum. The folded value projection and exact output are unchanged. FP16 tensor-core probabilities round at a running maximum, so bitwise equivalence is unlikely.

The full accumulator alone would take 49,152 floats per CTA, or 192 registers per thread at eight warps before any scoring work. A 256-byte stripe reduces that to 64 per thread but repeats the **entire** score calculation three times and reloads values. A 128-byte stripe requires six score scans. This saves the FP32 score write/read, without achieving one read of the packed cache.

## Reproduction

On a single L4 with the local model and cache symlink, run from the KVBits checkout.

```sh
export PYTHONPATH=. HF_HUB_OFFLINE=1 KVBITS_MODEL=Qwen3-4B
~/kvbits/.venv/bin/python -u tests/test_online.py
~/kvbits/.venv/bin/python -u scripts/bench_online.py 1 64 150 160
```

Both use gpu_lock. For each batch the benchmark constructs fresh stock then online caches with seed 2026. B1 uses the first 32,000 cached WikiText test tokens through actual model prefill. Larger batches use uniform random packed bytes and normal exact keys/values for capacity and timing only. Each graph overwrites position 32000. Two stream warmups precede capture. Check retained full logits for IDs 1, 2, 1, then take the mean of two CUDA-event medians, each with three warmups and 11 samples at B1 or seven otherwise, flushing 96 MiB before each sample. Rates are B divided by step time, excluding prefill, periodic encode and sampling. Fixed order, one graph per arm. No claim about generation quality.

Peak is PyTorch allocated bytes from after population through capture and replay, excluding driver allocations, model loading, prefill and the separate B1 layer audit. Decoder bytes sum resident tensor payloads including U. The merge also allocates B × 196,608 bytes transiently, captured in peak. Raw error triples are relative L2, maximum absolute logit difference and top-1 agreement fraction.

## Random decoder checks

B2 random bf16 queries, exact keys/values and packed codes, offset 4 and lengths 1, 65 and 31,868 across layers 0, 17 and 35. This exercises empty splits and incomplete tiles. Largest relative L2 over these trials was 5.21e-5 or less, maximum absolute error 0.000394. The 31,868-token decoder graph medians were as follows.

| Packed bytes per stripe | Warps | ms | Registers/thread and compiler spills for long specialization |
|---|---:|---:|---:|
| Stock | — | 0.774 | — |
| 128 | 4 | 2.666 | 255 / 206 |
| 256 | 8 | 1.731 | 255 / 168 |
| 256 | 4 | 1.603 | 255 / 274 |

Triton reported 57,344 shared bytes for each fused specialization. The eight-warp choice limits spilling among these long variants. Four warps won this small timing test. Spill counts are compiler metadata, not measured DRAM transactions. The experiment does not isolate recomputation, occupancy and spills from each other.

## Full decode

| B | Path | ms | tok/s | Decoder MB | U MB | Peak GB | Worst logits rel L2 | Min top-1 agreement |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | stock | 49.10 | 20.37 | 10.69 | 6.29 | 8.7620 | — | — |
| 1 | online | 74.44 | 13.43 | 6.33 | 6.29 | 8.7576 | 1.36% | 100.00% |
| 64 | stock | 921.95 | 69.42 | 292.01 | 12.58 | 14.5424 | — | — |
| 64 | online | 2353.49 | 27.19 | 12.68 | 12.58 | 14.2756 | 3.37% | 93.75% |
| 150 | stock | 2326.62 | 64.47 | 684.35 | 29.49 | 22.4373 | — | — |
| 150 | online | 5136.11 | 29.21 | 29.68 | 29.49 | 21.8112 | 3.60% | 95.33% |
| 160 | stock | OOM | — | 729.97 | 31.46 | — | — | — |
| 160 | online | 5582.57 | 28.66 | 31.66 | 31.46 | 22.6889 | — | — |

Keep stock as default. Online latency increased 1.52×, 2.55× and 2.21× at matched B1, B64 and B150. At B150 it recovered 626 MB of peak allocation despite the merge temporary. At B160 stock failed a 20 MiB allocation after setup. Online ran, but no paired logits or speed ratio are available there. This endpoint only establishes replay capacity. The encoder was not tested at that boundary.

For B1 the extra eager audit compared the bf16 output of every attention call to stock on the same query. Relative L2 was 0.0483% median and 0.0975% max across 36 layers. End-to-end errors were larger. Both unique B1 inputs retained top-1, with maximum absolute logit difference 0.1875. Both synthetic matched batches exceed the prior harness's 3% logit criterion, so treat these times as diagnostic. No accuracy conclusion follows from random cache histories or two real-history queries.

The companion JSON contains both runs. Initial B1/64/160 replaced the freshly allocated stock decoder before population for the online arm. The matched B1/150 rerun used the final constructor option directly, avoiding even that setup allocation, and added the layer audit. The table uses this rerun for B1. The repeated B1 errors agreed. A startup OOM during GPU lock handover while the prior CUDA context was exiting was discarded and rerun after confirming zero GPU memory in use. The B160 stock failure occurred separately during the initial run. Random test log lines give width, warps, length, relative L2 and maximum absolute error, followed by graph time and cumulative Triton cache metadata (registers, spills, shared bytes).
