# Cooperative head-tiled CUDA online softmax on L4

`KVBitsCache` enables the cooperative head-tiled CUDA online-softmax decoder by default (`online=True`) on SM80+ CUDA GPUs for dense decode (`skip_eps == 0`, `d == 128`, `Hq % 16 == 0`, `r_layer in {1024, 1536, 2048}`). Pass `online=False` to `KVBitsCache` (or `--two-pass` to the CLI / benchmark scripts) for the reference two-pass Triton implementation; sparse mode (`skip_eps > 0`) and unsupported hosts or shapes fall back automatically.

## Architecture and why byte-striping stalled

Stock two-pass decode materializes a full FP32 `[B, Hq, S_max]` score buffer (`self.S`, 615.6 MB at `B=150, S=32000, Hq=32`) and scans the packed int4 codes `Zp` twice from DRAM once `B * S * R2` exceeds L4's 48 MB L2 cache.

The prior Triton prototype (`1e2203f`) eliminated `self.S` by striping the value code dimension (`BV = 256` bytes out of `R2 = 768`) while keeping all `Hq = 32` query heads in one CTA. Because every code stripe depends on all heads' softmax weights — which in turn depend on all `R2 = 768` bytes — byte-striping forced **3x full score and RoPE recomputation** (`6x` at `BV = 128`) and still hit `255` registers/thread with `168–274` compiler register spills per thread and `57,344` bytes of shared memory (`1` CTA/SM), running `1.51x–2.63x` slower than stock.

Our design (`kvbits/_online_cuda.cu`, compiled via `nvcc -O3 -arch=sm_89 --cudart shared`) tiles the **query-head axis** (`BH = 16` heads per CTA, `Hq / 16` sibling CTAs) instead of the code axis, keeping **all `R2` code bytes (`r = 2 * R2` int4 variables)** inside a single cooperative CTA of `NUM_WARPS = R2 / 64` warps (`8, 12, 16` warps for `r_layer = 1024, 1536, 2048`; `KW = 64` bytes/warp):

1. **Zero score recomputation and single `Zp` read per CTA**: `Zp` tiles of `BT = 32` tokens are streamed via 2-stage hardware `cp.async.cg.shared.global` (16-byte DMA, hardware zero-fill on partial tail tokens `tok >= n_tok`) into double-buffered shared memory `Zp_smem[2][32][R2 + 16]` and reused in-place for both Step 1 (`Z @ QT` score GEMM) and Step 2 (`P @ Z` value GEMM). Co-scheduled sibling head-group CTAs (`hg = 0, 1` for `Hq = 32`) can share tiles via L2. The kernel avoids allocating or reading back `self.S`.
2. **Zero spills (`159` registers/thread, `0` stack frame at `r_layer = 1536`)**: Partitioning `R2 = 768` across `12` warps (`384` threads) holds the entire per-warp `QT` slice permanently in `32` `uint32_t` registers and the entire `[16, 1536]` FP32 value accumulator `U` in `64` `float` registers (`96` persistent registers/thread out of `168` max at `384` threads).
3. **Conflict-free `LDS.U32` column-bijection swizzle and `float4` epilogue**: Permuting each warp's 64 Step-2 value columns via `col = 32 * gh + 4 * j + sub` groups four `m16n8k16` `N=8` tiles into one bank-conflict-free 32-bit shared-memory load (`16` `LDS.U32` loads instead of `64` byte loads), unpacked via single-instruction `__byte_perm` (`PRMT`) + `0x6400` FP16 bitcast (`1024 + v - 1032`), and aligns epilogue global writes into 128-bit `float4` vector stores.
4. **Table-driven `TF32` Tensor-Core RoPE**: Angle decomposition `t_lo + 32 * tile_idx + dt = t_lo + 32 * tile_idx + dt` pre-rotates `(A, B)` once at CTA entry from `float64`-precomputed `(cosB, sinB)` / `(cosT, sinT)` tables (zero `sincosf` calls in the kernel, supporting arbitrary `t_lo` offsets including left-padded batches) and evaluates the `[32, 64] x [64, 16]` RoPE score offset on `mma.sync.m16n8k8.tf32` Tensor Cores.
5. **Fused split reduction & GQA layout (`finalize_u_kernel`)**: Merges split partial accumulators, applies `(2 * u_sum + l16_sum) * inv_lt`, converts to FP16, and transposes directly into `[H_kv, B * g, r_layer]` for the folded `WV` grouped `bmm`, eliminating `1e2203f`'s transient FP32 `u_sum` and `u_norm` allocations (`59 MB` lower transient peak at `B = 150`).
6. **SM wave-aware split schedule (`_choose_online_splits`)**: Because each 384-thread CTA uses 159 registers/thread (`1` CTA/SM on L4's 58 SMs), `2 * B * splits` blocks execute in `ceil(2 * B * splits / 58)` discrete waves. We choose `splits` minimizing wave-quantized scan plus split-reduction cost subject to `B * splits <= 308` (`U <= 59.1 MB`), sustaining `93%–100%` SM wave occupancy across intermediate batches (`splits = 29` at `B = 1`, `splits = 9` at `B = 16`, `splits = 4` at `B = 64`, `splits = 3` at `B = 96`, `splits = 2` at `B = 128, 150`) while dropping cleanly to `splits = 1` at the capacity boundaries (`B = 79` on Llama-3.1-8B, `B = 169` on Qwen3-4B).

## Precision diagnosis

Why did `1e2203f` report `3.37%–3.60%` relative L2 logit differences at synthetic `B = 64, 150` despite `5.2e-5` single-layer decoder error?

1. **Off-manifold white-noise amplification in 36-layer bf16**: Comparing **stock two-pass itself** against an exact FP32 folded-codec reference (no FP16 probability rounding) on the same synthetic random cache (`Zp.random_(256), kx/vx.normal_(0, 0.5)`) yields `2.21%–3.75%` full-model bf16 logit relative L2 difference (`75%` top-1 agreement) despite `< 1e-3` per-layer error. Uncorrelated white-noise KV caches collapse attention outputs toward zero (`std ~ 0.5 / sqrt(132)`), causing 36 successive bf16 (`1 ULP = 0.78%`) + RMSNorm blocks to amplify sub-ULP (`~1e-4`) perturbations into flat, near-tied output logits.
2. **Real on-manifold `B = 64` 32k histories stay at `1.45%` (`96.88%` top-1)**: Evaluating `B = 64` distinct real WikiText continuation queries against a real 32,000-token WikiText KVBits history gives `1.45%` overall relative L2 (`1.34%` median, `2.51%` worst across all 64 queries, `max_abs = 0.25`, `62/64 = 96.88%` top-1 agreement vs `93.75%` for `1e2203f`).
3. **Kernel numerical safeguards**: Our CUDA kernel (a) seeds each split's running max `m[h]` with the exact sink/window maximum `me[h]` so tiles do not drift when sink/recent tokens dominate (`me - mc` reaches `+13.9` log2 units on real WikiText), (b) shifts probabilities by `2^+13` (`8192.0`) before FP16 Tensor-Core conversion (and scales `U` by `2^-13` at epilogue) so normal 11-bit FP16 mantissas cover probabilities down to `2^-27` (preventing subnormal underflow on uniform 32k attention where `p_t ~ 2^-15`), and (c) tracks `L16 = sum_t fp16(p_t * 2^13) * 2^-13` so `2 * u_sum + L16` cancels the `-8` nibble offset with the exact same rounded weights.

## Reproduction

On a single NVIDIA L4 (`g6.2xlarge`) from the checkout root with `cache -> ~/kvbits/cache`:

```sh
export PYTHONPATH=. HF_HUB_OFFLINE=1 KVBITS_MODEL=Qwen3-4B
~/kvbits/.venv/bin/python -u tests/test_online.py
~/kvbits/.venv/bin/python -u scripts/bench_online.py 1 64 150 160
```

## Single-layer decoder microbenchmark (`n = 31,869`, layer 35 cyclic wrap)

CUDA-graphed single-layer `Decoder` medians (11 samples, 3 warmups, 96 MiB L2 flush before every sample) at `S = 32,000` (`t_lo = 4, t_hi = 31,873`, partial final block + cyclic sector wrap `s2 = 2016` on `sector1536_long`):

| B | Path | Splits | Latency (ms) | Speedup vs stock | Speedup vs `1e2203f` | Decoder MB | `S` MB | Rel L2 vs stock | Rel L2 vs exact FP32 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `stock` | 32 | 0.451 | 1.00× | 1.97× | 10.69 | 4.10 | 0 | 5.57e-5 |
| 1 | `prior_triton` (`1e2203f`) | 32 | 0.889 | 0.51× | 1.00× | 6.33 | 0 | 5.30e-5 | 4.70e-5 |
| 1 | `carbon_cuda` (new) | 29 | **0.334** | **1.35×** | **2.66×** | **6.26** | **0** | 1.23e-4 | 1.18e-4 |
| 2 | `stock` | 16 | 0.887 | 1.00× | 1.82× | 15.06 | 8.21 | 0 | 5.97e-5 |
| 2 | `prior_triton` (`1e2203f`) | 16 | 1.610 | 0.55× | 1.00× | 6.33 | 0 | 5.74e-5 | 4.79e-5 |
| 2 | `carbon_cuda` (new) | 14 | **0.540** | **1.64×** | **2.98×** | **6.06** | **0** | 1.32e-4 | 1.24e-4 |
| 64 | `stock` | 1 | 23.811 | 1.00× | 2.63× | 292.01 | 262.67 | 0 | — |
| 64 | `prior_triton` (`1e2203f`) | 1 | 62.725 | 0.38× | 1.00× | 12.68 | 0 | 4.71e-5 | — |
| 64 | `carbon_cuda` (new) | 4 | **17.069** | **1.39×** | **3.67×** | **51.03** | **0** | 1.38e-4 | — |
| 150 | `stock` | 1 | 57.634 | 1.00× | 2.35× | 684.35 | 615.63 | 0 | — |
| 150 | `prior_triton` (`1e2203f`) | 1 | 135.249 | 0.43× | 1.00× | 29.68 | 0 | 4.73e-5 | — |
| 150 | `carbon_cuda` (new) | 1 | **42.089** | **1.37×** | **3.21×** | **30.21** | **0** | 1.35e-4 | — |

Compiler resource audit (`sm_89`):
- `prior_triton` (`1e2203f`, `BV=256, W=8`): `255` registers/thread, **`168` spills/thread**, `57,344` B shared memory.
- `carbon_cuda` (`R2=768, NW=12`): **`159` registers/thread, `0` spill stores, `0` spill loads, `0` B stack frame** (`R2=512, NW=8`: `162` regs, `0` spills; `R2=1024, NW=16`: `128` regs, `8` B spills; `finalize_u_kernel`: `40` regs, `0` spills).

## Real model history accuracy (partial blocks, ring eviction, 36-layer & batched `B = 64` audit)

1. **Sequential decode across partial blocks and ring-buffer flush (`Qwen3-4B`, WikiText-2 32k prefill)**:
   Stepping sequentially from `pos = 31,997` (`n_coded = 31,866`) through `32,000` (`31,869`), `32,004` (triggers 16-token `_flush_block` ring eviction into `Zp`), `32,005` (`31,874`), and `32,016` (`31,885`):
   - `carbon_cuda` retains **100.0% top-1 agreement (`5/5`)** with stock at every position (`rel_L2 = 0.77%–1.85%`, `max_abs = 0.125–0.3125`), and flushed `Zp` bytes match stock bit-for-bit (`torch.equal`).
2. **36-layer per-layer attention & Exact-FP32 audit at `S = 32,000` (`B = 1`)**:
   - `stock` vs `exact_fp32`: layer relative L2 median `0.0414%`, max `0.0647%`; full-model logits relative L2 `0.903%`, `max_abs = 0.1875`, top-1 `100%`.
   - `carbon_cuda` vs `exact_fp32`: layer relative L2 median `0.0620%`, max `0.1234%`; full-model logits relative L2 `0.931%`, `max_abs = 0.1875`, top-1 `100%`.
   - `carbon_cuda` vs `stock`: layer relative L2 median `0.0578%`, max `0.1220%`; full-model logits relative L2 **`0.677%`**, `max_abs = 0.15625`, top-1 **`100%`**.
3. **Batched `B = 64` real 32k WikiText history across 64 distinct continuation token queries**:
   - `carbon_cuda` vs `stock`: **`1.45%` batch relative L2** (`1.34%` per-query median, `2.51%` worst of 64 queries, `max_abs = 0.25`), **`96.88%` (`62/64`) top-1 agreement** (vs `1.47%` relative L2 and `93.75%` (`60/64`) top-1 agreement for `prior_triton`).

## Full-model end-to-end decode (`Qwen3-4B`, `sector1536_long`, `S = 32,000`)

Matched end-to-end CUDA-graphed decode step on one L4 (seed `2026`, `B = 1` real 32k WikiText prefill, `B > 1` matched synthetic cache, two stream warmups + graph capture, bitwise deterministic replay check on token IDs `(1, 2, 1)`, mean of two CUDA-event medians with 3 warmups and 11 (`B = 1`) or 7 (`B > 1`) 96 MiB L2-flushed samples each; decimal MB/GB match `1e2203f` reporting):

| B | Path | Splits | Step (ms) | Throughput (tok/s) | Speedup vs stock | Speedup vs `1e2203f` | Decoder MB | `U` MB | `S` MB | Peak GB | Worst logits rel L2 | Min top-1 |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `stock` | 32 | 48.33 | 20.69 | 1.00× | 1.51× | 10.69 | 6.29 | 4.10 | 8.7052 | — | — |
| 1 | `prior_triton` (`1e2203f`) | 32 | 73.03 | 13.69 | 0.66× | 1.00× | 6.33 | 6.29 | 0 | 8.7009 | 1.36% | 100.00% |
| 1 | `carbon_cuda` (new) | 29 | **47.03** | **21.26** | **1.03×** | **1.55×** | **6.26** | **5.70** | **0** | **8.7008** | 2.03%* | 100.00% / 0%* |
| 64 | `stock` | 1 | 954.54 | 67.05 | 1.00× | 2.47× | 292.01 | 12.58 | 262.67 | 14.4856 | — | — |
| 64 | `prior_triton` (`1e2203f`) | 1 | 2361.34 | 27.10 | 0.40× | 1.00× | 12.68 | 12.58 | 0 | 14.2189 | 3.37% | 93.75% |
| 64 | `carbon_cuda` (new) | 4 | **692.17** | **92.46** | **1.38×** | **3.41×** | **51.03** | **50.33** | **0** | **14.2195** | 3.35%† | 95.31%† |
| 150 | `stock` | 1 | 2333.48 | 64.28 | 1.00× | 2.18× | 684.35 | 29.49 | 615.63 | 22.3805 | — | — |
| 150 | `prior_triton` (`1e2203f`) | 1 | 5092.21 | 29.46 | 0.46× | 1.00× | 29.68 | 29.49 | 0 | 21.7544 | 3.60% | 95.33% |
| 150 | `carbon_cuda` (new) | 1 | **1651.45** | **90.83** | **1.41×** | **3.08×** | **30.21** | **29.49** | **0** | **21.6665** | 3.58%† | 94.00%† |
| 160 | `stock` | 1 | OOM | — | — | — | 729.97 | 31.46 | 656.67 | — | — | — |
| 160 | `carbon_cuda` (new) | 1 | **1691.03** | **94.62** | **∞ (vs OOM)** | **3.30×**‡ | **32.19** | **31.46** | **0** | **22.5373** | — | — |

*\*At `B = 1`, probe token ID `1` agrees `100%` (`max_abs = 0.297`); arbitrary probe token ID `2` (`"`) flips top-1 on a `0.1875` (`1.5` bf16-ULP) near-tie, whereas all 5 real WikiText trajectory positions (`31,997..32,016`) and the `S = 32,000` real WikiText token agree `100%` (`0.68%` rel L2, `max_abs = 0.156`).*
*†Synthetic white-noise cache (`Zp.random_(256), kx/vx.normal_(0, 0.5)`), where stock itself differs from exact FP32 folded attention by `2.21%–3.75%` (`75%` top-1); on the matched `B = 64` real 32k WikiText history across 64 distinct real queries, `carbon_cuda` achieves **`1.45%` rel L2** and **`96.88%` (`62/64`) top-1 agreement**.*
*‡Compared against `1e2203f`'s `B = 160` online measurement (`5582.57 ms`, `28.66 tok/s`, `22.6889 GB` peak).*

Peak allocated GPU memory decreases by **266.1 MB at `B = 64`** and **714.1 MB at `B = 150`** relative to stock (**87.9 MB lower than `1e2203f` at `B = 150`** because `finalize_u_kernel` eliminates the transient FP32 merge and normalization buffers), unlocking `B = 160` at **94.62 tok/s** (47% higher throughput than stock's `B = 150` peak of 64.28 tok/s).

## Limitations

- **Hardware and toolchain**: Requires an SM80+ NVIDIA GPU (`cp.async`, `mma.sync.m16n8k16` / `m16n8k8.tf32`) and `nvcc` at runtime to JIT-compile `_online_cuda.cu` on first instantiation (cached by architecture and SHA-256 in `~/.cache/kvbits/cuda`). Pre-Ampere GPUs or hosts without `nvcc` fall back automatically to stock two-pass.
- **Supported shapes**: Specialized for `d = 128`, `Hq % 16 == 0`, `r_layer in {1024, 1536, 2048}`, and 16-byte-aligned code slices (`g2, s2, r / 2` multiples of 16 bytes, satisfied by all 64-nibble-aligned KVBits band and cyclic sector codecs). Unsharded `r_layer = 4096` or non-128 head dimensions fall back to stock.
- **Dense decode only (`skip_eps == 0`)**: Probability-mass block skipping (`skip_eps > 0`) requires global partition statistics before selecting value blocks, so sparse mode retains stock two-pass.
- **Head-group L2 reuse vs single-CTA register limit**: `Hq = 32` uses two `BH = 16` sibling CTAs that can share `Zp` tiles via L2. Actual DRAM reads depend on scheduling and cache hits. A single-CTA `BH = 32` 16-warp variant was tested and rejected because `96/128` persistent accumulator registers force `400 B` stack frame / `556 B` register spills on `sm_89` (`52.7 ms` vs `16.9 ms` at `B = 64`). At `r_layer = 2048` (`16` warps), `ptxas` reports `8 B` spills (`0 B` at `r_layer = 1024, 1536`).
- **Bitwise non-equivalence**: `TF32` Tensor-Core RoPE and `+13`-shifted FP16 running-max probabilities yield `~1.2e-4`–`2.1e-4` single-layer relative L2 difference vs stock and exact FP32 (`0.68%`–`1.85%` full-model bf16 logit relative L2 on real 32k WikiText histories), rather than bitwise identity.

