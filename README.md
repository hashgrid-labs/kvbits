<p align="center">
  <img src="assets/hero.gif" alt="KVBits: The 2KB Token" width="100%" />
</p>

<h1 align="center">KVBits: The 2KB Token</h1>

<p align="center">
  <strong>72× smaller LLM KV caches. Faster than <code>bf16</code> and 99.3% lossless.</strong><br />
  Up to 169 simultaneous 32k contexts during decode on a single 24 GB GPU.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2612.40502"><img src="https://img.shields.io/badge/arXiv-2612.40502-ff2d55.svg" alt="arXiv:2612.40502" /></a>
  <a href="https://huggingface.co/papers/2612.40502"><img src="https://img.shields.io/badge/HF%20Paper-2612.40502-ffd21e.svg" alt="HF Paper" /></a>
  <a href="https://huggingface.co/models?other=kvbits"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Codecs-Hugging%20Face-0a84ff.svg" alt="Hugging Face Codecs" /></a>
  <a href="paper/main.pdf"><img src="https://img.shields.io/badge/Paper-PDF-111110.svg" alt="Paper PDF" /></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-66655f.svg" alt="License: MITNC-1.0" /></a>
</p>

---

Long-context LLM inference is bottlenecked by the KV cache. On Qwen3-4B (36 layers), storing one token's keys and values in `bf16` takes **147 KB**, so a 24 GB GPU runs out of memory at just four concurrent 32k-token sequences (and at two on Llama-3.1-8B).

**KVBits** compresses all layers' keys and values of a token **64–72×** into a single shared **2 KB `int4` code** ($r = 4{,}096$ values). A fused CUDA online-softmax kernel attends to it *directly*, never unpacking keys or values back to `bf16` and never materializing an attention score matrix. Each layer reads only a 1,536-coordinate cyclic slice (`g=256` global + `b=1,280` local ring-buffer sector, 768 B), reducing logical cache reads **2.67× below `bf16`** with zero approximation.

---

## Headline Results (Single 24 GB NVIDIA L4)

### Long-Context Accuracy (Official 8-Task LongBench, 400 prompts/arm & 32k RULER)

| Model | Method | Cache / tok | LongBench Avg (% `bf16`) | 32k RULER |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3-4B** | Exact `bf16` | 147,456 B (1×) | 57.31 (100%) | 87.5% |
| | StreamingLLM (4+444) | 2,064 B (71×) | 40.19 (70.1%) | — |
| | SnapKV (448 tok, orthog.) | 2,064 B (71×) | 54.87 (95.7%) | — |
| | KIVI-2 (`g=32, W=128`) | 27,648 B (5.3×) | 56.62 (98.8%) | — |
| | **KVBits (2 KB/tok)** | **2,048 B (72×)** | **56.91 (99.30%)** | **85.0% (100% NIAH)** |
| | **KVBits + SnapKV (50%)** | **1,024 B (144×)** | **56.95 (99.37%)** | — |
| **Llama-3.1-8B-Instruct** | Exact `bf16` | 131,072 B (1×) | 59.08 (100%) | 82.5% |
| | SnapKV (500 tok, orthog.) | 2,048 B (64×) | 57.24 (96.89%) | — |
| | **KVBits (2 KB/tok)** | **2,048 B (64×)** | **58.39 (98.83%)** | **85.0% (100% NIAH)** |

### 32k Batched Serving Throughput (CUDA Graph, Incl. Encode, 24 GB L4)

| Model | Exact `bf16` FlashDecoding | **KVBits (2 KB/tok)** | Speedup / Capacity |
| :--- | :--- | :--- | :--- |
| **Qwen3-4B** | `B=1`: 18.6 tok/s · `B=3`: 33.0 tok/s · `B=4` OOM | `B=1`: 20.8 tok/s · Peak **97.9 tok/s** at `B=96` · **`B=169`**: 95.9 tok/s (23.02 GB) | **2.96×** peak · **56.3×** batch (5.41M tokens) |
| **Llama-3.1-8B** | `B=1`: 13.0 tok/s · `B=2` OOM | `B=1`: 13.8 tok/s · Peak **102.0 tok/s** at `B=75` · **`B=79`**: 100.8 tok/s (23.14 GB) | **7.84×** peak · **79×** batch (2.53M tokens) |

We timed CUDA Graph replay on populated caches at position 32,000 and included amortized 16-token block encoding for KVBits. Memory is the live PyTorch allocation before capture. Eliminating the $[B, H_q, S]$ score matrix with fused online softmax shrinks decoder buffers 22.7× at `B=160` (from 730.0 MB to 32.2 MB), lifting steady-state decode capacity from 160 to **169** requests on Qwen (OOM at 170) and from 75 to **79** on Llama (OOM at 80), confirmed in fresh processes. Simultaneous prefill can require more memory. [Capacity runs and reproduction instructions](results/capacity/README.md).

Attending directly in code space is **7.9–9.0× faster** than reconstructing `K`/`V` per layer at the exact same 2 KB/token footprint.

---

## Installation

```bash
pip install -e .
# Optional (for LongBench / RULER / dataset loading):
pip install -e ".[eval]"
```

Requires Python ≥ 3.10, PyTorch ≥ 2.5, Triton ≥ 3.0, and Transformers ≥ 4.48.

---

## Pretrained Codecs ([Hugging Face](https://huggingface.co/models?other=kvbits) · [Release v0.1.0](https://github.com/hashgrid-labs/kvbits/releases/tag/v0.1.0))

Self-contained folded runtime codecs (`r=4096`, `r_layer=1536`, `g=256`, cyclic sector, 3,600-step KL healing, frozen base model weights):

| Base Model | Compression | Codec Size | LongBench (% `bf16`) | Hugging Face Hub | GitHub Release |
| :--- | :---: | :---: | :---: | :--- | :--- |
| `Qwen/Qwen3-4B` | 72× raw (2 KB/tok) | 453.8 MB | 56.91 (99.30%) | [`lucianbicsi/kvbits-qwen3-4b`](https://huggingface.co/lucianbicsi/kvbits-qwen3-4b) | [`kvbits_qwen3-4b_sector1536_r4096_folded.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_qwen3-4b_sector1536_r4096_folded.pt) |
| `meta-llama/Llama-3.1-8B-Instruct` | 64× raw (2 KB/tok) | 403.4 MB | 58.39 (98.83%) | [`lucianbicsi/kvbits-llama-3.1-8b-instruct`](https://huggingface.co/lucianbicsi/kvbits-llama-3.1-8b-instruct) | [`kvbits_llama-3.1-8b-instruct_sector1536_r4096_folded.pt`](https://github.com/hashgrid-labs/kvbits/releases/download/v0.1.0/kvbits_llama-3.1-8b-instruct_sector1536_r4096_folded.pt) |

---

## Drop-In Hugging Face Usage

`kvbits.KVBitsCache` plugs directly into `transformers` `model.generate()` with zero model patching:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kvbits

kvbits.register_attention()
codec = kvbits.Codec.from_pretrained("lucianbicsi/kvbits-qwen3-4b", device="cuda")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", dtype=torch.bfloat16, attn_implementation="kvbits"
).cuda().eval()

ids = tok("Explain rotary positional embeddings in three sentences.", return_tensors="pt").input_ids.cuda()
cache = kvbits.KVBitsCache(codec, max_len=32768)
out = model.generate(ids, max_new_tokens=128, do_sample=False, past_key_values=cache)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

---

## Training, Folding & Reproducing Paper Results

All LLM weights remain **100% frozen**. Training the lightweight linear encoder and decoder offline by self-distilled KL healing takes **3.9–6.4 hours on a single 24 GB L4**.

```bash
# 1. Train cyclic-sector 2KB codec (3,600 steps: 1,200 @ lr=2e-3 + 2,400 @ lr=5e-4)
KVBITS_MODEL=Qwen/Qwen3-4B kvbits train \
  --name sector1536 --steps 1200 --lr 2e-3 --seq-len 4096 --repeat 1024 \
  --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864

KVBITS_MODEL=Qwen/Qwen3-4B kvbits train \
  --name sector1536_long --resume sector1536 --steps 2400 --lr 5e-4 --seq-len 4096 \
  --repeat 1024 --r 4096 --r-layer 1536 --global-vars 256 --cyclic --pos-jump --s-pos 36864

# 2. Fold whitening matrices + scales into a single runtime codec file
kvbits fold --model Qwen/Qwen3-4B --pair sector1536_long

# 3. Generate from CLI (accepts a Hugging Face repo ID or local .pt path)
kvbits generate --model Qwen/Qwen3-4B --codec lucianbicsi/kvbits-qwen3-4b \
  --prompt "Summarize this document."

# 4. Evaluate LongBench (exact bf16, KVBits, SnapKV, or composed KVBits+SnapKV)
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-longbench --arm kvbits --pair sector1536_long --n 50
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-longbench --arm kvbits_snapkv --pair sector1536_long --keep-ratio 0.5 --n 50

# 5. Evaluate 32k RULER & 32k batched serving throughput
KVBITS_MODEL=Qwen/Qwen3-4B kvbits eval-ruler --pair sector1536_long --ctx 32000 --trials 10
KVBITS_MODEL=Qwen/Qwen3-4B kvbits bench-batch --pair sector1536_long --ctx 32000 --batches 1,2,3,4,8,16,32,64
```

For `meta-llama/Llama-3.1-8B-Instruct`, use `--seq-len 2048 --repeat 512` (and `--max-prompt 24000` on LongBench to keep `bf16` prefill activations within 24 GB).

### Tests

```bash
python3 tests/test_cache.py           # Folded codec parity, batched B=2 cache, KVBits+SnapKV parity
python3 tests/test_decode_kernel.py   # Triton kernel vs fp32 reference across open + cyclic wrapping layers
```

---

## Repository Structure

| Path | Purpose |
| :--- | :--- |
| `kvbits/` | Installable Python package (`cache.py`, `decode_kernel.py`, `cli.py`, `heal.py`, `codes.py`, `calib.py`, `shared.py`, `common.py`) |
| `scripts/` | Paper evaluation and serving benchmarks (`eval_longbench.py`, `eval_suite.py`, `bench_batch.py`, `bench_decode.py`, `genrun.py`) |
| `tests/` | Unit tests for folded codec, batched Hugging Face cache, and Triton decode kernels |
| `assets/` | Hero animation (`hero.gif`) |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`), compiled paper (`main.pdf`), and arXiv bundle (`arxiv_2kb_token.tar.gz`) |
| `results/` | Raw JSON evaluation and benchmark outputs for every table and figure in the paper |

---

## Citation

```bibtex
@article{bicsi2026kvbits,
  title         = {The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache},
  author        = {Lucian Bicsi},
  journal       = {arXiv preprint arXiv:2612.40502},
  year          = {2026},
  eprint        = {2612.40502},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2612.40502}
}
```

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)**. See [LICENSE](LICENSE).
