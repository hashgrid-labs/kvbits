# KVBits — The 2KB Token

**Attending Directly to a Shared Cross-Layer KV Cache**

*Lucian Bicsi · Hashgrid · University of Bucharest*

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/Paper-PDF-red.svg)](paper/main.pdf)

Every cached token in a modern LLM is expensive: on Qwen3-4B (36 layers), storing all layers' keys and values in `bf16` takes **147 KB/token** (4.7 GB for a single 32k prompt).

**KVBits** compresses all $L$ layers' keys and values of each cached token into a single shared **2 KB `int4` code** ($r = 4{,}096$ `int4` values = **72× raw compression**, **56× total at 32k**) and attends **directly to the 2 KB codes** via a fused Triton kernel — never unpacking keys or values back to `bf16`. Each layer reads only a 1,536-element cyclic slice (`g=256` global + `b=1,280` local ring-buffer sector), cutting per-layer memory traffic **2.67× below `bf16`** with zero approximation.

---

## Headline Results (Single 24 GB NVIDIA L4)

### Long-Context Accuracy (Official 8-Task LongBench, 400 prompts/arm & 32k RULER)

| Model | Method | Cache / tok | LongBench Avg (% `bf16`) | 32k RULER |
| :--- | :--- | :---: | :---: | :---: |
| **Qwen3-4B** | Exact `bf16` | 147,456 B (1×) | 57.31 (100%) | 87.5% |
| | StreamingLLM (4+444) | 2,064 B (71×) | 40.19 (70.1%) | — |
| | SnapKV (448 tok, orthog.) | 2,064 B (71×) | 54.87 (95.7%) | — |
| | KIVI-2 (`g=32, W=128`) | 27,648 B (5.3×) | 56.62 (98.8%) | — |
| | **KVBits (2 KB/tok)** | **2,048 B (72×)** | **56.92 (99.32%)** | **85.0% (100% NIAH)** |
| | **KVBits + SnapKV (50%)** | **1,024 B (144×)** | **56.95 (99.37%)** | — |
| **Llama-3.1-8B-Instruct** | Exact `bf16` | 131,072 B (1×) | 59.08 (100%) | 82.5% |
| | SnapKV (500 tok, orthog.) | 2,048 B (64×) | 57.24 (96.89%) | — |
| | **KVBits (2 KB/tok)** | **2,048 B (64×)** | **58.39 (98.83%)** | **85.0% (100% NIAH)** |

### 32k Batched Serving Throughput (CUDA Graph, Incl. Encode, 24 GB L4)

| Model | Exact `bf16` FlashDecoding | **KVBits (2 KB/tok)** | Speedup / Capacity |
| :--- | :--- | :--- | :--- |
| **Qwen3-4B** | `B=1`: 18.6 tok/s · `B=3` max: 33.1 tok/s (22.3 GB) · `B=4` OOM | `B=1`: **20.2 tok/s** · `B=3`: **37.4 tok/s** · **`B=64`: 66.6 tok/s (19.0 GB)** | **1.09–1.13×** matched · **2.01×** peak · **21× batch (2.05M tok)** |
| **Llama-3.1-8B** | `B=1` max: 13.0 tok/s (20.4 GB) · `B=2` OOM | `B=1`: **13.6 tok/s** · **`B=32`: 68.2 tok/s (21.9 GB)** | **1.05×** matched · **5.25×** peak · **32× batch (1.02M tok)** |

Attending directly in code space is **7.9–9.0× faster** than reconstructing `K`/`V` per layer at the exact same 2 KB/token cache size.

---

## Installation

```bash
pip install -e .
# Optional (for LongBench / RULER / dataset loading):
pip install -e ".[eval]"
```

Requires Python ≥ 3.10, PyTorch ≥ 2.5, Triton ≥ 3.0, and Transformers ≥ 4.48.

---

## Drop-In Hugging Face Usage

`KVBitsCache` plugs directly into `transformers` `model.generate()` with zero model patching:

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import kvbits_cache as kvb

kvb.register_attention()
codec = kvb.Codec.load("codec_sector1536_long_folded.pt", device="cuda")

tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen3-4B", dtype=torch.bfloat16, attn_implementation="kvbits"
).cuda().eval()

ids = tok("Explain rotary positional embeddings in three sentences.", return_tensors="pt").input_ids.cuda()
cache = kvb.KVBitsCache(codec, max_len=32768)
out = model.generate(ids, max_new_tokens=128, do_sample=False, past_key_values=cache)
print(tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True))
```

---

## Training, Folding & Reproducing Paper Results

All LLM weights remain **100% frozen**. Training the lightweight linear encoder/decoder offline by self-distilled KL healing takes **3.9–6.4 hours on a single 24 GB L4** (`453.8 MB` folded codec on Qwen3-4B; `403.4 MB` on Llama-3.1-8B).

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

# 3. Generate from CLI
kvbits generate --model Qwen/Qwen3-4B --pair sector1536_long --prompt "Summarize this document."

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
python3 test_cache.py           # Folded codec parity, batched B=2 cache, KVBits+SnapKV parity
python3 test_decode_kernel.py   # Triton kernel vs fp32 reference across open + cyclic wrapping layers
```

---

## Repository Structure

| File / Directory | Purpose |
| :--- | :--- |
| `kvbits_cache.py` | Drop-in Hugging Face `KVBitsCache`, `Codec` folding/serialization, `register_attention()` |
| `decode_kernel.py` | Zero-materialization 2-pass Triton decode kernels (`_scores`, `_values`) with branchless `int4` unpack and cyclic sector wrap |
| `kvbits_cli.py` | Unified `kvbits` CLI (`train`, `fold`, `generate`, `eval-longbench`, `eval-ruler`, `bench-batch`, `bench-decode`) |
| `heal.py` | Self-distilled KL healing trainer (repeat-copy passages, position jumps, coordinate-normalized Adam) |
| `codes.py`, `calib.py`, `shared.py`, `common.py` | RoPE mean removal, attention-weighted whitening frame, uniform `int4` quantization, and dataset/model helpers |
| `eval_longbench.py`, `eval_suite.py`, `genrun.py` | Official LongBench (with StreamingLLM, SnapKV, KIVI-2, and KVBits+SnapKV), 32k RULER, and free-running copy benchmarks |
| `bench_batch.py`, `bench_decode.py` | CUDA-graphed batched serving and micro-kernel latency benchmarks |
| `test_cache.py`, `test_decode_kernel.py` | Unit tests for folded codec, batched cache, and Triton kernels |
| `paper/` | LaTeX source (`main.tex`, `refs.bib`), compiled paper (`main.pdf`), and arXiv bundle (`arxiv_2kb_token.tar.gz`) |
| `results/` | Raw JSON evaluation and benchmark outputs for every table and figure in the paper |

---

## Citation

```bibtex
@article{bicsi2026kvbits,
  title   = {The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache},
  author  = {Lucian Bicsi},
  journal = {arXiv preprint},
  year    = {2026},
  url     = {https://github.com/hashgrid-labs/kvbits}
}
```

## License

Licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** — see [LICENSE](LICENSE).
