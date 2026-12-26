# Cache lifetime rerun

On a 24 GB NVIDIA L4, we repeated the 32,000-token batch sweep with the
sector1536_long codecs and a weak back-reference from each layer to its cache.
The original benchmark results are archived here with the suffix `-original.json`.
These JSON files record the new runs, using PyTorch 2.15.0, Transformers
4.57.1 and Triton 3.9.0.

The benchmark samples `torch.cuda.memory_allocated()` after allocating each
cache and before capturing its decode graph. This is a snapshot of live tensor
allocations in decimal GB. Peak memory during generation can be higher.

| Model | Requests | Original | Rerun | Rerun tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Qwen3-4B | 64 | 19.02 GB | 14.34 GB | 65.6 |
| Llama-3.1-8B-Instruct | 32 | 21.92 GB | 19.37 GB | 66.8 |
| Llama-3.1-8B-Instruct | 64 | Unreported | 22.17 GB | 68.2 |

The benchmark uses synthetic cache contents and measures decode throughput.
It does not establish peak prefill memory or the maximum supported batch size.

## Direct lifetime check

We compared the cache at e486352 with the patched implementation using the same
loaded codec, batch size 32 and max_len 32064. With automatic cyclic collection
disabled, we measured bytes above the pre-cache baseline after deleting the
cache and calling `torch.cuda.empty_cache()`.

| Model | Allocated bytes | Original retained | Patched retained |
| --- | ---: | ---: | ---: |
| Qwen3-4B | 2,873,105,408 | 2,873,105,408 | 0 |
| Llama-3.1-8B-Instruct | 2,801,981,952 | 2,801,981,952 | 0 |

An explicit `gc.collect()` returned both versions to baseline. The original
cache held its layer proxies and each proxy held the cache, so the timing of
cyclic collection could affect later samples in a sweep.

## Reproducing the sweep

Run in a separate checkout with the models and folded codecs available.
The script writes to the model's default results path.

```sh
for model in Qwen3-4B Llama-3.1-8B-Instruct; do
  KVBITS_MODEL="$model" PYTHONPATH=. python scripts/bench_batch.py --pair sector1536_long
done
```
