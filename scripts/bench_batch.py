"""Batched 32k decode throughput benchmark (bf16 FlashDecoding vs kvbits band1536) on a real HF model."""

import argparse
import json
import os

import torch
from transformers import AutoModelForCausalLM
from transformers.cache_utils import Cache, CacheLayerMixin

import kvbits as kvb
from bench_decode import graphed, timed
from kvbits.common import CACHE, DEV, MODEL, RESULTS, gpu_lock


class FairStaticLayer(CacheLayerMixin):
    """Mask-free preallocated bf16 KV cache layer so PyTorch SDPA dispatches FlashDecoding."""

    def __init__(self, B: int, H: int, S: int, d: int, device: torch.device) -> None:
        super().__init__()
        self.S = S
        self.k = torch.randn(B, H, S + 16, d, device=device, dtype=torch.bfloat16)
        self.v = torch.randn(B, H, S + 16, d, device=device, dtype=torch.bfloat16)
        self.is_initialized = True

    def lazy_initialization(self, k: torch.Tensor) -> None:
        pass

    def update(self, k: torch.Tensor, v: torch.Tensor, cache_kwargs=None):  # type: ignore[no-untyped-def]
        self.k[:, :, self.S : self.S + 1] = k
        self.v[:, :, self.S : self.S + 1] = v
        return self.k[:, :, : self.S + 1], self.v[:, :, : self.S + 1]

    def get_seq_length(self, cp=None) -> int:  # type: ignore[no-untyped-def]
        return self.S

    def get_max_cache_shape(self) -> int:
        return self.S + 16

    def get_mask_sizes(self, cp: torch.Tensor) -> tuple[int, int]:
        return self.S + 1, 0


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--S", type=int, default=32000)
    p.add_argument("--pair", default="band1536")
    p.add_argument("--batches", default="1,2,3,4,8,16,32,64")
    args = p.parse_args()
    batches = [int(x) for x in args.batches.split(",")]
    S = args.S

    kvb.register_attention()
    with gpu_lock(), torch.no_grad():
        rows = []
        # 1) Fair bf16 FlashDecoding sweep until OOM
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval()
        L = model.config.num_hidden_layers
        H_kv = model.config.num_key_value_heads
        d = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
        bf_res: dict[int, dict[str, float | str]] = {}
        for B in batches:
            try:
                torch.cuda.empty_cache()
                cache = Cache(layers=[FairStaticLayer(B, H_kv, S, d, DEV) for _ in range(L)])
                tok = torch.ones(B, 1, dtype=torch.long, device=DEV)
                cp = torch.tensor([S], device=DEV)
                mem = torch.cuda.memory_allocated() / 1e9
                ms = timed(graphed(lambda: model(tok, past_key_values=cache, cache_position=cp, use_cache=True, logits_to_keep=1)))
                bf_res[B] = {"ms": round(ms, 2), "tok_s": round(1000.0 * B / ms, 1), "mem_GB": round(mem, 2)}
                print(f"bf16   B={B:2d}: {ms:6.2f} ms  ({1000*B/ms:6.1f} tok/s)  mem={mem:5.2f} GB", flush=True)
                del cache
            except torch.OutOfMemoryError:
                bf_res[B] = {"oom": "OOM"}
                print(f"bf16   B={B:2d}: OOM", flush=True)
                torch.cuda.empty_cache()
                break
        del model
        torch.cuda.empty_cache()

        # 2) kvbits band1536 sweep via drop-in KVBitsCache
        folded = os.path.join(CACHE, "heal", f"{args.pair}_folded.pt")
        codec = kvb.Codec.load(folded, device=DEV)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="kvbits").to(DEV).eval()
        kv_res: dict[int, dict[str, float | str]] = {}
        for B in batches:
            try:
                torch.cuda.empty_cache()
                cache = kvb.KVBitsCache(codec, max_len=S + 64, batch_size=B)
                cache.Zp[:, :S].random_(0, 256)
                cache.kx.normal_(0, 0.5)
                cache.vx.normal_(0, 0.5)
                tok = torch.ones(B, 1, dtype=torch.long, device=DEV)
                cp = torch.tensor([S], device=DEV)
                # Ensure steady-state position S (not a 16-token flush boundary) during CUDA graph capture
                def step() -> object:
                    cache._seen = S + 1
                    return model(tok, past_key_values=cache, cache_position=cp, use_cache=True, logits_to_keep=1)

                mem = torch.cuda.memory_allocated() / 1e9
                ms = timed(graphed(step))
                # Also measure 16-token block encode amortized per step
                t0 = torch.cuda.Event(enable_timing=True)
                t1 = torch.cuda.Event(enable_timing=True)
                cache._flush_block(S - codec.window)
                torch.cuda.synchronize()
                t0.record()
                cache._flush_block(S - codec.window)
                t1.record()
                t1.synchronize()
                enc_ms = t0.elapsed_time(t1) / codec.block
                tot_ms = ms + enc_ms
                kv_res[B] = {
                    "graph_ms": round(ms, 2),
                    "enc_amort_ms": round(enc_ms, 2),
                    "total_ms": round(tot_ms, 2),
                    "tok_s": round(1000.0 * B / tot_ms, 1),
                    "mem_GB": round(mem, 2),
                }
                print(f"kvbits B={B:2d}: {ms:6.2f} ms (+{enc_ms:4.2f} enc = {tot_ms:6.2f} ms, {1000*B/tot_ms:6.1f} tok/s)  mem={mem:5.2f} GB", flush=True)
                del cache
            except torch.OutOfMemoryError:
                kv_res[B] = {"oom": "OOM"}
                print(f"kvbits B={B:2d}: OOM", flush=True)
                torch.cuda.empty_cache()
                break

        out = {"model": os.environ.get("KVBITS_MODEL", MODEL), "S": S, "pair": args.pair, "bf16": bf_res, "kvbits": kv_res}
        out_path = os.path.join(RESULTS, f"bench_batch_{args.pair}_S{S}.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1)
        print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
