"""Batched 32k decode throughput benchmark (bf16 FlashDecoding vs kvbits band1536) on a real HF model."""

import argparse
import json
import os
import weakref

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


def is_cuda_oom(error: RuntimeError) -> bool:
    # Graph instantiation can surface CUDA_ERROR_OUT_OF_MEMORY through
    # AcceleratorError instead of the caching allocator's OutOfMemoryError.
    return isinstance(error, torch.OutOfMemoryError) or "CUDA error: out of memory" in str(error)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--S", type=int, default=32000)
    p.add_argument("--pair", default="band1536")
    p.add_argument("--batches", default="1,2,3,4,8,16,32,64")
    p.add_argument("--kvbits-only", action="store_true", help="Skip the baseline when testing large batches")
    p.add_argument("--probe", action="store_true", help="Check decode and encode capacity without timing")
    p.add_argument("--output", help="Alternate results file (required for partial runs)")
    p.add_argument("--online", action="store_true", help="Require the fused CUDA decoder")
    p.add_argument("--two-pass", action="store_true", help="Use the two-pass Triton decoder")
    args = p.parse_args()
    if args.online and args.two_pass:
        p.error("--online and --two-pass are mutually exclusive")
    use_online = not args.two_pass
    if (args.kvbits_only or args.probe) and not args.output:
        p.error("--output is required for partial runs")
    if args.probe and not args.kvbits_only:
        p.error("--probe requires --kvbits-only")
    batches = [int(x) for x in args.batches.split(",")]
    S = args.S

    torch.manual_seed(2026)
    kvb.register_attention()
    with gpu_lock(), torch.no_grad():
        bf_res: dict[int, dict[str, float | str]] = {}
        if not args.kvbits_only:
            # 1) Fair bf16 FlashDecoding sweep until OOM
            model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").to(DEV).eval()
            L = model.config.num_hidden_layers
            H_kv = model.config.num_key_value_heads
            d = getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads)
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
                except RuntimeError as error:
                    if not is_cuda_oom(error):
                        raise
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
                torch.cuda.reset_peak_memory_stats()
                stage = "allocation"
                cache = kvb.KVBitsCache(codec, max_len=S + 64, batch_size=B, online=use_online)
                if args.online and cache.dec.online_mode != "cuda":
                    raise RuntimeError("Fused CUDA decoder unavailable")
                cache.Zp[:, :S].random_(0, 256)
                cache.kx.normal_(0, 0.5)
                cache.vx.normal_(0, 0.5)
                tok = torch.ones(B, 1, dtype=torch.long, device=DEV)
                cp = torch.tensor([S], device=DEV)
                # Ensure steady-state position S (not a 16-token flush boundary) during CUDA graph capture
                def step() -> object:
                    cache._seen = S
                    return model(tok, past_key_values=cache, cache_position=cp, use_cache=True, logits_to_keep=1)

                mem = torch.cuda.memory_allocated() / 1e9
                stage = "capture and decode"
                if args.probe:
                    replay = graphed(step)
                    replay()
                    torch.cuda.synchronize()
                    del replay
                    stage = "encode"
                    cache._flush_block(S - codec.window)
                    torch.cuda.synchronize()
                    kv_res[B] = {"mem_GB": round(mem, 2)}
                    print(f"probe B={B}: {mem:.2f} GB", flush=True)
                else:
                    ms = timed(graphed(step))
                    stage = "encode"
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
                kv_res[B]["peak_allocated_GB"] = round(torch.cuda.max_memory_allocated() / 1e9, 3)
                # A retained cache silently inflates the next batch's allocation.
                previous = weakref.ref(cache)
                del cache
                if previous() is not None:
                    raise RuntimeError(f"KVBits cache for batch {B} survived teardown")
            except RuntimeError as error:
                if not is_cuda_oom(error):
                    raise
                kv_res[B] = {"oom": "OOM", "stage": stage}
                print(f"kvbits B={B:2d}: OOM during {stage}", flush=True)
                torch.cuda.empty_cache()
                break

        out = {"model": os.environ.get("KVBITS_MODEL", MODEL), "S": S, "pair": args.pair, "bf16": bf_res, "kvbits": kv_res}
        out["decoder"] = "online_cuda" if use_online else "two_pass"
        if args.probe:
            out["probe"] = True
        out_path = args.output or os.path.join(RESULTS, f"bench_batch_{args.pair}_S{S}.json")
        with open(out_path, "w") as f:
            json.dump(out, f, indent=1)
        print("wrote", out_path, flush=True)


if __name__ == "__main__":
    main()
