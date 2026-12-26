"""Run from repo root with PYTHONPATH=. KVBITS_MODEL=Qwen3-4B."""
import gc
import json
import os
import statistics
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import kvbits as kv
from kvbits.common import CACHE, DEV, MODEL, gpu_lock

S = 32000
cuda = torch.cuda


def run(model, codec, batch, width, reference):
    from scripts import bench_decode as bench
    torch.manual_seed(2026)
    cache = kv.KVBitsCache(codec, max_len=S + 64, batch_size=batch, online_bv=width)
    if batch == 1:
        ids = np.load(os.path.join(CACHE, "wiki_test.npy")).reshape(-1)[:S]
        assert len(ids) == S
        model(torch.tensor(ids, device=DEV, dtype=torch.long)[None], past_key_values=cache,
              use_cache=True, logits_to_keep=1)
    else:
        cache.Zp[:, :S].random_(256)
        cache.kx.normal_(0, .5)
        cache.vx.normal_(0, .5)
    tok = torch.ones(batch, 1, dtype=torch.long, device=DEV)
    pos = torch.tensor([S], device=DEV)
    outputs = []

    def step():
        cache._seen = S
        outputs[:] = [model(tok, past_key_values=cache, cache_position=pos, use_cache=True, logits_to_keep=1).logits]

    cuda.synchronize()
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    dec = cache.dec
    stats = dict(batch=batch, width=width, pre=cuda.memory_allocated(), splits=dec.splits,
                 decoder=sum(x.nbytes for x in vars(dec).values() if torch.is_tensor(x)),
                 partial=dec.U.nbytes, scores=0 if dec.S is None else dec.S.nbytes)
    print("setup", stats, flush=True)
    replay = bench.graphed(step)
    logits = []
    errors = []
    for i, token in enumerate((1, 2, 1)):
        tok.fill_(token)
        replay()
        x = outputs[0].cpu().float()
        assert torch.isfinite(x).all()
        logits.append(x)
        if reference:
            delta = x - reference[i]
            errors.append([float(delta.norm() / reference[i].norm()), float(delta.abs().max()),
                           float((x.argmax(-1) == reference[i].argmax(-1)).float().mean())])
    assert torch.equal(logits[0], logits[2]) and not torch.equal(logits[0], logits[1])
    bench.REPS = 11 if batch == 1 else 7
    times = [bench.timed(replay) for _ in range(2)]
    stats.update(ms=times, tok_s=batch * 1000 / statistics.mean(times), errors=errors,
                 peak=cuda.max_memory_allocated(), reserved=cuda.max_memory_reserved())
    if width and batch == 1:
        from kvbits.decode_kernel import Decoder
        stock = Decoder(codec.r_layer, codec.H_q, codec.H_kv, codec.d, codec.theta, S + 64, DEV,
                        inv_freq=codec.inv_freq)
        attend = cache.attend
        layer_errors = []

        def audit(layer, q):
            actual = attend(layer, q)
            cache.dec = stock
            expected = attend(layer, q)
            cache.dec = dec
            delta = actual.float() - expected.float()
            layer_errors.append(float(delta.norm() / expected.float().norm()))
            return actual

        cache.attend = audit
        step()
        del cache.attend
        assert len(layer_errors) == codec.num_layers
        stats.update(layer_max=max(layer_errors), layer_median=statistics.median(layer_errors))
    print(json.dumps(stats), flush=True)
    return logits


if __name__ == "__main__":
    with gpu_lock(), torch.no_grad():
        kv.register_attention()
        codec = kv.Codec.load(os.path.join(CACHE, "heal/sector1536_long_folded.pt"), device=DEV)
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16,
                                                    attn_implementation="kvbits").to(DEV).eval()
        for b in map(int, sys.argv[1:]):
            ref = None
            for bv in (0, 256):
                gc.collect()
                cuda.empty_cache()
                try:
                    ref = run(model, codec, b, bv, ref)
                except RuntimeError as exc:
                    if "out of memory" not in str(exc).lower():
                        raise
                    print("OOM", b, bv, str(exc), flush=True)
