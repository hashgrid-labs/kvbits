"""End-to-end L4 benchmark & precision audit: Stock vs Prior Triton Stripe (1e2203f) vs Carbon Cooperative CUDA.

Run from repo root:
    PYTHONPATH=. HF_HUB_OFFLINE=1 KVBITS_MODEL=Qwen3-4B ~/kvbits/.venv/bin/python -u scripts/bench_online.py 1 64 150 160
"""

import gc
import json
import os
import statistics
import sys
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForCausalLM

import kvbits as kv
from kvbits.common import CACHE, DEV, MODEL, gpu_lock
from kvbits.decode_kernel import Decoder, _online
from tests.test_online import _exact_fp32_folded

S = 32000
cuda = torch.cuda


def is_oom(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in msg


def make_cache(codec: kv.Codec, batch: int, arm: str, max_len: int = S + 64) -> kv.KVBitsCache:
    if arm == "stock":
        return kv.KVBitsCache(codec, max_len=max_len, batch_size=batch, online=False)
    if arm == "prior_triton":
        return kv.KVBitsCache(codec, max_len=max_len, batch_size=batch, online_bv=256, online_mode="triton_stripe")
    if arm == "carbon_cuda":
        return kv.KVBitsCache(codec, max_len=max_len, batch_size=batch, online=True, online_mode="cuda")
    raise ValueError(f"Unknown arm: {arm}")


def decoder_microbench(codec: kv.Codec) -> list[dict[str, Any]]:
    from scripts import bench_decode as bench

    bench.REPS = 11
    rows: list[dict[str, Any]] = []
    ly = codec.layers[35]
    n = S - 127 - 4  # 31,869 tokens (partial block + cyclic wrap at layer 35)
    for b in (1, 2, 64, 150):
        torch.manual_seed(42 + b)
        Zp = torch.randint(0, 256, (b, S + 64, codec.r // 2), device=DEV, dtype=torch.uint8)
        kx = torch.randn(b, codec.H_kv, 132, codec.d, device=DEV, dtype=torch.bfloat16)
        vx = torch.randn(b, codec.H_kv, 132, codec.d, device=DEV, dtype=torch.bfloat16)
        q = torch.randn(b, codec.H_q, codec.d, device=DEV, dtype=torch.bfloat16)
        qi = q[0] if b == 1 else q
        zi = Zp[0] if b == 1 else Zp
        ki = kx[0] if b == 1 else kx
        vi = vx[0] if b == 1 else vx

        dec_st = Decoder(codec.r_layer, codec.H_q, codec.H_kv, codec.d, codec.theta, S + 64, DEV,
                         B=b, inv_freq=codec.inv_freq)
        ref_st = dec_st(qi, ly, zi, 4, 4 + n, ki, vi)
        ref_fp32 = _exact_fp32_folded(dec_st, qi, ly, zi, 4, 4 + n, ki, vi) if b <= 2 else None
        del dec_st

        for arm, cfg in [
            ("stock", {}),
            ("prior_triton", {"ONLINE_BV": 256, "ONLINE_MODE": "triton_stripe", "ONLINE_WARPS": 8}),
            ("carbon_cuda", {"ONLINE": 1, "ONLINE_MODE": "cuda"}),
        ]:
            dec = Decoder(codec.r_layer, codec.H_q, codec.H_kv, codec.d, codec.theta, S + 64, DEV,
                          B=b, inv_freq=codec.inv_freq, cfg=cfg)
            assert (dec.S is None) == (arm != "stock")
            out = dec(qi, ly, zi, 4, 4 + n, ki, vi)
            err_st = float((out - ref_st).norm() / ref_st.norm())
            max_st = float((out - ref_st).abs().max())
            err_fp32 = None if ref_fp32 is None else float((out - ref_fp32).norm() / ref_fp32.norm())
            ms = float(bench.timed(bench.graphed(lambda: dec(qi, ly, zi, 4, 4 + n, ki, vi))))
            dec_bytes = sum(x.nbytes for x in vars(dec).values() if torch.is_tensor(x))
            row: dict[str, Any] = {
                "batch": b, "arm": arm, "n_tok": n, "splits": dec.splits,
                "ms": ms, "decoder_bytes": dec_bytes,
                "partial_bytes": dec.U.nbytes, "scores_bytes": 0 if dec.S is None else dec.S.nbytes,
                "rel_l2_vs_stock": err_st, "max_abs_vs_stock": max_st, "rel_l2_vs_fp32": err_fp32,
            }
            if arm == "prior_triton" and b == 2:
                row["triton_meta"] = [
                    {"regs": k.n_regs, "spills": k.n_spills, "shared": k.metadata.shared}
                    for k in _online.device_caches[0][0].values()
                ]
            if arm == "carbon_cuda" and b == 2:
                row["ptxas"] = dec.ptxas_log.strip()
            print("micro", json.dumps({k: v for k, v in row.items() if k != "ptxas"}), flush=True)
            rows.append(row)
            del dec, out
            cuda.empty_cache()
        del Zp, kx, vx, q, ref_st, ref_fp32
        gc.collect()
        cuda.empty_cache()
    return rows


def real_history_accuracy_audit(model: Any, codec: kv.Codec) -> dict[str, Any]:
    """Audit real WikiText model histories across partial blocks, ring-buffer flush, 36 layers, and B=1 & B=64 real queries."""
    ids_all = np.load(os.path.join(CACHE, "wiki_test.npy")).reshape(-1)
    assert len(ids_all) >= S + 128

    # Prefill B=1 once up to S_base = 31,997 (partial block: n_coded = 31,997 - 128 + 1 - 4 = 31,866)
    S_base = 31997
    c_ref = make_cache(codec, 1, "stock", max_len=S + 64)
    model(torch.tensor(ids_all[:S_base], device=DEV, dtype=torch.long)[None],
          past_key_values=c_ref, use_cache=True, logits_to_keep=1)

    c_prior = make_cache(codec, 1, "prior_triton", max_len=S + 64)
    c_carbon = make_cache(codec, 1, "carbon_cuda", max_len=S + 64)
    for dst in (c_prior, c_carbon):
        dst.Zp.copy_(c_ref.Zp)
        dst.kx.copy_(c_ref.kx)
        dst.vx.copy_(c_ref.vx)
        dst._seen = c_ref._seen
        dst._row_seen = list(c_ref._row_seen)

    # Step sequentially from 31,997 -> 32,017 (exercises partial blocks AND periodic 16-token _flush_block at 32,004 / 32,020!)
    step_Positions = [31997, 32000, 32004, 32005, 32016]
    traj_errors: dict[str, list[dict[str, Any]]] = {"prior_triton": [], "carbon_cuda": []}
    snap_32k: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None

    for p in range(S_base, 32017):
        if p == S:
            snap_32k = (c_ref.Zp[0].clone(), c_ref.kx[:, 0].clone(), c_ref.vx[:, 0].clone())
        tok_p = torch.tensor([[int(ids_all[p])]], device=DEV, dtype=torch.long)
        out_st = model(tok_p, past_key_values=c_ref, use_cache=True, logits_to_keep=1).logits.float().cpu()
        out_pr = model(tok_p, past_key_values=c_prior, use_cache=True, logits_to_keep=1).logits.float().cpu()
        out_ca = model(tok_p, past_key_values=c_carbon, use_cache=True, logits_to_keep=1).logits.float().cpu()
        if p in step_Positions:
            for name, x in [("prior_triton", out_pr), ("carbon_cuda", out_ca)]:
                d = x - out_st
                traj_errors[name].append({
                    "pos": p,
                    "n_coded": p - codec.window + 1 - codec.sinks,
                    "rel_l2": float(d.norm() / out_st.norm()),
                    "max_abs": float(d.abs().max()),
                    "top1_match": float((x.argmax(-1) == out_st.argmax(-1)).float().mean()),
                })
            assert torch.equal(c_carbon.Zp, c_ref.Zp), f"Zp flush diverged at pos={p}"

    assert snap_32k is not None
    zp_32k, kx_32k, vx_32k = snap_32k
    for c_tmp in (c_ref, c_prior, c_carbon):
        c_tmp.Zp[0].copy_(zp_32k)
        c_tmp.kx[:, 0].copy_(kx_32k)
        c_tmp.vx[:, 0].copy_(vx_32k)

    # At S=32000: 36-layer per-layer attention output audit vs Stock AND vs Exact FP32 Folded Reference
    pos_32k = torch.tensor([S], device=DEV)
    q_tok = torch.tensor([[int(ids_all[S])]], device=DEV, dtype=torch.long)

    def layer_audit_vs_stock_and_fp32(cache_arm: kv.KVBitsCache) -> dict[str, Any]:
        orig_attend = cache_arm.attend
        dec_stock = c_ref.dec
        vs_stock, vs_fp32 = [], []

        def wrapped(l: int, q: torch.Tensor) -> torch.Tensor:
            actual = orig_attend(l, q)
            t_hi = cache_arm._cur_pos - cache_arm.window + 1
            exp_st = dec_stock(q[0, :, 0], codec.layers[l], cache_arm.Zp[0], cache_arm.sinks, t_hi,
                               cache_arm.kx[l, 0], cache_arm.vx[l, 0]).to(q.dtype).view(1, 1, codec.H_q, codec.d)
            exp_fp32 = _exact_fp32_folded(dec_stock, q[0, :, 0], codec.layers[l], cache_arm.Zp[0], cache_arm.sinks, t_hi,
                                          cache_arm.kx[l, 0], cache_arm.vx[l, 0]).to(q.dtype).view(1, 1, codec.H_q, codec.d)
            vs_stock.append(float((actual.float() - exp_st.float()).norm() / exp_st.float().norm()))
            vs_fp32.append(float((actual.float() - exp_fp32.float()).norm() / exp_fp32.float().norm()))
            return actual

        cache_arm.attend = wrapped  # type: ignore[method-assign]
        cache_arm._seen = S
        logits = model(q_tok, past_key_values=cache_arm, cache_position=pos_32k, use_cache=True, logits_to_keep=1).logits.float().cpu()
        del cache_arm.attend
        return {
            "logits": logits,
            "layer_vs_stock_median": float(statistics.median(vs_stock)),
            "layer_vs_stock_max": float(max(vs_stock)),
            "layer_vs_fp32_median": float(statistics.median(vs_fp32)),
            "layer_vs_fp32_max": float(max(vs_fp32)),
        }

    # Also compute Exact FP32 full-model logits at S=32000 on the same query
    orig_ref_attend = c_ref.attend
    def exact_attend(l: int, q: torch.Tensor) -> torch.Tensor:
        t_hi = c_ref._cur_pos - c_ref.window + 1
        return _exact_fp32_folded(c_ref.dec, q[0, :, 0], codec.layers[l], c_ref.Zp[0], c_ref.sinks, t_hi,
                                  c_ref.kx[l, 0], c_ref.vx[l, 0]).to(q.dtype).view(1, 1, codec.H_q, codec.d)
    c_ref.attend = exact_attend  # type: ignore[method-assign]
    c_ref._seen = S
    logits_fp32 = model(q_tok, past_key_values=c_ref, cache_position=pos_32k, use_cache=True, logits_to_keep=1).logits.float().cpu()
    del c_ref.attend

    # Restore exact kx/vx at position S (since step overwrote slot(S))
    for c_tmp in (c_ref, c_prior, c_carbon):
        c_tmp.kx[:, 0].copy_(kx_32k)
        c_tmp.vx[:, 0].copy_(vx_32k)

    aud_stock = layer_audit_vs_stock_and_fp32(c_ref)
    for c_tmp in (c_prior, c_carbon):
        c_tmp.kx[:, 0].copy_(kx_32k)
        c_tmp.vx[:, 0].copy_(vx_32k)
    aud_prior = layer_audit_vs_stock_and_fp32(c_prior)
    aud_carbon = layer_audit_vs_stock_and_fp32(c_carbon)

    layer_summary = {}
    for name, aud in [("stock", aud_stock), ("prior_triton", aud_prior), ("carbon_cuda", aud_carbon)]:
        lg = aud["logits"]
        d_fp = lg - logits_fp32
        d_st = lg - aud_stock["logits"]
        layer_summary[name] = {
            "layer_vs_stock_median": aud["layer_vs_stock_median"],
            "layer_vs_stock_max": aud["layer_vs_stock_max"],
            "layer_vs_fp32_median": aud["layer_vs_fp32_median"],
            "layer_vs_fp32_max": aud["layer_vs_fp32_max"],
            "logits_vs_fp32_rel_l2": float(d_fp.norm() / logits_fp32.norm()),
            "logits_vs_fp32_max_abs": float(d_fp.abs().max()),
            "logits_vs_fp32_top1": float((lg.argmax(-1) == logits_fp32.argmax(-1)).float().mean()),
            "logits_vs_stock_rel_l2": float(d_st.norm() / aud_stock["logits"].norm()),
            "logits_vs_stock_max_abs": float(d_st.abs().max()),
            "logits_vs_stock_top1": float((lg.argmax(-1) == aud_stock["logits"].argmax(-1)).float().mean()),
        }

    del c_ref, c_prior, c_carbon
    gc.collect()
    cuda.empty_cache()

    # Batched B=64 real 32k WikiText history with 64 DISTINCT real continuation token queries!
    B_real = 64
    q64 = torch.tensor(ids_all[S : S + B_real], device=DEV, dtype=torch.long)[:, None]
    real_b64_logits: dict[str, torch.Tensor] = {}
    for arm in ("stock", "prior_triton", "carbon_cuda"):
        cb = make_cache(codec, B_real, arm, max_len=S + 64)
        cb.Zp.copy_(zp_32k[None].expand(B_real, -1, -1))
        cb.kx.copy_(kx_32k[:, None].expand(-1, B_real, -1, -1, -1))
        cb.vx.copy_(vx_32k[:, None].expand(-1, B_real, -1, -1, -1))
        cb._seen = S
        real_b64_logits[arm] = model(q64, past_key_values=cb, cache_position=pos_32k,
                                     use_cache=True, logits_to_keep=1).logits.float().cpu()
        del cb
        gc.collect()
        cuda.empty_cache()

    real_b64_summary = {}
    ref64 = real_b64_logits["stock"]
    for arm in ("prior_triton", "carbon_cuda"):
        d = real_b64_logits[arm] - ref64
        per_row_rel = (d.squeeze(1).norm(dim=-1) / ref64.squeeze(1).norm(dim=-1)).tolist()
        real_b64_summary[arm] = {
            "batch": B_real,
            "rel_l2": float(d.norm() / ref64.norm()),
            "per_query_rel_l2_median": float(statistics.median(per_row_rel)),
            "per_query_rel_l2_max": float(max(per_row_rel)),
            "max_abs": float(d.abs().max()),
            "top1_agreement": float((real_b64_logits[arm].argmax(-1) == ref64.argmax(-1)).float().mean()),
        }

    del zp_32k, kx_32k, vx_32k, real_b64_logits
    gc.collect()
    cuda.empty_cache()
    res = {
        "trajectory_partial_and_flush": traj_errors,
        "b1_32k_layer_and_fp32_audit": layer_summary,
        "b64_real_32k_64queries_vs_stock": real_b64_summary,
    }
    print("real_audit", json.dumps(res), flush=True)
    return res


def run_matched_arm(model: Any, codec: kv.Codec, batch: int, arm: str,
                    reference: list[torch.Tensor] | None) -> tuple[dict[str, Any], list[torch.Tensor]]:
    from scripts import bench_decode as bench

    torch.manual_seed(2026)
    cache = make_cache(codec, batch, arm, max_len=S + 64)
    if batch == 1:
        ids = np.load(os.path.join(CACHE, "wiki_test.npy")).reshape(-1)[:S]
        assert len(ids) == S
        model(torch.tensor(ids, device=DEV, dtype=torch.long)[None], past_key_values=cache,
              use_cache=True, logits_to_keep=1)
    else:
        cache.Zp[:, :S].random_(256)
        cache.kx.normal_(0, 0.5)
        cache.vx.normal_(0, 0.5)

    tok = torch.ones(batch, 1, dtype=torch.long, device=DEV)
    pos = torch.tensor([S], device=DEV)
    outputs: list[torch.Tensor] = []

    def step() -> None:
        cache._seen = S
        outputs[:] = [model(tok, past_key_values=cache, cache_position=pos, use_cache=True, logits_to_keep=1).logits]

    cuda.synchronize()
    cuda.empty_cache()
    cuda.reset_peak_memory_stats()
    dec = cache.dec
    assert dec is not None
    assert (dec.S is None) == (arm != "stock")
    stats: dict[str, Any] = dict(
        batch=batch,
        arm=arm,
        online_mode=dec.online_mode,
        pre=cuda.memory_allocated(),
        splits=dec.splits,
        decoder=sum(x.nbytes for x in vars(dec).values() if torch.is_tensor(x)),
        partial=dec.U.nbytes,
        scores=0 if dec.S is None else dec.S.nbytes,
    )
    print("setup", stats, flush=True)
    replay = bench.graphed(step)
    logits: list[torch.Tensor] = []
    errors: list[list[float]] = []
    for i, token in enumerate((1, 2, 1)):
        tok.fill_(token)
        replay()
        x = outputs[0].cpu().float()
        assert torch.isfinite(x).all()
        logits.append(x)
        if reference is not None:
            delta = x - reference[i]
            errors.append([
                float(delta.norm() / reference[i].norm()),
                float(delta.abs().max()),
                float((x.argmax(-1) == reference[i].argmax(-1)).float().mean()),
            ])
    assert torch.equal(logits[0], logits[2]) and not torch.equal(logits[0], logits[1])
    bench.REPS = 11 if batch == 1 else 7
    times = [float(bench.timed(replay)) for _ in range(2)]
    mean_ms = statistics.mean(times)
    stats.update(
        ms=times,
        mean_ms=mean_ms,
        tok_s=batch * 1000.0 / mean_ms,
        errors=errors,
        peak=cuda.max_memory_allocated(),
        reserved=cuda.max_memory_reserved(),
    )
    print("result", json.dumps(stats), flush=True)
    del replay, outputs, tok, pos, cache
    return stats, logits


def main() -> None:
    batches = [int(x) for x in sys.argv[1:]] or [1, 64, 150, 160]
    out_path = os.environ.get("KVBITS_BENCH_OUT", "docs/online-softmax.json")
    with gpu_lock(), torch.no_grad():
        kv.register_attention()
        codec = kv.Codec.load(os.path.join(CACHE, "heal/sector1536_long_folded.pt"), device=DEV)

        # 1. Single-layer microbenchmark before loading 8 GB model weights
        micro = decoder_microbench(codec)

        # 2. Load Qwen3-4B once for real-history accuracy audit & matched full-decode sweep
        model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.bfloat16, attn_implementation="kvbits"
        ).to(DEV).eval()

        real_audit = real_history_accuracy_audit(model, codec)

        full_decode: list[dict[str, Any]] = []
        for b in batches:
            ref_logits: list[torch.Tensor] | None = None
            arms = ("stock", "prior_triton", "carbon_cuda") if b <= 150 else ("stock", "carbon_cuda")
            for arm in arms:
                gc.collect()
                cuda.empty_cache()
                try:
                    st, lg = run_matched_arm(model, codec, b, arm, ref_logits)
                    full_decode.append(st)
                    if arm == "stock":
                        ref_logits = lg
                    del lg
                except RuntimeError as exc:
                    if not is_oom(exc):
                        raise
                    oom_rec = {"batch": b, "arm": arm, "oom": str(exc)}
                    print("OOM", json.dumps(oom_rec), flush=True)
                    full_decode.append(oom_rec)
                gc.collect()
                cuda.empty_cache()
            del ref_logits
            gc.collect()
            cuda.empty_cache()

        payload = {
            "device": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "model": "Qwen3-4B",
            "codec": "sector1536_long_folded",
            "seq_len": S,
            "microbench": micro,
            "real_history_audit": real_audit,
            "full_decode": full_decode,
        }
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(payload, f, indent=2)
        print(f"WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
