"""Standard RULER-style long-context evaluation suite running through the real drop-in Hugging Face KVBitsCache.

Tasks (all free-running model.generate(), zero teacher forcing):
  - s_niah:  Single needle-in-a-haystack (7-digit passkey hidden at 10 depths)
  - mk_niah: Multi-key NIAH (4 distinct key-value needles scattered across context; retrieve a queried key)
  - mv_niah: Multi-value NIAH (4 values assigned to the same variable across context; retrieve all 4)
  - vt:      Variable tracking (5-hop assignment chain scattered across context; find all variables holding the value)

Works with both instruct models (e.g., Qwen3-4B with enable_thinking=False) and base models.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

if "--model" in sys.argv:
    os.environ["KVBITS_MODEL"] = sys.argv[sys.argv.index("--model") + 1]
os.environ.setdefault("KVBITS_MODEL", "Qwen3-4B")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import kvbits as kvb
from kvbits.common import CACHE, DEV, MODEL, RESULTS, gpu_lock, wiki_tokens

DEPTHS = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
WORDS = ["amber", "cobalt", "quartz", "cedar", "falcon", "velvet", "prism", "granite", "harbor", "maple", "opal", "summit"]
VARS = ["ALPHA", "BRAVO", "CHARLIE", "DELTA", "ECHO", "FOXTROT", "GOLF", "HOTEL", "INDIA", "JULIET"]


def format_prompt(tok, user_text: str, instruct: bool) -> list[int]:  # type: ignore[no-untyped-def]
    if instruct and getattr(tok, "chat_template", None):
        msgs = [{"role": "user", "content": user_text}]
        try:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return tok(s, add_special_tokens=False)["input_ids"]
    return tok(user_text)["input_ids"]


def build_haystack(tok, filler: torch.Tensor, target_len: int, inserts: list[tuple[float, str]],
                   head: str, tail: str, rng: np.random.Generator, instruct: bool) -> torch.Tensor:  # type: ignore[no-untyped-def]
    """Place (depth, text) needles into wikitext-validation filler so total length is ~target_len."""
    ins_toks = [(d, tok(s, add_special_tokens=False)["input_ids"]) for d, s in sorted(inserts)]
    head_t = tok(head, add_special_tokens=False)["input_ids"]
    tail_t = tok(tail, add_special_tokens=False)["input_ids"]
    overhead = len(head_t) + len(tail_t) + sum(len(x) for _, x in ins_toks) + (64 if instruct else 0)
    n_fill = max(64, target_len - overhead)
    start = int(rng.integers(0, len(filler) - n_fill))
    f = filler[start : start + n_fill].tolist()
    parts, last = [head_t], 0
    for d, nt in ins_toks:
        cut = min(n_fill, max(last, int(d * n_fill)))
        parts.append(f[last:cut])
        parts.append(nt)
        last = cut
    parts.append(f[last:])
    parts.append(tail_t)
    body = tok.decode([t for p in parts for t in p], skip_special_tokens=True)
    return torch.tensor(format_prompt(tok, body, instruct), dtype=torch.long)


def make_tasks(tok, filler: torch.Tensor, ctx: int, per_task: int, instruct: bool, seed: int = 42) -> dict[str, list[tuple[torch.Tensor, list[str], int]]]:  # type: ignore[no-untyped-def]
    rng = np.random.default_rng(seed)
    tasks: dict[str, list[tuple[torch.Tensor, list[str], int]]] = {"s_niah": [], "mk_niah": [], "mv_niah": [], "vt": []}

    for i in range(per_task):
        # 1) Single-needle passkey
        d = DEPTHS[i % len(DEPTHS)]
        val = str(int(rng.integers(1_000_000, 9_999_999)))
        ids = build_haystack(
            tok, filler, ctx, [(d, f"\nOne of the special magic numbers is: {val}.\n")],
            "Read the following text carefully and find the special magic number hidden inside it.\n\n",
            "\n\nWhat is the special magic number mentioned in the text? Reply with ONLY the number.",
            rng, instruct,
        )
        tasks["s_niah"].append((ids, [val], 16))

        # 2) Multi-key NIAH (4 keys, query 1)
        keys = rng.choice(WORDS, size=4, replace=False).tolist()
        vals = [str(int(rng.integers(1_000_000, 9_999_999))) for _ in range(4)]
        ds = sorted(rng.uniform(0.05, 0.95, size=4).tolist())
        q_idx = i % 4
        inserts = [(dd, f"\nThe special magic number for {k} is: {v}.\n") for dd, k, v in zip(ds, keys, vals)]
        ids = build_haystack(
            tok, filler, ctx, inserts,
            "Read the following text carefully. Several words have special magic numbers assigned to them.\n\n",
            f"\n\nWhat is the special magic number for {keys[q_idx]}? Reply with ONLY the number.",
            rng, instruct,
        )
        tasks["mk_niah"].append((ids, [vals[q_idx]], 16))

        # 3) Multi-value NIAH (same key assigned 4 values across context; retrieve all 4)
        k_mv = str(rng.choice(WORDS))
        vals_mv = [str(int(rng.integers(100_000, 999_999))) for _ in range(4)]
        ds_mv = sorted(rng.uniform(0.05, 0.95, size=4).tolist())
        inserts_mv = [(dd, f"\nOne of the special magic numbers for {k_mv} is: {v}.\n") for dd, v in zip(ds_mv, vals_mv)]
        ids = build_haystack(
            tok, filler, ctx, inserts_mv,
            f"Read the following text carefully. Multiple special magic numbers are assigned to {k_mv}.\n\n",
            f"\n\nList ALL 4 special magic numbers for {k_mv} mentioned in the text, separated by commas.",
            rng, instruct,
        )
        tasks["mv_niah"].append((ids, vals_mv, 48))

        # 4) Variable tracking (5-hop chain scattered across context)
        vnames = rng.choice(VARS, size=5, replace=False).tolist()
        num = str(int(rng.integers(10_000, 99_999)))
        ds_vt = sorted(rng.uniform(0.05, 0.92, size=5).tolist())
        stmts = [f"\nVAR {vnames[0]} = {num}\n"] + [f"\nVAR {vnames[j]} = VAR {vnames[j - 1]}\n" for j in range(1, 5)]
        ids = build_haystack(
            tok, filler, ctx, list(zip(ds_vt, stmts)),
            "Memorize the variable assignments hidden in the following text.\n\n",
            f"\n\nWhat is the numerical value of VAR {vnames[-1]}? Reply with ONLY the number.",
            rng, instruct,
        )
        tasks["vt"].append((ids, [num], 16))

    return tasks


@torch.no_grad()
def run_eval(arm: str, pair: str, ctx: int, per_task: int, instruct: bool, max_len: int, online: bool = False) -> dict[str, object]:
    kvb.register_attention()
    with gpu_lock():
        tok = AutoTokenizer.from_pretrained(MODEL)
        attn_impl = "kvbits" if arm == "kvbits" else "sdpa"
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation=attn_impl).to(DEV).eval()
        codec = None
        if online:
            codec = kvb.Codec.load(os.path.join(CACHE, "heal", f"{pair}_folded.pt"), device=DEV)
        elif arm == "kvbits":
            sh_path = os.path.join(CACHE, "heal", "frame.pt")
            if not os.path.exists(sh_path):
                sh_path = os.path.join(CACHE, "shared", "online_v4096_calib425984x32768p2_doc8192_decay1_frozen426k_warm.pt")
            h_path = os.path.join(CACHE, "heal", f"{pair}.pt")
            codec = kvb.Codec.from_heal(sh_path, h_path, H_q=model.config.num_attention_heads, device=DEV)
        filler = wiki_tokens("validation", tok)
        tasks = make_tasks(tok, filler, ctx, per_task, instruct)
        scores: dict[str, list[float]] = {}
        samples: dict[str, list[dict[str, object]]] = {}
        t0 = time.time()
        for tname, items in tasks.items():
            sc, smp = [], []
            for ids, golds, max_new in items:
                x = ids[None].to(DEV)
                kw: dict[str, object] = dict(max_new_tokens=max_new, do_sample=False, use_cache=True, pad_token_id=tok.eos_token_id)
                if codec is not None:
                    kw["past_key_values"] = kvb.KVBitsCache(codec, max_len=max(max_len, x.shape[1] + max_new + 64), online=online)
                    if online and kw["past_key_values"].dec.online_mode != "cuda":
                        raise RuntimeError("Fused CUDA decoder unavailable")
                    out = model.generate(x, **kw)
                    gen = tok.decode(out[0, x.shape[1] :], skip_special_tokens=True).strip()
                else:
                    # 4k-chunked prefill for bf16 so 8B models fit 32k prompts on a 24 GB GPU without MLP activation OOM
                    from transformers.cache_utils import DynamicCache
                    pkv = DynamicCache()
                    for i0 in range(0, x.shape[1] - 1, 4096):
                        i1 = min(x.shape[1] - 1, i0 + 4096)
                        model(x[:, i0:i1], past_key_values=pkv, use_cache=True, logits_to_keep=1)
                    kw["past_key_values"] = pkv
                    out = model.generate(x, **kw)
                    gen = tok.decode(out[0, x.shape[1] :], skip_special_tokens=True).strip()
                    del pkv
                del x, out
                if "past_key_values" in kw:
                    del kw["past_key_values"]
                torch.cuda.empty_cache()
                hit = float(np.mean([g in gen for g in golds]))
                sc.append(hit)
                if len(smp) < 3:
                    smp.append({"gold": golds, "got": gen[:120], "score": hit})
            scores[tname] = sc
            samples[tname] = smp
            print(f"[{arm}] ctx={ctx} {tname:8s}: {np.mean(sc) * 100:5.1f}%  (n={len(sc)}, {time.time() - t0:.0f}s)", flush=True)
        summary = {k: round(float(np.mean(v)), 4) for k, v in scores.items()}
        summary["mean"] = round(float(np.mean(list(summary.values()))), 4)
        print(f"[{arm}] OVERALL mean={summary['mean'] * 100:.1f}%", flush=True)
    return {"model": os.environ["KVBITS_MODEL"], "arm": arm, "pair": pair, "ctx": ctx, "per_task": per_task, "summary": summary, "scores": scores, "samples": samples}


def main() -> None:
    a = argparse.ArgumentParser()
    a.add_argument("--model", default="")
    a.add_argument("--arm", choices=["bf16", "kvbits"], required=True)
    a.add_argument("--pair", default="")
    a.add_argument("--ctx", type=int, default=32_000)
    a.add_argument("--per-task", type=int, default=10)
    a.add_argument("--max-len", type=int, default=32_768)
    a.add_argument("--base", action="store_true", help="do not use chat template")
    a.add_argument("--tag", default="")
    a.add_argument("--online", action="store_true", help="Require the fused CUDA decoder")
    o = a.parse_args()
    if o.online:
        if o.arm != "kvbits":
            a.error("--online requires --arm kvbits")
        o.tag = "online" + ("_" + o.tag if o.tag else "")
    res = run_eval(o.arm, o.pair, o.ctx, o.per_task, not o.base, o.max_len, o.online)
    os.makedirs(RESULTS, exist_ok=True)
    name = f"ruler_{o.arm}" + (f"_{o.pair}" if o.pair else "") + f"_ctx{o.ctx}" + (f"_{o.tag}" if o.tag else "")
    with open(os.path.join(RESULTS, f"{name}.json"), "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
