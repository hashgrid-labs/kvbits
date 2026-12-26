"""Clean unified CLI for kvbits: fold, generate, train, eval-ruler, eval-longbench, bench-batch."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time


def _run(script: str, extra: list[str], model: str | None = None) -> int:
    env = os.environ.copy()
    if model:
        env["KVBITS_MODEL"] = model
    pkg_dir = os.path.dirname(os.path.abspath(__file__))
    repo_dir = os.path.dirname(pkg_dir)
    target = os.path.join(pkg_dir, script) if os.path.exists(os.path.join(pkg_dir, script)) else os.path.join(repo_dir, "scripts", script)
    env["PYTHONPATH"] = repo_dir + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return subprocess.call([sys.executable, target, *extra], env=env)


def cmd_fold(args: argparse.Namespace) -> int:
    os.environ["KVBITS_MODEL"] = args.model
    import torch
    from transformers import AutoConfig
    import kvbits as kvb
    from kvbits.common import CACHE, MODEL

    cfg = AutoConfig.from_pretrained(MODEL)
    sh_path = args.shared or os.path.join(CACHE, "heal", "frame.pt")
    if not os.path.exists(sh_path):
        sh_path = os.path.join(CACHE, "shared", "online_v4096_calib425984x32768p2_doc8192_decay1_frozen426k_warm.pt")
    h_path = os.path.join(CACHE, "heal", f"{args.pair}.pt")
    out_path = args.out or os.path.join(CACHE, "heal", f"{args.pair}_folded.pt")
    codec = kvb.Codec.from_heal(sh_path, h_path, H_q=cfg.num_attention_heads, device="cpu")
    codec.save(out_path)
    mb = os.path.getsize(out_path) / 1e6
    print(f"Saved folded codec -> {out_path} ({mb:.1f} MB, r={codec.r}, r_layer={codec.r_layer}, g={codec.g}, L={codec.levels})")
    return 0


def cmd_generate(args: argparse.Namespace) -> int:
    os.environ["KVBITS_MODEL"] = args.model
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import kvbits as kvb
    from kvbits.common import CACHE, DEV, MODEL

    kvb.register_attention()
    codec_path = args.codec or os.path.join(CACHE, "heal", f"{args.pair}_folded.pt")
    tok = AutoTokenizer.from_pretrained(MODEL)
    codec = kvb.Codec.load(codec_path, device=DEV)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="kvbits").to(DEV).eval()
    text = open(args.prompt_file).read() if args.prompt_file else args.prompt
    if not args.raw and getattr(tok, "chat_template", None):
        try:
            text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt")["input_ids"].to(DEV)
    use_online = not getattr(args, "two_pass", False)
    cache = kvb.KVBitsCache(codec, max_len=max(args.max_len, ids.shape[1] + args.max_new_tokens + 64), online=use_online)
    if args.online and (cache.dec is None or cache.dec.online_mode != "cuda"):
        raise RuntimeError("Fused CUDA decoder unavailable")
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=args.max_new_tokens, do_sample=False, past_key_values=cache, use_cache=True, pad_token_id=tok.eos_token_id)
    torch.cuda.synchronize()
    dt = time.time() - t0
    gen = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True)
    print(gen)
    print(f"\n[kvbits: prompt={ids.shape[1]} tok, gen={out.shape[1] - ids.shape[1]} tok, {dt:.2f}s, vram={torch.cuda.memory_allocated()/1e9:.2f} GB]", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="kvbits", description="Cross-layer int4 KV-cache compression CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fold", help="Fold a heal.py checkpoint into a single runtime codec .pt file")
    pf.add_argument("--model", default="Qwen3-4B")
    pf.add_argument("--pair", default="sector1536_long")
    pf.add_argument("--shared", default="")
    pf.add_argument("--out", default="")
    pf.set_defaults(fn=cmd_fold)

    pg = sub.add_parser("generate", help="Run drop-in Hugging Face generation with KVBitsCache")
    pg.add_argument("--model", default="Qwen3-4B")
    pg.add_argument("--pair", default="sector1536_long")
    pg.add_argument("--codec", default="")
    pg.add_argument("--prompt", default="Explain how rotary positional embeddings work in three sentences.")
    pg.add_argument("--prompt-file", default="")
    pg.add_argument("--max-new-tokens", type=int, default=128)
    pg.add_argument("--max-len", type=int, default=32768)
    pg.add_argument("--online", action="store_true", help="Require the fused CUDA decoder")
    pg.add_argument("--two-pass", action="store_true", help="Use the two-pass Triton decoder")
    pg.add_argument("--raw", action="store_true")
    pg.set_defaults(fn=cmd_generate)

    for name, script in [
        ("train", "heal.py"),
        ("eval-ruler", "eval_suite.py"),
        ("eval-longbench", "eval_longbench.py"),
        ("bench-batch", "bench_batch.py"),
        ("bench-decode", "bench_decode.py"),
    ]:
        ps = sub.add_parser(name, help=f"Forward arguments to {script}")
        ps.set_defaults(script=script)

    args, rest = p.parse_known_args(argv)
    if hasattr(args, "fn"):
        sys.exit(args.fn(args))
    if args.cmd == "train":
        rest = ["train", *rest]
    sys.exit(_run(args.script, rest))


if __name__ == "__main__":
    main()
