"""Find an adjacent successful batch and OOM for the 32k KVBits decode test."""

import argparse
from functools import cache
import json
import os
from pathlib import Path
import subprocess
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, required=True, help="First batch in the ascending sweep")
    parser.add_argument("--stop", type=int, required=True, help="Largest batch to try (inclusive)")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--online", action="store_true", help="Require the fused CUDA decoder")
    args = parser.parse_args()
    if not 1 <= args.start < args.stop:
        parser.error("require 1 <= start < stop")
    if not os.environ.get("KVBITS_MODEL"):
        parser.error("set KVBITS_MODEL to the local model name")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    def run(batches: range, label: str, probe: bool = True) -> dict:
        path = args.output_dir / f"{label}.json"
        if path.exists():
            raise FileExistsError(path)
        cmd = [
            sys.executable, str(Path(__file__).with_name("bench_batch.py")),
            "--kvbits-only", "--pair", "sector1536_long", "--S", "32000",
            "--batches", ",".join(map(str, batches)), "--output", str(path),
        ]
        if args.online:
            cmd.append("--online")
        if probe:
            cmd.append("--probe")
        subprocess.run(cmd, check=True)
        return json.loads(path.read_text())["kvbits"]

    sweep = run(range(args.start, args.stop + 1), "sweep")
    failed = next((int(b) for b, row in sweep.items() if "oom" in row), None)
    if failed is None or failed == args.start:
        raise RuntimeError("Sweep did not bracket the limit. Expand the range and use a new output directory.")

    # A previous graph can affect allocator state. Find both endpoints again
    # with a fresh process per candidate, then time the successful endpoint.
    @cache
    def fits(batch: int) -> bool:
        rows = run(range(batch, batch + 1), f"isolated-{batch}")
        return "oom" not in rows[str(batch)]

    while failed <= args.stop and fits(failed):
        failed += 1
    if failed > args.stop:
        raise RuntimeError("Increase --stop to find an isolated OOM")
    while failed > args.start and not fits(failed - 1):
        failed -= 1
    if failed <= args.start:
        raise RuntimeError("Decrease --start to find an isolated success")
    largest = failed - 1
    result = run(range(largest, failed), "timed", probe=False)[str(largest)]
    if "oom" in result:
        raise RuntimeError("The timed run did not reproduce the probe")
    print(f"Confirmed B={largest}, OOM at B={failed}: {result}", flush=True)


if __name__ == "__main__":
    main()
