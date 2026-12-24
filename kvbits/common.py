import contextlib
import fcntl
import json
import os
import time
import types
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM, apply_rotary_pos_emb, rotate_half

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOWNLOADS = os.path.expanduser("~/kvbits-downloads")
MODEL_NAME = os.environ.get("KVBITS_MODEL", "Qwen3-4B")
_LOCAL_MODEL = os.path.join(DOWNLOADS, MODEL_NAME)
MODEL = _LOCAL_MODEL if os.path.exists(_LOCAL_MODEL) else MODEL_NAME
WIKI = os.path.join(DOWNLOADS, "wikitext", "wikitext-2-raw-v1")
_SUB = MODEL_NAME.rstrip("/").split("/")[-1]
RESULTS = os.path.join(HERE, "results", _SUB)
CACHE = os.path.join(HERE, "cache", _SUB)
GPU_LOCK = "/tmp/kvbits-gpu.lock"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


_held = [0]


@contextlib.contextmanager
def gpu_lock(shared: bool = False) -> Iterator[float]:
    # why: the L4 is shared with the bitsdpa and bitquant sessions; every GPU job holds this flock, a few minutes at a time; reentrant, since a second flock from this process would wait on itself; shared lets the shards of one job run side by side while still excluding every other job
    if _held[0]:
        _held[0] += 1
        try:
            yield time.time()
        finally:
            _held[0] -= 1
        return
    with open(GPU_LOCK, "w") as f:
        t = time.time()
        # why: a process waiting for the lock still holds its allocator's cached GPU memory, which can leave the lock's holder unable to
        # allocate (two kvbits jobs deadlocked that way); waiting processes give it back first
        if torch.cuda.is_initialized():
            torch.cuda.empty_cache()
        fcntl.flock(f, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        if time.time() - t > 1:
            print(f"waited {time.time() - t:.0f}s for the GPU", flush=True)
        _held[0] = 1
        try:
            yield time.time()
        finally:
            _held[0] = 0
            fcntl.flock(f, fcntl.LOCK_UN)


def load_model() -> tuple[Qwen2ForCausalLM, PreTrainedTokenizerBase]:
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False)
    for attempt in range(60):
        # why: the flock orders GPU work, not memory; another session's process may hold the memory between its locked stretches
        try:
            model = model.to(DEV)
            break
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print("GPU memory full, retrying in 30s", flush=True)
            time.sleep(30)
    install(model)
    return model, tok


def wiki_tokens(split: str, tok: PreTrainedTokenizerBase) -> torch.Tensor:
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"wiki_{split}.npy")
    if not os.path.exists(path):
        pq_path = os.path.join(WIKI, f"{split}-00000-of-00001.parquet")
        if os.path.exists(pq_path):
            import pyarrow.parquet as pq

            rows = pq.read_table(pq_path).column("text").to_pylist()
        else:
            from datasets import load_dataset

            rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=split)["text"]
        text = "\n\n".join(rows)
        np.save(path, np.array(tok(text)["input_ids"], dtype=np.int32))
    return torch.from_numpy(np.load(path).astype(np.int64))


def arxiv_tokens(tok: PreTrainedTokenizerBase, n: int) -> torch.Tensor:
    """Tokenize n tokens of arXiv abstracts (title + abstract) from local cache or Hugging Face datasets."""
    import gzip

    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"arxiv_{n}.npy")
    if not os.path.exists(path):
        local_gz = os.path.expanduser(
            "~/.cache/huggingface/hub/datasets--gfissore--arxiv-abstracts-2021/"
            "snapshots/e4c5fbd4dec8e46a5dc869216fe1c94cc585757a/arxiv-abstracts.jsonl.gz"
        )
        ids: list[int] = []
        if os.path.exists(local_gz):
            for line in gzip.open(local_gz, "rt"):
                r = json.loads(line)
                ids += tok(r["title"].strip() + "\n\n" + " ".join(r["abstract"].split()) + "\n\n")["input_ids"]
                if len(ids) >= n:
                    break
        else:
            from datasets import load_dataset

            for r in load_dataset("gfissore/arxiv-abstracts-2021", split="train", streaming=True):
                ids += tok(r["title"].strip() + "\n\n" + " ".join(r["abstract"].split()) + "\n\n")["input_ids"]
                if len(ids) >= n:
                    break
        np.save(path, np.array(ids[:n], dtype=np.int32))
    return torch.from_numpy(np.load(path).astype(np.int64))


class Stop(Exception):
    pass


@dataclass
class AttnState:
    codec: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]] | None = None
    capture: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], None] | None = None
    probe: Callable[[int, torch.Tensor, torch.Tensor], None] | None = None
    stop: bool = False
    step: Callable[[int, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None
    extra: dict[str, object] = field(default_factory=dict)


def install(model: Qwen2ForCausalLM) -> None:
    for layer in model.model.layers:
        a = layer.self_attn
        a.kv = AttnState()
        a._orig_forward = a.forward
        a.forward = types.MethodType(attn_forward, a)


def states(model: Qwen2ForCausalLM) -> list[AttnState]:
    return [layer.self_attn.kv for layer in model.model.layers]


def reset(model: Qwen2ForCausalLM) -> None:
    for layer in model.model.layers:
        layer.self_attn.kv = AttnState()


def attn_forward(self, hidden_states, position_embeddings, attention_mask=None, past_key_values=None, cache_position=None, **kw):  # type: ignore[no-untyped-def]
    # why: the simulation path sees post-RoPE q, k and v of a full causal sequence (no padding, no cache); generation keeps HF's path
    st: AttnState = self.kv
    # why: generation keeps HF's path; every full-sequence forward takes this one, exact or not (HF's own path was 2x slower at 8k tokens)
    if past_key_values is not None:
        return self._orig_forward(hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask, past_key_values=past_key_values, cache_position=cache_position, **kw)
    b, s, _ = hidden_states.shape
    shape = (b, s, -1, self.head_dim)
    q = self.q_proj(hidden_states).view(shape)
    k = self.k_proj(hidden_states).view(shape)
    if hasattr(self, "q_norm"):
        # why: Qwen3's per-head RMSNorm of queries and keys, before RoPE
        q, k = self.q_norm(q), self.k_norm(k)
    q, k = q.transpose(1, 2), k.transpose(1, 2)
    v = self.v_proj(hidden_states).view(shape).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    if st.capture is not None:
        st.capture(self.layer_idx, q, k, v)
    if st.stop:
        raise Stop
    if st.step is not None:
        # why: one generated token whose cache is the caller's own (genrun): its new q, k, v in, its heads' outputs back
        return self.o_proj(st.step(self.layer_idx, q, k, v).reshape(b, s, -1).to(hidden_states.dtype)), None
    kh, vh = st.codec(k, v) if st.codec is not None else (k, v)
    window = getattr(st.codec, "window", 0)
    if window:
        o = window_attention(q, kh, vh, k, v, window, getattr(st.codec, "old_upto", None), getattr(st.codec, "old_recent", None))
    else:
        o = F.scaled_dot_product_attention(q, kh, vh, is_causal=True, enable_gqa=True)
    if st.probe is not None:
        st.probe(self.layer_idx, o, F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True))
    o = o.transpose(1, 2).reshape(b, s, -1)
    return self.o_proj(o), None


_FLEX = torch.compile(flex_attention)


def window_attention(q: torch.Tensor, kh: torch.Tensor, vh: torch.Tensor, k: torch.Tensor, v: torch.Tensor, window: int, old_upto: int | None = None, old_recent: int | None = None) -> torch.Tensor:
    # why: each query sees decoded keys and values more than `window` back and exact ones within it: [decoded | exact] side by side under
    # one block-sparse mask (FlexAttention), which skips the masked blocks. A dense bool mask forced SDPA onto a kernel that forms every
    # score: 3.4x slower at 32k tokens
    return _FLEX(q, torch.cat([kh, k], 2), torch.cat([vh, v], 2), block_mask=window_block_mask(q.shape[2], window, q.device, old_upto, old_recent), enable_gqa=True)


def window_block_mask(s: int, window: int, dev: torch.device, old_upto: int | None = None, old_recent: int | None = None,
                      cache: dict[tuple[int, int, int | None, int | None], BlockMask] = {}) -> BlockMask:
    # why: eviction (e.g. StreamingLLM): with old_upto set, the old half keeps only positions j < old_upto and, with old_recent, the
    # why: last old_recent (j > i - old_recent); the rest is dropped, not zeroed
    key = (s, window, old_upto, old_recent)
    if key not in cache:
        upto = s if old_upto is None else old_upto
        recent = 0 if old_recent is None else old_recent

        def mask(b: torch.Tensor, h: torch.Tensor, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
            exact = j >= s
            return (~exact & (j <= i - window) & ((j < upto) | (j > i - recent))) | (exact & (j - s <= i) & (j - s > i - window))

        cache[key] = create_block_mask(mask, None, None, s, 2 * s, device=dev, _compile=True)
    return cache[key]


def rope_at(model: Qwen2ForCausalLM, x: torch.Tensor, pos: torch.Tensor, table: dict[str, torch.Tensor] = {}) -> torch.Tensor:
    # why: Gaussian samples get RoPE at a random position each; x [N, H, d], pos [N]
    key = "cs"
    if key not in table:
        p = torch.arange(32768, device=DEV)[None]
        cos, sin = model.model.rotary_emb(torch.zeros(1, device=DEV, dtype=torch.float32), p)
        table[key] = torch.stack([cos[0], sin[0]]).float()
    cos, sin = table[key][0][pos][:, None], table[key][1][pos][:, None]
    return x * cos + rotate_half(x) * sin


@torch.no_grad()
def nll(model: Qwen2ForCausalLM, ids: torch.Tensor, chunk: int = 512) -> torch.Tensor:
    h = model.model(input_ids=ids, use_cache=False).last_hidden_state
    out = []
    for i in range(0, ids.shape[1] - 1, chunk):
        j = min(ids.shape[1] - 1, i + chunk)
        logits = model.lm_head(h[:, i:j]).float()
        out.append(F.cross_entropy(logits.flatten(0, 1), ids[:, i + 1 : j + 1].flatten(), reduction="none").view(ids.shape[0], -1))
    return torch.cat(out, 1)


@torch.no_grad()
def perplexity(model: Qwen2ForCausalLM, tokens: torch.Tensor, ctx: int = 2048, windows: int = 64, batch: int = 4) -> float:
    w = tokens[: ctx * windows].view(windows, ctx).to(DEV)
    tot = 0.0
    for i in range(0, windows, batch):
        tot += float(nll(model, w[i : i + batch]).sum())
    return float(np.exp(tot / (windows * (ctx - 1))))


def needle_batch(tok: PreTrainedTokenizerBase, filler: torch.Tensor, ctx: int, depths: list[float], keys: int, seed: int = 0) -> tuple[torch.Tensor, int]:
    # why: passkey retrieval (Mohtashami & Jaggi 2023) with real-text filler; all rows have one length, the 5-digit answer is the last 5 tokens
    rng = np.random.default_rng(seed)
    head = tok("There is an important pass key hidden inside a lot of irrelevant text. Find it and memorize it. I will quiz you about it.\n\n")["input_ids"]
    tail = tok("\n\nWhat is the pass key? The pass key is")["input_ids"]
    rows = []
    for d in depths:
        for _ in range(keys):
            key = "".join(str(x) for x in rng.integers(0, 10, 5))
            needle = tok(f" The pass key is {key}. Remember it. {key} is the pass key. ")["input_ids"]
            ans = tok(" " + key)["input_ids"]
            n_fill = ctx - len(head) - len(tail) - len(needle) - len(ans)
            start = int(rng.integers(0, len(filler) - n_fill))
            f = filler[start : start + n_fill].tolist()
            cut = int(d * n_fill)
            rows.append(head + f[:cut] + needle + f[cut:] + tail + ans)
    n_ans = len(tok(" 12345")["input_ids"])
    return torch.tensor(rows), n_ans


@torch.no_grad()
def needle(model: Qwen2ForCausalLM, tok: PreTrainedTokenizerBase, filler: torch.Tensor, ctx: int, depths: list[float] | None = None, keys: int = 8, batch: int = 2) -> dict[str, object]:
    depths = depths or [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    rows, n_ans = needle_batch(tok, filler, ctx, depths, keys)
    ok = []
    for i in range(0, len(rows), batch):
        ids = rows[i : i + batch].to(DEV)
        # why: only the key's digits are scored (teacher-forced after the leading space); a model may format the answer its own way
        # (Qwen3-0.6B-Base writes " **86523**", so requiring the space token too scored a model that retrieves every key at 0)
        nd = len(tok("12345")["input_ids"])
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, -nd - 1 : -1]
        pred = model.lm_head(h).argmax(-1)
        ok += (pred == ids[:, -nd:]).all(1).tolist()
    by_depth = np.array(ok, dtype=float).reshape(len(depths), keys).mean(1)
    return {"acc": float(np.mean(ok)), "by_depth": [round(float(x), 2) for x in by_depth]}


def recall_rows(filler: torch.Tensor, ctx: int, seg: int = 32, per_depth: int = 8, seed: int = 0) -> tuple[torch.Tensor, list[float]]:
    # why: the copy test's sequences: a segment of seg tokens drawn at random from the filler, placed at a depth of real-text filler and
    # repeated at the end (the last seg tokens); rows are depth-major, per_depth each
    rng = np.random.default_rng(seed)
    depths = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    n_fill = ctx - 2 * seg
    rows = []
    for d in depths:
        for _ in range(per_depth):
            s = filler[torch.from_numpy(rng.integers(0, len(filler), seg))]
            start = int(rng.integers(0, len(filler) - n_fill))
            f = filler[start : start + n_fill]
            cut = int(d * n_fill)
            rows.append(torch.cat([f[:cut], s, f[cut:], s]))
    return torch.stack(rows), depths


def recall_pairs(filler: torch.Tensor, ctx: int, seg: int, per_depth: int, source: torch.Tensor, lo: int, hi: int, seed: int = 0) -> tuple[dict[str, tuple[torch.Tensor, torch.Tensor]], list[float], list[int]]:
    """Why: the copy test twice on the same filler and cut: R, recall_rows' random segment (the same rng calls, so the same rows), and N,
    seg consecutive tokens of natural text from source[lo:hi], a range held out of every calibration. Each comes with a control row whose
    first copy is another segment of the same kind, so nothing in it can be retrieved: (code - exact) / (control - exact) in target NLL is
    the share of what retrieval buys that the code loses. Returns {kind: (rows, controls)}, the depths and each row's cut."""
    rng, rng2 = np.random.default_rng(seed), np.random.default_rng(seed + 1)
    depths = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95]
    n_fill = ctx - 2 * seg
    out: dict[str, tuple[list[torch.Tensor], list[torch.Tensor]]] = {"R": ([], []), "N": ([], [])}
    cuts = []
    for d in depths:
        for _ in range(per_depth):
            s = filler[torch.from_numpy(rng.integers(0, len(filler), seg))]
            start = int(rng.integers(0, len(filler) - n_fill))
            f = filler[start : start + n_fill]
            cut = int(d * n_fill)
            s2 = filler[torch.from_numpy(rng2.integers(0, len(filler), seg))]
            o, o2 = int(rng2.integers(lo, hi - seg)), int(rng2.integers(lo, hi - seg))
            for k, (a, b) in {"R": (s, s2), "N": (source[o : o + seg], source[o2 : o2 + seg])}.items():
                out[k][0].append(torch.cat([f[:cut], a, f[cut:], a]))
                out[k][1].append(torch.cat([f[:cut], b, f[cut:], a]))
            cuts.append(cut)
    return {k: (torch.stack(r), torch.stack(c)) for k, (r, c) in out.items()}, depths, cuts


@torch.no_grad()
def recall(model: Qwen2ForCausalLM, filler: torch.Tensor, ctx: int, seg: int = 32, cue: int = 4, per_depth: int = 8, batch: int = 2, seed: int = 0) -> dict[str, object]:
    """Why: long-range retrieval that base models do without instructions (Qwen3-0.6B-Base scores ~0 on passkey): a segment of seg
    tokens drawn at random from the filler is placed at a depth of real-text filler and repeated at the end; after the first cue
    tokens of the repeat, an induction head can only predict the rest by finding the first copy. Score: argmax accuracy on those."""
    ids_all, depths = recall_rows(filler, ctx, seg, per_depth, seed)
    acc = []
    for i in range(0, len(ids_all), batch):
        ids = ids_all[i : i + batch].to(DEV)
        h = model.model(input_ids=ids, use_cache=False).last_hidden_state[:, ctx - seg + cue - 1 : ctx - 1]
        acc += (model.lm_head(h).argmax(-1) == ids[:, ctx - seg + cue :]).float().mean(1).tolist()
    by = np.array(acc).reshape(len(depths), per_depth).mean(1)
    return {"acc": float(np.mean(acc)), "by_depth": [round(float(x), 2) for x in by]}


def save(name: str, row: dict[str, object]) -> None:
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, f"{name}.json"), "w") as f:
        json.dump(row, f, indent=1)
    print(json.dumps({k: v for k, v in row.items() if k not in ("layers", "probe")}), flush=True)
