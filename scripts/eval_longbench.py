"""Official LongBench evaluation for bf16 vs drop-in KVBitsCache (`kvbits.py`).

Uses the official THUDM/LongBench prompt templates and scoring functions (token F1,
ROUGE-L, passage retrieval EM, and code edit similarity) with middle truncation.
"""

from __future__ import annotations

import argparse
import collections
import difflib
import json
import os
import re
import string
import sys
import time

if "--model" in sys.argv:
    os.environ["KVBITS_MODEL"] = sys.argv[sys.argv.index("--model") + 1]
os.environ.setdefault("KVBITS_MODEL", "Qwen3-4B")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import Cache, CacheLayerMixin
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

import kvbits as kvb
from kvbits.common import CACHE, DEV, MODEL, RESULTS, gpu_lock

LONGBENCH_DIR = os.path.expanduser("~/kvbits-downloads/longbench/data")

# Official THUDM/LongBench prompt templates and max_gen lengths
PROMPTS: dict[str, tuple[str, int, str, bool]] = {
    # task: (template, max_gen, metric, use_chat)
    "qasper": (
        "You are given a scientific article and a question. Answer the question as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on the above article as concisely as you can, using a single phrase or sentence if possible. If the question cannot be answered based on the information in the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:",
        128, "f1", True,
    ),
    "multifieldqa_en": (
        "Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        64, "f1", True,
    ),
    "hotpotqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        32, "f1", True,
    ),
    "2wikimqa": (
        "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
        32, "f1", True,
    ),
    "triviaqa": (
        "Answer the question based on the given passage. Only give me the answer and do not output any other words. The following are some examples.\n\n{context}\n\n{input}",
        32, "f1", False,
    ),
    "passage_retrieval_en": (
        "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract.\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\nThe answer is:",
        32, "retrieval", True,
    ),
    "gov_report": (
        "You are given a report by a government agency. Write a one-page summary of the report.\n\nReport:\n{context}\n\nNow, write a one-page summary of the report.\n\nSummary:",
        256, "rouge_l", True,
    ),
    "lcc": (
        "Please complete the code given below. \n{context}Next line of code:\n",
        64, "code_sim", False,
    ),
    "repobench-p": (
        "Please complete the code given below. \n{context}{input}Next line of code:\n",
        64, "code_sim", False,
    ),
}

DEFAULT_TASKS = ["qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "triviaqa", "passage_retrieval_en", "gov_report", "lcc"]


def _normalize(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred: str, gold: str) -> float:
    pt, gt = _normalize(pred).split(), _normalize(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = sum((collections.Counter(pt) & collections.Counter(gt)).values())
    if common == 0:
        return 0.0
    p, r = common / len(pt), common / len(gt)
    return 2 * p * r / (p + r)


def rouge_l(pred: str, gold: str) -> float:
    pt, gt = _normalize(pred).split(), _normalize(gold).split()
    if not pt or not gt:
        return 0.0
    # Standard token-level LCS F1 (matches official LongBench rouge-l)
    m, n = len(pt), len(gt)
    dp = [0] * (n + 1)
    for w in pt:
        prev = 0
        for j in range(1, n + 1):
            cur = dp[j]
            dp[j] = prev + 1 if w == gt[j - 1] else (dp[j] if dp[j] >= dp[j - 1] else dp[j - 1])
            prev = cur
    lcs = dp[n]
    if lcs == 0:
        return 0.0
    p, r = lcs / m, lcs / n
    return 2 * p * r / (p + r)


def retrieval_em(pred: str, gold: str) -> float:
    pat = r"Paragraph (\d+)"
    gm = re.findall(pat, gold)
    if not gm:
        return 0.0
    gnum = gm[0]
    pm = re.findall(r"\d+", pred)
    if not pm:
        return 0.0
    return float(sum(1 for x in pm if x == gnum) / len(pm))


def code_sim(pred: str, gold: str) -> float:
    lines = [ln.lstrip() for ln in pred.splitlines() if ln.lstrip() and not ln.lstrip().startswith(("#", "//", "/*"))]
    line = lines[0] if lines else pred.strip()
    return difflib.SequenceMatcher(None, line, gold.strip()).ratio()


def score_sample(task: str, pred: str, answers: list[str], metric: str) -> float:
    if task in ("triviaqa",):
        pred = pred.lstrip("\n").split("\n")[0]
    fn = {"f1": qa_f1, "rouge_l": rouge_l, "retrieval": retrieval_em, "code_sim": code_sim}[metric]
    return max(fn(pred, a) for a in answers)


def build_prompt_ids(tok, task: str, row: dict, max_prompt: int) -> torch.Tensor:  # type: ignore[no-untyped-def]
    tmpl, _, _, use_chat = PROMPTS[task]
    text = tmpl.format(context=row["context"], input=row.get("input", ""))
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) > max_prompt:
        half = max_prompt // 2
        ids = ids[:half] + ids[-half:]
        text = tok.decode(ids, skip_special_tokens=True)
    if use_chat and getattr(tok, "chat_template", None):
        try:
            text = tok.apply_chat_template(
                [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False,
            )
        except TypeError:
            text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    out = tok.encode(text, add_special_tokens=not use_chat)
    if len(out) > max_prompt + 64:
        half = max_prompt // 2
        out = out[:half] + out[-half:]
    return torch.tensor([out], dtype=torch.long)


def _kivi2_quant_k(k: torch.Tensor, g: int = 32) -> torch.Tensor:
    """KIVI 2-bit per-channel key quantization over groups of g=32 tokens. k: [1, H, n, d]."""
    b, h, n, d = k.shape
    m = (n // g) * g
    if m == 0:
        return k
    x = k[:, :, :m].float().view(b, h, m // g, g, d)
    lo = x.amin(dim=3, keepdim=True).half().float()
    hi = x.amax(dim=3, keepdim=True).half().float()
    sc = ((hi - lo) / 3.0).clamp_min(1e-6).half().float()
    q = ((x - lo) / sc).round().clamp(0, 3)
    out = (q * sc + lo).view(b, h, m, d).to(k.dtype)
    return torch.cat([out, k[:, :, m:]], 2) if m < n else out


def _kivi2_quant_v(v: torch.Tensor, g: int = 32) -> torch.Tensor:
    """KIVI 2-bit per-token value quantization over groups of g=32 channels. v: [1, H, n, d]."""
    b, h, n, d = v.shape
    x = v.float().view(b, h, n, d // g, g)
    lo = x.amin(dim=-1, keepdim=True).half().float()
    hi = x.amax(dim=-1, keepdim=True).half().float()
    sc = ((hi - lo) / 3.0).clamp_min(1e-6).half().float()
    q = ((x - lo) / sc).round().clamp(0, 3)
    return (q * sc + lo).view(b, h, n, d).to(v.dtype)


class _BaselineLayer(CacheLayerMixin):
    """Hugging Face Cache layer for StreamingLLM (sinks + recent window) or KIVI-2 (exact sinks+window, 2-bit old)."""

    def __init__(self, mode: str, sinks: int = 4, window: int = 128) -> None:
        super().__init__()
        self.mode, self.sinks, self.window = mode, sinks, window
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self._seen = 0
        self.is_initialized = True

    def lazy_initialization(self, k: torch.Tensor) -> None:
        pass

    def update(self, k: torch.Tensor, v: torch.Tensor, cache_kwargs=None):  # type: ignore[no-untyped-def]
        q_len = k.shape[2]
        if self.k is None:
            self._seen = q_len
            if self.mode == "streaming":
                if q_len <= self.sinks + self.window:
                    self.k, self.v = k, v
                else:
                    self.k = torch.cat([k[:, :, : self.sinks], k[:, :, -self.window :]], 2)
                    self.v = torch.cat([v[:, :, : self.sinks], v[:, :, -self.window :]], 2)
                return k, v
            # kivi2: quantize [sinks : q_len - window] in exact KIVI-2 per-channel K / per-token V format
            if q_len > self.sinks + self.window:
                mid_k = _kivi2_quant_k(k[:, :, self.sinks : q_len - self.window])
                mid_v = _kivi2_quant_v(v[:, :, self.sinks : q_len - self.window])
                self.k = torch.cat([k[:, :, : self.sinks], mid_k, k[:, :, -self.window :]], 2)
                self.v = torch.cat([v[:, :, : self.sinks], mid_v, v[:, :, -self.window :]], 2)
            else:
                self.k, self.v = k, v
            return k, v
        self._seen += q_len
        self.k = torch.cat([self.k, k], 2)
        self.v = torch.cat([self.v, v], 2)
        if self.mode == "streaming" and self.k.shape[2] > self.sinks + self.window:
            self.k = torch.cat([self.k[:, :, : self.sinks], self.k[:, :, -self.window :]], 2)
            self.v = torch.cat([self.v[:, :, : self.sinks], self.v[:, :, -self.window :]], 2)
        return self.k, self.v

    def get_seq_length(self, cp=None) -> int:  # type: ignore[no-untyped-def]
        return self._seen

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, cp: torch.Tensor) -> tuple[int, int]:
        kv_len = (self.k.shape[2] if self.k is not None else 0) + cp.shape[0]
        return kv_len, 0


def make_baseline_cache(n_layers: int, mode: str, sinks: int = 4, window: int = 444) -> Cache:
    return Cache(layers=[_BaselineLayer(mode, sinks=sinks, window=window) for _ in range(n_layers)])


class _SnapKVPrefillRef:
    """Carries the prefill K tensor + owning _SnapKVLayer into snapkv_attention_forward without monkey-patching models."""

    def __init__(self, layer: "_SnapKVLayer", k: torch.Tensor) -> None:
        self.layer = layer
        self.k = k


class _SnapKVLayer(CacheLayerMixin):
    """Exact textbook SnapKV (Li et al., NeurIPS 2024) per-KV-head prefill eviction cache."""

    def __init__(self, capacity: int = 448, obs_window: int = 32, kernel_size: int = 7) -> None:
        super().__init__()
        self.capacity = capacity
        self.obs_window = obs_window
        self.kernel_size = kernel_size
        self.k: torch.Tensor | None = None
        self.v: torch.Tensor | None = None
        self._seen = 0
        self.is_initialized = True

    def lazy_initialization(self, k: torch.Tensor) -> None:
        pass

    def compress(self, query: torch.Tensor, k: torch.Tensor, v: torch.Tensor, scaling: float) -> None:
        # query: [B, H_q, S, d], k/v: [B, H_kv, S, d]
        B, H_q, S, d = query.shape
        H_kv = k.shape[1]
        if S <= self.capacity:
            self.k, self.v = k, v
            return
        w = min(self.obs_window, self.capacity - 1, S - 1)
        k_keep = self.capacity - w
        g = H_q // H_kv
        q_obs = query[:, :, -w:, :].float().view(B, H_kv, g, w, d)
        kf = k.float()  # [B, H_kv, S, d]
        logits = torch.einsum("bhgwd,bhsd->bhgws", q_obs, kf) * scaling
        # Exact causal mask on the w x w observation tail
        causal = torch.triu(torch.ones(w, w, device=query.device, dtype=torch.bool), diagonal=1)
        logits[:, :, :, :, -w:].masked_fill_(causal, float("-inf"))
        attn = torch.softmax(logits, dim=-1)  # [B, H_kv, g, w, S]
        # Aggregate attention from observation window to prefix [0 : S - w) across obs tokens and GQA query heads
        vote = attn[:, :, :, :, :-w].sum(dim=3).mean(dim=2)  # [B, H_kv, S - w]
        if self.kernel_size > 1 and vote.shape[-1] >= self.kernel_size:
            vote = F.avg_pool1d(vote, kernel_size=self.kernel_size, stride=1, padding=self.kernel_size // 2)
            vote = vote[:, :, : S - w]
        topk = vote.topk(k_keep, dim=-1).indices.sort(dim=-1).values  # [B, H_kv, k_keep], chronological order
        idx = topk.unsqueeze(-1).expand(-1, -1, -1, d)
        k_sel = torch.gather(k[:, :, :-w, :], 2, idx)
        v_sel = torch.gather(v[:, :, :-w, :], 2, idx)
        self.k = torch.cat([k_sel, k[:, :, -w:, :]], dim=2).contiguous()
        self.v = torch.cat([v_sel, v[:, :, -w:, :]], dim=2).contiguous()

    def update(self, k: torch.Tensor, v: torch.Tensor, cache_kwargs=None):  # type: ignore[no-untyped-def]
        q_len = k.shape[2]
        if self.k is None and q_len > 1:
            self._seen = q_len
            return _SnapKVPrefillRef(self, k), v
        self._seen += q_len
        if self.k is None:
            self.k, self.v = k, v
        else:
            self.k = torch.cat([self.k, k], 2)
            self.v = torch.cat([self.v, v], 2)
        return self.k, self.v

    def get_seq_length(self, cp=None) -> int:  # type: ignore[no-untyped-def]
        return self._seen

    def get_max_cache_shape(self) -> int:
        return -1

    def get_mask_sizes(self, cp: torch.Tensor) -> tuple[int, int]:
        kv_len = (self.k.shape[2] if self.k is not None else 0) + cp.shape[0]
        return kv_len, 0


def snapkv_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):  # type: ignore[no-untyped-def]
    if isinstance(key, _SnapKVPrefillRef):
        layer, k_full = key.layer, key.k
        is_causal = query.shape[2] > 1 and attention_mask is None
        o = F.scaled_dot_product_attention(
            query, k_full, value, attn_mask=attention_mask, dropout_p=dropout,
            is_causal=is_causal, scale=scaling, enable_gqa=(query.shape[1] != k_full.shape[1]),
        )
        layer.compress(query, k_full, value, scaling)
        return o.transpose(1, 2).contiguous(), None
    is_causal = query.shape[2] > 1 and attention_mask is None
    o = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout,
        is_causal=is_causal, scale=scaling, enable_gqa=(query.shape[1] != key.shape[1]),
    )
    return o.transpose(1, 2).contiguous(), None


def make_snapkv_cache(n_layers: int, capacity: int = 448, obs_window: int = 32, kernel_size: int = 7) -> Cache:
    return Cache(layers=[_SnapKVLayer(capacity=capacity, obs_window=obs_window, kernel_size=kernel_size) for _ in range(n_layers)])


class _KVBitsSnapRef:
    """Carries prefill (k, v) or decode sentinel into kvbits_snapkv_attention_forward."""

    def __init__(self, cache: "_KVBitsSnapCache", layer_idx: int, k: torch.Tensor | None = None) -> None:
        self.cache = cache
        self.layer_idx = layer_idx
        self.k = k


class _KVBitsSnapLayerProxy(CacheLayerMixin):
    def __init__(self, cache: "_KVBitsSnapCache", layer_idx: int) -> None:
        super().__init__()
        self.cache = cache
        self.layer_idx = layer_idx
        self.is_initialized = True

    def lazy_initialization(self, k: torch.Tensor) -> None:
        pass

    def update(self, k: torch.Tensor, v: torch.Tensor, cache_kwargs=None):  # type: ignore[no-untyped-def]
        return self.cache._update_layer(k, v, self.layer_idx)

    def get_seq_length(self, cp=None) -> int:  # type: ignore[no-untyped-def]
        return self.cache._seen

    def get_max_cache_shape(self) -> int:
        return self.cache.max_len

    def get_mask_sizes(self, cp: torch.Tensor) -> tuple[int, int]:
        return self.cache._seen + cp.shape[0], 0


class _KVBitsSnapCache(Cache):
    """Composed KVBits + layer-pooled SnapKV eviction: keeps top `keep_ratio` coded tokens across layers in 2 KB codes."""

    def __init__(self, codec: kvb.Codec, max_len: int, keep_ratio: float = 0.5, obs_window: int = 32, kernel_size: int = 7) -> None:
        self.codec = codec
        self.max_len = max_len
        self.keep_ratio = keep_ratio
        self.obs_window = obs_window
        self.kernel_size = kernel_size
        self.sinks = codec.sinks
        self.window = codec.window
        self.block = codec.block
        dev = codec.device
        L, H, d = codec.num_layers, codec.H_kv, codec.d
        self.kx = torch.zeros(L, 1, H, self.sinks + self.window, d, device=dev, dtype=torch.bfloat16)
        self.vx = torch.zeros_like(self.kx)
        self.Zp: torch.Tensor | None = None
        self.pos_coded: torch.Tensor | None = None
        self._tail_zp: torch.Tensor | None = None
        self._prefill_n = 0
        self._prefill_h: torch.Tensor | None = None
        self._vote_sum: torch.Tensor | None = None
        self._seen = 0
        self._cur_pos = 0
        super().__init__(layers=[_KVBitsSnapLayerProxy(self, l) for l in range(L)])

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._seen

    def record_vote(self, query: torch.Tensor, k: torch.Tensor, scaling: float) -> None:
        # Layer-pooled SnapKV vote over prefix [0 : S - w)
        B, H_q, S, d = query.shape
        if S <= self.sinks + self.window:
            return
        w = min(self.obs_window, self.window, S - 1)
        H_kv = k.shape[1]
        g = H_q // H_kv
        q_obs = query[:, :, -w:, :].float().view(B, H_kv, g, w, d)
        logits = torch.einsum("bhgwd,bhsd->bhgws", q_obs, k.float()) * scaling
        causal = torch.triu(torch.ones(w, w, device=query.device, dtype=torch.bool), diagonal=1)
        logits[:, :, :, :, -w:].masked_fill_(causal, float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        vote = attn[0, :, :, :, :-w].sum(dim=2).mean(dim=(0, 1))  # [S - w]
        if self._vote_sum is None:
            self._vote_sum = vote
        else:
            self._vote_sum.add_(vote)

    def _finalize_prefill(self, q_len: int) -> None:
        assert self._prefill_h is not None
        dev = self.codec.device
        self._prefill_n = q_len
        if q_len <= self.sinks + self.window:
            self.Zp = torch.empty(0, self.codec.r // 2, device=dev, dtype=torch.uint8)
            self.pos_coded = torch.empty(0, device=dev, dtype=torch.long)
            self._tail_zp = None
        else:
            mid_lo, mid_hi = self.sinks, q_len - self.window
            m_len = mid_hi - mid_lo
            k_keep = max(1, round(m_len * self.keep_ratio)) if self.keep_ratio < 1.0 else m_len
            if k_keep < m_len and self._vote_sum is not None:
                v = self._vote_sum[mid_lo:mid_hi].view(1, 1, -1)
                if self.kernel_size > 1 and m_len >= self.kernel_size:
                    v = F.avg_pool1d(v, kernel_size=self.kernel_size, stride=1, padding=self.kernel_size // 2)[:, :, :m_len]
                rel_idx = v.view(-1).topk(k_keep).indices.sort().values
                kept_pos = rel_idx + mid_lo
            else:
                kept_pos = torch.arange(mid_lo, mid_hi, device=dev, dtype=torch.long)
            zp_chunks = []
            for i in range(0, len(kept_pos), 4096):
                zp_chunks.append(self.codec.quantize_pack(self._prefill_h[kept_pos[i : i + 4096]]))
            self.Zp = torch.cat(zp_chunks, 0)
            self.pos_coded = kept_pos
            self._tail_zp = self.codec.quantize_pack(self._prefill_h[mid_hi:q_len])
        self._prefill_h = None
        self._vote_sum = None
        self._seen = q_len

    def _evict_one(self, t: int) -> None:
        assert self.Zp is not None and self.pos_coded is not None
        dev = self.codec.device
        tail_lo = self._prefill_n - self.window
        if self._tail_zp is not None and tail_lo <= t < self._prefill_n:
            zp_one = self._tail_zp[t - tail_lo : t - tail_lo + 1]
        else:
            slot = self.sinks + (t - self.sinks) % self.window
            pos = torch.tensor([t], device=dev, dtype=torch.long)
            h = self.codec.e_bias.unsqueeze(0).clone()
            for l in range(self.codec.num_layers):
                self.codec.encode_layer_into(h, l, self.kx[l, 0, :, slot : slot + 1].transpose(0, 1), self.vx[l, 0, :, slot : slot + 1].transpose(0, 1), pos)
            zp_one = self.codec.quantize_pack(h)
        self.Zp = torch.cat([self.Zp, zp_one], 0)
        self.pos_coded = torch.cat([self.pos_coded, torch.tensor([t], device=dev, dtype=torch.long)], 0)

    def _update_layer(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int):  # type: ignore[no-untyped-def]
        q_len = key_states.shape[2]
        p0 = self._seen
        if q_len > 1:
            if layer_idx == 0:
                self._prefill_h = self.codec.e_bias.unsqueeze(0).expand(q_len, -1).clone()
                self._vote_sum = None
            if q_len <= self.sinks + self.window:
                self.kx[layer_idx, :, :, :q_len] = key_states
                self.vx[layer_idx, :, :, :q_len] = value_states
            else:
                self.kx[layer_idx, :, :, : self.sinks] = key_states[:, :, : self.sinks]
                self.vx[layer_idx, :, :, : self.sinks] = value_states[:, :, : self.sinks]
                t = torch.arange(q_len - self.window, q_len, device=key_states.device)
                self.kx[layer_idx, :, :, self.sinks + (t - self.sinks) % self.window] = key_states[:, :, q_len - self.window : q_len]
                self.vx[layer_idx, :, :, self.sinks + (t - self.sinks) % self.window] = value_states[:, :, q_len - self.window : q_len]
            assert self._prefill_h is not None
            for i in range(0, q_len, 4096):
                e = min(q_len, i + 4096)
                pos = torch.arange(i, e, device=key_states.device)
                self.codec.encode_layer_into(
                    self._prefill_h[i:e], layer_idx,
                    key_states[0, :, i:e].transpose(0, 1), value_states[0, :, i:e].transpose(0, 1), pos,
                )
            return _KVBitsSnapRef(self, layer_idx, key_states), value_states

        p = p0
        if layer_idx == 0:
            self._cur_pos = p
            if p >= self.sinks + self.window:
                self._evict_one(p - self.window)
        if p < self.sinks + self.window:
            self.kx[layer_idx, :, :, p] = key_states[:, :, 0]
            self.vx[layer_idx, :, :, p] = value_states[:, :, 0]
            if layer_idx == self.codec.num_layers - 1:
                self._seen = p + 1
            return self.kx[layer_idx, :, :, : p + 1], self.vx[layer_idx, :, :, : p + 1]
        slot = self.sinks + (p - self.sinks) % self.window
        self.kx[layer_idx, :, :, slot] = key_states[:, :, 0]
        self.vx[layer_idx, :, :, slot] = value_states[:, :, 0]
        if layer_idx == self.codec.num_layers - 1:
            self._seen = p + 1
        return _KVBitsSnapRef(self, layer_idx, None), None

    def attend(self, layer_idx: int, q: torch.Tensor) -> torch.Tensor:
        """Zero-materialization code-space attention over arbitrary surviving positions `self.pos_coded`."""
        from kvbits import codes as cd

        c = self.codec
        ly = c.layers[layer_idx]
        g = c.H_q // c.H_kv
        qf = q[0, :, 0].float()
        q_hkv = qf.view(c.H_kv, g, c.d)
        qh = torch.bmm((q_hkv * ly.sK[:, None, None]).half(), ly.WK).float().view(c.H_q, c.r_layer)
        kvh = torch.arange(c.H_q, device=q.device) // g
        scale = 1.4426950408889634 / c.d ** 0.5
        s_ex = torch.bmm((qf * scale).view(c.H_kv, g, c.d), self.kx[layer_idx, 0].float().transpose(1, 2)).view(c.H_q, -1)
        assert self.Zp is not None and self.pos_coded is not None
        n = len(self.pos_coded)
        if n == 0:
            p_e = torch.softmax(s_ex * (1.0 / 1.4426950408889634), dim=-1)
            oe = torch.bmm(p_e.view(c.H_kv, g, -1), self.vx[layer_idx, 0].float()).view(c.H_q, c.d)
            return oe.to(q.dtype).view(1, 1, c.H_q, c.d)
        # Slice layer's cyclic sector bytes from Zp [n, r/2]
        g2 = c.r_layer // 2 if ly.g2 < 0 else ly.g2
        b2 = c.r_layer // 2 - g2
        parts = []
        if g2:
            parts.append(self.Zp[:, :g2])
        if b2:
            r2_stride = self.Zp.shape[1]
            if ly.s2 + b2 > r2_stride:
                first = r2_stride - ly.s2
                parts.append(self.Zp[:, ly.s2 : r2_stride])
                parts.append(self.Zp[:, g2 : g2 + (b2 - first)])
            else:
                parts.append(self.Zp[:, ly.s2 : ly.s2 + b2])
        zp = torch.cat(parts, 1)
        # Unpack odd int4 levels in [even | odd] fp16 order
        z_ord = torch.cat([(zp & 15).to(torch.float16) * 2.0 - 15.0, (zp >> 4).to(torch.float16) * 2.0 - 15.0], 1)  # [n, r_layer]
        if q.device.type == "cuda":
            s_code = torch.mm(qh.half(), z_ord.T, out_dtype=torch.float32) + (q_hkv * ly.cK_f[:, None, :]).sum(-1).view(c.H_q, 1)
        else:
            s_code = qh @ z_ord.float().T + (q_hkv * ly.cK_f[:, None, :]).sum(-1).view(c.H_q, 1)
        rope_m = cd.rope_offset(ly.mu, self.pos_coded, c.theta, c.d, inv_freq=c.inv_freq).transpose(0, 1)  # [n, H_kv, d]
        s_code = s_code + torch.einsum("hd,nhd->hn", qf * scale, rope_m[:, kvh])
        s_all = torch.cat([s_code, s_ex], 1)
        p_all = torch.exp2(s_all - s_all.max(1, keepdim=True).values)
        p_all = p_all / p_all.sum(1, keepdim=True)
        p_c, p_e = p_all[:, :n], p_all[:, n:]
        if q.device.type == "cuda":
            u_norm = torch.mm(p_c.half(), z_ord, out_dtype=torch.float32)
            oc = (torch.bmm(u_norm.view(c.H_kv, g, c.r_layer).half(), ly.WV, out_dtype=torch.float32) * ly.sV[:, None, None]).view(c.H_q, c.d)
        else:
            u_norm = p_c @ z_ord.float()
            oc = (torch.bmm(u_norm.view(c.H_kv, g, c.r_layer), ly.WV.float()) * ly.sV[:, None, None]).view(c.H_q, c.d)
        oc = oc + p_c.sum(1, keepdim=True) * ly.cV_f[kvh]
        oe = torch.bmm(p_e.view(c.H_kv, g, -1), self.vx[layer_idx, 0].float()).view(c.H_q, c.d)
        return (oc + oe).to(q.dtype).view(1, 1, c.H_q, c.d)


def kvbits_snapkv_attention_forward(module, query, key, value, attention_mask, scaling, dropout=0.0, **kwargs):  # type: ignore[no-untyped-def]
    if isinstance(key, _KVBitsSnapRef):
        if key.k is None:
            return key.cache.attend(key.layer_idx, query), None
        k_full = key.k
        is_causal = query.shape[2] > 1 and attention_mask is None
        o = F.scaled_dot_product_attention(
            query, k_full, value, attn_mask=attention_mask, dropout_p=dropout,
            is_causal=is_causal, scale=scaling, enable_gqa=(query.shape[1] != k_full.shape[1]),
        )
        key.cache.record_vote(query, k_full, scaling)
        if key.layer_idx == key.cache.codec.num_layers - 1:
            key.cache._finalize_prefill(query.shape[2])
        return o.transpose(1, 2).contiguous(), None
    is_causal = query.shape[2] > 1 and attention_mask is None
    o = F.scaled_dot_product_attention(
        query, key, value, attn_mask=attention_mask, dropout_p=dropout,
        is_causal=is_causal, scale=scaling, enable_gqa=(query.shape[1] != key.shape[1]),
    )
    return o.transpose(1, 2).contiguous(), None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default=os.environ.get("KVBITS_MODEL", "Qwen3-4B"))
    p.add_argument("--arm", choices=["bf16", "kvbits", "streaming", "kivi2", "snapkv", "kvbits_snapkv"], required=True)
    p.add_argument("--pair", default="band1536")
    p.add_argument("--stream-window", type=int, default=444, help="exact recent window for StreamingLLM (4+444=448 matches 72x at 32k)")
    p.add_argument("--snap-capacity", type=int, default=448, help="total kept prompt tokens for SnapKV (448 matches 71x at 32k)")
    p.add_argument("--snap-window", type=int, default=32, help="SnapKV observation window size")
    p.add_argument("--snap-kernel", type=int, default=7, help="SnapKV avg_pool1d kernel size")
    p.add_argument("--keep-ratio", type=float, default=0.5, help="fraction of coded tokens kept for kvbits_snapkv (0.5 -> 1 KB/tok = 144x)")
    p.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    p.add_argument("--max-samples", type=int, default=50)
    p.add_argument("--max-prompt", type=int, default=31500)
    p.add_argument("--tag", default="")
    p.add_argument("--online", action="store_true", help="Require the fused CUDA decoder")
    args = p.parse_args()
    if args.online:
        if args.arm != "kvbits":
            p.error("--online requires --arm kvbits")
        args.tag = "online" + ("_" + args.tag if args.tag else "")
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]

    tag = f"_{args.tag}" if args.tag else ""
    out_path = os.path.join(RESULTS, f"longbench_{args.arm}{('_' + args.pair) if args.arm in ('kvbits', 'kvbits_snapkv') else ''}_n{args.max_samples}{tag}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results: dict = json.load(open(out_path)) if os.path.exists(out_path) else {"model": args.model, "arm": args.arm, "pair": args.pair, "max_samples": args.max_samples, "tasks": {}}

    kvb.register_attention()
    ALL_ATTENTION_FUNCTIONS["snapkv"] = snapkv_attention_forward
    ALL_ATTENTION_FUNCTIONS["kvbits_snapkv"] = kvbits_snapkv_attention_forward
    with gpu_lock(), torch.no_grad():
        tok = AutoTokenizer.from_pretrained(MODEL)
        codec = None
        if args.arm in ("kvbits", "kvbits_snapkv"):
            folded = os.path.join(CACHE, "heal", f"{args.pair}_folded.pt")
            codec = kvb.Codec.load(folded, device=DEV)
            attn_impl = args.arm
        elif args.arm == "snapkv":
            attn_impl = "snapkv"
        else:
            attn_impl = "sdpa"
        model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, attn_implementation=attn_impl).to(DEV).eval()

        for task in tasks:
            if task in results["tasks"] and results["tasks"][task].get("n", 0) >= args.max_samples:
                print(f"[skip] {task}: {results['tasks'][task]['score']:.2f}", flush=True)
                continue
            path = os.path.join(LONGBENCH_DIR, f"{task}.jsonl")
            rows = [json.loads(ln) for ln in open(path)]
            # Deterministic evenly spaced subsample when max_samples < len(rows)
            if 0 < args.max_samples < len(rows):
                step = len(rows) / args.max_samples
                rows = [rows[int(i * step)] for i in range(args.max_samples)]
            _, max_gen, metric, _ = PROMPTS[task]
            scores, lens = [], []
            t0 = time.time()
            for idx, row in enumerate(rows):
                ids = build_prompt_ids(tok, task, row, args.max_prompt).to(DEV)
                lens.append(ids.shape[1])
                kw: dict = {"max_new_tokens": max_gen, "do_sample": False, "use_cache": True, "pad_token_id": tok.eos_token_id}
                if args.arm == "kvbits" and codec is not None:
                    kw["past_key_values"] = kvb.KVBitsCache(codec, max_len=ids.shape[1] + max_gen + 32, online=args.online)
                    if args.online and kw["past_key_values"].dec.online_mode != "cuda":
                        raise RuntimeError("Fused CUDA decoder unavailable")
                elif args.arm == "kvbits_snapkv" and codec is not None:
                    kw["past_key_values"] = _KVBitsSnapCache(codec, max_len=ids.shape[1] + max_gen + 32, keep_ratio=args.keep_ratio, obs_window=args.snap_window, kernel_size=args.snap_kernel)
                elif args.arm == "streaming":
                    kw["past_key_values"] = make_baseline_cache(model.config.num_hidden_layers, "streaming", sinks=4, window=args.stream_window)
                elif args.arm == "snapkv":
                    kw["past_key_values"] = make_snapkv_cache(model.config.num_hidden_layers, capacity=args.snap_capacity, obs_window=args.snap_window, kernel_size=args.snap_kernel)
                elif args.arm == "kivi2":
                    kw["past_key_values"] = make_baseline_cache(model.config.num_hidden_layers, "kivi2", sinks=4, window=128)
                elif args.arm == "bf16" and ids.shape[1] > 8192:
                    from transformers.cache_utils import DynamicCache
                    pkv = DynamicCache()
                    for i0 in range(0, ids.shape[1] - 1, 4096):
                        i1 = min(ids.shape[1] - 1, i0 + 4096)
                        model(ids[:, i0:i1], past_key_values=pkv, use_cache=True, logits_to_keep=1)
                    kw["past_key_values"] = pkv
                out = model.generate(ids, **kw)
                pred = tok.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()
                sc = score_sample(task, pred, row["answers"], metric)
                scores.append(sc)
                if (idx + 1) % 10 == 0 or idx + 1 == len(rows):
                    print(f"[{args.arm}] {task:22s} {idx+1:3d}/{len(rows)}  mean={100*sum(scores)/len(scores):5.2f}  avg_len={sum(lens)/len(lens):6.0f}  ({time.time()-t0:.0f}s)", flush=True)
                del ids, out
                if "past_key_values" in kw:
                    del kw["past_key_values"]
                torch.cuda.empty_cache()
            results["tasks"][task] = {
                "score": round(100.0 * sum(scores) / len(scores), 2),
                "n": len(scores),
                "avg_len": round(sum(lens) / len(lens), 1),
                "metric": metric,
                "elapsed_s": round(time.time() - t0, 1),
            }
            valid_scores = [v["score"] for v in results["tasks"].values()]
            results["overall"] = round(sum(valid_scores) / len(valid_scores), 2)
            with open(out_path + ".tmp", "w") as f:
                json.dump(results, f, indent=1)
            os.replace(out_path + ".tmp", out_path)
            print(f"==> [{args.arm}] {task}: {results['tasks'][task]['score']:.2f}  (running avg={results['overall']:.2f})", flush=True)
        print("DONE", out_path, "overall =", results.get("overall"), flush=True)


if __name__ == "__main__":
    main()
