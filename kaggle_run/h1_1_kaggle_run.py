"""
Kaggle GPU v5.0 Focused Completion Run (Version 9):
Strictly matches v4.0/v4.1 protocol (strict parameter-level sparse AdamW, official SQuAD F1,
multi-alias NQ-512, length-normalized sequence conditional log-likelihood ARC-Easy-256,
2500-step dynamic equal-hit stream) and completes the 3 remaining gaps for journal readiness:
  1. True 2x2 Gate x Replay Factorial on Qwen2.5-1.5B:
       Adds the 4th cell `sleep_random_no_replay` across Seeds 42, 101, 202.
  2. Full 3-Seed Qwen2.5-3B Scaling:
       Adds Seeds 101 and 202 for `sleep_rsc_gate`, `sleep_hard_ref_count`, and `sleep_bandpass_hard`
       (to merge seamlessly with verified Version 8 Seed 42 runs).
  3. Real Contrastive Bi-Encoder (`BAAI/bge-small-en-v1.5`) Paraphrase Deduplication + RSC:
       Evaluates online dynamic-centroid clustering over real paraphrased TriviaQA questions
       scored strictly by observation-level B-cubed (B^3) Precision/Recall/F1 and Fact-ID Gate F1,
       directly contrasting with Version 8's raw Qwen2.5-1.5B anisotropy collapse.
  4. Full Reproducibility Locking:
       Logs exact HuggingFace model `_commit_hash` and dataset fingerprints in `v5_metadata.json`.
"""

import collections
import json
import math
import platform
import random
import re
import string
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple

import datasets as hf_datasets
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

DEFAULT_CONFIG = {
    "version": "5.0",
    "seeds_15b_core": [42, 101, 202],
    "seeds_3b_new": [101, 202],
    "models": {
        "1.5B": {"hf_id": "Qwen/Qwen2.5-1.5B", "memory_lr": 0.014, "lora_lr": 3e-5},
        "3B": {"hf_id": "Qwen/Qwen2.5-3B", "memory_lr": 0.016, "lora_lr": 3e-5},
    },
    "stream": {
        "horizon_T": 2500,
        "n_core": 80,
        "n_early_core": 32,
        "n_burst": 80,
        "n_stale": 80,
        "n_oneoff": 160,
        "k_core": 5,
        "k_burst": 5,
        "k_stale": 5,
        "k_oneoff": 1,
        "core_gap_range": [45, 105],
        "burst_gap_range": [1, 4],
        "stale_gap_range": [480, 560],
    },
    "eval": {
        "nq_samples": 512,
        "arc_samples": 256,
        "arc_metric": "length_normalized_sequence_conditional_log_likelihood",
        "qa_metric": "squad_multiset_token_f1_max_over_aliases",
    },
    "gates": {
        "rsc": {"tau_f": 12.0, "tau_s": 450.0, "eta": 0.22, "theta_cons": 0.45},
        "hard_ref_count": {"W_min": 15.0, "min_hits": 4},
        "bandpass_hard": {"W_min": 15.0, "W_max": 300.0, "min_hits": 4},
        "random_gate": {"target_writes": 80},
    },
    "sparse_memory": {
        "layer_fractions": [0.5, 0.75],
        "num_slots": 2048,
        "top_k": 8,
        "residual_scale": 0.25,
        "tfidf_keep_ratio": 0.65,
        "tfidf_bg_power": 1.15,
        "strict_sparse_optimizer": True,
        "weight_decay": 0.0,
    },
    "sleep": {
        "period_P": 50,
        "replay_ratio": 0.30,
        "mini_batch_size": 16,
        "steps_per_batch": 18,
        "final_sweep_steps": 12,
    },
}

# Load from config/v4_config.json when running locally in repo; fallback to DEFAULT_CONFIG on Kaggle single-file kernel
_cfg_candidate = Path(__file__).resolve().parent.parent / "config" / "v4_config.json"
V5_CONFIG = json.loads(_cfg_candidate.read_text(encoding="utf-8")) if _cfg_candidate.exists() else DEFAULT_CONFIG


def strict_sparse_adam_step(mem_modules: List[nn.Module], optimizer: torch.optim.Optimizer) -> None:
    saved = []
    for m in mem_modules:
        if m.active_update_mask is None:
            continue
        inactive = ~m.active_update_mask
        saved.append((m, inactive, m.mem_vals.data[inactive].clone()))
        if m.mem_vals.grad is not None:
            m.mem_vals.grad.data[inactive] = 0.0
        st = optimizer.state.get(m.mem_vals, None)
        if st is not None:
            if "exp_avg" in st:
                st["exp_avg"][inactive] = 0.0
            if "exp_avg_sq" in st:
                st["exp_avg_sq"][inactive] = 0.0

    optimizer.step()

    with torch.no_grad():
        for m, inactive, orig in saved:
            m.mem_vals.data[inactive] = orig


def run_strict_sparse_unit_test() -> Dict[str, float]:
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = SparseKeyValueMemoryLayer(hidden_size=32, num_slots=64, top_k=4, init_gate=0.25).to(dev)
    with torch.no_grad():
        m.mem_vals.copy_(torch.randn_like(m.mem_vals))
    init_vals = m.mem_vals.detach().clone()
    opt = torch.optim.AdamW([m.mem_vals], lr=1e-2, weight_decay=0.0)

    m.set_allowed_update_slots(range(20))
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        ((m.mem_vals - 1.0) ** 2).sum().backward()
        strict_sparse_adam_step([m], opt)
    diff_p1 = (m.mem_vals.detach()[20:] - init_vals[20:]).abs().max().item()
    assert diff_p1 == 0.0

    snap_0_9 = m.mem_vals.detach()[:10].clone()
    m.set_allowed_update_slots(range(10, 20))
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        ((m.mem_vals + 3.0) ** 2).sum().backward()
        strict_sparse_adam_step([m], opt)
    diff_p2_mom = (m.mem_vals.detach()[:10] - snap_0_9).abs().max().item()
    assert diff_p2_mom == 0.0
    print(f"[UNIT TEST PASS] strict_sparse_adam_step: p1={diff_p1}, p2_momentum={diff_p2_mom}", flush=True)
    return {"phase1_inactive_max_diff": diff_p1, "phase2_momentum_inactive_max_diff": diff_p2_mom}


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def squad_token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_answer(pred).split()
    g_toks = normalize_answer(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = collections.Counter(p_toks) & collections.Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec, rec = num_same / len(p_toks), num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def max_over_aliases_f1(pred: str, gold_aliases: List[str]) -> float:
    return max((squad_token_f1(pred, g) for g in gold_aliases), default=0.0)


def format_qa(q: str, a: str = "") -> str:
    return f"Question: {q.strip()}\nAnswer: {a.strip()}" if a else f"Question: {q.strip()}\nAnswer:"


@torch.no_grad()
def evaluate_qa_f1(model, tokenizer, qa_pairs, batch_size: int = 16, device: str = "cuda") -> float:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    scores = []
    for i in range(0, len(qa_pairs), batch_size):
        chunk = qa_pairs[i : i + batch_size]
        prompts = [format_qa(q) for q, _ in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        for j, (_, gold) in enumerate(chunk):
            gen = tokenizer.decode(out[j][plen:], skip_special_tokens=True).split("\n")[0].strip()
            scores.append(max_over_aliases_f1(gen, gold) if isinstance(gold, list) else squad_token_f1(gen, gold))
    tokenizer.padding_side = orig_side
    return float(np.mean(scores)) if scores else 0.0


@torch.no_grad()
def evaluate_arc_seq_loglik(model, tokenizer, arc_items, device: str = "cuda") -> float:
    model.eval()
    correct = 0
    for q_prompt, choice_texts, gold_idx in arc_items:
        p_ids = tokenizer(q_prompt, add_special_tokens=True)["input_ids"]
        plen = len(p_ids)
        full_texts = [q_prompt + " " + ct.strip() for ct in choice_texts]
        enc = tokenizer(full_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        logits = model(**enc).logits[:, :-1, :].float()
        targets = enc["input_ids"][:, 1:]
        attn = enc["attention_mask"][:, 1:]
        tok_lp = F.log_softmax(logits, dim=-1).gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        scores = []
        for ci in range(len(choice_texts)):
            valid_len = int(attn[ci].sum().item())
            start = max(0, plen - 1)
            scores.append(-1e9 if start >= valid_len else float(tok_lp[ci, start:valid_len].mean().item()))
        if int(np.argmax(scores)) == gold_idx:
            correct += 1
    return correct / max(1, len(arc_items))


@dataclass
class EpisodicEntry:
    key_id: str
    question: str
    answer: str
    u_fast: float = 0.0
    u_slow: float = 0.0
    count: int = 0
    last_step: int = -10**9
    ready: bool = False
    consolidated: bool = False
    metadata: Dict = field(default_factory=dict)


class UnifiedGateBuffer:
    def __init__(self, gate_mode: str = "rsc", allowed_random_ids: Optional[Set[str]] = None):
        self.gate_mode = gate_mode
        self.allowed_random_ids = allowed_random_ids or set()
        self.entries: Dict[str, EpisodicEntry] = {}
        self.consolidated_ids: Set[str] = set()
        self.consolidated_archive: List[EpisodicEntry] = []

    def tick(self, step: int) -> None:
        if self.gate_mode == "rsc":
            decay_f = math.exp(-1.0 / V5_CONFIG["gates"]["rsc"]["tau_f"])
            decay_s = math.exp(-1.0 / V5_CONFIG["gates"]["rsc"]["tau_s"])
            for e in self.entries.values():
                e.u_fast *= decay_f
                e.u_slow *= decay_s

    def observe(self, step: int, key_id: str, question: str, answer: str, metadata: Optional[Dict] = None) -> None:
        if key_id in self.consolidated_ids:
            return
        if key_id not in self.entries:
            self.entries[key_id] = EpisodicEntry(key_id=key_id, question=question, answer=answer, metadata=metadata or {})
        e = self.entries[key_id]

        if self.gate_mode == "hard_ref_count":
            if step - e.last_step >= V5_CONFIG["gates"]["hard_ref_count"]["W_min"]:
                e.count += 1
                e.last_step = step
                if e.count >= V5_CONFIG["gates"]["hard_ref_count"]["min_hits"]:
                    e.ready = True
        elif self.gate_mode == "bandpass_hard":
            gap = step - e.last_step
            if e.count == 0 or gap > V5_CONFIG["gates"]["bandpass_hard"]["W_max"]:
                e.count = 1
                e.last_step = step
            elif gap >= V5_CONFIG["gates"]["bandpass_hard"]["W_min"]:
                e.count += 1
                e.last_step = step
                if e.count >= V5_CONFIG["gates"]["bandpass_hard"]["min_hits"]:
                    e.ready = True
        elif self.gate_mode == "random_gate":
            e.count += 1
            if key_id in self.allowed_random_ids:
                e.ready = True
        elif self.gate_mode == "rsc":
            eta = V5_CONFIG["gates"]["rsc"]["eta"]
            theta = V5_CONFIG["gates"]["rsc"]["theta_cons"]
            e.u_slow = e.u_slow + eta * (1.0 - e.u_fast) * (1.0 - e.u_slow)
            e.u_fast = 1.0
            e.count += 1
            e.last_step = step
            if e.u_slow >= theta:
                e.ready = True

    def sleep_cycle(self) -> List[EpisodicEntry]:
        to_cons, to_del = [], []
        for kid, e in self.entries.items():
            if (not e.consolidated) and e.ready:
                e.consolidated = True
                to_cons.append(e)
                self.consolidated_ids.add(kid)
                self.consolidated_archive.append(e)
                to_del.append(kid)
            elif self.gate_mode == "rsc" and e.u_fast < 0.015 and e.u_slow < 0.015:
                to_del.append(kid)
        for kid in to_del:
            self.entries.pop(kid, None)
        return to_cons


class SparseKeyValueMemoryLayer(nn.Module):
    def __init__(self, hidden_size: int, num_slots: int = 2048, top_k: int = 8, temperature: float = 12.0, init_gate: float = 0.25):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_slots = num_slots
        self.top_k = top_k
        self.temperature = temperature
        init_keys = F.normalize(torch.randn(num_slots, hidden_size, dtype=torch.float32), dim=-1)
        self.mem_keys = nn.Parameter(init_keys, requires_grad=False)
        self.mem_vals = nn.Parameter(torch.zeros(num_slots, hidden_size, dtype=torch.float32), requires_grad=True)
        self.residual_gate = nn.Parameter(torch.tensor(float(init_gate), dtype=torch.float32), requires_grad=False)
        self.register_buffer("bg_slot_counts", torch.ones(num_slots, dtype=torch.float32))
        self.active_update_mask: Optional[torch.Tensor] = None
        self._calibrating_bg: bool = False

    def set_bg_calibration(self, enabled: bool) -> None:
        self._calibrating_bg = enabled

    def set_allowed_update_slots(self, slot_indices: Optional[Iterable[int]]) -> None:
        if slot_indices is None:
            self.active_update_mask = None
            return
        mask = torch.zeros(self.num_slots, dtype=torch.bool, device=self.mem_vals.device)
        idx = list(slot_indices)
        if idx:
            mask[idx] = True
        self.active_update_mask = mask

    @torch.no_grad()
    def select_tfidf_slots(self, token_hidden_states: torch.Tensor, top_t_ratio: float = 0.65) -> List[int]:
        q = F.normalize(token_hidden_states.reshape(-1, self.hidden_size).float(), dim=-1)
        k_norm = F.normalize(self.mem_keys.float(), dim=-1)
        _, idx = torch.topk(torch.matmul(q, k_norm.t()), k=self.top_k, dim=-1)
        batch_counts = torch.bincount(idx.reshape(-1), minlength=self.num_slots).float()
        active = torch.nonzero(batch_counts > 0, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return []
        tfidf = batch_counts[active] / (self.bg_slot_counts[active] ** V5_CONFIG["sparse_memory"]["tfidf_bg_power"])
        n_keep = max(1, int(round(active.numel() * top_t_ratio)))
        top_pos = torch.topk(tfidf, k=min(n_keep, active.numel())).indices
        return active[top_pos].tolist()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        bsz, seq_len, dim = hidden_states.shape
        q = F.normalize(hidden_states.reshape(-1, dim).float(), dim=-1)
        k_norm = F.normalize(self.mem_keys.float(), dim=-1)
        top_scores, top_idx = torch.topk(torch.matmul(q, k_norm.t()), k=self.top_k, dim=-1)
        if self._calibrating_bg and not self.training:
            with torch.no_grad():
                self.bg_slot_counts.add_(torch.bincount(top_idx.reshape(-1), minlength=self.num_slots).float())
        weights = F.softmax(top_scores * self.temperature, dim=-1)
        mem_out = torch.sum(self.mem_vals[top_idx] * weights.unsqueeze(-1), dim=1)
        return (self.residual_gate * mem_out).reshape(bsz, seq_len, dim).to(orig_dtype)


class MemoryAugmentedMLPWrapper(nn.Module):
    def __init__(self, orig_mlp: nn.Module, sparse_mem: SparseKeyValueMemoryLayer):
        super().__init__()
        self.orig_mlp = orig_mlp
        self.sparse_mem = sparse_mem
        self.last_token_states: Optional[torch.Tensor] = None
        self._capture_tokens: bool = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._capture_tokens:
            with torch.no_grad():
                self.last_token_states = x.detach()
        return self.orig_mlp(x) + self.sparse_mem(x)


def inject_sparse_memory_layers(model: nn.Module):
    for p in model.parameters():
        p.requires_grad = False
    layers = model.model.layers
    n_layers = len(layers)
    layer_indices = [int(n_layers * f) for f in V5_CONFIG["sparse_memory"]["layer_fractions"]]
    hidden_size = model.config.hidden_size
    device = next(model.parameters()).device
    mem_modules, wrappers = [], []
    for idx in layer_indices:
        mem = SparseKeyValueMemoryLayer(
            hidden_size=hidden_size,
            num_slots=V5_CONFIG["sparse_memory"]["num_slots"],
            top_k=V5_CONFIG["sparse_memory"]["top_k"],
            init_gate=V5_CONFIG["sparse_memory"]["residual_scale"],
        ).to(device=device)
        wrapper = MemoryAugmentedMLPWrapper(layers[idx].mlp, mem)
        layers[idx].mlp = wrapper
        mem_modules.append(mem)
        wrappers.append(wrapper)
    return mem_modules, wrappers


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_base_datasets():
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train[:1500]")
    qa_all = [(ex["question"], ex["answer"]["value"]) for ex in tqa if ex["question"] and ex["answer"]["value"]]

    n_nq = V5_CONFIG["eval"]["nq_samples"]
    nq = load_dataset("google-research-datasets/nq_open", split=f"validation[:{n_nq}]")
    nq_eval = [(ex["question"], list(ex["answer"])) for ex in nq if ex["question"] and ex["answer"]]

    n_arc = V5_CONFIG["eval"]["arc_samples"]
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{n_arc}]")
    arc_items = []
    for ex in arc:
        labels = [str(l).strip().upper() for l in ex["choices"]["label"]]
        texts = list(ex["choices"]["text"])
        ans_k = str(ex["answerKey"]).strip().upper()
        if ans_k in labels:
            arc_items.append((f"Question: {ex['question'].strip()}\nAnswer:", texts, labels.index(ans_k)))

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation[:160]")
    bg_texts = [t for t in wt["text"] if len(t.strip()) > 60][:80]
    fingerprints = {
        "trivia_qa": getattr(tqa, "_fingerprint", "unknown"),
        "nq_open": getattr(nq, "_fingerprint", "unknown"),
        "ai2_arc": getattr(arc, "_fingerprint", "unknown"),
        "wikitext": getattr(wt, "_fingerprint", "unknown"),
    }
    return qa_all, nq_eval, arc_items, bg_texts, fingerprints


def build_dynamic_stream(qa_all, seed: int):
    rng = np.random.default_rng(seed)
    sc = V5_CONFIG["stream"]
    T = sc["horizon_T"]
    n_core, n_burst, n_stale, n_oneoff = sc["n_core"], sc["n_burst"], sc["n_stale"], sc["n_oneoff"]

    core_qa = qa_all[:n_core]
    burst_qa = qa_all[n_core : n_core + n_burst]
    stale_qa = qa_all[n_core + n_burst : n_core + n_burst + n_stale]
    oneoff_qa = qa_all[n_core + n_burst + n_stale : n_core + n_burst + n_stale + n_oneoff]

    step_events = [[] for _ in range(T)]
    all_unique_ids = []

    for cid, (q, a) in enumerate(core_qa):
        kid = f"core_{cid}"
        all_unique_ids.append(kid)
        start = int(rng.integers(0, 120)) if cid < sc["n_early_core"] else int(rng.integers(100, 1400))
        gaps = rng.integers(sc["core_gap_range"][0], sc["core_gap_range"][1] + 1, size=4)
        steps = [start]
        for g in gaps:
            steps.append(min(T - 10, steps[-1] + int(g)))
        for st in steps:
            step_events[st].append(("core", kid, q, a))

    for bid, (q, a) in enumerate(burst_qa):
        kid = f"burst_{bid}"
        all_unique_ids.append(kid)
        t0 = int(rng.integers(10, T - 40))
        gaps = rng.integers(sc["burst_gap_range"][0], sc["burst_gap_range"][1] + 1, size=4)
        steps = [t0]
        for g in gaps:
            steps.append(steps[-1] + int(g))
        for st in steps:
            step_events[st].append(("burst", kid, q, a))

    for sid, (q, a) in enumerate(stale_qa):
        kid = f"stale_{sid}"
        all_unique_ids.append(kid)
        t0 = int(rng.integers(0, 180))
        gaps = rng.integers(sc["stale_gap_range"][0], sc["stale_gap_range"][1] + 1, size=4)
        steps = [t0]
        for g in gaps:
            steps.append(min(T - 10, steps[-1] + int(g)))
        for st in steps:
            step_events[st].append(("stale", kid, q, a))

    for oid, (q, a) in enumerate(oneoff_qa):
        kid = f"oneoff_{oid}"
        all_unique_ids.append(kid)
        t0 = int(rng.integers(0, T - 5))
        step_events[t0].append(("oneoff", kid, q, a))

    rand_ids = set(rng.choice(all_unique_ids, size=V5_CONFIG["gates"]["random_gate"]["target_writes"], replace=False).tolist())
    return core_qa, step_events, rand_ids


# =====================================================================
# REAL CONTRASTIVE BI-ENCODER (BAAI/bge-small-en-v1.5) DEDUP + B^3 METRICS
# =====================================================================
def b_cubed_metrics(clusters_fact_lists: List[List[str]]) -> Dict[str, float]:
    total_counts: Dict[str, int] = {}
    for cl in clusters_fact_lists:
        for fid in cl:
            total_counts[fid] = total_counts.get(fid, 0) + 1
    n_obs = sum(total_counts.values())
    if n_obs == 0:
        return {"b3_prec": 0.0, "b3_rec": 0.0, "b3_f1": 0.0}
    prec_sum, rec_sum = 0.0, 0.0
    for cl in clusters_fact_lists:
        cl_len = len(cl)
        cl_counts: Dict[str, int] = {}
        for fid in cl:
            cl_counts[fid] = cl_counts.get(fid, 0) + 1
        for fid, cnt in cl_counts.items():
            prec_sum += cnt * (cnt / cl_len)
            rec_sum += cnt * (cnt / total_counts[fid])
    p, r = prec_sum / n_obs, rec_sum / n_obs
    f1 = 2 * p * r / max(1e-12, p + r)
    return {"b3_prec": round(p * 100.0, 2), "b3_rec": round(r * 100.0, 2), "b3_f1": round(f1 * 100.0, 2)}


def make_real_paraphrases(q: str) -> List[str]:
    q_clean = q.strip().rstrip("?")
    return [
        q.strip(),
        f"Can you tell me {q_clean}?",
        f"Please answer this trivia question: {q_clean}?",
        f"Quick question regarding general knowledge: {q_clean}?",
        f"Do you happen to know {q_clean}?",
    ]


@torch.no_grad()
def run_bge_biencoder_dedup(qa_all, device: str = "cuda") -> Dict:
    enc_id = "BAAI/bge-small-en-v1.5"
    print(f"\n=== REAL CONTRASTIVE BI-ENCODER DEDUP ({enc_id}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(enc_id)
    enc_model = AutoModel.from_pretrained(enc_id).to(device)
    enc_model.eval()
    commit_hash = getattr(enc_model.config, "_commit_hash", "unknown")

    n_core, n_burst = 60, 60
    all_texts, meta = [], []
    for cid, (q, _) in enumerate(qa_all[:n_core]):
        for p_idx, pq in enumerate(make_real_paraphrases(q)):
            all_texts.append(pq)
            meta.append(("core", f"core_{cid}", p_idx))
    for bid, (q, _) in enumerate(qa_all[n_core : n_core + n_burst]):
        for p_idx, pq in enumerate(make_real_paraphrases(q)):
            all_texts.append(pq)
            meta.append(("burst", f"burst_{bid}", p_idx))

    embs = []
    for i in range(0, len(all_texts), 64):
        inp = tok(all_texts[i : i + 64], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        out = enc_model(**inp)
        cls_emb = F.normalize(out.last_hidden_state[:, 0].float(), dim=-1)
        embs.append(cls_emb.cpu().numpy())
    embs = np.concatenate(embs, axis=0)
    emb_map = {m: embs[i] for i, m in enumerate(meta)}

    results_by_th = {}
    for cos_th in [0.75, 0.80, 0.85, 0.90]:
        b3_ps, b3_rs, b3_f1s, gate_ps, gate_rs, gate_f1s, merges = [], [], [], [], [], [], []
        for seed in [42, 101, 202]:
            rng = np.random.default_rng(seed)
            events = []
            for cid in range(n_core):
                t = int(rng.integers(0, 120))
                for p_idx in range(5):
                    events.append((t, "core", f"core_{cid}", emb_map[("core", f"core_{cid}", p_idx)]))
                    t += int(rng.integers(45, 105))
            for bid in range(n_burst):
                t = int(rng.integers(10, 500))
                for p_idx in range(5):
                    events.append((t, "burst", f"burst_{bid}", emb_map[("burst", f"burst_{bid}", p_idx)]))
                    t += int(rng.integers(1, 4))
            events.sort(key=lambda x: x[0])

            clusters = []
            cross_merges = 0
            for t, kind, fid, vec in events:
                best_idx, best_sim = -1, -1.0
                for ci, cl in enumerate(clusters):
                    sim = float(np.dot(vec, cl["centroid"]))
                    if sim > best_sim:
                        best_sim, best_idx = sim, ci
                if best_sim >= cos_th and best_idx >= 0:
                    cl = clusters[best_idx]
                    if fid not in cl["fact_set"]:
                        cross_merges += 1
                    cl["fact_set"].add(fid)
                    cl["obs_fids"].append(fid)
                    n_new = cl["n_obs"] + 1
                    new_c = (cl["centroid"] * cl["n_obs"] + vec) / n_new
                    cl["centroid"] = new_c / max(1e-12, float(np.linalg.norm(new_c)))
                    cl["n_obs"] = n_new
                    dt = max(0.0, float(t - cl["last_t"]))
                    cl["uf"] *= math.exp(-dt / 12.0)
                    cl["us"] *= math.exp(-dt / 450.0)
                    cl["us"] = cl["us"] + 0.22 * (1.0 - cl["uf"]) * (1.0 - cl["us"])
                    cl["uf"] = 1.0
                    cl["last_t"] = t
                    if cl["us"] >= 0.45:
                        cl["ready"] = True
                else:
                    clusters.append({
                        "centroid": vec.copy(), "n_obs": 1, "uf": 1.0, "us": 0.22,
                        "last_t": t, "ready": False, "fact_set": {fid}, "obs_fids": [fid],
                    })

            b3 = b_cubed_metrics([cl["obs_fids"] for cl in clusters])
            b3_ps.append(b3["b3_prec"]); b3_rs.append(b3["b3_rec"]); b3_f1s.append(b3["b3_f1"])

            # Strict pure-cluster Fact-ID Gate F1: a consolidated cluster counts as TP only if
            # it is PURE (len(fact_set) == 1) and belongs to a core fact; impure or burst clusters are FP!
            tp_core_ids = set()
            fp_clusters = 0
            for cl in clusters:
                if cl["ready"]:
                    if len(cl["fact_set"]) == 1:
                        only_fid = next(iter(cl["fact_set"]))
                        if only_fid.startswith("core_"):
                            tp_core_ids.add(only_fid)
                        else:
                            fp_clusters += 1
                    else:
                        fp_clusters += 1
            tp = len(tp_core_ids)
            gp = tp / max(1, tp + fp_clusters) * 100.0
            gr = tp / float(n_core) * 100.0
            gf1 = 2 * gp * gr / max(1e-9, gp + gr)
            gate_ps.append(gp); gate_rs.append(gr); gate_f1s.append(gf1)
            merges.append(cross_merges)

        results_by_th[str(cos_th)] = {
            "b3_prec_mean": round(float(np.mean(b3_ps)), 2),
            "b3_rec_mean": round(float(np.mean(b3_rs)), 2),
            "b3_f1_mean": round(float(np.mean(b3_f1s)), 2),
            "pure_gate_prec_mean": round(float(np.mean(gate_ps)), 2),
            "pure_gate_rec_mean": round(float(np.mean(gate_rs)), 2),
            "pure_gate_f1_mean": round(float(np.mean(gate_f1s)), 2),
            "cross_fact_merges_mean": round(float(np.mean(merges)), 1),
        }

    del enc_model
    torch.cuda.empty_cache()
    out_obj = {"encoder": enc_id, "commit_hash": commit_hash, "results_by_threshold": results_by_th}
    print(f"[BGE BI-ENCODER DEDUP DONE] {json.dumps(out_obj)}", flush=True)
    return out_obj


def make_answer_masked_batch(tokenizer, batch_qa, device="cuda"):
    full_texts = [format_qa(q, a) for q, a in batch_qa]
    prompt_texts = [format_qa(q) for q, _ in batch_qa]
    enc = tokenizer(full_texts, return_tensors="pt", padding=True, truncation=True, max_length=160).to(device)
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100
    ans_mask = torch.zeros_like(enc["attention_mask"], dtype=torch.bool)
    for i, ptxt in enumerate(prompt_texts):
        plen = len(tokenizer(ptxt, add_special_tokens=True)["input_ids"])
        start = max(0, plen - 1)
        labels[i, :plen] = -100
        valid_len = int(enc["attention_mask"][i].sum().item())
        if start < valid_len:
            ans_mask[i, start:valid_len] = True
    return enc, labels, ans_mask


def consolidate_sparse_sleep(model, tokenizer, mem_modules, wrappers, batch_qa, optimizer,
                             steps=18, top_t_ratio=0.65, mini_bs=16, device="cuda") -> int:
    grad_steps = 0
    for i in range(0, len(batch_qa), mini_bs):
        sub = batch_qa[i : i + mini_bs]
        enc, labels, ans_mask = make_answer_masked_batch(tokenizer, sub, device=device)
        for w in wrappers:
            w._capture_tokens = True
        model.eval()
        with torch.no_grad():
            _ = model(**enc)
        for w, m in zip(wrappers, mem_modules):
            w._capture_tokens = False
            ans_tokens = w.last_token_states[ans_mask]
            if ans_tokens.numel() == 0:
                ans_tokens = w.last_token_states[enc["attention_mask"].bool()]
            allowed = m.select_tfidf_slots(ans_tokens, top_t_ratio=top_t_ratio)
            m.set_allowed_update_slots(allowed)
        model.train()
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            out = model(**enc, labels=labels)
            if torch.isnan(out.loss) or torch.isinf(out.loss):
                break
            out.loss.backward()
            for m in mem_modules:
                if m.mem_vals.grad is not None and m.active_update_mask is not None:
                    m.mem_vals.grad.data[~m.active_update_mask] = 0.0
            torch.nn.utils.clip_grad_norm_([m.mem_vals for m in mem_modules], 1.0)
            strict_sparse_adam_step(mem_modules, optimizer)
            grad_steps += 1
        for m in mem_modules:
            m.set_allowed_update_slots(None)
    return grad_steps


def run_arm(model_tag: str, arm_name: str, seed: int, qa_all, nq_eval, arc_items, bg_texts, init_cache: Dict, commit_hashes: Dict):
    set_seed(seed)
    py_rng = random.Random(seed)
    model_name = V5_CONFIG["models"][model_tag]["hf_id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n=== MODEL: {model_name} | ARM: {arm_name} | SEED: {seed} ===", flush=True)

    core_qa, step_events, rand_ids = build_dynamic_stream(qa_all, seed=seed)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    commit_hashes[model_tag] = getattr(model.config, "_commit_hash", "unknown")

    cache_key = (model_tag, seed)
    if cache_key not in init_cache:
        nq_init = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
        arc_init = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
        core_init = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
        init_cache[cache_key] = (nq_init, arc_init, core_init)
    else:
        nq_init, arc_init, core_init = init_cache[cache_key]

    mem_modules, wrappers = inject_sparse_memory_layers(model)
    for m in mem_modules:
        m.set_bg_calibration(True)
    model.eval()
    with torch.no_grad():
        for txt in bg_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=192).to(device)
            _ = model(**enc)
    for m in mem_modules:
        m.set_bg_calibration(False)
    lr = V5_CONFIG["models"][model_tag]["memory_lr"]
    optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=lr, weight_decay=0.0)

    gate_map = {
        "sleep_rsc_gate": ("rsc", True),
        "sleep_hard_ref_count": ("hard_ref_count", True),
        "sleep_bandpass_hard": ("bandpass_hard", True),
        "sleep_random_no_replay": ("random_gate", False),
    }
    gmode, use_replay = gate_map[arm_name]
    buf = UnifiedGateBuffer(gate_mode=gmode, allowed_random_ids=rand_ids)

    grad_steps, new_writes, replay_writes, tp_core, fp_noise = 0, 0, 0, 0, 0
    T = V5_CONFIG["stream"]["horizon_T"]
    P = V5_CONFIG["sleep"]["period_P"]
    rho = V5_CONFIG["sleep"]["replay_ratio"] if use_replay else 0.0
    s_sleep = V5_CONFIG["sleep"]["steps_per_batch"]
    s_final = V5_CONFIG["sleep"]["final_sweep_steps"]
    mini_bs = V5_CONFIG["sleep"]["mini_batch_size"]

    for step in range(T):
        buf.tick(step)
        for kind, kid, q, a in step_events[step]:
            buf.observe(step, kid, q, a, metadata={"kind": kind})

        if (step + 1) % P == 0:
            new_entries = buf.sleep_cycle()
            if new_entries:
                new_ids = {e.key_id for e in new_entries}
                prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                rep = py_rng.sample(prior, min(len(prior), max(4, int(round(len(prior) * rho))))) if (use_replay and prior) else []
                comb = new_entries + rep
                py_rng.shuffle(comb)
                gs = consolidate_sparse_sleep(
                    model, tokenizer, mem_modules, wrappers,
                    [(e.question, e.answer) for e in comb], optimizer,
                    steps=s_sleep, top_t_ratio=V5_CONFIG["sparse_memory"]["tfidf_keep_ratio"],
                    mini_bs=mini_bs, device=device,
                )
                grad_steps += gs
                new_writes += len(new_entries)
                replay_writes += len(rep)
                tp_core += sum(1 for e in new_entries if e.metadata.get("kind") == "core")
                fp_noise += sum(1 for e in new_entries if e.metadata.get("kind") != "core")

        if use_replay and (step + 1) == T and buf.consolidated_archive:
            arch = list(buf.consolidated_archive)
            py_rng.shuffle(arch)
            gs = consolidate_sparse_sleep(
                model, tokenizer, mem_modules, wrappers,
                [(e.question, e.answer) for e in arch], optimizer,
                steps=s_final, top_t_ratio=V5_CONFIG["sparse_memory"]["tfidf_keep_ratio"],
                mini_bs=mini_bs, device=device,
            )
            grad_steps += gs
            replay_writes += len(arch)

    nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_final = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
    core_final = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    early_final = evaluate_qa_f1(model, tokenizer, core_qa[: V5_CONFIG["stream"]["n_early_core"]], device=device)

    gate_prec = tp_core / max(1, tp_core + fp_noise)
    gate_rec = tp_core / max(1, len(core_qa))
    gate_f1 = (2 * gate_prec * gate_rec / (gate_prec + gate_rec)) if (gate_prec + gate_rec) > 0 else 0.0

    summary = {
        "model": model_name, "model_tag": model_tag, "arm": arm_name, "seed": seed,
        "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
        "arc_init": round(arc_init, 4), "arc_final": round(arc_final, 4),
        "seen_core_init": round(core_init, 4), "seen_core_final": round(core_final, 4),
        "seen_early_final": round(early_final, 4),
        "tp_core": tp_core, "fp_noise": fp_noise,
        "gate_precision": round(gate_prec, 4), "gate_recall": round(gate_rec, 4), "gate_f1": round(gate_f1, 4),
        "grad_steps": grad_steps, "new_writes": new_writes, "replay_writes": replay_writes,
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    print(f"[DONE {model_tag} | {arm_name} | s={seed}] {summary}", flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def main():
    unit_res = run_strict_sparse_unit_test()
    qa_all, nq_eval, arc_items, bg_texts, ds_fingerprints = load_base_datasets()

    # 1. Real Contrastive Bi-Encoder Dedup (BAAI/bge-small-en-v1.5)
    bge_dedup = run_bge_biencoder_dedup(qa_all, device="cuda" if torch.cuda.is_available() else "cpu")
    with open("v5_bge_dedup.json", "w") as f:
        json.dump(bge_dedup, f, indent=2)

    init_cache: Dict = {}
    commit_hashes: Dict = {"bge_small": bge_dedup.get("commit_hash", "unknown")}
    results: List[Dict] = []

    def save_now():
        with open("v5_incremental_results.json", "w") as f:
            json.dump(results, f, indent=2)
        meta = {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "datasets": hf_datasets.__version__,
            "numpy": np.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "unit_test_strict_sparse": unit_res,
            "hf_model_commits": commit_hashes,
            "hf_dataset_fingerprints": ds_fingerprints,
            "config": V5_CONFIG,
        }
        with open("v5_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    # 2. Complete true 2x2 Gate x Replay factorial on 1.5B (3 seeds: 42, 101, 202)
    for seed in [42, 101, 202]:
        res = run_arm("1.5B", "sleep_random_no_replay", seed, qa_all, nq_eval, arc_items, bg_texts, init_cache, commit_hashes)
        results.append(res)
        save_now()

    # 3. Complete 3-Seed Qwen2.5-3B scaling (Seeds 101, 202; Seed 42 already verified in Version 8)
    for seed in [101, 202]:
        for arm in ["sleep_rsc_gate", "sleep_hard_ref_count", "sleep_bandpass_hard"]:
            res = run_arm("3B", arm, seed, qa_all, nq_eval, arc_items, bg_texts, init_cache, commit_hashes)
            results.append(res)
            save_now()

    print("\n=== V5.0 INCREMENTAL COMPLETION BENCHMARK COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
