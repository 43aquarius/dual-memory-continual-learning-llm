"""
Kaggle GPU v5.2 Unified Single-Codebase Verification Suite (Version 11):
Eliminates ALL version-mixing, single-seed curve, BWT anchor, BGE metadata, and fixed-fact-subset issues:
  1. SINGLE UNIFIED CODEBASE (7 arms x 3 seeds = 21 runs on Qwen2.5-1.5B):
       - rsc_full          (Smooth RSC + Periodic 30% + Final 12-Step Sweep)
       - rsc_periodic_only (Smooth RSC + Periodic 30%, No Sweep)
       - rsc_sweep_only    (Smooth RSC + No Periodic, Final 12-Step Sweep)
       - rsc_no_replay     (Smooth RSC + 0% Replay, No Sweep)
       - hard_ref_full     (One-Sided Hard Refractory W=15 + Periodic 30% + Sweep)
       - bandpass_full     (Two-Sided Band-Pass Hard [15,300] + Periodic 30% + Sweep)
       - bge_e2e_rsc_full  (Oracle-Free BAAI/bge-small-en-v1.5 cos>=0.88 + Smooth RSC + Full Replay)
  2. INDEPENDENT FACT SUBSETS PER SEED (Seeds 42, 101, 202):
       Each seed draws an independent random permutation of TriviaQA facts (saved in v5_2_metadata.json),
       shared identically across all 7 arms within that seed, proving cross-fact generalization!
  3. 3-SEED RETENTION CURVES & TRUE POST-CONSOLIDATION BWT:
       Evaluates Early (0..31), Mid (32..55), Late (56..79) at t = [600, 1100, 1600, 2100, 2500]
       for ALL 3 seeds on ALL 7 arms! Since 100% of Early facts graduate by t <= 550 < 600,
       BWT_early = F_early(2500) - F_early(600) is true post-consolidation Backward Transfer,
       reported alongside Peak-to-Final Early-Cohort Retention Drop!
  4. FIXED FACT-LEVEL BGE E2E METRICS (3 SEEDS):
       Tracks complete `true_fact_ids` set and `obs_fids` list per cluster, reporting true
       observation-level B^3 Precision/Recall/F1 and strict pure-cluster Fact-ID Gate P/R/F1.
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
from huggingface_hub import HfApi
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

DEFAULT_CONFIG = {
    "version": "5.2",
    "seeds": [42, 101, 202],
    "independent_fact_subset_per_seed": True,
    "models": {
        "1.5B": {"hf_id": "Qwen/Qwen2.5-1.5B", "memory_lr": 0.014},
        "dedup_encoder": {"hf_id": "BAAI/bge-small-en-v1.5", "cos_threshold": 0.88},
    },
    "stream": {
        "horizon_T": 2500,
        "eval_checkpoints": [600, 1100, 1600, 2100, 2500],
        "n_core": 80,
        "cohorts": {"early": [0, 32], "mid": [32, 56], "late": [56, 80]},
        "n_burst": 80,
        "n_stale": 80,
        "n_oneoff": 160,
        "core_gap_range": [45, 105],
        "burst_gap_range": [1, 4],
        "stale_gap_range": [480, 560],
    },
    "eval": {"nq_samples": 512, "arc_samples": 256},
    "gates": {
        "rsc": {"tau_f": 12.0, "tau_s": 450.0, "eta": 0.22, "theta_cons": 0.45},
        "hard_ref_count": {"W_min": 15.0, "min_hits": 4},
        "bandpass_hard": {"W_min": 15.0, "W_max": 300.0, "min_hits": 4},
    },
    "sparse_memory": {
        "layer_fractions": [0.5, 0.75],
        "num_slots": 2048,
        "top_k": 8,
        "residual_scale": 0.25,
        "tfidf_keep_ratio": 0.65,
        "tfidf_bg_power": 1.15,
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

_cfg_file = Path(__file__).resolve().parent.parent / "config" / "v5_2_config.json"
CFG = json.loads(_cfg_file.read_text(encoding="utf-8")) if _cfg_file.exists() else DEFAULT_CONFIG


def get_hf_commit_sha(repo_id: str) -> str:
    try:
        return str(getattr(HfApi().model_info(repo_id), "sha", "unknown"))
    except Exception:
        return "unknown"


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
    diff_p2 = (m.mem_vals.detach()[:10] - snap_0_9).abs().max().item()
    assert diff_p2 == 0.0
    print(f"[UNIT TEST PASS] strict_sparse_adam_step: p1={diff_p1}, p2_momentum={diff_p2}", flush=True)
    return {"phase1_inactive_max_diff": diff_p1, "phase2_momentum_inactive_max_diff": diff_p2}


def normalize_answer(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def squad_token_f1(pred: str, gold: str) -> float:
    p_toks, g_toks = normalize_answer(pred).split(), normalize_answer(gold).split()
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
        plen = len(tokenizer(q_prompt, add_special_tokens=True)["input_ids"])
        full_texts = [q_prompt + " " + ct.strip() for ct in choice_texts]
        enc = tokenizer(full_texts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        logits = model(**enc).logits[:, :-1, :].float()
        targets, attn = enc["input_ids"][:, 1:], enc["attention_mask"][:, 1:]
        tok_lp = F.log_softmax(logits, dim=-1).gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)
        scores = []
        for ci in range(len(choice_texts)):
            valid_len = int(attn[ci].sum().item())
            start = max(0, plen - 1)
            scores.append(-1e9 if start >= valid_len else float(tok_lp[ci, start:valid_len].mean().item()))
        if int(np.argmax(scores)) == gold_idx:
            correct += 1
    return correct / max(1, len(arc_items))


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
    true_fact_ids: Set[str] = field(default_factory=set)
    true_kinds: Set[str] = field(default_factory=set)


class UnifiedGateBuffer:
    def __init__(self, gate_mode: str = "rsc"):
        self.gate_mode = gate_mode
        self.entries: Dict[str, EpisodicEntry] = {}
        self.consolidated_ids: Set[str] = set()
        self.consolidated_archive: List[EpisodicEntry] = []

    def tick(self, step: int) -> None:
        if self.gate_mode == "rsc":
            df = math.exp(-1.0 / CFG["gates"]["rsc"]["tau_f"])
            ds = math.exp(-1.0 / CFG["gates"]["rsc"]["tau_s"])
            for e in self.entries.values():
                e.u_fast *= df
                e.u_slow *= ds

    def observe(self, step: int, key_id: str, question: str, answer: str, true_fid: str, true_kind: str) -> None:
        if key_id in self.consolidated_ids:
            return
        if key_id not in self.entries:
            self.entries[key_id] = EpisodicEntry(key_id=key_id, question=question, answer=answer)
        e = self.entries[key_id]
        # Track ALL true fact IDs & kinds merged into this entry (fixes E2E metadata bug!)
        e.true_fact_ids.add(true_fid)
        e.true_kinds.add(true_kind)

        if self.gate_mode == "hard_ref_count":
            if step - e.last_step >= CFG["gates"]["hard_ref_count"]["W_min"]:
                e.count += 1
                e.last_step = step
                if e.count >= CFG["gates"]["hard_ref_count"]["min_hits"]:
                    e.ready = True
        elif self.gate_mode == "bandpass_hard":
            gap = step - e.last_step
            if e.count == 0 or gap > CFG["gates"]["bandpass_hard"]["W_max"]:
                e.count = 1
                e.last_step = step
            elif gap >= CFG["gates"]["bandpass_hard"]["W_min"]:
                e.count += 1
                e.last_step = step
                if e.count >= CFG["gates"]["bandpass_hard"]["min_hits"]:
                    e.ready = True
        elif self.gate_mode == "rsc":
            eta, theta = CFG["gates"]["rsc"]["eta"], CFG["gates"]["rsc"]["theta_cons"]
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
        self.hidden_size, self.num_slots, self.top_k, self.temperature = hidden_size, num_slots, top_k, temperature
        self.mem_keys = nn.Parameter(F.normalize(torch.randn(num_slots, hidden_size, dtype=torch.float32), dim=-1), requires_grad=False)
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
        tfidf = batch_counts[active] / (self.bg_slot_counts[active] ** CFG["sparse_memory"]["tfidf_bg_power"])
        n_keep = max(1, int(round(active.numel() * top_t_ratio)))
        return active[torch.topk(tfidf, k=min(n_keep, active.numel())).indices].tolist()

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
        self.orig_mlp, self.sparse_mem = orig_mlp, sparse_mem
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
    layer_indices = [int(n_layers * f) for f in CFG["sparse_memory"]["layer_fractions"]]
    hidden_size, device = model.config.hidden_size, next(model.parameters()).device
    mem_modules, wrappers = [], []
    for idx in layer_indices:
        mem = SparseKeyValueMemoryLayer(
            hidden_size=hidden_size, num_slots=CFG["sparse_memory"]["num_slots"],
            top_k=CFG["sparse_memory"]["top_k"], init_gate=CFG["sparse_memory"]["residual_scale"],
        ).to(device=device)
        wrapper = MemoryAugmentedMLPWrapper(layers[idx].mlp, mem)
        layers[idx].mlp = wrapper
        mem_modules.append(mem); wrappers.append(wrapper)
    return mem_modules, wrappers


def set_seed(seed: int) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_base_datasets():
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train[:2000]")
    qa_all = [(ex["question"], ex["answer"]["value"]) for ex in tqa if ex["question"] and ex["answer"]["value"]]
    nq = load_dataset("google-research-datasets/nq_open", split=f"validation[:{CFG['eval']['nq_samples']}]")
    nq_eval = [(ex["question"], list(ex["answer"])) for ex in nq if ex["question"] and ex["answer"]]
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{CFG['eval']['arc_samples']}]")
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


def build_independent_cohort_stream(qa_all, seed: int):
    """
    Each seed draws an INDEPENDENT random subset of 400 TriviaQA facts (shared across all 7 arms
    for that seed!), proving cross-fact-subset generalization!
    """
    rng = np.random.default_rng(seed)
    sc = CFG["stream"]
    T = sc["horizon_T"]
    n_core, n_burst, n_stale, n_oneoff = sc["n_core"], sc["n_burst"], sc["n_stale"], sc["n_oneoff"]
    total_needed = n_core + n_burst + n_stale + n_oneoff
    perm_idx = rng.choice(len(qa_all), size=total_needed, replace=False).tolist()
    sampled = [qa_all[i] for i in perm_idx]

    core_qa = sampled[:n_core]
    burst_qa = sampled[n_core : n_core + n_burst]
    stale_qa = sampled[n_core + n_burst : n_core + n_burst + n_stale]
    oneoff_qa = sampled[n_core + n_burst + n_stale :]

    step_events = [[] for _ in range(T)]
    for cid, (q, a) in enumerate(core_qa):
        if cid < 32:
            start = int(rng.integers(0, 120))      # 5th hit <= 119 + 4*105 = 539 -> graduates by t=550 < 600!
        elif cid < 56:
            start = int(rng.integers(620, 1020))   # Mid cohort
        else:
            start = int(rng.integers(1450, 1950))  # Late cohort
        gaps = rng.integers(sc["core_gap_range"][0], sc["core_gap_range"][1] + 1, size=4)
        steps = [start]
        for g in gaps:
            steps.append(min(T - 10, steps[-1] + int(g)))
        for st in steps:
            step_events[st].append(("core", f"core_{cid}", q, a))

    for bid, (q, a) in enumerate(burst_qa):
        t0 = int(rng.integers(10, T - 40))
        gaps = rng.integers(sc["burst_gap_range"][0], sc["burst_gap_range"][1] + 1, size=4)
        steps = [t0]
        for g in gaps:
            steps.append(steps[-1] + int(g))
        for st in steps:
            step_events[st].append(("burst", f"burst_{bid}", q, a))

    for sid, (q, a) in enumerate(stale_qa):
        t0 = int(rng.integers(0, 180))
        gaps = rng.integers(sc["stale_gap_range"][0], sc["stale_gap_range"][1] + 1, size=4)
        steps = [t0]
        for g in gaps:
            steps.append(min(T - 10, steps[-1] + int(g)))
        for st in steps:
            step_events[st].append(("stale", f"stale_{sid}", q, a))

    for oid, (q, a) in enumerate(oneoff_qa):
        step_events[int(rng.integers(0, T - 5))].append(("oneoff", f"oneoff_{oid}", q, a))

    return core_qa, step_events, perm_idx[:n_core]


def make_paraphrase(q: str, occ_idx: int) -> str:
    qc = q.strip().rstrip("?")
    templates = [
        q.strip(),
        f"Can you tell me {qc}?",
        f"Please answer this trivia question: {qc}?",
        f"Quick question regarding general knowledge: {qc}?",
        f"Do you happen to know {qc}?",
    ]
    return templates[occ_idx % len(templates)]


@torch.no_grad()
def build_bge_oracle_free_stream(step_events, device: str = "cuda"):
    enc_id = CFG["models"]["dedup_encoder"]["hf_id"]
    cos_th = CFG["models"]["dedup_encoder"]["cos_threshold"]
    tok = AutoTokenizer.from_pretrained(enc_id)
    enc_model = AutoModel.from_pretrained(enc_id).to(device)
    enc_model.eval()

    occ_count: Dict[str, int] = {}
    flat_events = []
    for t, evs in enumerate(step_events):
        for kind, true_kid, q, a in evs:
            idx = occ_count.get(true_kid, 0)
            occ_count[true_kid] = idx + 1
            flat_events.append((t, kind, true_kid, make_paraphrase(q, idx), a))

    texts = [x[3] for x in flat_events]
    embs = []
    for i in range(0, len(texts), 64):
        inp = tok(texts[i : i + 64], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        embs.append(F.normalize(enc_model(**inp).last_hidden_state[:, 0].float(), dim=-1).cpu().numpy())
    embs = np.concatenate(embs, axis=0)
    del enc_model
    torch.cuda.empty_cache()

    clusters = []
    new_step_events = [[] for _ in range(len(step_events))]
    for (t, kind, true_kid, pq, a), vec in zip(flat_events, embs):
        best_i, best_s = -1, -1.0
        for ci, cl in enumerate(clusters):
            s = float(np.dot(vec, cl["centroid"]))
            if s > best_s:
                best_s, best_i = s, ci
        if best_s >= cos_th and best_i >= 0:
            cl = clusters[best_i]
            n_new = cl["n"] + 1
            nc = (cl["centroid"] * cl["n"] + vec) / n_new
            cl["centroid"] = nc / max(1e-12, float(np.linalg.norm(nc)))
            cl["n"] = n_new
            cl["obs_fids"].append(true_kid)
            cid_str = f"bge_cluster_{best_i}"
        else:
            cid_str = f"bge_cluster_{len(clusters)}"
            clusters.append({"centroid": vec.copy(), "n": 1, "obs_fids": [true_kid]})
        # Pass BOTH assigned cluster_id AND true_kid (only used for post-hoc evaluation, NEVER by gate!)
        new_step_events[t].append((kind, cid_str, true_kid, pq, a))

    b3 = b_cubed_metrics([cl["obs_fids"] for cl in clusters])
    pure_n = sum(1 for cl in clusters if len(set(cl["obs_fids"])) == 1)
    print(f"[BGE E2E STREAM] clusters={len(clusters)}, pure={pure_n} ({pure_n/max(1,len(clusters))*100:.1f}%), B3={b3}", flush=True)
    return new_step_events, b3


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
            m.set_allowed_update_slots(m.select_tfidf_slots(ans_tokens, top_t_ratio=top_t_ratio))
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


def run_arm(arm_name: str, gate_mode: str, use_periodic: bool, use_final_sweep: bool,
            seed: int, core_qa, step_events, bge_events_and_b3, nq_eval, arc_items, bg_texts, init_cache: Dict):
    set_seed(seed)
    py_rng = random.Random(seed)
    model_name = CFG["models"]["1.5B"]["hf_id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    use_bge = (arm_name == "bge_e2e_rsc_full")
    print(f"\n=== V5.2 ARM: {arm_name} | seed={seed} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)

    if seed not in init_cache:
        nq_init = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
        arc_init = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
        core_init = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
        init_cache[seed] = (nq_init, arc_init, core_init)
    else:
        nq_init, arc_init, core_init = init_cache[seed]

    mem_modules, wrappers = inject_sparse_memory_layers(model)
    for m in mem_modules:
        m.set_bg_calibration(True)
    model.eval()
    with torch.no_grad():
        for txt in bg_texts:
            _ = model(**tokenizer(txt, return_tensors="pt", truncation=True, max_length=192).to(device))
    for m in mem_modules:
        m.set_bg_calibration(False)
    optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=CFG["models"]["1.5B"]["memory_lr"], weight_decay=0.0)

    buf = UnifiedGateBuffer(gate_mode=gate_mode)
    grad_steps, new_writes, replay_writes = 0, 0, 0
    T, P = CFG["stream"]["horizon_T"], CFG["sleep"]["period_P"]
    rho = CFG["sleep"]["replay_ratio"] if use_periodic else 0.0
    s_sleep, s_final, mini_bs = CFG["sleep"]["steps_per_batch"], CFG["sleep"]["final_sweep_steps"], CFG["sleep"]["mini_batch_size"]
    checkpoints = set(CFG["stream"]["eval_checkpoints"])
    retention_curve = []

    early_qa, mid_qa, late_qa = core_qa[:32], core_qa[32:56], core_qa[56:80]
    active_events = bge_events_and_b3[0] if use_bge else step_events
    bge_b3 = bge_events_and_b3[1] if use_bge else None

    for step in range(T):
        buf.tick(step)
        if use_bge:
            for kind, cid_str, true_kid, pq, a in active_events[step]:
                buf.observe(step, cid_str, pq, a, true_fid=true_kid, true_kind=kind)
        else:
            for kind, kid, q, a in active_events[step]:
                buf.observe(step, kid, q, a, true_fid=kid, true_kind=kind)

        if (step + 1) % P == 0:
            new_entries = buf.sleep_cycle()
            if new_entries:
                new_ids = {e.key_id for e in new_entries}
                prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                rep = py_rng.sample(prior, min(len(prior), max(4, int(round(len(prior) * rho))))) if (use_periodic and prior) else []
                comb = new_entries + rep
                py_rng.shuffle(comb)
                gs = consolidate_sparse_sleep(
                    model, tokenizer, mem_modules, wrappers,
                    [(e.question, e.answer) for e in comb], optimizer,
                    steps=s_sleep, top_t_ratio=CFG["sparse_memory"]["tfidf_keep_ratio"], mini_bs=mini_bs, device=device,
                )
                grad_steps += gs
                new_writes += len(new_entries)
                replay_writes += len(rep)

        if use_final_sweep and (step + 1) == T and buf.consolidated_archive:
            arch = list(buf.consolidated_archive)
            py_rng.shuffle(arch)
            gs = consolidate_sparse_sleep(
                model, tokenizer, mem_modules, wrappers,
                [(e.question, e.answer) for e in arch], optimizer,
                steps=s_final, top_t_ratio=CFG["sparse_memory"]["tfidf_keep_ratio"], mini_bs=mini_bs, device=device,
            )
            grad_steps += gs
            replay_writes += len(arch)

        if (step + 1) in checkpoints:
            e_f1 = evaluate_qa_f1(model, tokenizer, early_qa, device=device)
            m_f1 = evaluate_qa_f1(model, tokenizer, mid_qa, device=device)
            l_f1 = evaluate_qa_f1(model, tokenizer, late_qa, device=device)
            retention_curve.append({"step": step + 1, "early_f1": round(e_f1, 4), "mid_f1": round(m_f1, 4), "late_f1": round(l_f1, 4), "grad_steps": grad_steps})

    # Strict pure-cluster Fact-ID Gate Precision / Recall / F1
    tp_core_ids: Set[str] = set()
    fp_entries = 0
    for e in buf.consolidated_archive:
        if len(e.true_fact_ids) == 1 and e.true_kinds == {"core"}:
            tp_core_ids.add(next(iter(e.true_fact_ids)))
        else:
            fp_entries += 1
    tp_core = len(tp_core_ids)
    gate_prec = tp_core / max(1, tp_core + fp_entries)
    gate_rec = tp_core / max(1, len(core_qa))
    gate_f1 = (2 * gate_prec * gate_rec / (gate_prec + gate_rec)) if (gate_prec + gate_rec) > 0 else 0.0

    nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_final = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
    core_final = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    early_final = retention_curve[-1]["early_f1"]
    early_at_600 = retention_curve[0]["early_f1"]
    early_peak = max(pt["early_f1"] for pt in retention_curve)
    bwt_early_600_to_2500 = round(early_final - early_at_600, 4)
    peak_to_final_drop = round(early_peak - early_final, 4)

    summary = {
        "model": model_name, "arm": arm_name, "seed": seed,
        "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
        "arc_init": round(arc_init, 4), "arc_final": round(arc_final, 4),
        "seen_core_init": round(core_init, 4), "seen_core_final": round(core_final, 4),
        "seen_early_final": round(early_final, 4),
        "bwt_early_600_to_2500": bwt_early_600_to_2500,
        "peak_to_final_early_drop": peak_to_final_drop,
        "tp_core_pure": tp_core, "fp_entries": fp_entries,
        "gate_precision_pure": round(gate_prec, 4), "gate_recall_pure": round(gate_rec, 4), "gate_f1_pure": round(gate_f1, 4),
        "bge_b3": bge_b3,
        "grad_steps": grad_steps, "new_writes": new_writes, "replay_writes": replay_writes,
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "retention_curve": retention_curve,
    }
    print(f"[DONE {arm_name} | s={seed}] Core={core_final:.4f} Early={early_final:.4f} BWT={bwt_early_600_to_2500:+.4f} Drop={peak_to_final_drop:.4f} GateF1={gate_f1:.3f} grad={grad_steps} wall={summary['wall_min']}m", flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def main():
    unit_res = run_strict_sparse_unit_test()
    qa_all, nq_eval, arc_items, bg_texts, ds_fingerprints = load_base_datasets()
    hf_commits = {
        "Qwen/Qwen2.5-1.5B": get_hf_commit_sha("Qwen/Qwen2.5-1.5B"),
        "BAAI/bge-small-en-v1.5": get_hf_commit_sha("BAAI/bge-small-en-v1.5"),
    }

    init_cache: Dict = {}
    seed_core_indices: Dict = {}
    results: List[Dict] = []

    def save_now():
        with open("v5_2_unified_21_results.json", "w") as f:
            json.dump(results, f, indent=2)
        meta = {
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "datasets": hf_datasets.__version__,
            "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "unit_test_strict_sparse": unit_res, "hf_model_commits": hf_commits,
            "hf_dataset_fingerprints": ds_fingerprints,
            "per_seed_core_triviaqa_indices": seed_core_indices,
            "config": CFG,
        }
        with open("v5_2_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    arms = [
        ("rsc_full",          "rsc",            True,  True),
        ("rsc_periodic_only", "rsc",            True,  False),
        ("rsc_sweep_only",    "rsc",            False, True),
        ("rsc_no_replay",     "rsc",            False, False),
        ("hard_ref_full",     "hard_ref_count", True,  True),
        ("bandpass_full",     "bandpass_hard",  True,  True),
        ("bge_e2e_rsc_full",  "rsc",            True,  True),
    ]

    for seed in CFG["seeds"]:
        core_qa, step_events, core_idx = build_independent_cohort_stream(qa_all, seed=seed)
        seed_core_indices[str(seed)] = core_idx
        bge_events_and_b3 = build_bge_oracle_free_stream(step_events, device="cuda" if torch.cuda.is_available() else "cpu")
        for arm_name, gmode, u_per, u_swp in arms:
            r = run_arm(arm_name, gmode, u_per, u_swp, seed, core_qa, step_events, bge_events_and_b3, nq_eval, arc_items, bg_texts, init_cache)
            results.append(r)
            save_now()

    print("\n=== V5.2 UNIFIED 21-RUN BENCHMARK COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
