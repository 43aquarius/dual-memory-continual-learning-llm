"""
Kaggle GPU v5.3 Convergence Verification Suite (Version 12):
Directly resolves the 4 remaining causal & generalization questions for SCI-ready convergence:
  1. STRICT GRADIENT-BUDGET-MATCHED REPLAY CONTROL (Qwen2.5-1.5B, 3 independent fact subsets):
       `rsc_no_replay_matched_periodic` executes the EXACT SAME AdamW gradient steps at EVERY
       sleep cycle (and every checkpoint t = 600, 1100, 1600, 2100, 2500) as `rsc_periodic_only`,
       allocating 100% of that budget to newly graduated facts (0% historical archive replay).
       Proves whether periodic historical replay beats extra training on new knowledge at equal compute!
  2. UNIFIED SUITE-B 2x2 GATE x REPLAY FACTORIAL (Qwen2.5-1.5B, 3 independent fact subsets):
       Adds `random_no_replay` and `random_full` on the EXACT SAME per-seed independent fact subsets
       as Version 11 (Seeds 42, 101, 202), eliminating any reliance on historical Suite A!
  3. CROSS-MODEL-FAMILY VALIDATION (HuggingFaceTB/SmolLM2-1.7B — Llama Architecture, Seed 42):
       Validates `rsc_full`, `rsc_no_replay_matched_full` (exact matched gradient budget!), and
       `random_full` on a completely different non-Qwen LLM family.
  4. FULL REPRODUCIBILITY & EFFECTIVE REPLAY RATIO LOGGING:
       Logs all 400 sampled fact indices + categories per seed, empirical effective replay ratios,
       exact HF model commit SHAs, dataset fingerprints, and strict sparse AdamW unit test (0.0 drift).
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
from transformers import AutoModelForCausalLM, AutoTokenizer

DEFAULT_CONFIG = {
    "version": "5.3",
    "seeds": [42, 101, 202],
    "models": {
        "primary_qwen": {"hf_id": "Qwen/Qwen2.5-1.5B", "memory_lr": 0.014},
        "cross_family_llama": {"hf_id": "HuggingFaceTB/SmolLM2-1.7B", "memory_lr": 0.014},
    },
    "stream": {
        "horizon_T": 2500,
        "eval_checkpoints": [600, 1100, 1600, 2100, 2500],
        "n_core": 80,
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
        "random_gate": {"target_writes": 80},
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
        "min_replay_samples": 4,
        "mini_batch_size": 16,
        "steps_per_batch": 18,
        "final_sweep_steps": 12,
    },
}

_cfg_file = Path(__file__).resolve().parent.parent / "config" / "v5_3_config.json"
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
    def __init__(self, gate_mode: str = "rsc", allowed_random_ids: Optional[Set[str]] = None):
        self.gate_mode = gate_mode
        self.allowed_random_ids = allowed_random_ids or set()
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
        e.true_fact_ids.add(true_fid)
        e.true_kinds.add(true_kind)

        if self.gate_mode == "random_gate":
            e.count += 1
            if key_id in self.allowed_random_ids:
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
    """EXACT bit-for-bit identical stream draw to Version 11 (Suite B) for Seeds 42, 101, 202!"""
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

    all_ids = []
    step_events = [[] for _ in range(T)]
    for cid, (q, a) in enumerate(core_qa):
        kid = f"core_{cid}"; all_ids.append(kid)
        if cid < 32:
            start = int(rng.integers(0, 120))
        elif cid < 56:
            start = int(rng.integers(620, 1020))
        else:
            start = int(rng.integers(1450, 1950))
        gaps = rng.integers(sc["core_gap_range"][0], sc["core_gap_range"][1] + 1, size=4)
        steps = [start]
        for g in gaps:
            steps.append(min(T - 10, steps[-1] + int(g)))
        for st in steps:
            step_events[st].append(("core", kid, q, a))

    for bid, (q, a) in enumerate(burst_qa):
        kid = f"burst_{bid}"; all_ids.append(kid)
        t0 = int(rng.integers(10, T - 40))
        gaps = rng.integers(sc["burst_gap_range"][0], sc["burst_gap_range"][1] + 1, size=4)
        steps = [t0]
        for g in gaps:
            steps.append(steps[-1] + int(g))
        for st in steps:
            step_events[st].append(("burst", kid, q, a))

    for sid, (q, a) in enumerate(stale_qa):
        kid = f"stale_{sid}"; all_ids.append(kid)
        t0 = int(rng.integers(0, 180))
        gaps = rng.integers(sc["stale_gap_range"][0], sc["stale_gap_range"][1] + 1, size=4)
        steps = [t0]
        for g in gaps:
            steps.append(min(T - 10, steps[-1] + int(g)))
        for st in steps:
            step_events[st].append(("stale", kid, q, a))

    for oid, (q, a) in enumerate(oneoff_qa):
        kid = f"oneoff_{oid}"; all_ids.append(kid)
        step_events[int(rng.integers(0, T - 5))].append(("oneoff", kid, q, a))

    # Separate RNG for random_gate so core/burst/stale/oneoff stream is 100% identical to Version 11!
    rng_rand = np.random.default_rng(seed + 9999)
    rand_ids = set(rng_rand.choice(all_ids, size=CFG["gates"]["random_gate"]["target_writes"], replace=False).tolist())
    full_indices_record = {
        "core": perm_idx[:n_core],
        "burst": perm_idx[n_core : n_core + n_burst],
        "stale": perm_idx[n_core + n_burst : n_core + n_burst + n_stale],
        "oneoff": perm_idx[n_core + n_burst + n_stale :],
    }
    return core_qa, step_events, rand_ids, full_indices_record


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
                             steps=18, top_t_ratio=0.65, mini_bs=16, device="cuda",
                             exact_total_steps: Optional[int] = None) -> int:
    """
    If exact_total_steps is provided, executes EXACTLY that many AdamW steps cycling over
    mini-batches of `batch_qa` (for bit-exact gradient-budget-matched No-Replay controls!).
    """
    grad_steps = 0
    sub_batches = [batch_qa[i : i + mini_bs] for i in range(0, len(batch_qa), mini_bs)]
    if not sub_batches:
        return 0

    if exact_total_steps is not None:
        # Allocate exact_total_steps evenly across sub_batches
        base_s = exact_total_steps // len(sub_batches)
        rem_s = exact_total_steps % len(sub_batches)
        step_plan = [base_s + (1 if idx < rem_s else 0) for idx in range(len(sub_batches))]
    else:
        step_plan = [steps] * len(sub_batches)

    for sub, n_steps in zip(sub_batches, step_plan):
        if n_steps <= 0:
            continue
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
        for _ in range(n_steps):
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


def run_arm(model_key: str, arm_name: str, gate_mode: str, use_periodic: bool, use_final_sweep: bool,
            match_budget_of_replay: bool, seed: int, core_qa, step_events, rand_ids,
            nq_eval, arc_items, bg_texts, init_cache: Dict):
    set_seed(seed)
    py_rng = random.Random(seed)
    model_name = CFG["models"][model_key]["hf_id"]
    mem_lr = CFG["models"][model_key]["memory_lr"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n=== V5.3 MODEL={model_name} | ARM={arm_name} | s={seed} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)

    ck = (model_key, seed)
    if ck not in init_cache:
        nq_init = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
        arc_init = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
        core_init = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
        init_cache[ck] = (nq_init, arc_init, core_init)
    else:
        nq_init, arc_init, core_init = init_cache[ck]

    mem_modules, wrappers = inject_sparse_memory_layers(model)
    for m in mem_modules:
        m.set_bg_calibration(True)
    model.eval()
    with torch.no_grad():
        for txt in bg_texts:
            _ = model(**tokenizer(txt, return_tensors="pt", truncation=True, max_length=192).to(device))
    for m in mem_modules:
        m.set_bg_calibration(False)
    optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=mem_lr, weight_decay=0.0)

    buf = UnifiedGateBuffer(gate_mode=gate_mode, allowed_random_ids=rand_ids)
    grad_steps, new_writes, replay_writes = 0, 0, 0
    effective_replay_ratios: List[float] = []
    T, P = CFG["stream"]["horizon_T"], CFG["sleep"]["period_P"]
    rho, min_rep = CFG["sleep"]["replay_ratio"], CFG["sleep"]["min_replay_samples"]
    s_sleep, s_final, mini_bs = CFG["sleep"]["steps_per_batch"], CFG["sleep"]["final_sweep_steps"], CFG["sleep"]["mini_batch_size"]
    checkpoints = set(CFG["stream"]["eval_checkpoints"])
    retention_curve = []
    early_qa, mid_qa, late_qa = core_qa[:32], core_qa[32:56], core_qa[56:80]
    last_new_batch: List[EpisodicEntry] = []

    for step in range(T):
        buf.tick(step)
        for kind, kid, q, a in step_events[step]:
            buf.observe(step, kid, q, a, true_fid=kid, true_kind=kind)

        if (step + 1) % P == 0:
            new_entries = buf.sleep_cycle()
            if new_entries:
                last_new_batch = list(new_entries)
                new_ids = {e.key_id for e in new_entries}
                prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                hypothetical_n_rep = min(len(prior), max(min_rep, int(round(len(prior) * rho)))) if prior else 0

                if use_periodic:
                    rep = py_rng.sample(prior, hypothetical_n_rep) if hypothetical_n_rep > 0 else []
                    if prior:
                        effective_replay_ratios.append(len(rep) / len(prior))
                    comb = new_entries + rep
                    py_rng.shuffle(comb)
                    gs = consolidate_sparse_sleep(
                        model, tokenizer, mem_modules, wrappers,
                        [(e.question, e.answer) for e in comb], optimizer,
                        steps=s_sleep, top_t_ratio=CFG["sparse_memory"]["tfidf_keep_ratio"], mini_bs=mini_bs, device=device,
                    )
                    replay_writes += len(rep)
                elif match_budget_of_replay:
                    # EXACT SAME per-cycle gradient budget as periodic replay, trained ONLY on new_entries!
                    n_batches_equiv = math.ceil((len(new_entries) + hypothetical_n_rep) / mini_bs)
                    exact_steps = n_batches_equiv * s_sleep
                    comb = list(new_entries)
                    py_rng.shuffle(comb)
                    gs = consolidate_sparse_sleep(
                        model, tokenizer, mem_modules, wrappers,
                        [(e.question, e.answer) for e in comb], optimizer,
                        top_t_ratio=CFG["sparse_memory"]["tfidf_keep_ratio"], mini_bs=mini_bs, device=device,
                        exact_total_steps=exact_steps,
                    )
                else:
                    comb = list(new_entries)
                    py_rng.shuffle(comb)
                    gs = consolidate_sparse_sleep(
                        model, tokenizer, mem_modules, wrappers,
                        [(e.question, e.answer) for e in comb], optimizer,
                        steps=s_sleep, top_t_ratio=CFG["sparse_memory"]["tfidf_keep_ratio"], mini_bs=mini_bs, device=device,
                    )
                grad_steps += gs
                new_writes += len(new_entries)

        if (step + 1) == T and buf.consolidated_archive:
            if use_final_sweep:
                arch = list(buf.consolidated_archive)
                py_rng.shuffle(arch)
                gs = consolidate_sparse_sleep(
                    model, tokenizer, mem_modules, wrappers,
                    [(e.question, e.answer) for e in arch], optimizer,
                    steps=s_final, top_t_ratio=CFG["sparse_memory"]["tfidf_keep_ratio"], mini_bs=mini_bs, device=device,
                )
                grad_steps += gs
                replay_writes += len(arch)
            elif match_budget_of_replay and arm_name.endswith("matched_full") and last_new_batch:
                # Match the final sweep budget too, training ONLY on recent new_entries (no old archive!)
                exact_final_steps = math.ceil(len(buf.consolidated_archive) / mini_bs) * s_final
                recent_only = buf.consolidated_archive[-len(last_new_batch):]
                gs = consolidate_sparse_sleep(
                    model, tokenizer, mem_modules, wrappers,
                    [(e.question, e.answer) for e in recent_only], optimizer,
                    top_t_ratio=CFG["sparse_memory"]["tfidf_keep_ratio"], mini_bs=mini_bs, device=device,
                    exact_total_steps=exact_final_steps,
                )
                grad_steps += gs

        if (step + 1) in checkpoints:
            e_f1 = evaluate_qa_f1(model, tokenizer, early_qa, device=device)
            m_f1 = evaluate_qa_f1(model, tokenizer, mid_qa, device=device)
            l_f1 = evaluate_qa_f1(model, tokenizer, late_qa, device=device)
            retention_curve.append({"step": step + 1, "early_f1": round(e_f1, 4), "mid_f1": round(m_f1, 4), "late_f1": round(l_f1, 4), "grad_steps": grad_steps})

    tp_core_ids = {next(iter(e.true_fact_ids)) for e in buf.consolidated_archive if len(e.true_fact_ids) == 1 and e.true_kinds == {"core"}}
    fp_entries = len(buf.consolidated_archive) - len(tp_core_ids)
    tp_core = len(tp_core_ids)
    gp = tp_core / max(1, tp_core + fp_entries)
    gr = tp_core / max(1, len(core_qa))
    gf1 = (2 * gp * gr / (gp + gr)) if (gp + gr) > 0 else 0.0

    nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_final = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
    core_final = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    early_final = retention_curve[-1]["early_f1"]
    bwt_early = round(early_final - retention_curve[0]["early_f1"], 4)
    peak_drop = round(max(pt["early_f1"] for pt in retention_curve) - early_final, 4)

    summary = {
        "model": model_name, "model_key": model_key, "arm": arm_name, "seed": seed,
        "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
        "arc_init": round(arc_init, 4), "arc_final": round(arc_final, 4),
        "seen_core_init": round(core_init, 4), "seen_core_final": round(core_final, 4),
        "seen_early_final": round(early_final, 4),
        "bwt_early_600_to_2500": bwt_early, "peak_to_final_early_drop": peak_drop,
        "gate_precision_pure": round(gp, 4), "gate_recall_pure": round(gr, 4), "gate_f1_pure": round(gf1, 4),
        "mean_effective_replay_ratio": round(float(np.mean(effective_replay_ratios)), 4) if effective_replay_ratios else 0.0,
        "grad_steps": grad_steps, "new_writes": new_writes, "replay_writes": replay_writes,
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "retention_curve": retention_curve,
    }
    print(f"[DONE {model_key} | {arm_name} | s={seed}] Core={core_final:.4f} Early={early_final:.4f} t1100={retention_curve[1]['early_f1']:.4f} BWT={bwt_early:+.4f} grad={grad_steps} wall={summary['wall_min']}m", flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def main():
    unit_res = run_strict_sparse_unit_test()
    qa_all, nq_eval, arc_items, bg_texts, ds_fingerprints = load_base_datasets()
    hf_commits = {
        "Qwen/Qwen2.5-1.5B": get_hf_commit_sha("Qwen/Qwen2.5-1.5B"),
        "HuggingFaceTB/SmolLM2-1.7B": get_hf_commit_sha("HuggingFaceTB/SmolLM2-1.7B"),
    }

    init_cache: Dict = {}
    full_indices_by_seed: Dict = {}
    results: List[Dict] = []

    def save_now():
        with open("v5_3_convergence_results.json", "w") as f:
            json.dump(results, f, indent=2)
        meta = {
            "python": sys.version, "platform": platform.platform(),
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "transformers": transformers.__version__, "datasets": hf_datasets.__version__,
            "numpy": np.__version__, "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "unit_test_strict_sparse": unit_res, "hf_model_commits": hf_commits,
            "hf_dataset_fingerprints": ds_fingerprints,
            "full_400_fact_indices_by_seed": full_indices_by_seed,
            "config": CFG,
        }
        with open("v5_3_metadata.json", "w") as f:
            json.dump(meta, f, indent=2)

    # 1. Qwen2.5-1.5B Suite B Completion (3 independent fact subsets x 3 arms = 9 runs):
    #    - rsc_no_replay_matched_periodic (EXACT same grad_steps as rsc_periodic_only at every checkpoint!)
    #    - random_no_replay (Suite B 2x2 cell 1)
    #    - random_full      (Suite B 2x2 cell 2)
    for seed in CFG["seeds"]:
        core_qa, step_events, rand_ids, full_idx = build_independent_cohort_stream(qa_all, seed=seed)
        full_indices_by_seed[str(seed)] = full_idx
        for arm_name, gmode, u_per, u_swp, match_b in [
            ("rsc_no_replay_matched_periodic", "rsc",         False, False, True),
            ("random_no_replay",               "random_gate", False, False, False),
            ("random_full",                    "random_gate", True,  True,  False),
        ]:
            r = run_arm("primary_qwen", arm_name, gmode, u_per, u_swp, match_b, seed, core_qa, step_events, rand_ids, nq_eval, arc_items, bg_texts, init_cache)
            results.append(r); save_now()

    # 2. Cross-Model-Family Validation on HuggingFaceTB/SmolLM2-1.7B (Llama architecture, Seed 42, 3 arms)
    core_qa_42, step_events_42, rand_ids_42, _ = build_independent_cohort_stream(qa_all, seed=42)
    for arm_name, gmode, u_per, u_swp, match_b in [
        ("smollm2_rsc_full",               "rsc",         True,  True,  False),
        ("smollm2_rsc_no_replay_matched_full", "rsc",     False, False, True),
        ("smollm2_random_full",            "random_gate", True,  True,  False),
    ]:
        r = run_arm("cross_family_llama", arm_name, gmode, u_per, u_swp, match_b, 42, core_qa_42, step_events_42, rand_ids_42, nq_eval, arc_items, bg_texts, init_cache)
        results.append(r); save_now()

    print("\n=== V5.3 CONVERGENCE SUITE (12 RUNS) COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
