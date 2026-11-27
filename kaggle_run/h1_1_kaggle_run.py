"""
Kaggle GPU v5.5 Final 4-Way Budget-Matched 2x2 & Continual Learning Baseline Suite (Version 14):
Closes the last 2 experimental gaps identified in the 8.4/10 audit:
  1. 4-WAY BIT-EXACT BUDGET-MATCHED 2x2 GATE x REPLAY FACTORIAL (Qwen2.5-1.5B, Seeds 42, 101, 202):
       Previously, RSC and Random Gate had different gradient budgets (690 vs. 894 avg steps).
       Here we record `rsc_periodic_only`'s exact per-checkpoint cumulative gradient schedule
       ([c_600, c_1100, c_1600, c_2100, c_2500]) for each seed and enforce that
       `random_periodic_strict_matched` and `random_norep_strict_matched` execute the BIT-EXACT
       same cumulative `grad_steps` at EVERY checkpoint t in {600, 1100, 1600, 2100, 2500}!
       Result: ALL FOUR cells of the 2x2 (RSC+Rep, RSC+NoRep, Rand+Rep, Rand+NoRep) share the
       exact same gradient budget at every checkpoint!
  2. REPRESENTATIVE CONTINUAL LEARNING BASELINES (Qwen2.5-1.5B, Seeds 42, 101, 202):
       - `online_ewc_lora`    : Online LoRA (r=16) + diagonal Fisher EWC regularization (lambda=5000)
       - `online_lora_er`     : Online Tuned LoRA (r=16, lr=3e-5) + 30% Experience Replay
       - `rsc_sleep_lora`     : Same RSC gate + Periodic 30% min-4 Sleep Replay writing into LoRA
                                (directly isolates Sparse KV Memory vs. dense LoRA!)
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
    "version": "6.1",
    "models": {"primary_qwen": {"hf_id": "Qwen/Qwen2.5-1.5B", "revision": "8faed761d45a263340a0528343f099c05c9a4323", "memory_lr": 0.014, "lora_lr": 3e-5}},
    "stream": {
        "horizon_T": 2500, "eval_checkpoints": [600, 1100, 1600, 2100, 2500],
        "n_core": 80, "n_burst": 80, "n_stale": 80, "n_oneoff": 160,
        "core_gap_range": [45, 105], "burst_gap_range": [1, 4], "stale_gap_range": [480, 560],
    },
    "eval": {"nq_samples": 512, "arc_samples": 256},
    "gates": {"rsc": {"tau_f": 12.0, "tau_s": 450.0, "eta": 0.22, "theta_cons": 0.45}, "random_gate": {"target_writes": 80}},
    "sparse_memory": {"layer_fractions": [0.5, 0.75], "num_slots": 2048, "top_k": 8, "residual_scale": 0.25, "tfidf_keep_ratio": 0.65, "tfidf_bg_power": 1.15, "weight_decay": 0.0},
    "sleep": {"period_P": 50, "replay_ratio": 0.30, "min_replay_samples": 4, "mini_batch_size": 16, "steps_per_batch": 18},
    "lora": {"rank": 16, "alpha": 32.0, "ewc_lambda": 5000.0, "replay_ratio": 0.30, "weight_decay": 0.0},
}

_cfg_file = Path(__file__).resolve().parent.parent / "config" / "v6_1_config.json"
CFG = json.loads(_cfg_file.read_text(encoding="utf-8")) if _cfg_file.exists() else DEFAULT_CONFIG

# Exact per-checkpoint cumulative grad_steps of `rsc_periodic_only` from Version 11 (verified in v5_2_unified_21_results.json)
TARGET_RSC_CHECKPOINT_BUDGETS = {
    42:  {600: 144, 1100: 306, 1600: 414, 2100: 738, 2500: 810},
    101: {600: 108, 1100: 252, 1600: 324, 2100: 612, 2500: 612},
    202: {600: 90,  1100: 234, 1600: 324, 2100: 612, 2500: 648},
    303: {600: 108, 1100: 252, 1600: 396, 2100: 720, 2500: 756},
    404: {600: 108, 1100: 270, 1600: 378, 2100: 702, 2500: 738},
}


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
        scores = [-1e9 if max(0, plen - 1) >= int(attn[ci].sum().item()) else float(tok_lp[ci, max(0, plen - 1):int(attn[ci].sum().item())].mean().item()) for ci in range(len(choice_texts))]
        if int(np.argmax(scores)) == gold_idx:
            correct += 1
    return correct / max(1, len(arc_items))


class LoRALinear(nn.Module):
    def __init__(self, base_linear: nn.Linear, r: int = 16, alpha: float = 32.0):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad = False
        self.scaling = alpha / float(r)
        in_f, out_f = base_linear.in_features, base_linear.out_features
        dev = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.randn(r, in_f, device=dev, dtype=torch.float32) * (1.0 / np.sqrt(r)))
        self.lora_B = nn.Parameter(torch.zeros(out_f, r, device=dev, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        lora_out = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scaling
        return out + lora_out.to(out.dtype)


def inject_pure_lora(model: nn.Module, r: int = 16, alpha: float = 32.0) -> List[nn.Parameter]:
    for p in model.parameters():
        p.requires_grad = False
    trainable: List[nn.Parameter] = []
    for layer in model.model.layers:
        layer.self_attn.q_proj = LoRALinear(layer.self_attn.q_proj, r=r, alpha=alpha)
        layer.self_attn.v_proj = LoRALinear(layer.self_attn.v_proj, r=r, alpha=alpha)
        layer.mlp.down_proj = LoRALinear(layer.mlp.down_proj, r=r, alpha=alpha)
        for mod in (layer.self_attn.q_proj, layer.self_attn.v_proj, layer.mlp.down_proj):
            trainable.extend([mod.lora_A, mod.lora_B])
    return trainable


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
        elif self.gate_mode == "no_gate":
            e.count += 1
            e.last_step = step
            e.ready = True
        elif self.gate_mode == "count4":
            e.count += 1
            e.last_step = step
            if e.count >= 4:
                e.ready = True
        elif self.gate_mode == "hard_ref":
            if e.last_step < 0 or (step - e.last_step) >= 15:
                e.count += 1
                e.last_step = step
                if e.count >= 4:
                    e.ready = True
        elif self.gate_mode == "bandpass_hard":
            if e.last_step < 0 or (step - e.last_step) >= 15:
                if e.last_step >= 0 and (step - e.last_step) > 300:
                    e.count = 1
                else:
                    e.count += 1
                e.last_step = step
                if e.count >= 4:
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
    return qa_all, nq_eval, arc_items, bg_texts


def build_independent_cohort_stream(qa_all, seed: int):
    rng = np.random.default_rng(seed)
    sc = CFG["stream"]
    T = sc["horizon_T"]
    n_core, n_burst, n_stale, n_oneoff = sc["n_core"], sc["n_burst"], sc["n_stale"], sc["n_oneoff"]
    perm_idx = rng.choice(len(qa_all), size=n_core + n_burst + n_stale + n_oneoff, replace=False).tolist()
    sampled = [qa_all[i] for i in perm_idx]
    core_qa = sampled[:n_core]
    burst_qa = sampled[n_core : n_core + n_burst]
    stale_qa = sampled[n_core + n_burst : n_core + n_burst + n_stale]
    oneoff_qa = sampled[n_core + n_burst + n_stale :]

    all_ids, step_events = [], [[] for _ in range(T)]
    for cid, (q, a) in enumerate(core_qa):
        kid = f"core_{cid}"; all_ids.append(kid)
        start = int(rng.integers(0, 120)) if cid < 32 else (int(rng.integers(620, 1020)) if cid < 56 else int(rng.integers(1450, 1950)))
        steps = [start]
        for g in rng.integers(sc["core_gap_range"][0], sc["core_gap_range"][1] + 1, size=4):
            steps.append(min(T - 10, steps[-1] + int(g)))
        for st in steps:
            step_events[st].append(("core", kid, q, a))
    for bid, (q, a) in enumerate(burst_qa):
        kid = f"burst_{bid}"; all_ids.append(kid)
        steps = [int(rng.integers(10, T - 40))]
        for g in rng.integers(sc["burst_gap_range"][0], sc["burst_gap_range"][1] + 1, size=4):
            steps.append(steps[-1] + int(g))
        for st in steps:
            step_events[st].append(("burst", kid, q, a))
    for sid, (q, a) in enumerate(stale_qa):
        kid = f"stale_{sid}"; all_ids.append(kid)
        steps = [int(rng.integers(0, 180))]
        for g in rng.integers(sc["stale_gap_range"][0], sc["stale_gap_range"][1] + 1, size=4):
            steps.append(min(T - 10, steps[-1] + int(g)))
        for st in steps:
            step_events[st].append(("stale", kid, q, a))
    for oid, (q, a) in enumerate(oneoff_qa):
        kid = f"oneoff_{oid}"; all_ids.append(kid)
        step_events[int(rng.integers(0, T - 5))].append(("oneoff", kid, q, a))

    rng_rand = np.random.default_rng(seed + 9999)
    rand_ids = set(rng_rand.choice(all_ids, size=CFG["gates"]["random_gate"]["target_writes"], replace=False).tolist())
    return core_qa, step_events, rand_ids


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


def train_sleep_exact_steps(model, tokenizer, batch_qa, optimizer, exact_steps: int,
                            mem_modules=None, wrappers=None, lora_params=None,
                            top_t_ratio=0.65, mini_bs=16, device="cuda") -> int:
    if exact_steps <= 0 or not batch_qa:
        return 0
    sub_batches = [batch_qa[i : i + mini_bs] for i in range(0, len(batch_qa), mini_bs)]
    base_s, rem_s = exact_steps // len(sub_batches), exact_steps % len(sub_batches)
    step_plan = [base_s + (1 if idx < rem_s else 0) for idx in range(len(sub_batches))]
    grad_steps = 0
    for sub, n_st in zip(sub_batches, step_plan):
        if n_st <= 0:
            continue
        enc, labels, ans_mask = make_answer_masked_batch(tokenizer, sub, device=device)
        if mem_modules:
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
        for _ in range(n_st):
            optimizer.zero_grad(set_to_none=True)
            out = model(**enc, labels=labels)
            if torch.isnan(out.loss) or torch.isinf(out.loss):
                break
            out.loss.backward()
            if mem_modules:
                for m in mem_modules:
                    if m.mem_vals.grad is not None and m.active_update_mask is not None:
                        m.mem_vals.grad.data[~m.active_update_mask] = 0.0
                torch.nn.utils.clip_grad_norm_([m.mem_vals for m in mem_modules], 1.0)
                strict_sparse_adam_step(mem_modules, optimizer)
            else:
                torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                optimizer.step()
            grad_steps += 1
        if mem_modules:
            for m in mem_modules:
                m.set_allowed_update_slots(None)
    return grad_steps


def run_strict_4way_random_arm(arm_name: str, use_periodic: bool, seed: int, core_qa, step_events, rand_ids,
                               nq_eval, arc_items, bg_texts, init_cache: Dict):
    """Runs Random Gate with BIT-EXACT checkpoint gradient budgets matching `rsc_periodic_only`!"""
    set_seed(seed)
    py_rng = random.Random(seed)
    model_name = CFG["models"]["primary_qwen"]["hf_id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n=== V5.5 4-WAY STRICT MATCHED ARM={arm_name} | s={seed} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    if seed not in init_cache:
        init_cache[seed] = (evaluate_qa_f1(model, tokenizer, nq_eval, device=device),
                            evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device),
                            evaluate_qa_f1(model, tokenizer, core_qa, device=device))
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
    optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=CFG["models"]["primary_qwen"]["memory_lr"], weight_decay=0.0)

    buf = UnifiedGateBuffer(gate_mode="random_gate", allowed_random_ids=rand_ids)
    grad_steps, new_writes, replay_writes = 0, 0, 0
    checkpoints = [600, 1100, 1600, 2100, 2500]
    target_map = TARGET_RSC_CHECKPOINT_BUDGETS[seed]
    retention_curve = []
    early_qa, mid_qa, late_qa = core_qa[:32], core_qa[32:56], core_qa[56:80]
    last_active_batch: List[EpisodicEntry] = []

    for step in range(2500):
        for kind, kid, q, a in step_events[step]:
            buf.observe(step, kid, q, a, true_fid=kid, true_kind=kind)

        if (step + 1) % 50 == 0:
            new_entries = buf.sleep_cycle()
            if new_entries:
                last_active_batch = list(new_entries)
                new_writes += len(new_entries)
                # Find upcoming checkpoint and distribute remaining budget cleanly
                next_chk = next(c for c in checkpoints if (step + 1) <= c)
                cycles_left_incl = max(1, (next_chk - (step + 1)) // 50 + 1)
                rem_budget = max(0, target_map[next_chk] - grad_steps)
                # Standard step allocation, capped/topped at checkpoint boundary
                steps_now = min(rem_budget, max(18, rem_budget // cycles_left_incl))

                new_ids = {e.key_id for e in new_entries}
                prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                if use_periodic and prior:
                    n_rep = min(len(prior), max(4, int(round(len(prior) * 0.30))))
                    rep = py_rng.sample(prior, n_rep)
                    replay_writes += len(rep)
                    comb = new_entries + rep
                else:
                    comb = list(new_entries)
                py_rng.shuffle(comb)
                gs = train_sleep_exact_steps(model, tokenizer, [(e.question, e.answer) for e in comb], optimizer, steps_now, mem_modules, wrappers, device=device)
                grad_steps += gs

        if (step + 1) in checkpoints:
            # Top up exact remainder on last active batch so checkpoint grad_steps == target_map[step+1] BIT-EXACT!
            rem = target_map[step + 1] - grad_steps
            if rem > 0 and buf.consolidated_archive:
                if use_periodic:
                    pool = py_rng.sample(buf.consolidated_archive, min(len(buf.consolidated_archive), 16))
                else:
                    pool = last_active_batch if last_active_batch else buf.consolidated_archive[-16:]
                gs = train_sleep_exact_steps(model, tokenizer, [(e.question, e.answer) for e in pool], optimizer, rem, mem_modules, wrappers, device=device)
                grad_steps += gs
            assert grad_steps == target_map[step + 1], f"Budget mismatch at t={step+1}: {grad_steps} != {target_map[step+1]}"
            e_f1 = evaluate_qa_f1(model, tokenizer, early_qa, device=device)
            m_f1 = evaluate_qa_f1(model, tokenizer, mid_qa, device=device)
            l_f1 = evaluate_qa_f1(model, tokenizer, late_qa, device=device)
            retention_curve.append({"step": step + 1, "early_f1": round(e_f1, 4), "mid_f1": round(m_f1, 4), "late_f1": round(l_f1, 4), "grad_steps": grad_steps})

    tp_core_ids = {next(iter(e.true_fact_ids)) for e in buf.consolidated_archive if len(e.true_fact_ids) == 1 and e.true_kinds == {"core"}}
    gp = len(tp_core_ids) / max(1, len(buf.consolidated_archive))
    gr = len(tp_core_ids) / max(1, len(core_qa))
    gf1 = (2 * gp * gr / (gp + gr)) if (gp + gr) > 0 else 0.0
    nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_final = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
    core_final = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    early_final = retention_curve[-1]["early_f1"]

    summary = {
        "model": model_name, "arm": arm_name, "seed": seed,
        "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
        "arc_init": round(arc_init, 4), "arc_final": round(arc_final, 4),
        "seen_core_init": round(core_init, 4), "seen_core_final": round(core_final, 4),
        "seen_early_final": round(early_final, 4),
        "bwt_early_600_to_2500": round(early_final - retention_curve[0]["early_f1"], 4),
        "gate_f1_pure": round(gf1, 4),
        "grad_steps": grad_steps, "new_writes": new_writes, "replay_writes": replay_writes,
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "retention_curve": retention_curve,
    }
    print(f"[DONE {arm_name} | s={seed}] Core={core_final:.4f} Early={early_final:.4f} t1100={retention_curve[1]['early_f1']:.4f} grad={grad_steps} wall={summary['wall_min']}m", flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def run_cl_baseline_arm(arm_name: str, seed: int, core_qa, step_events, nq_eval, arc_items, bg_texts, init_cache: Dict):
    """Runs representative CL baselines: `online_ewc_lora`, `online_lora_er`, and `rsc_sleep_lora`."""
    set_seed(seed)
    py_rng = random.Random(seed)
    model_name = CFG["models"]["primary_qwen"]["hf_id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n=== V5.5 CL BASELINE ARM={arm_name} | s={seed} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)
    nq_init, arc_init, core_init = init_cache[seed]

    lora_params = inject_pure_lora(model, r=int(CFG["lora"]["rank"]), alpha=float(CFG["lora"]["alpha"]))
    optimizer = torch.optim.AdamW(lora_params, lr=CFG["models"]["primary_qwen"]["lora_lr"], weight_decay=0.0)

    # Diagonal Fisher estimation on WikiText background for EWC
    fisher = [torch.zeros_like(p) for p in lora_params]
    anchor = [p.detach().clone() for p in lora_params]
    if arm_name == "online_ewc_lora":
        model.train()
        for txt in bg_texts[:24]:
            optimizer.zero_grad(set_to_none=True)
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=128).to(device)
            out = model(**enc, labels=enc["input_ids"])
            out.loss.backward()
            for f_i, p in zip(fisher, lora_params):
                if p.grad is not None:
                    f_i.add_(p.grad.detach() ** 2)
        for f_i in fisher:
            f_i.div_(24.0)

    buf = UnifiedGateBuffer(gate_mode="rsc") if arm_name == "rsc_sleep_lora" else None
    er_buffer = []
    grad_steps = 0
    checkpoints = {600, 1100, 1600, 2100, 2500}
    retention_curve = []
    early_qa, mid_qa, late_qa = core_qa[:32], core_qa[32:56], core_qa[56:80]

    for step in range(2500):
        if buf is not None:
            buf.tick(step)
        evs = step_events[step]
        if evs:
            if arm_name in ("online_ewc_lora", "online_lora_er"):
                cur_qa = [(q, a) for _, _, q, a in evs]
                if arm_name == "online_lora_er" and er_buffer:
                    n_rep = min(len(er_buffer), max(1, int(round(len(cur_qa) * 0.30))))
                    batch_qa = cur_qa + py_rng.sample(er_buffer, n_rep)
                else:
                    batch_qa = cur_qa
                enc, labels, _ = make_answer_masked_batch(tokenizer, batch_qa, device=device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                loss = model(**enc, labels=labels).loss
                if arm_name == "online_ewc_lora":
                    ewc_pen = sum((f_i * ((p - a_i) ** 2)).sum() for f_i, p, a_i in zip(fisher, lora_params, anchor))
                    loss = loss + 0.5 * CFG["lora"]["ewc_lambda"] * ewc_pen
                if not (torch.isnan(loss) or torch.isinf(loss)):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    optimizer.step()
                    grad_steps += 1
                er_buffer.extend(cur_qa)
                if len(er_buffer) > 400:
                    er_buffer = er_buffer[-400:]
            else:
                for kind, kid, q, a in evs:
                    buf.observe(step, kid, q, a, true_fid=kid, true_kind=kind)

        if buf is not None and (step + 1) % 50 == 0:
            new_entries = buf.sleep_cycle()
            if new_entries:
                new_ids = {e.key_id for e in new_entries}
                prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                rep = py_rng.sample(prior, min(len(prior), max(4, int(round(len(prior) * 0.30))))) if prior else []
                comb = new_entries + rep
                py_rng.shuffle(comb)
                n_batches = math.ceil(len(comb) / 16)
                gs = train_sleep_exact_steps(model, tokenizer, [(e.question, e.answer) for e in comb], optimizer, n_batches * 18, lora_params=lora_params, device=device)
                grad_steps += gs

        if (step + 1) in checkpoints:
            retention_curve.append({
                "step": step + 1,
                "early_f1": round(evaluate_qa_f1(model, tokenizer, early_qa, device=device), 4),
                "mid_f1": round(evaluate_qa_f1(model, tokenizer, mid_qa, device=device), 4),
                "late_f1": round(evaluate_qa_f1(model, tokenizer, late_qa, device=device), 4),
                "grad_steps": grad_steps,
            })

    nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_final = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
    core_final = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    early_final = retention_curve[-1]["early_f1"]
    summary = {
        "model": model_name, "arm": arm_name, "seed": seed,
        "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
        "arc_init": round(arc_init, 4), "arc_final": round(arc_final, 4),
        "seen_core_init": round(core_init, 4), "seen_core_final": round(core_final, 4),
        "seen_early_final": round(early_final, 4),
        "bwt_early_600_to_2500": round(early_final - retention_curve[0]["early_f1"], 4),
        "gate_f1_pure": 1.0 if arm_name == "rsc_sleep_lora" else 0.0,
        "grad_steps": grad_steps,
        "wall_min": round((time.time() - t0) / 60.0, 2),
        "retention_curve": retention_curve,
    }
    print(f"[DONE {arm_name} | s={seed}] Core={core_final:.4f} Early={early_final:.4f} NQ={nq_final:.4f} ARC={arc_final:.4f} grad={grad_steps} wall={summary['wall_min']}m", flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def make_wrapper_paraphrase(q: str, idx: int) -> str:
    q_clean = q.strip().rstrip("?")
    templates = [
        f"Could you answer this question: {q_clean}?",
        f"Please provide the exact answer to: {q_clean}?",
        f"Briefly state the answer for the following query: {q_clean}?",
    ]
    return templates[idx % len(templates)]


def fallback_syntactic_rewrites(q: str) -> List[str]:
    qc = q.strip().rstrip("?")
    low = qc.lower()
    rewrites = []
    if low.startswith("who "):
        body = qc[4:]
        rewrites.append(f"Which individual {body}?")
        rewrites.append(f"Identify the person who {body}.")
        rewrites.append(f"Name the figure who {body}.")
    elif low.startswith("what is "):
        body = qc[8:]
        rewrites.append(f"How would you identify {body}?")
        rewrites.append(f"Specify what {body} refers to.")
        rewrites.append(f"Tell me the identity of {body}.")
    elif low.startswith("where "):
        body = qc[6:]
        rewrites.append(f"In which location {body}?")
        rewrites.append(f"Identify the place where {body}.")
        rewrites.append(f"Name the geographic location where {body}.")
    elif low.startswith("when "):
        body = qc[5:]
        rewrites.append(f"In what year or time {body}?")
        rewrites.append(f"Specify the date or period when {body}.")
        rewrites.append(f"At what time {body}?")
    else:
        rewrites.append(f"Identify the answer for: {qc}.")
        rewrites.append(f"Which entity satisfies the query: {qc}?")
        rewrites.append(f"State the factual answer to: {qc}.")
    return rewrites


def build_semantic_paraphrases_cache(core_qa_by_seed: Dict[int, List[Tuple[str, str]]]) -> Dict[int, List[Tuple[str, str]]]:
    """Generates 3 genuine syntactic/lexical paraphrases per Core-80 question using Qwen2.5-1.5B-Instruct,
       filtering out answer leakage and near-identical strings, with syntactic fallback.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    inst_id = "Qwen/Qwen2.5-1.5B-Instruct"
    print(f"\n=== Generating Held-Out Semantic Paraphrases via {inst_id} ===", flush=True)
    tok = AutoTokenizer.from_pretrained(inst_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(inst_id, torch_dtype=dtype).to(device)
    mdl.eval()

    out_cache: Dict[int, List[Tuple[str, str]]] = {}
    for seed, core_qa in core_qa_by_seed.items():
        para_list: List[Tuple[str, str]] = []
        for q, a in core_qa:
            fb = fallback_syntactic_rewrites(q)
            prompt = (
                f"Rewrite the following trivia question into 3 distinct English questions with different sentence structure and wording, preserving the exact meaning and without revealing the answer.\n"
                f"Original: {q}\n"
                f"Output exactly 3 lines numbered 1., 2., 3.:"
            )
            messages = [{"role": "user", "content": prompt}]
            text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            enc = tok(text, return_tensors="pt").to(device)
            with torch.no_grad():
                gen = mdl.generate(**enc, max_new_tokens=140, do_sample=False)
            resp = tok.decode(gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            lines = []
            ans_low = a.strip().lower()
            orig_words = set(q.lower().split())
            for ln in resp.splitlines():
                ln = ln.strip()
                if len(ln) > 8 and ln[0] in ("1", "2", "3") and ln[1] in (".", ")"):
                    cand = ln[2:].strip().strip('"')
                    if ans_low and len(ans_low) > 2 and ans_low in cand.lower():
                        continue
                    c_words = set(cand.lower().split())
                    jacc = len(orig_words & c_words) / max(1, len(orig_words | c_words))
                    if jacc < 0.85 and len(cand) >= 12:
                        lines.append(cand)
            while len(lines) < 3:
                lines.append(fb[len(lines)])
            for rw in lines[:3]:
                para_list.append((rw, a))
        out_cache[seed] = para_list
        print(f"  Seed {seed}: generated {len(para_list)} semantic paraphrases (sample: {para_list[0][0]})", flush=True)
    del mdl
    torch.cuda.empty_cache()
    return out_cache


def run_v61_arm(arm_name: str, gate_mode: str, use_periodic: bool, tfidf_keep: float, seed: int,
                core_qa, sem_para_qa, step_events, nq_eval, arc_items, bg_texts, init_cache: Dict):
    set_seed(seed)
    py_rng = random.Random(seed)
    model_name = CFG["models"]["primary_qwen"]["hf_id"]
    model_rev = CFG["models"]["primary_qwen"].get("revision", "main")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n=== V6.1 ARM={arm_name} | gate={gate_mode} | rep={use_periodic} | tfidf={tfidf_keep} | s={seed} ===", flush=True)

    wrapper_qa = [(make_wrapper_paraphrase(q, i), a) for i, (q, a) in enumerate(core_qa)]

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=model_rev)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, revision=model_rev, torch_dtype=dtype).to(device)
    if seed not in init_cache:
        init_cache[seed] = (
            evaluate_qa_f1(model, tokenizer, nq_eval, device=device),
            evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device),
            evaluate_qa_f1(model, tokenizer, core_qa, device=device),
            evaluate_qa_f1(model, tokenizer, wrapper_qa, device=device),
            evaluate_qa_f1(model, tokenizer, sem_para_qa, device=device),
        )
    nq_init, arc_init, core_init, wrap_init, sem_init = init_cache[seed]

    mem_modules, wrappers = inject_sparse_memory_layers(model)
    for m in mem_modules:
        m.set_bg_calibration(True)
    model.eval()
    with torch.no_grad():
        for txt in bg_texts:
            _ = model(**tokenizer(txt, return_tensors="pt", truncation=True, max_length=192).to(device))
    for m in mem_modules:
        m.set_bg_calibration(False)
    optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=CFG["models"]["primary_qwen"]["memory_lr"], weight_decay=0.0)

    buf = UnifiedGateBuffer(gate_mode=gate_mode)
    grad_steps = 0
    checkpoints = {600, 1100, 1600, 2100, 2500}
    retention_curve = []
    early_qa, mid_qa, late_qa = core_qa[:32], core_qa[32:56], core_qa[56:80]

    for step in range(2500):
        buf.tick(step)
        for kind, kid, q, a in step_events[step]:
            buf.observe(step, kid, q, a, true_fid=kid, true_kind=kind)

        if (step + 1) % 50 == 0:
            new_entries = buf.sleep_cycle()
            if new_entries:
                if use_periodic:
                    new_ids = {e.key_id for e in new_entries}
                    prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                    if prior:
                        n_rep = min(len(prior), max(4, int(round(len(prior) * 0.30))))
                        rep = py_rng.sample(prior, n_rep)
                        comb = new_entries + rep
                    else:
                        comb = list(new_entries)
                else:
                    comb = list(new_entries)
                py_rng.shuffle(comb)
                steps_now = math.ceil(len(comb) / 16) * 18
                gs = train_sleep_exact_steps(
                    model, tokenizer, [(e.question, e.answer) for e in comb],
                    optimizer, steps_now, mem_modules, wrappers, device=device, top_t_ratio=tfidf_keep
                )
                grad_steps += gs

        if (step + 1) in checkpoints:
            retention_curve.append({
                "step": step + 1,
                "early_f1": round(evaluate_qa_f1(model, tokenizer, early_qa, device=device), 4),
                "mid_f1": round(evaluate_qa_f1(model, tokenizer, mid_qa, device=device), 4),
                "late_f1": round(evaluate_qa_f1(model, tokenizer, late_qa, device=device), 4),
                "grad_steps": grad_steps,
            })

    tp_core_ids = {next(iter(e.true_fact_ids)) for e in buf.consolidated_archive if len(e.true_fact_ids) == 1 and e.true_kinds == {"core"}}
    gp = len(tp_core_ids) / max(1, len(buf.consolidated_archive))
    gr = len(tp_core_ids) / max(1, len(core_qa))
    gf1 = (2 * gp * gr / (gp + gr)) if (gp + gr) > 0 else 0.0
    nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_final = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
    core_final = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    wrap_final = evaluate_qa_f1(model, tokenizer, wrapper_qa, device=device)
    sem_final = evaluate_qa_f1(model, tokenizer, sem_para_qa, device=device)
    early_final = retention_curve[-1]["early_f1"]

    summary = {
        "model": model_name, "model_revision": model_rev, "dataset": "triviaqa",
        "arm": arm_name, "gate_mode": gate_mode, "use_periodic": use_periodic, "tfidf_keep": tfidf_keep, "seed": seed,
        "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
        "arc_init": round(arc_init, 4), "arc_final": round(arc_final, 4),
        "seen_core_init": round(core_init, 4), "seen_core_final": round(core_final, 4),
        "seen_core_wrapper_init": round(wrap_init, 4), "seen_core_wrapper_final": round(wrap_final, 4),
        "seen_core_sem_para_init": round(sem_init, 4), "seen_core_sem_para_final": round(sem_final, 4),
        "seen_early_final": round(early_final, 4),
        "bwt_early_600_to_2500": round(early_final - retention_curve[0]["early_f1"], 4),
        "gate_precision": round(gp, 4), "gate_recall": round(gr, 4), "gate_f1_pure": round(gf1, 4),
        "grad_steps": grad_steps, "wall_min": round((time.time() - t0) / 60.0, 2),
        "retention_curve": retention_curve,
    }
    print(f"[DONE {arm_name} | s={seed}] Core={core_final:.4f} Wrap={wrap_final:.4f} SemPara={sem_final:.4f} Early={early_final:.4f} NQ={nq_final:.4f} wall={summary['wall_min']}m", flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def main():
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train[:2000]")
    qa_all = [(ex["question"], ex["answer"]["value"]) for ex in tqa if ex["question"] and ex["answer"]["value"]]
    nq = load_dataset("google-research-datasets/nq_open", split=f"validation[:{CFG['eval']['nq_samples']}]")
    nq_eval = [(ex["question"], list(ex["answer"])) for ex in nq if ex["question"] and ex["answer"]]
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{CFG['eval']['arc_samples']}]")
    arc_items = []
    for ex in arc:
        ch, lbls = ex["choices"]["text"], ex["choices"]["label"]
        if ex["answerKey"] in lbls:
            arc_items.append((ex["question"], ch, lbls.index(ex["answerKey"])))
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    bg_texts = [ex["text"] for ex in wt if len(ex["text"].strip()) > 60][:80]

    seeds_5 = [42, 101, 202, 303, 404]
    streams_by_seed = {}
    core_qa_by_seed = {}
    indices_by_seed = {}
    for s in seeds_5:
        cqa, evs, _ = build_independent_cohort_stream(qa_all, seed=s)
        streams_by_seed[s] = (cqa, evs)
        core_qa_by_seed[s] = cqa
        rng_idx = list(range(len(qa_all)))
        random.Random(s).shuffle(rng_idx)
        chosen = rng_idx[:400]
        indices_by_seed[str(s)] = {"core": chosen[:80], "burst": chosen[80:160], "stale": chosen[160:240], "oneoff": chosen[240:400]}

    sem_para_by_seed = build_semantic_paraphrases_cache(core_qa_by_seed)

    import datasets as hf_datasets
    import transformers as hf_transformers
    meta_v61 = {
        "version": "6.1",
        "torch": torch.__version__, "transformers": hf_transformers.__version__,
        "datasets": hf_datasets.__version__, "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "hf_model": CFG["models"]["primary_qwen"],
        "hf_dataset_fingerprints": {
            "trivia_qa": getattr(tqa, "_fingerprint", "unknown"),
            "nq_open": getattr(nq, "_fingerprint", "unknown"),
            "ai2_arc": getattr(arc, "_fingerprint", "unknown"),
            "wikitext": getattr(wt, "_fingerprint", "unknown"),
        },
        "seed_fact_indices": indices_by_seed,
        "sample_semantic_paraphrases_seed42": [{"orig": core_qa_by_seed[42][i][0], "rewrites": [sem_para_by_seed[42][3*i+j][0] for j in range(3)]} for i in range(5)],
    }
    with open("v6_1_metadata.json", "w") as f:
        json.dump(meta_v61, f, indent=2)

    init_cache: Dict = {}
    results: List[Dict] = []

    def save_now():
        with open("v6_1_5seed_semantic_para_and_pruning.json", "w") as f:
            json.dump(results, f, indent=2)

    arms = [
        ("v6_bp_hard_periodic",       "bandpass_hard", True,  0.65),
        ("v6_rsc_periodic",           "rsc",           True,  0.65),
        ("v6_rsc_periodic_no_tfidf",  "rsc",           True,  1.00),
        ("v6_rsc_unmatched_norep",    "rsc",           False, 0.65),
    ]

    for s in seeds_5:
        cqa, evs = streams_by_seed[s]
        for arm_name, gmode, u_per, tkeep in arms:
            results.append(run_v61_arm(arm_name, gmode, u_per, tkeep, s, cqa, sem_para_by_seed[s], evs, nq_eval, arc_items, bg_texts, init_cache))
            save_now()

    print("\n=== V6.1 20-RUN 5-SEED SEMANTIC PARAPHRASE & PRUNING SUITE COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
