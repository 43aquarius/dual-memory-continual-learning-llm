"""
Kaggle GPU v4.0 Rigorous Multi-Seed Benchmark (Version 8):
Addresses EVERY P0 & P1 code, statistical, and methodological finding from independent audit:
  1. STRICT PARAMETER-LEVEL SPARSE ADAMW: weight_decay=0.0, zeros grad + exp_avg + exp_avg_sq
     on inactive slots and restores inactive rows verbatim after optimizer.step().
     Verified at startup by automated unit test (inactive_max_abs_diff == 0.0).
  2. SINGLE SOURCE OF TRUTH CONFIG: Embedded V4_CONFIG matches config/v4_config.json identically.
  3. STANDARD EVALUATION METRICS:
       - Official SQuAD multiset Token F1 (Counter-based + punctuation/article normalization)
       - Multi-Alias NaturalQuestions-512 (max F1 across ALL gold answer aliases)
       - True Length-Normalized Conditional Sequence Log-Likelihood ARC-Easy-256
       - Explicitly labeled Seen-Fact Recall (Core-80 / Early-32)
  4. REAL DYNAMIC EQUAL-HIT STREAM (T=2500):
       - 80 spaced core facts (k=5, gaps [45, 105])
       - 80 rapid bursty distractors (k=5, gaps [1, 4])
       - 80 stale over-long distractors (k=5, gaps [480, 560])  [tests upper band-pass cutoff!]
       - 160 one-off distractors (k=1)
  5. 3-SEED 1.5B CORE ARMS (Seeds 42, 101, 202) + 2x2 GATE x REPLAY ABLATION + RANDOM GATE:
       - sleep_rsc_gate, sleep_rsc_no_replay (0% replay), sleep_hard_ref_count (W=15),
         sleep_bandpass_hard ([15, 300]), sleep_random_gate (matched 80 writes)
       - Auxiliary Seed-42 1.5B: sleep_simple_count, lora_er_tuned
       - Qwen2.5-3B (Seed 42): sleep_rsc_gate, sleep_hard_ref_count, sleep_bandpass_hard
  6. REAL LLM-EMBEDDING PARAPHRASE DEDUPLICATION (NO SYNTHETIC GAUSSIAN VECTORS):
       - Uses Qwen2.5-1.5B mean-pooled hidden states on real paraphrased TriviaQA questions
         with dynamic centroid updates and strict original-fact-ID Precision / Recall / F1.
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
from typing import Dict, Iterable, List, Optional, Set, Tuple

import datasets as hf_datasets
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

V4_CONFIG = {
    "version": "4.0",
    "seeds_15b_core": [42, 101, 202],
    "seed_aux": 42,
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
        "simple_count": {"min_hits": 4},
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
    "lora": {
        "rank": 16,
        "alpha": 32.0,
        "target_modules": ["q_proj", "v_proj", "down_proj"],
        "replay_ratio": 0.30,
        "weight_decay": 0.0,
    },
}


# =====================================================================
# 1. STRICT PARAMETER-LEVEL SPARSE ADAM STEP & AUTOMATED UNIT TEST
# =====================================================================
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

    # Phase 1: slots 0..19 active, 20..63 inactive
    m.set_allowed_update_slots(range(20))
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        ((m.mem_vals - 1.0) ** 2).sum().backward()
        strict_sparse_adam_step([m], opt)
    diff_p1 = (m.mem_vals.detach()[20:] - init_vals[20:]).abs().max().item()
    assert diff_p1 == 0.0, f"Phase 1 inactive mutation: {diff_p1}"

    # Phase 2: slots 0..9 now inactive AFTER accumulating Adam momentum!
    snap_0_9 = m.mem_vals.detach()[:10].clone()
    m.set_allowed_update_slots(range(10, 20))
    for _ in range(5):
        opt.zero_grad(set_to_none=True)
        ((m.mem_vals + 3.0) ** 2).sum().backward()
        strict_sparse_adam_step([m], opt)
    diff_p2_mom = (m.mem_vals.detach()[:10] - snap_0_9).abs().max().item()
    diff_p2_never = (m.mem_vals.detach()[20:] - init_vals[20:]).abs().max().item()
    assert diff_p2_mom == 0.0, f"Phase 2 momentum inactive mutation: {diff_p2_mom}"
    assert diff_p2_never == 0.0, f"Phase 2 never-active mutation: {diff_p2_never}"
    print(f"[UNIT TEST PASS] strict_sparse_adam_step: p1={diff_p1}, p2_momentum={diff_p2_mom}, p2_never={diff_p2_never}", flush=True)
    return {"phase1_inactive_max_diff": diff_p1, "phase2_momentum_inactive_max_diff": diff_p2_mom}


# =====================================================================
# 2. STANDARD EVALUATION METRICS (SQUAD MULTISET F1 & SEQ LOG-LIK ARC)
# =====================================================================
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
    prec = num_same / len(p_toks)
    rec = num_same / len(g_toks)
    return 2.0 * prec * rec / (prec + rec)


def max_over_aliases_f1(pred: str, gold_aliases: List[str]) -> float:
    if not gold_aliases:
        return 0.0
    return max(squad_token_f1(pred, g) for g in gold_aliases)


def format_qa(q: str, a: str = "") -> str:
    return f"Question: {q.strip()}\nAnswer: {a.strip()}" if a else f"Question: {q.strip()}\nAnswer:"


@torch.no_grad()
def evaluate_qa_f1(model, tokenizer, qa_pairs, batch_size: int = 16, device: str = "cuda") -> float:
    """qa_pairs: list of (question, gold_str_or_list_of_aliases)"""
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
            if isinstance(gold, list):
                scores.append(max_over_aliases_f1(gen, gold))
            else:
                scores.append(squad_token_f1(gen, gold))
    tokenizer.padding_side = orig_side
    return float(np.mean(scores)) if scores else 0.0


@torch.no_grad()
def evaluate_arc_seq_loglik(model, tokenizer, arc_items, device: str = "cuda") -> float:
    """
    True length-normalized conditional sequence log-likelihood over full answer choice texts:
    arc_items: list of (question_prompt, list_of_choice_texts, gold_index)
    """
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
        log_probs = F.log_softmax(logits, dim=-1)
        tok_lp = log_probs.gather(dim=-1, index=targets.unsqueeze(-1)).squeeze(-1)

        scores = []
        for ci in range(len(choice_texts)):
            valid_len = int(attn[ci].sum().item())
            start = max(0, plen - 1)
            if start >= valid_len:
                scores.append(-1e9)
            else:
                seg = tok_lp[ci, start:valid_len]
                scores.append(float(seg.mean().item()))
        if int(np.argmax(scores)) == gold_idx:
            correct += 1
    return correct / max(1, len(arc_items))


# =====================================================================
# 3. MODULES: LoRA, SPARSE MEMORY LAYER, UNIFIED GATE BUFFER
# =====================================================================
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
            decay_f = math.exp(-1.0 / V4_CONFIG["gates"]["rsc"]["tau_f"])
            decay_s = math.exp(-1.0 / V4_CONFIG["gates"]["rsc"]["tau_s"])
            for e in self.entries.values():
                e.u_fast *= decay_f
                e.u_slow *= decay_s

    def observe(self, step: int, key_id: str, question: str, answer: str, metadata: Optional[Dict] = None) -> None:
        if key_id in self.consolidated_ids:
            return
        if key_id not in self.entries:
            self.entries[key_id] = EpisodicEntry(key_id=key_id, question=question, answer=answer, metadata=metadata or {})
        e = self.entries[key_id]

        if self.gate_mode == "simple_count":
            e.count += 1
            if e.count >= V4_CONFIG["gates"]["simple_count"]["min_hits"]:
                e.ready = True
        elif self.gate_mode == "hard_ref_count":
            W_min = V4_CONFIG["gates"]["hard_ref_count"]["W_min"]
            if step - e.last_step >= W_min:
                e.count += 1
                e.last_step = step
                if e.count >= V4_CONFIG["gates"]["hard_ref_count"]["min_hits"]:
                    e.ready = True
        elif self.gate_mode == "bandpass_hard":
            W_min = V4_CONFIG["gates"]["bandpass_hard"]["W_min"]
            W_max = V4_CONFIG["gates"]["bandpass_hard"]["W_max"]
            gap = step - e.last_step
            if e.count == 0 or gap > W_max:
                e.count = 1
                e.last_step = step
            elif gap >= W_min:
                e.count += 1
                e.last_step = step
                if e.count >= V4_CONFIG["gates"]["bandpass_hard"]["min_hits"]:
                    e.ready = True
        elif self.gate_mode == "random_gate":
            e.count += 1
            if key_id in self.allowed_random_ids:
                e.ready = True
        elif self.gate_mode == "rsc":
            eta = V4_CONFIG["gates"]["rsc"]["eta"]
            theta = V4_CONFIG["gates"]["rsc"]["theta_cons"]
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
        scores = torch.matmul(q, k_norm.t())
        _, idx = torch.topk(scores, k=self.top_k, dim=-1)
        batch_counts = torch.bincount(idx.reshape(-1), minlength=self.num_slots).float()
        active = torch.nonzero(batch_counts > 0, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return []
        tfidf = batch_counts[active] / (self.bg_slot_counts[active] ** V4_CONFIG["sparse_memory"]["tfidf_bg_power"])
        n_keep = max(1, int(round(active.numel() * top_t_ratio)))
        top_pos = torch.topk(tfidf, k=min(n_keep, active.numel())).indices
        return active[top_pos].tolist()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        orig_dtype = hidden_states.dtype
        bsz, seq_len, dim = hidden_states.shape
        q = F.normalize(hidden_states.reshape(-1, dim).float(), dim=-1)
        k_norm = F.normalize(self.mem_keys.float(), dim=-1)
        scores = torch.matmul(q, k_norm.t())
        top_scores, top_idx = torch.topk(scores, k=self.top_k, dim=-1)
        if self._calibrating_bg and not self.training:
            with torch.no_grad():
                counts = torch.bincount(top_idx.reshape(-1), minlength=self.num_slots).float()
                self.bg_slot_counts.add_(counts)
        weights = F.softmax(top_scores * self.temperature, dim=-1)
        selected_vals = self.mem_vals[top_idx]
        mem_out = torch.sum(selected_vals * weights.unsqueeze(-1), dim=1)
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
    layer_indices = [int(n_layers * f) for f in V4_CONFIG["sparse_memory"]["layer_fractions"]]
    hidden_size = model.config.hidden_size
    device = next(model.parameters()).device
    mem_modules, wrappers = [], []
    for idx in layer_indices:
        mem = SparseKeyValueMemoryLayer(
            hidden_size=hidden_size,
            num_slots=V4_CONFIG["sparse_memory"]["num_slots"],
            top_k=V4_CONFIG["sparse_memory"]["top_k"],
            init_gate=V4_CONFIG["sparse_memory"]["residual_scale"],
        ).to(device=device)
        wrapper = MemoryAugmentedMLPWrapper(layers[idx].mlp, mem)
        layers[idx].mlp = wrapper
        mem_modules.append(mem)
        wrappers.append(wrapper)
    return mem_modules, wrappers


# =====================================================================
# 4. DATASETS & DYNAMIC EQUAL-HIT STREAM BUILDER
# =====================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_base_datasets():
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train[:1500]")
    qa_all = [(ex["question"], ex["answer"]["value"]) for ex in tqa if ex["question"] and ex["answer"]["value"]]

    n_nq = V4_CONFIG["eval"]["nq_samples"]
    nq = load_dataset("google-research-datasets/nq_open", split=f"validation[:{n_nq}]")
    nq_eval = [(ex["question"], list(ex["answer"])) for ex in nq if ex["question"] and ex["answer"]]

    n_arc = V4_CONFIG["eval"]["arc_samples"]
    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{n_arc}]")
    arc_items = []
    for ex in arc:
        labels = [str(l).strip().upper() for l in ex["choices"]["label"]]
        texts = list(ex["choices"]["text"])
        ans_k = str(ex["answerKey"]).strip().upper()
        if ans_k in labels:
            gold_idx = labels.index(ans_k)
            arc_items.append((f"Question: {ex['question'].strip()}\nAnswer:", texts, gold_idx))

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation[:160]")
    bg_texts = [t for t in wt["text"] if len(t.strip()) > 60][:80]
    return qa_all, nq_eval, arc_items, bg_texts


def build_dynamic_stream(qa_all, seed: int):
    rng = np.random.default_rng(seed)
    sc = V4_CONFIG["stream"]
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

    # Deterministic random subset of 80 unique items for Random Gate baseline
    rand_ids = set(rng.choice(all_unique_ids, size=V4_CONFIG["gates"]["random_gate"]["target_writes"], replace=False).tolist())
    return core_qa, step_events, rand_ids


# =====================================================================
# 5. REAL LLM-EMBEDDING PARAPHRASE DEDUPLICATION (NO GAUSSIAN VECTORS)
# =====================================================================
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
def run_real_llm_embedding_dedup(model, tokenizer, qa_all, device: str = "cuda") -> Dict:
    """
    Tests online cosine-similarity deduplication + RSC using REAL Qwen2.5-1.5B mean-pooled
    last-layer hidden states on real paraphrased TriviaQA questions, with dynamic centroid
    updates and strict original-fact-ID Precision / Recall / F1.
    """
    model.eval()
    n_core, n_burst = 60, 60
    core_qs = [q for q, _ in qa_all[:n_core]]
    burst_qs = [q for q, _ in qa_all[n_core : n_core + n_burst]]

    # Encode all 5 real paraphrases for each core & burst fact
    all_texts = []
    meta = []
    for cid, q in enumerate(core_qs):
        for p_idx, pq in enumerate(make_real_paraphrases(q)):
            all_texts.append(pq)
            meta.append(("core", f"core_{cid}", p_idx))
    for bid, q in enumerate(burst_qs):
        for p_idx, pq in enumerate(make_real_paraphrases(q)):
            all_texts.append(pq)
            meta.append(("burst", f"burst_{bid}", p_idx))

    embs = []
    bs = 32
    for i in range(0, len(all_texts), bs):
        enc = tokenizer(all_texts[i : i + bs], return_tensors="pt", padding=True, truncation=True, max_length=96).to(device)
        out = model(**enc, output_hidden_states=True)
        h = out.hidden_states[-1].float()
        mask = enc["attention_mask"].unsqueeze(-1).float()
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
        embs.append(F.normalize(pooled, dim=-1).cpu().numpy())
    embs = np.concatenate(embs, axis=0)

    # Map (kind, fact_id, p_idx) -> real LLM embedding
    emb_map = {m: embs[i] for i, m in enumerate(meta)}

    # Build 5-seed streams and sweep cosine thresholds
    results_by_thresh = {}
    for cos_th in [0.75, 0.80, 0.85, 0.90]:
        precs, recs, f1s, merge_errs = [], [], [], []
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

            # Online clustering with DYNAMIC centroid update + RSC state
            clusters = []  # each: dict(centroid, n_obs, uf, us, last_t, ready, fact_ids_seen)
            cross_fact_merges = 0
            for t, kind, fid, vec in events:
                best_idx, best_sim = -1, -1.0
                for ci, cl in enumerate(clusters):
                    sim = float(np.dot(vec, cl["centroid"]))
                    if sim > best_sim:
                        best_sim, best_idx = sim, ci
                if best_sim >= cos_th and best_idx >= 0:
                    cl = clusters[best_idx]
                    if fid not in cl["fact_ids_seen"]:
                        cross_fact_merges += 1
                    cl["fact_ids_seen"].add(fid)
                    # Dynamic centroid update (running mean + L2 normalize)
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
                        "last_t": t, "ready": False, "fact_ids_seen": {fid}, "origin_fid": fid,
                    })

            # STRICT ORIGINAL-FACT-ID EVALUATION (no cluster double-counting!)
            cons_core_ids = set()
            cons_noise_ids = set()
            for cl in clusters:
                if cl["ready"]:
                    # Attribute cluster to its majority/origin fact_id
                    fid = cl["origin_fid"]
                    if fid.startswith("core_"):
                        cons_core_ids.add(fid)
                    else:
                        cons_noise_ids.add(fid)
            tp = len(cons_core_ids)
            fp = len(cons_noise_ids)
            p = tp / max(1, tp + fp) * 100.0
            r = tp / float(n_core) * 100.0
            f1 = 2 * p * r / max(1e-9, p + r)
            precs.append(p)
            recs.append(r)
            f1s.append(f1)
            merge_errs.append(cross_fact_merges)

        results_by_thresh[str(cos_th)] = {
            "prec_mean": round(float(np.mean(precs)), 2),
            "prec_std": round(float(np.std(precs)), 2),
            "rec_mean": round(float(np.mean(recs)), 2),
            "rec_std": round(float(np.std(recs)), 2),
            "f1_mean": round(float(np.mean(f1s)), 2),
            "f1_std": round(float(np.std(f1s)), 2),
            "cross_fact_merges_mean": round(float(np.mean(merge_errs)), 1),
        }
    print(f"[REAL LLM DEDUP DONE] {json.dumps(results_by_thresh)}", flush=True)
    return results_by_thresh


# =====================================================================
# 6. TRAINING & CONSOLIDATION LOOP
# =====================================================================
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


def run_arm(model_tag: str, arm_name: str, seed: int, qa_all, nq_eval, arc_items, bg_texts,
            init_cache: Dict, run_dedup_once: bool = False):
    set_seed(seed)
    py_rng = random.Random(seed)
    model_name = V4_CONFIG["models"][model_tag]["hf_id"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n=== MODEL: {model_name} | ARM: {arm_name} | SEED: {seed} ===", flush=True)

    core_qa, step_events, rand_ids = build_dynamic_stream(qa_all, seed=seed)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)

    dedup_res = None
    if run_dedup_once:
        dedup_res = run_real_llm_embedding_dedup(model, tokenizer, qa_all, device=device)
        with open("v4_dedup_real_llm.json", "w") as f:
            json.dump(dedup_res, f, indent=2)

    cache_key = (model_tag, seed)
    if cache_key not in init_cache:
        nq_init = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
        arc_init = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
        core_init = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
        init_cache[cache_key] = (nq_init, arc_init, core_init)
        print(f"[Init {model_tag} s={seed}] NQ-512={nq_init:.4f} | ARC-SeqLL-256={arc_init:.4f} | SeenCore-80={core_init:.4f}", flush=True)
    else:
        nq_init, arc_init, core_init = init_cache[cache_key]

    mem_modules, wrappers, lora_params = [], [], []
    if arm_name == "lora_er_tuned":
        lora_params = inject_pure_lora(model, r=V4_CONFIG["lora"]["rank"], alpha=V4_CONFIG["lora"]["alpha"])
        optimizer = torch.optim.AdamW(lora_params, lr=V4_CONFIG["models"][model_tag]["lora_lr"], weight_decay=0.0)
    else:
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
        lr = V4_CONFIG["models"][model_tag]["memory_lr"]
        optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=lr, weight_decay=0.0)

    gate_map = {
        "sleep_rsc_gate": ("rsc", True),
        "sleep_rsc_no_replay": ("rsc", False),
        "sleep_hard_ref_count": ("hard_ref_count", True),
        "sleep_bandpass_hard": ("bandpass_hard", True),
        "sleep_random_gate": ("random_gate", True),
        "sleep_simple_count": ("simple_count", True),
    }
    use_replay = True
    if arm_name in gate_map:
        gmode, use_replay = gate_map[arm_name]
        buf = UnifiedGateBuffer(gate_mode=gmode, allowed_random_ids=rand_ids)
    else:
        buf = None
    er_buffer: List[Tuple[str, str]] = []

    grad_steps, new_writes, replay_writes, tp_core, fp_noise = 0, 0, 0, 0, 0
    T = V4_CONFIG["stream"]["horizon_T"]
    P = V4_CONFIG["sleep"]["period_P"]
    rho = V4_CONFIG["sleep"]["replay_ratio"] if use_replay else 0.0
    s_sleep = V4_CONFIG["sleep"]["steps_per_batch"]
    s_final = V4_CONFIG["sleep"]["final_sweep_steps"]
    mini_bs = V4_CONFIG["sleep"]["mini_batch_size"]

    for step in range(T):
        if buf is not None:
            buf.tick(step)
        events = step_events[step]
        if events:
            if arm_name == "lora_er_tuned":
                cur_qa = [(q, a) for _, _, q, a in events]
                n_rep = min(len(er_buffer), max(1, int(round(len(cur_qa) * V4_CONFIG["lora"]["replay_ratio"])))) if er_buffer else 0
                rep_qa = py_rng.sample(er_buffer, n_rep) if n_rep > 0 else []
                enc, labels, _ = make_answer_masked_batch(tokenizer, cur_qa + rep_qa, device=device)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                out = model(**enc, labels=labels)
                if not (torch.isnan(out.loss) or torch.isinf(out.loss)):
                    out.loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    optimizer.step()
                    grad_steps += 1
                er_buffer.extend(cur_qa)
                if len(er_buffer) > 400:
                    er_buffer = er_buffer[-400:]
                new_writes += len(events)
                replay_writes += len(rep_qa)
            else:
                for kind, kid, q, a in events:
                    buf.observe(step, kid, q, a, metadata={"kind": kind})

        if buf is not None and ((step + 1) % P == 0):
            new_entries = buf.sleep_cycle()
            if new_entries:
                new_ids = {e.key_id for e in new_entries}
                prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                if use_replay and prior:
                    n_rep = min(len(prior), max(4, int(round(len(prior) * rho))))
                    rep = py_rng.sample(prior, n_rep)
                else:
                    rep = []
                comb = new_entries + rep
                py_rng.shuffle(comb)
                gs = consolidate_sparse_sleep(
                    model, tokenizer, mem_modules, wrappers,
                    [(e.question, e.answer) for e in comb], optimizer,
                    steps=s_sleep, top_t_ratio=V4_CONFIG["sparse_memory"]["tfidf_keep_ratio"],
                    mini_bs=mini_bs, device=device,
                )
                grad_steps += gs
                new_writes += len(new_entries)
                replay_writes += len(rep)
                tp_core += sum(1 for e in new_entries if e.metadata.get("kind") == "core")
                fp_noise += sum(1 for e in new_entries if e.metadata.get("kind") != "core")

        if buf is not None and use_replay and (step + 1) == T and buf.consolidated_archive:
            arch = list(buf.consolidated_archive)
            py_rng.shuffle(arch)
            gs = consolidate_sparse_sleep(
                model, tokenizer, mem_modules, wrappers,
                [(e.question, e.answer) for e in arch], optimizer,
                steps=s_final, top_t_ratio=V4_CONFIG["sparse_memory"]["tfidf_keep_ratio"],
                mini_bs=mini_bs, device=device,
            )
            grad_steps += gs
            replay_writes += len(arch)

    nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_final = evaluate_arc_seq_loglik(model, tokenizer, arc_items, device=device)
    core_final = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    early_final = evaluate_qa_f1(model, tokenizer, core_qa[: V4_CONFIG["stream"]["n_early_core"]], device=device)

    gate_prec = tp_core / max(1, tp_core + fp_noise) if buf else 0.0
    gate_rec = tp_core / max(1, len(core_qa)) if buf else 0.0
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
    meta = {
        "python": sys.version,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "transformers": transformers.__version__,
        "datasets": hf_datasets.__version__,
        "numpy": np.__version__,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "config": V4_CONFIG,
    }
    meta["unit_test_strict_sparse"] = run_strict_sparse_unit_test()
    with open("v4_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    print("METADATA:", json.dumps({k: v for k, v in meta.items() if k != "config"}), flush=True)

    qa_all, nq_eval, arc_items, bg_texts = load_base_datasets()
    init_cache: Dict = {}
    results: List[Dict] = []

    def save_now():
        with open("v4_results.json", "w") as f:
            json.dump(results, f, indent=2)

    # 1. 3-Seed Qwen2.5-1.5B Core Comparison (5 arms x 3 seeds = 15 runs)
    dedup_done = False
    for seed in V4_CONFIG["seeds_15b_core"]:
        for arm in [
            "sleep_rsc_gate",
            "sleep_rsc_no_replay",
            "sleep_hard_ref_count",
            "sleep_bandpass_hard",
            "sleep_random_gate",
        ]:
            res = run_arm("1.5B", arm, seed, qa_all, nq_eval, arc_items, bg_texts, init_cache, run_dedup_once=(not dedup_done))
            dedup_done = True
            results.append(res)
            save_now()

    # 2. Auxiliary Seed-42 1.5B Baselines
    for arm in ["sleep_simple_count", "lora_er_tuned"]:
        res = run_arm("1.5B", arm, V4_CONFIG["seed_aux"], qa_all, nq_eval, arc_items, bg_texts, init_cache)
        results.append(res)
        save_now()

    # 3. Qwen2.5-3B Scaling Comparison (Seed 42: RSC vs Hard Refractory vs Band-Pass Hard)
    for arm in ["sleep_rsc_gate", "sleep_hard_ref_count", "sleep_bandpass_hard"]:
        res = run_arm("3B", arm, V4_CONFIG["seed_aux"], qa_all, nq_eval, arc_items, bg_texts, init_cache)
        results.append(res)
        save_now()

    print("\n=== V4.0 MULTI-SEED BENCHMARK COMPLETE ===", flush=True)
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
