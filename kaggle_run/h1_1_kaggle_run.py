"""
Kaggle GPU Multi-Seed Statistical Validation (Version 5 — H1.3):
Runs Seeds 101 & 202 across all 4 arms on Qwen/Qwen2.5-1.5B (combining with
completed Seed 42 results to yield full 3-seed mean ± std error bars):
  1. h1_3_sleep_replay  (Rectified Asymmetric BF + Answer-Span TF-IDF Multi-Slot + 30% Sleep Replay)
  2. sparse_ft          (Direct Sparse Memory Finetuning, Lin et al. 2025)
  3. sym_bf_sparse      (Symmetric Benna-Fusi, Memini formulation)
  4. seq_lora           (Pure-PyTorch Sequential LoRA r=16)

Persists JSON/CSV incrementally after every arm.
"""

import csv
import json
import random
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer


# =============================================================================
# 1. Pure-PyTorch LoRA (Zero peft / torchao dependency)
# =============================================================================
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


# =============================================================================
# 2. Benna-Fusi Episodic Buffer (Rectified vs Symmetric)
# =============================================================================
@dataclass
class EpisodicEntry:
    key_id: str
    question: str
    answer: str
    u_fast: float = 1.0
    u_slow: float = 0.0
    ready: bool = False
    consolidated: bool = False
    metadata: Dict = field(default_factory=dict)


class DualMemoryBuffer:
    def __init__(
        self,
        mode: str = "rectified_bf",
        tau_fast: float = 4.0,
        tau_slow: float = 300.0,
        coupling: float = 0.06,
        u_fast_cap: float = 1.05,
        cons_thresh: float = 0.290,
        prune_thresh: float = 0.015,
        prune_enabled: bool = True,
    ):
        self.mode = mode
        self.tau_fast = tau_fast
        self.tau_slow = tau_slow
        self.coupling = coupling
        self.u_fast_cap = u_fast_cap
        self.cons_thresh = cons_thresh
        self.prune_thresh = prune_thresh
        self.prune_enabled = prune_enabled
        self.entries: Dict[str, EpisodicEntry] = {}
        self.consolidated_ids: Set[str] = set()
        self.consolidated_archive: List[EpisodicEntry] = []

    def tick(self, dt: float = 1.0) -> None:
        for e in self.entries.values():
            if self.mode == "rectified_bf":
                flow = self.coupling * max(0.0, e.u_fast - e.u_slow)
                du_fast = (-e.u_fast / self.tau_fast - flow) * dt
                du_slow = (-e.u_slow / self.tau_slow + flow) * dt
                e.u_fast = max(0.0, e.u_fast + du_fast)
                e.u_slow = max(0.0, e.u_slow + du_slow)
            else:
                du_fast = (-e.u_fast / self.tau_fast + self.coupling * (e.u_slow - e.u_fast)) * dt
                du_slow = (-e.u_slow / self.tau_slow + self.coupling * (e.u_fast - e.u_slow)) * dt
                e.u_fast = max(0.0, e.u_fast + du_fast)
                e.u_slow = max(0.0, e.u_slow + du_slow)
            if (not e.consolidated) and (e.u_slow >= self.cons_thresh):
                e.ready = True

    def observe(self, key_id: str, question: str, answer: str, metadata: Optional[Dict] = None) -> None:
        if key_id in self.consolidated_ids:
            return
        if key_id in self.entries:
            e = self.entries[key_id]
            e.u_fast = min(e.u_fast + 1.0, self.u_fast_cap)
        else:
            self.entries[key_id] = EpisodicEntry(
                key_id=key_id, question=question, answer=answer,
                u_fast=1.0, u_slow=0.0, metadata=metadata or {},
            )

    def sleep_cycle(self) -> Tuple[List[EpisodicEntry], int]:
        to_cons, to_del = [], []
        pruned = 0
        for kid, e in self.entries.items():
            if (not e.consolidated) and (e.ready or e.u_slow >= self.cons_thresh):
                e.consolidated = True
                to_cons.append(e)
                self.consolidated_ids.add(kid)
                self.consolidated_archive.append(e)
                if self.prune_enabled:
                    to_del.append(kid)
            elif self.prune_enabled and (e.u_fast < self.prune_thresh) and (e.u_slow < self.prune_thresh):
                to_del.append(kid)
                pruned += 1
        for kid in to_del:
            self.entries.pop(kid, None)
        return to_cons, pruned

    def fast_lookup(self, question: str) -> Optional[str]:
        q_norm = " ".join(question.lower().strip().split())
        for e in self.entries.values():
            if " ".join(e.question.lower().strip().split()) == q_norm:
                return e.answer
        return None


# =============================================================================
# 3. Sparse Key-Value Memory Layer
# =============================================================================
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

    def apply_gradient_mask(self) -> None:
        if self.mem_vals.grad is not None and self.active_update_mask is not None:
            self.mem_vals.grad.mul_(self.active_update_mask.unsqueeze(-1))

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
        tfidf = batch_counts[active] / (self.bg_slot_counts[active] ** 1.15)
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


def inject_sparse_memory_layers(model: nn.Module, num_slots: int = 2048, top_k: int = 8, init_gate: float = 0.25):
    for p in model.parameters():
        p.requires_grad = False
    layers = model.model.layers
    n_layers = len(layers)
    layer_indices = [n_layers // 2, (3 * n_layers) // 4]
    hidden_size = model.config.hidden_size
    device = next(model.parameters()).device
    mem_modules, wrappers = [], []
    for idx in layer_indices:
        mem = SparseKeyValueMemoryLayer(hidden_size=hidden_size, num_slots=num_slots, top_k=top_k, init_gate=init_gate).to(device=device)
        wrapper = MemoryAugmentedMLPWrapper(layers[idx].mlp, mem)
        layers[idx].mlp = wrapper
        mem_modules.append(mem)
        wrappers.append(wrapper)
    return mem_modules, wrappers


# =============================================================================
# 4. Helpers & Multi-Seed Runner
# =============================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_qa(q: str, a: str = "") -> str:
    return f"Question: {q.strip()}\nAnswer: {a.strip()}" if a else f"Question: {q.strip()}\nAnswer:"


def token_f1(pred: str, gold: str) -> float:
    p = " ".join(pred.lower().strip().split()).split()
    g = " ".join(gold.lower().strip().split()).split()
    if not p or not g:
        return 0.0
    common = set(p) & set(g)
    if not common:
        return 0.0
    prec, rec = len(common) / len(p), len(common) / len(g)
    return 2 * prec * rec / (prec + rec)


@torch.no_grad()
def evaluate_qa_f1_batched(model, tokenizer, qa_pairs, fast_buf=None, batch_size=16, device="cuda") -> float:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    scores, to_gen = [], []
    for q, gold in qa_pairs:
        if fast_buf is not None:
            hit = fast_buf.fast_lookup(q)
            if hit is not None:
                scores.append(token_f1(hit, gold))
                continue
        to_gen.append((q, gold))
    for i in range(0, len(to_gen), batch_size):
        chunk = to_gen[i : i + batch_size]
        prompts = [format_qa(q) for q, _ in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        prompt_len = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        for j, (_, gold) in enumerate(chunk):
            gen = tokenizer.decode(out[j][prompt_len:], skip_special_tokens=True).split("\n")[0].strip()
            scores.append(token_f1(gen, gold))
    tokenizer.padding_side = orig_side
    return float(np.mean(scores)) if scores else 0.0


def build_datasets_for_seed(qa_pool, nq_eval, seed: int, n_core=80, n_burst=120, n_oneoff=240):
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(qa_pool))
    shuffled = [qa_pool[i] for i in idx]
    core_qa = shuffled[:n_core]
    burst_qa = shuffled[n_core : n_core + n_burst]
    oneoff_qa = shuffled[n_core + n_burst : n_core + n_burst + n_oneoff]

    step_events = [[] for _ in range(800)]
    for cid, (q, a) in enumerate(core_qa):
        start = int(rng.integers(0, 120)) if cid < 32 else int(rng.integers(40, 260))
        gaps = rng.integers(55, 120, size=4)
        steps = [start]
        for g in gaps:
            nxt = steps[-1] + int(g)
            if nxt < 790:
                steps.append(nxt)
        for st in steps:
            step_events[st].append(("core", f"core_{cid}", q, a))

    for bid, (q, a) in enumerate(burst_qa):
        t0 = int(rng.integers(10, 785))
        for dt in (0, 2, 4):
            step_events[t0 + dt].append(("burst", f"burst_{bid}", q, a))

    for oid, (q, a) in enumerate(oneoff_qa):
        t0 = int(rng.integers(0, 800))
        step_events[t0].append(("oneoff", f"oneoff_{oid}", q, a))

    return core_qa, step_events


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


def consolidate_batch(model, tokenizer, mem_modules, wrappers, batch_qa, optimizer,
                      steps=24, top_t_ratio=0.65, mini_batch_size=16, device="cuda"):
    for i in range(0, len(batch_qa), mini_batch_size):
        sub = batch_qa[i : i + mini_batch_size]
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
                m.apply_gradient_mask()
            torch.nn.utils.clip_grad_norm_([m.mem_vals for m in mem_modules], 1.0)
            optimizer.step()
        for m in mem_modules:
            m.set_allowed_update_slots(None)


def run_arm(model_name, method, core_qa, step_events, nq_eval, bg_texts, seed):
    set_seed(seed)
    py_rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n=== SEED {seed} | ARM: {method} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)

    nq_init = evaluate_qa_f1_batched(model, tokenizer, nq_eval, device=device)
    core_init = evaluate_qa_f1_batched(model, tokenizer, core_qa, device=device)

    mem_modules, wrappers, lora_params = [], [], []
    if method == "seq_lora":
        lora_params = inject_pure_lora(model, r=16, alpha=32.0)
        optimizer = torch.optim.AdamW(lora_params, lr=1.5e-4)
    else:
        gate = 0.25 if method == "h1_3_sleep_replay" else 0.20
        mem_modules, wrappers = inject_sparse_memory_layers(model, num_slots=2048, top_k=8, init_gate=gate)
        for m in mem_modules:
            m.set_bg_calibration(True)
        model.eval()
        with torch.no_grad():
            for txt in bg_texts:
                enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=192).to(device)
                _ = model(**enc)
        for m in mem_modules:
            m.set_bg_calibration(False)
        lr = 1.4e-2 if method == "h1_3_sleep_replay" else 1.0e-2
        optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=lr)

    buf = None
    if method == "h1_3_sleep_replay":
        buf = DualMemoryBuffer(mode="rectified_bf", tau_fast=4.0, tau_slow=300.0,
                               coupling=0.06, u_fast_cap=1.05, cons_thresh=0.290, prune_thresh=0.015)
    elif method == "sym_bf_sparse":
        buf = DualMemoryBuffer(mode="symmetric_bf", tau_fast=5.0, tau_slow=220.0,
                               coupling=0.10, u_fast_cap=1.15, cons_thresh=0.35, prune_thresh=0.015)

    new_writes, replay_writes, core_writes, noise_writes = 0, 0, 0, 0

    for step in range(800):
        if buf is not None:
            buf.tick(1.0)
        events = step_events[step]
        if events:
            if method == "seq_lora":
                batch_qa = [(q, a) for _, _, q, a in events]
                enc, labels, _ = make_answer_masked_batch(tokenizer, batch_qa, device=device)
                model.train()
                for _ in range(2):
                    optimizer.zero_grad(set_to_none=True)
                    out = model(**enc, labels=labels)
                    if torch.isnan(out.loss) or torch.isinf(out.loss):
                        break
                    out.loss.backward()
                    torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                    optimizer.step()
                new_writes += len(events)
                core_writes += sum(1 for ev in events if ev[0] == "core")
                noise_writes += sum(1 for ev in events if ev[0] != "core")
            elif method == "sparse_ft":
                batch_qa = [(q, a) for _, _, q, a in events]
                consolidate_batch(model, tokenizer, mem_modules, wrappers, batch_qa, optimizer,
                                  steps=4, top_t_ratio=0.55, mini_batch_size=16, device=device)
                new_writes += len(events)
                core_writes += sum(1 for ev in events if ev[0] == "core")
                noise_writes += sum(1 for ev in events if ev[0] != "core")
            else:
                for kind, kid, q, a in events:
                    buf.observe(kid, q, a, metadata={"kind": kind})

        if buf is not None and ((step + 1) % 50 == 0):
            new_entries, _ = buf.sleep_cycle()
            if new_entries:
                if method == "h1_3_sleep_replay":
                    new_ids = {e.key_id for e in new_entries}
                    prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                    n_rep = min(len(prior), max(4, int(round(len(prior) * 0.30))))
                    rep = py_rng.sample(prior, n_rep) if n_rep > 0 else []
                    comb = new_entries + rep
                    py_rng.shuffle(comb)
                    consolidate_batch(model, tokenizer, mem_modules, wrappers,
                                      [(e.question, e.answer) for e in comb], optimizer,
                                      steps=24, top_t_ratio=0.65, mini_batch_size=16, device=device)
                    replay_writes += len(rep)
                else:
                    consolidate_batch(model, tokenizer, mem_modules, wrappers,
                                      [(e.question, e.answer) for e in new_entries], optimizer,
                                      steps=20, top_t_ratio=0.55, mini_batch_size=16, device=device)
                new_writes += len(new_entries)
                core_writes += sum(1 for e in new_entries if e.metadata.get("kind") == "core")
                noise_writes += sum(1 for e in new_entries if e.metadata.get("kind") != "core")

        if method == "h1_3_sleep_replay" and (step + 1) == 800 and buf.consolidated_archive:
            arch = list(buf.consolidated_archive)
            py_rng.shuffle(arch)
            consolidate_batch(model, tokenizer, mem_modules, wrappers,
                              [(e.question, e.answer) for e in arch], optimizer,
                              steps=16, top_t_ratio=0.65, mini_batch_size=16, device=device)
            replay_writes += len(arch)

    nq_final = evaluate_qa_f1_batched(model, tokenizer, nq_eval, device=device)
    core_param = evaluate_qa_f1_batched(model, tokenizer, core_qa, fast_buf=None, device=device)
    early_param = evaluate_qa_f1_batched(model, tokenizer, core_qa[:32], fast_buf=None, device=device)
    core_hybrid = evaluate_qa_f1_batched(model, tokenizer, core_qa, fast_buf=buf, device=device) if buf else core_param

    wall_min = round((time.time() - t0) / 60.0, 2)
    rel_forget = max(0.0, (nq_init - nq_final) / max(nq_init, 1e-6))
    summary = {
        "seed": seed, "method": method, "model_name": model_name,
        "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
        "rel_forgetting_drop": round(rel_forget, 4),
        "core_init": round(core_init, 4),
        "core_final_param": round(core_param, 4),
        "core_final_hybrid": round(core_hybrid, 4),
        "early_core_final": round(early_param, 4),
        "new_writes": new_writes, "replay_writes": replay_writes,
        "total_fact_updates": new_writes + replay_writes,
        "core_writes": core_writes, "noise_writes": noise_writes,
        "gate_precision": round(core_writes / max(1, new_writes), 4),
        "wall_min": wall_min,
    }
    print(f"[DONE Seed {seed} | {method}] {summary}", flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def main():
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    model_name = "Qwen/Qwen2.5-1.5B"
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train[:1200]")
    qa_pool = [(ex["question"], ex["answer"]["value"]) for ex in tqa if ex["question"] and ex["answer"]["value"]]
    nq = load_dataset("google-research-datasets/nq_open", split="validation[:64]")
    nq_eval = [(ex["question"], ex["answer"][0]) for ex in nq if ex["question"] and ex["answer"]]
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation[:160]")
    bg_texts = [t for t in wt["text"] if len(t.strip()) > 60][:80]

    all_summaries = []
    for seed in [101, 202]:
        core_qa, step_events = build_datasets_for_seed(qa_pool, nq_eval, seed=seed)
        for method in ["h1_3_sleep_replay", "sparse_ft", "sym_bf_sparse", "seq_lora"]:
            s = run_arm(model_name, method, core_qa, step_events, nq_eval, bg_texts, seed=seed)
            all_summaries.append(s)
            with open("h1_3_multiseed_summary.json", "w") as f:
                json.dump(all_summaries, f, indent=2)

    print("\n=== MULTI-SEED VALIDATION (SEEDS 101 & 202) COMPLETE ===")
    print(json.dumps(all_summaries, indent=2))


if __name__ == "__main__":
    main()
