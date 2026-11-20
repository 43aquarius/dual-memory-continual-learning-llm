"""
Kaggle GPU Experiment Runner (Version 4 — H1.3):
Rectified Asymmetric Benna-Fusi + Token-Level Answer-Span TF-IDF Multi-Slot +
Biological Interleaved Sleep Replay on Qwen2.5-1.5B (Exact Seed-42 Split as Version 3).

Pre-registered hypothesis (H1.3):
  Interleaving 30% previously consolidated core memories into each sleep cycle
  (plus a lightweight end-of-horizon sleep replay sweep) will lift H1.2 Core F1
  from 0.3379 to >= 0.50 (surpassing direct sparse_ft's 0.4944) while preserving
  100.0% gate precision (0 noise writes), 0.0% NQ forgetting, and <5 min GPU time.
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
# 1. Rectified Asymmetric Benna-Fusi Episodic Buffer (H1.3)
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


class RectifiedBennaFusiBuffer:
    def __init__(
        self,
        tau_fast: float = 4.0,
        tau_slow: float = 300.0,
        coupling: float = 0.06,
        u_fast_cap: float = 1.05,
        cons_thresh: float = 0.290,
        prune_thresh: float = 0.015,
        prune_enabled: bool = True,
    ):
        self.tau_fast = tau_fast
        self.tau_slow = tau_slow
        self.coupling = coupling
        self.u_fast_cap = u_fast_cap
        self.cons_thresh = cons_thresh
        self.prune_thresh = prune_thresh
        self.prune_enabled = prune_enabled
        self.entries: Dict[str, EpisodicEntry] = {}
        self.consolidated_ids: Set[str] = set()
        # Lightweight replay archive of consolidated core memories (for hippocampal sleep replay)
        self.consolidated_archive: List[EpisodicEntry] = []

    def tick(self, dt: float = 1.0) -> None:
        for e in self.entries.values():
            flow = self.coupling * max(0.0, e.u_fast - e.u_slow)
            du_fast = (-e.u_fast / self.tau_fast - flow) * dt
            du_slow = (-e.u_slow / self.tau_slow + flow) * dt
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
        """Fast hippocampal buffer check for recently observed but not-yet-consolidated facts."""
        q_norm = " ".join(question.lower().strip().split())
        for e in self.entries.values():
            if " ".join(e.question.lower().strip().split()) == q_norm:
                return e.answer
        return None


# =============================================================================
# 2. Token-Level TF-IDF Sparse Key-Value Memory Layer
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


def inject_sparse_memory_layers(model: nn.Module, num_slots: int = 2048, top_k: int = 8):
    for p in model.parameters():
        p.requires_grad = False
    layers = model.model.layers
    n_layers = len(layers)
    layer_indices = [n_layers // 2, (3 * n_layers) // 4]
    hidden_size = model.config.hidden_size
    device = next(model.parameters()).device

    mem_modules, wrappers = [], []
    for idx in layer_indices:
        mem = SparseKeyValueMemoryLayer(hidden_size=hidden_size, num_slots=num_slots, top_k=top_k).to(device=device)
        wrapper = MemoryAugmentedMLPWrapper(layers[idx].mlp, mem)
        layers[idx].mlp = wrapper
        mem_modules.append(mem)
        wrappers.append(wrapper)
    return mem_modules, wrappers


# =============================================================================
# 3. Exact Same Seed-42 Dataset Split & Evaluation as Version 3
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
def evaluate_qa_f1_batched(
    model, tokenizer, qa_pairs: List[Tuple[str, str]],
    fast_buf: Optional[RectifiedBennaFusiBuffer] = None,
    batch_size: int = 16, device: str = "cuda"
) -> float:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    scores = []
    # Separate items answered by fast buffer (only if hybrid dual-read enabled)
    to_gen = []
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
        out = model.generate(
            **enc, max_new_tokens=16, do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        for j, (_, gold) in enumerate(chunk):
            gen = tokenizer.decode(out[j][prompt_len:], skip_special_tokens=True).split("\n")[0].strip()
            scores.append(token_f1(gen, gold))
    tokenizer.padding_side = orig_side
    return float(np.mean(scores)) if scores else 0.0


def build_datasets(seed: int = 42, n_core: int = 80, n_burst: int = 120, n_oneoff: int = 240, n_nq: int = 64):
    rng = np.random.default_rng(seed)
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train[:1000]")
    qa_all = [(ex["question"], ex["answer"]["value"]) for ex in tqa if ex["question"] and ex["answer"]["value"]]
    core_qa = qa_all[:n_core]
    burst_qa = qa_all[n_core : n_core + n_burst]
    oneoff_qa = qa_all[n_core + n_burst : n_core + n_burst + n_oneoff]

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

    nq = load_dataset("google-research-datasets/nq_open", split=f"validation[:{n_nq}]")
    nq_eval = [(ex["question"], ex["answer"][0]) for ex in nq if ex["question"] and ex["answer"]]

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation[:160]")
    bg_texts = [t for t in wt["text"] if len(t.strip()) > 60][:80]
    return core_qa, step_events, nq_eval, bg_texts


def make_answer_masked_batch(tokenizer, batch_qa: List[Tuple[str, str]], device: str = "cuda"):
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


def consolidate_batch(
    model, tokenizer, mem_modules, wrappers, batch_qa: List[Tuple[str, str]],
    optimizer, steps: int = 24, top_t_ratio: float = 0.65, mini_batch_size: int = 16, device: str = "cuda"
):
    """Consolidate a batch (or interleaved replay batch) in mini-batches with TF-IDF slot masking."""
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


def run_h1_3(model_name: str, core_qa, step_events, nq_eval, bg_texts, seed: int = 42):
    set_seed(seed)
    rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n================ H1.3 SLEEP-INTERLEAVED REPLAY | {model_name} | {device} ({dtype}) ================", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)

    nq_init = evaluate_qa_f1_batched(model, tokenizer, nq_eval, device=device)
    core_init = evaluate_qa_f1_batched(model, tokenizer, core_qa, device=device)
    print(f"[Init] NQ F1={nq_init:.4f} | Core F1={core_init:.4f}", flush=True)

    mem_modules, wrappers = inject_sparse_memory_layers(model, num_slots=2048, top_k=8)
    for m in mem_modules:
        m.set_bg_calibration(True)
    model.eval()
    with torch.no_grad():
        for txt in bg_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=192).to(device)
            _ = model(**enc)
    for m in mem_modules:
        m.set_bg_calibration(False)

    optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=1.4e-2)
    buf = RectifiedBennaFusiBuffer(
        tau_fast=4.0, tau_slow=300.0, coupling=0.06,
        u_fast_cap=1.05, cons_thresh=0.290, prune_thresh=0.015, prune_enabled=True,
    )

    param_writes, core_writes, noise_writes, replay_writes = 0, 0, 0, 0
    traj = []

    for step in range(800):
        buf.tick(1.0)
        for kind, kid, q, a in step_events[step]:
            buf.observe(kid, q, a, metadata={"kind": kind})

        # Biological sleep cycle every 50 steps with interleaved replay of prior consolidated memories
        if (step + 1) % 50 == 0:
            new_entries, _ = buf.sleep_cycle()
            if new_entries:
                new_ids = {e.key_id for e in new_entries}
                prior_pool = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                n_replay = min(len(prior_pool), max(4, int(round(len(prior_pool) * 0.30))))
                replay_sample = rng.sample(prior_pool, n_replay) if n_replay > 0 else []

                combined = new_entries + replay_sample
                rng.shuffle(combined)
                batch_qa = [(e.question, e.answer) for e in combined]
                consolidate_batch(
                    model, tokenizer, mem_modules, wrappers, batch_qa, optimizer,
                    steps=24, top_t_ratio=0.65, mini_batch_size=16, device=device
                )
                param_writes += len(new_entries)
                replay_writes += len(replay_sample)
                core_writes += sum(1 for e in new_entries if e.metadata.get("kind") == "core")
                noise_writes += sum(1 for e in new_entries if e.metadata.get("kind") != "core")

        # Final lightweight end-of-horizon sleep sweep at step 800 over consolidated archive (2 mini-passes)
        if (step + 1) == 800 and buf.consolidated_archive:
            arch = list(buf.consolidated_archive)
            rng.shuffle(arch)
            arch_qa = [(e.question, e.answer) for e in arch]
            consolidate_batch(
                model, tokenizer, mem_modules, wrappers, arch_qa, optimizer,
                steps=16, top_t_ratio=0.65, mini_batch_size=16, device=device
            )
            replay_writes += len(arch)

        if (step + 1) in (200, 400, 600, 800):
            nq_f1 = evaluate_qa_f1_batched(model, tokenizer, nq_eval, device=device)
            core_f1_param = evaluate_qa_f1_batched(model, tokenizer, core_qa, fast_buf=None, device=device)
            early_f1_param = evaluate_qa_f1_batched(model, tokenizer, core_qa[:32], fast_buf=None, device=device)
            core_f1_hybrid = evaluate_qa_f1_batched(model, tokenizer, core_qa, fast_buf=buf, device=device)
            row = {
                "method": "h1_3_sleep_replay", "step": step + 1,
                "nq_f1": round(nq_f1, 4),
                "core_f1_param": round(core_f1_param, 4),
                "core_f1_hybrid": round(core_f1_hybrid, 4),
                "early_core_f1": round(early_f1_param, 4),
                "new_writes": param_writes, "replay_writes": replay_writes,
                "core_writes": core_writes, "noise_writes": noise_writes,
                "gate_precision": round(core_writes / max(1, param_writes), 4),
                "ext_buf_size": len(buf.entries),
            }
            traj.append(row)
            print(f"[Step {step+1}] {row}", flush=True)

    wall_min = round((time.time() - t0) / 60.0, 2)
    rel_forget = max(0.0, (nq_init - traj[-1]["nq_f1"]) / max(nq_init, 1e-6))
    summary = {
        "method": "h1_3_sleep_replay", "model_name": model_name, "seed": seed,
        "nq_init": round(nq_init, 4), "nq_final": traj[-1]["nq_f1"],
        "rel_forgetting_drop": round(rel_forget, 4),
        "core_init": round(core_init, 4),
        "core_final_param": traj[-1]["core_f1_param"],
        "core_final_hybrid": traj[-1]["core_f1_hybrid"],
        "early_core_final": traj[-1]["early_core_f1"],
        "new_writes": param_writes, "replay_writes": replay_writes,
        "total_fact_updates": param_writes + replay_writes,
        "core_writes": core_writes, "noise_writes": noise_writes,
        "gate_precision": traj[-1]["gate_precision"],
        "ext_buf_size": traj[-1]["ext_buf_size"],
        "wall_min": wall_min,
    }
    return summary, traj


def main():
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    model_name = "Qwen/Qwen2.5-1.5B"
    core_qa, step_events, nq_eval, bg_texts = build_datasets(seed=42)
    summary, traj = run_h1_3(model_name, core_qa, step_events, nq_eval, bg_texts, seed=42)

    with open("h1_3_kaggle_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    with open("h1_3_kaggle_traj.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(traj[0].keys()))
        w.writeheader()
        w.writerows(traj)

    print("\n=== H1.3 COMPLETE ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
