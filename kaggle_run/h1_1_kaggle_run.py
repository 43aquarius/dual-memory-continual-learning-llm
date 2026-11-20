"""
Kaggle GPU v2.0 Rigorous Benchmark (Version 6):
Directly addresses peer-review critiques:
  1. Expanded Held-Out Retention: NaturalQuestions (256 samples, 4x larger) + ARC-Easy (128 samples)
  2. Expanded Continual Stream: 120 spaced core facts + 180 bursty distractors + 360 one-off noise
  3. Critical Missing Baselines on Qwen2.5-1.5B:
       - rag_external  : External RAG store over full noisy stream (non-parametric baseline)
       - lora_er       : Sequential LoRA + 30% Experience Replay
       - sparse_ft_er  : Direct Sparse Memory FT + 30% Experience Replay (fair replay control!)
  4. Full Component & Sensitivity Ablations on Qwen2.5-1.5B:
       - h1_3_full              : Proposed (Rectified BF + Saturation + TF-IDF + Answer-Span + 30% Replay)
       - ablation_no_saturation : Rectified BF WITHOUT synaptic saturation (u_fast_cap=None)
       - ablation_no_tfidf      : H1.3 with random slot selection instead of TF-IDF
       - ablation_replay_15     : H1.3 with 15% sleep replay ratio
  5. Cross-Scale Validation on Qwen/Qwen2.5-3B (2x larger model, bf16/fp16):
       - h1_3_full vs sparse_ft_er on Qwen2.5-3B
"""

import json
import math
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
# 2. External RAG Baseline (TF-IDF Lexical Retriever over Growing Store)
# =============================================================================
class ExternalRAGStore:
    """Non-parametric external episodic store with top-3 TF-IDF context retrieval."""

    def __init__(self):
        self.docs: List[Tuple[str, str, Set[str]]] = []
        self.df: Dict[str, int] = {}

    def add(self, q: str, a: str) -> None:
        toks = set(" ".join(q.lower().split()).split())
        self.docs.append((q, a, toks))
        for t in toks:
            self.df[t] = self.df.get(t, 0) + 1

    def retrieve_context(self, query: str, top_k: int = 3) -> str:
        if not self.docs:
            return ""
        q_toks = set(" ".join(query.lower().split()).split())
        n_docs = len(self.docs) + 1
        scored = []
        for idx, (dq, da, dtoks) in enumerate(self.docs):
            inter = q_toks & dtoks
            if not inter:
                continue
            score = sum(math.log(n_docs / (1.0 + self.df.get(t, 0))) for t in inter) / (math.sqrt(len(dtoks)) + 1e-6)
            scored.append((score, idx))
        if not scored:
            return ""
        scored.sort(key=lambda x: x[0], reverse=True)
        ctx = []
        for _, idx in scored[:top_k]:
            dq, da, _ = self.docs[idx]
            ctx.append(f"Question: {dq.strip()}\nAnswer: {da.strip()}")
        return "\n".join(ctx) + "\n"


# =============================================================================
# 3. Rectified Asymmetric Benna-Fusi Episodic Buffer (with Saturation Ablation)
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


class RectifiedBFBuffer:
    def __init__(
        self,
        tau_fast: float = 4.0,
        tau_slow: float = 300.0,
        coupling: float = 0.06,
        u_fast_cap: Optional[float] = 1.05,
        cons_thresh: float = 0.290,
        prune_thresh: float = 0.015,
    ):
        self.tau_fast = tau_fast
        self.tau_slow = tau_slow
        self.coupling = coupling
        self.u_fast_cap = u_fast_cap
        self.cons_thresh = cons_thresh
        self.prune_thresh = prune_thresh
        self.entries: Dict[str, EpisodicEntry] = {}
        self.consolidated_ids: Set[str] = set()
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
            e.u_fast = min(e.u_fast + 1.0, self.u_fast_cap) if self.u_fast_cap is not None else (e.u_fast + 1.0)
        else:
            self.entries[key_id] = EpisodicEntry(
                key_id=key_id, question=question, answer=answer,
                u_fast=1.0, u_slow=0.0, metadata=metadata or {},
            )

    def sleep_cycle(self) -> List[EpisodicEntry]:
        to_cons, to_del = [], []
        for kid, e in self.entries.items():
            if (not e.consolidated) and (e.ready or e.u_slow >= self.cons_thresh):
                e.consolidated = True
                to_cons.append(e)
                self.consolidated_ids.add(kid)
                self.consolidated_archive.append(e)
                to_del.append(kid)
            elif (e.u_fast < self.prune_thresh) and (e.u_slow < self.prune_thresh):
                to_del.append(kid)
        for kid in to_del:
            self.entries.pop(kid, None)
        return to_cons


# =============================================================================
# 4. Sparse Key-Value Memory Layer (with TF-IDF vs Random Slot Ablation)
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
    def select_slots(self, token_hidden_states: torch.Tensor, top_t_ratio: float = 0.65, use_tfidf: bool = True) -> List[int]:
        q = F.normalize(token_hidden_states.reshape(-1, self.hidden_size).float(), dim=-1)
        k_norm = F.normalize(self.mem_keys.float(), dim=-1)
        scores = torch.matmul(q, k_norm.t())
        _, idx = torch.topk(scores, k=self.top_k, dim=-1)
        batch_counts = torch.bincount(idx.reshape(-1), minlength=self.num_slots).float()
        active = torch.nonzero(batch_counts > 0, as_tuple=False).squeeze(-1)
        if active.numel() == 0:
            return []
        n_keep = max(1, int(round(active.numel() * top_t_ratio)))
        if use_tfidf:
            tfidf = batch_counts[active] / (self.bg_slot_counts[active] ** 1.15)
            top_pos = torch.topk(tfidf, k=min(n_keep, active.numel())).indices
            return active[top_pos].tolist()
        else:
            perm = torch.randperm(active.numel(), device=active.device)[:n_keep]
            return active[perm].tolist()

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
# 5. Datasets (Expanded NQ-256 + ARC-Easy-128 + 120 Core TriviaQA) & Eval
# =============================================================================
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_qa(q: str, a: str = "", prefix: str = "") -> str:
    return f"{prefix}Question: {q.strip()}\nAnswer: {a.strip()}" if a else f"{prefix}Question: {q.strip()}\nAnswer:"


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
def evaluate_qa_f1(model, tokenizer, qa_pairs, rag_store: Optional[ExternalRAGStore] = None, batch_size: int = 16, device: str = "cuda") -> float:
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    scores = []
    for i in range(0, len(qa_pairs), batch_size):
        chunk = qa_pairs[i : i + batch_size]
        prompts = [format_qa(q, prefix=(rag_store.retrieve_context(q, top_k=3) if rag_store else "")) for q, _ in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=256).to(device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        for j, (_, gold) in enumerate(chunk):
            gen = tokenizer.decode(out[j][plen:], skip_special_tokens=True).split("\n")[0].strip()
            scores.append(token_f1(gen, gold))
    tokenizer.padding_side = orig_side
    return float(np.mean(scores)) if scores else 0.0


@torch.no_grad()
def evaluate_arc_acc(model, tokenizer, arc_items, batch_size: int = 16, device: str = "cuda") -> float:
    """Multiple-choice accuracy on ARC-Easy (128 samples) via prompt-generation of choice letter."""
    model.eval()
    orig_side = tokenizer.padding_side
    tokenizer.padding_side = "left"
    correct = 0
    for i in range(0, len(arc_items), batch_size):
        chunk = arc_items[i : i + batch_size]
        prompts = [p for p, _ in chunk]
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=220).to(device)
        plen = enc["input_ids"].shape[1]
        out = model.generate(**enc, max_new_tokens=3, do_sample=False, pad_token_id=tokenizer.eos_token_id)
        for j, (_, ans_key) in enumerate(chunk):
            gen = tokenizer.decode(out[j][plen:], skip_special_tokens=True).strip().upper()
            if gen.startswith(ans_key):
                correct += 1
    tokenizer.padding_side = orig_side
    return correct / max(1, len(arc_items))


def build_v2_datasets(seed: int = 42, n_core: int = 120, n_burst: int = 180, n_oneoff: int = 360, n_nq: int = 256, n_arc: int = 128):
    rng = np.random.default_rng(seed)
    tqa = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="train[:1500]")
    qa_all = [(ex["question"], ex["answer"]["value"]) for ex in tqa if ex["question"] and ex["answer"]["value"]]
    core_qa = qa_all[:n_core]
    burst_qa = qa_all[n_core : n_core + n_burst]
    oneoff_qa = qa_all[n_core + n_burst : n_core + n_burst + n_oneoff]

    step_events = [[] for _ in range(800)]
    for cid, (q, a) in enumerate(core_qa):
        start = int(rng.integers(0, 120)) if cid < 48 else int(rng.integers(40, 260))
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

    arc = load_dataset("allenai/ai2_arc", "ARC-Easy", split=f"test[:{n_arc}]")
    arc_items = []
    for ex in arc:
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        opts = "\n".join(f"{l}. {t}" for l, t in zip(labels, texts))
        prompt = f"Question: {ex['question']}\n{opts}\nAnswer with the letter only:"
        arc_items.append((prompt, ex["answerKey"].strip().upper()))

    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation[:160]")
    bg_texts = [t for t in wt["text"] if len(t.strip()) > 60][:80]
    return core_qa, step_events, nq_eval, arc_items, bg_texts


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


def update_sparse(model, tokenizer, mem_modules, wrappers, batch_qa, optimizer,
                  steps=24, top_t_ratio=0.65, use_tfidf=True, mini_bs=16, device="cuda"):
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
            allowed = m.select_slots(ans_tokens, top_t_ratio=top_t_ratio, use_tfidf=use_tfidf)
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


def run_arm(model_name: str, arm_name: str, core_qa, step_events, nq_eval, arc_items, bg_texts, seed: int = 42):
    set_seed(seed)
    py_rng = random.Random(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    t0 = time.time()
    print(f"\n=== MODEL: {model_name} | ARM: {arm_name} ===", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype).to(device)

    nq_init = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_init = evaluate_arc_acc(model, tokenizer, arc_items, device=device)
    core_init = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    print(f"[Init] NQ-256={nq_init:.4f} | ARC-128={arc_init:.4f} | Core-120={core_init:.4f}", flush=True)

    # RAG-only external memory baseline
    if arm_name == "rag_external":
        rag = ExternalRAGStore()
        for step in range(800):
            for _, _, q, a in step_events[step]:
                rag.add(q, a)
        nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, rag_store=rag, device=device)
        arc_final = evaluate_arc_acc(model, tokenizer, arc_items, device=device)
        core_final = evaluate_qa_f1(model, tokenizer, core_qa, rag_store=rag, device=device)
        early_final = evaluate_qa_f1(model, tokenizer, core_qa[:48], rag_store=rag, device=device)
        summary = {
            "model": model_name, "arm": arm_name, "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
            "arc_init": round(arc_init, 4), "arc_final": round(arc_final, 4),
            "core_final": round(core_final, 4), "early_core_final": round(early_final, 4),
            "gate_precision": 0.0, "total_updates": 0, "noise_writes": 0,
            "wall_min": round((time.time() - t0) / 60.0, 2),
        }
        print(f"[DONE {arm_name}] {summary}", flush=True)
        del model
        torch.cuda.empty_cache()
        return summary

    mem_modules, wrappers, lora_params = [], [], []
    if arm_name == "lora_er":
        lora_params = inject_pure_lora(model, r=16, alpha=32.0)
        optimizer = torch.optim.AdamW(lora_params, lr=1.5e-4)
    else:
        mem_modules, wrappers = inject_sparse_memory_layers(model, num_slots=2048, top_k=8, init_gate=0.25)
        for m in mem_modules:
            m.set_bg_calibration(True)
        model.eval()
        with torch.no_grad():
            for txt in bg_texts:
                enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=192).to(device)
                _ = model(**enc)
        for m in mem_modules:
            m.set_bg_calibration(False)
        lr = 1.4e-2 if arm_name.startswith(("h1_3", "ablation")) else 1.0e-2
        optimizer = torch.optim.AdamW([m.mem_vals for m in mem_modules], lr=lr)

    use_bf = arm_name.startswith(("h1_3", "ablation"))
    u_cap = None if arm_name == "ablation_no_saturation" else 1.05
    use_tfidf = (arm_name != "ablation_no_tfidf")
    replay_ratio = 0.15 if arm_name == "ablation_replay_15" else 0.30
    buf = RectifiedBFBuffer(u_fast_cap=u_cap) if use_bf else None
    er_buffer: List[Tuple[str, str]] = []

    new_writes, replay_writes, core_writes, noise_writes = 0, 0, 0, 0

    for step in range(800):
        if buf is not None:
            buf.tick(1.0)
        events = step_events[step]
        if events:
            if arm_name in ("lora_er", "sparse_ft_er"):
                cur_qa = [(q, a) for _, _, q, a in events]
                n_rep = min(len(er_buffer), max(1, int(round(len(cur_qa) * 0.30)))) if er_buffer else 0
                rep_qa = py_rng.sample(er_buffer, n_rep) if n_rep > 0 else []
                comb = cur_qa + rep_qa
                if arm_name == "lora_er":
                    enc, labels, _ = make_answer_masked_batch(tokenizer, comb, device=device)
                    model.train()
                    for _ in range(2):
                        optimizer.zero_grad(set_to_none=True)
                        out = model(**enc, labels=labels)
                        if torch.isnan(out.loss) or torch.isinf(out.loss):
                            break
                        out.loss.backward()
                        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
                        optimizer.step()
                else:
                    update_sparse(model, tokenizer, mem_modules, wrappers, comb, optimizer,
                                  steps=4, top_t_ratio=0.65, use_tfidf=True, mini_bs=16, device=device)
                er_buffer.extend(cur_qa)
                if len(er_buffer) > 400:
                    er_buffer = er_buffer[-400:]
                new_writes += len(events)
                replay_writes += len(rep_qa)
                core_writes += sum(1 for ev in events if ev[0] == "core")
                noise_writes += sum(1 for ev in events if ev[0] != "core")
            else:
                for kind, kid, q, a in events:
                    buf.observe(kid, q, a, metadata={"kind": kind})

        if buf is not None and ((step + 1) % 50 == 0):
            new_entries = buf.sleep_cycle()
            if new_entries:
                new_ids = {e.key_id for e in new_entries}
                prior = [e for e in buf.consolidated_archive if e.key_id not in new_ids]
                n_rep = min(len(prior), max(4, int(round(len(prior) * replay_ratio)))) if replay_ratio > 0 else 0
                rep = py_rng.sample(prior, n_rep) if n_rep > 0 else []
                comb = new_entries + rep
                py_rng.shuffle(comb)
                update_sparse(model, tokenizer, mem_modules, wrappers,
                              [(e.question, e.answer) for e in comb], optimizer,
                              steps=24, top_t_ratio=0.65, use_tfidf=use_tfidf, mini_bs=16, device=device)
                new_writes += len(new_entries)
                replay_writes += len(rep)
                core_writes += sum(1 for e in new_entries if e.metadata.get("kind") == "core")
                noise_writes += sum(1 for e in new_entries if e.metadata.get("kind") != "core")

        if buf is not None and (step + 1) == 800 and buf.consolidated_archive:
            arch = list(buf.consolidated_archive)
            py_rng.shuffle(arch)
            update_sparse(model, tokenizer, mem_modules, wrappers,
                          [(e.question, e.answer) for e in arch], optimizer,
                          steps=16, top_t_ratio=0.65, use_tfidf=use_tfidf, mini_bs=16, device=device)
            replay_writes += len(arch)

    nq_final = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    arc_final = evaluate_arc_acc(model, tokenizer, arc_items, device=device)
    core_final = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
    early_final = evaluate_qa_f1(model, tokenizer, core_qa[:48], device=device)
    summary = {
        "model": model_name, "arm": arm_name,
        "nq_init": round(nq_init, 4), "nq_final": round(nq_final, 4),
        "arc_init": round(arc_init, 4), "arc_final": round(arc_final, 4),
        "core_init": round(core_init, 4), "core_final": round(core_final, 4),
        "early_core_final": round(early_final, 4),
        "new_writes": new_writes, "replay_writes": replay_writes,
        "total_updates": new_writes + replay_writes,
        "core_writes": core_writes, "noise_writes": noise_writes,
        "gate_precision": round(core_writes / max(1, new_writes), 4),
        "wall_min": round((time.time() - t0) / 60.0, 2),
    }
    print(f"[DONE {model_name} | {arm_name}] {summary}", flush=True)
    del model
    torch.cuda.empty_cache()
    return summary


def main():
    print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU", flush=True)
    core_qa, step_events, nq_eval, arc_items, bg_texts = build_v2_datasets(seed=42)

    results = []
    # Part A: Strong Baselines + Component Ablations on Qwen2.5-1.5B (Expanded NQ-256 + ARC-128)
    arms_1_5b = [
        "h1_3_full",
        "sparse_ft_er",
        "rag_external",
        "lora_er",
        "ablation_no_saturation",
        "ablation_no_tfidf",
        "ablation_replay_15",
    ]
    for arm in arms_1_5b:
        res = run_arm("Qwen/Qwen2.5-1.5B", arm, core_qa, step_events, nq_eval, arc_items, bg_texts, seed=42)
        results.append(res)
        with open("v2_expanded_results.json", "w") as f:
            json.dump(results, f, indent=2)

    # Part B: 2x Scale-Up Verification on Qwen/Qwen2.5-3B
    for arm in ["h1_3_full", "sparse_ft_er"]:
        res = run_arm("Qwen/Qwen2.5-3B", arm, core_qa, step_events, nq_eval, arc_items, bg_texts, seed=42)
        results.append(res)
        with open("v2_expanded_results.json", "w") as f:
            json.dump(results, f, indent=2)

    print("\n=== V2 EXPANDED BENCHMARK COMPLETE ===")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
