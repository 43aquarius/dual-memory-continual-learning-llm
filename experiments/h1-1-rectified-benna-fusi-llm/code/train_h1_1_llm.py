"""
Single-GPU Continual Learning Runner for H1.1 (Rectified Asymmetric Benna-Fusi +
Key-Aligned Sparse Memory Layer) on HuggingFace LLMs (Qwen2.5-3B / Llama-3.1-8B).

Supports 4 pre-registered experimental arms:
  - seq_lora          : Sequential LoRA baseline (peft)
  - sparse_ft         : Direct Sparse Memory Finetuning (Lin et al., 2025)
  - sym_bf_sparse     : Symmetric Benna-Fusi gate + Key-Aligned Sparse Slots
  - h1_1_rectified_bf : Proposed Rectified Asymmetric Benna-Fusi + Key-Aligned Sparse Slots

Usage:
  python train_h1_1_llm.py \
    --model_name Qwen/Qwen2.5-3B \
    --method h1_1_rectified_bf \
    --seed 42 \
    --output_dir ./results_h1_1
"""

import argparse
import csv
import json
import os
import random
from typing import Dict, List, Tuple

import numpy as np
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from rectified_benna_fusi import EpisodicEntry, RectifiedBennaFusiBuffer
from sparse_memory_layer import inject_sparse_memory_layers


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def format_qa(question: str, answer: str = "") -> str:
    if answer:
        return f"Question: {question.strip()}\nAnswer: {answer.strip()}"
    return f"Question: {question.strip()}\nAnswer:"


def normalize_text(s: str) -> str:
    return " ".join(s.lower().strip().split())


def token_f1(pred: str, gold: str) -> float:
    p_toks = normalize_text(pred).split()
    g_toks = normalize_text(gold).split()
    if not p_toks or not g_toks:
        return 0.0
    common = set(p_toks) & set(g_toks)
    if not common:
        return 0.0
    prec = len(common) / len(p_toks)
    rec = len(common) / len(g_toks)
    return 2 * prec * rec / (prec + rec)


@torch.no_grad()
def evaluate_qa_f1(
    model,
    tokenizer,
    qa_pairs: List[Tuple[str, str]],
    max_new_tokens: int = 16,
    device: str = "cuda",
) -> float:
    model.eval()
    scores = []
    for q, gold in qa_pairs:
        prompt = format_qa(q)
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        gen = tokenizer.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        gen_line = gen.split("\n")[0].strip()
        scores.append(token_f1(gen_line, gold))
    return float(np.mean(scores)) if scores else 0.0


def build_bursty_triviaqa_stream(seed: int, n_core: int = 100, n_burst: int = 160, n_oneoff: int = 320):
    """
    Constructs an 800-step continual factual stream from TriviaQA (rc.nocontext):
      - n_core spaced core facts (4-5 occurrences spaced >= 50 steps apart)
      - n_burst short-burst transient distractors (3 hits within 5 steps, then gone)
      - n_oneoff single-exposure noise facts
    """
    rng = np.random.default_rng(seed)
    ds = load_dataset("trivia_qa", "rc.nocontext", split="train[:1200]")
    qa_all = []
    for ex in ds:
        ans = ex["answer"]["value"]
        if ex["question"] and ans:
            qa_all.append((ex["question"], ans))
    assert len(qa_all) >= n_core + n_burst + n_oneoff

    core_qa = qa_all[:n_core]
    burst_qa = qa_all[n_core : n_core + n_burst]
    oneoff_qa = qa_all[n_core + n_burst : n_core + n_burst + n_oneoff]

    step_events = [[] for _ in range(800)]
    for cid, (q, a) in enumerate(core_qa):
        start = int(rng.integers(0, 120)) if cid < 40 else int(rng.integers(40, 260))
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


def load_nq_retention_set(n_samples: int = 120) -> List[Tuple[str, str]]:
    """Loads held-out NaturalQuestions validation QA pairs for pretraining capability retention."""
    ds = load_dataset("nq_open", split=f"validation[:{n_samples}]")
    pairs = []
    for ex in ds:
        if ex["question"] and ex["answer"]:
            pairs.append((ex["question"], ex["answer"][0]))
    return pairs


def calibrate_background_slots(model, tokenizer, mem_modules, n_docs: int = 128, device: str = "cuda"):
    """Records background pretraining slot activation frequencies on WikiText-2 (no grad)."""
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation[:256]")
    texts = [t for t in ds["text"] if len(t.strip()) > 60][:n_docs]
    for m in mem_modules:
        m.set_bg_calibration(True)
    model.eval()
    with torch.no_grad():
        for txt in texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=256).to(device)
            _ = model(**enc)
    for m in mem_modules:
        m.set_bg_calibration(False)


def update_sparse_batch(
    model,
    tokenizer,
    mem_modules,
    wrappers,
    batch_qa: List[Tuple[str, str]],
    optimizer,
    key_aligned: bool = True,
    steps: int = 6,
    device: str = "cuda",
):
    """Consolidate a batch of QA facts into Sparse Memory Layer slots with strict gradient masking."""
    texts = [format_qa(q, a) for q, a in batch_qa]
    enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
    labels = enc["input_ids"].clone()
    labels[enc["attention_mask"] == 0] = -100

    # Step 1: Capture hidden-state centroids and allocate/select allowed slots
    for w in wrappers:
        w._capture_centroid = True
    model.eval()
    with torch.no_grad():
        _ = model(**enc)
    for w, m in zip(wrappers, mem_modules):
        w._capture_centroid = False
        if key_aligned:
            assigned = m.allocate_key_aligned_slots(w.last_input_centroid)
            m.set_allowed_update_slots(assigned)
        else:
            allowed = m.select_tfidf_slots(w.last_input_centroid, top_t_ratio=0.5)
            m.set_allowed_update_slots(allowed)

    # Step 2: Masked gradient updates strictly on allowed sparse memory values
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(**enc, labels=labels)
        out.loss.backward()
        for m in mem_modules:
            m.apply_gradient_mask()
        optimizer.step()

    for m in mem_modules:
        m.set_allowed_update_slots(None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B")
    parser.add_argument(
        "--method",
        type=str,
        default="h1_1_rectified_bf",
        choices=["seq_lora", "sparse_ft", "sym_bf_sparse", "h1_1_rectified_bf"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_slots", type=int, default=4096)
    parser.add_argument("--top_k", type=int, default=8)
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--sleep_period", type=int, default=50)
    parser.add_argument("--output_dir", type=str, default="./results_h1_1")
    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    print(f"[H1.1] Loading {args.model_name} on {device} ({dtype}) | method={args.method} | seed={args.seed}")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=dtype).to(device)

    core_qa, step_events = build_bursty_triviaqa_stream(seed=args.seed)
    nq_eval = load_nq_retention_set(n_samples=120)

    # Baseline held-out NQ F1 before continual stream
    nq_init = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
    print(f"[Sanity] Pretrained NaturalQuestions F1 = {nq_init:.4f}")

    mem_modules, wrappers = [], []
    if args.method == "seq_lora":
        from peft import LoraConfig, get_peft_model

        lora_cfg = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj", "down_proj"], bias="none")
        model = get_peft_model(model, lora_cfg)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    else:
        mem_modules, wrappers = inject_sparse_memory_layers(model, num_slots=args.num_slots, top_k=args.top_k)
        calibrate_background_slots(model, tokenizer, mem_modules, device=device)
        trainable = [m.mem_vals for m in mem_modules]
        optimizer = torch.optim.AdamW(trainable, lr=args.lr)

    buf = None
    if args.method == "h1_1_rectified_bf":
        buf = RectifiedBennaFusiBuffer(
            mode="rectified_bf", tau_fast=4.0, tau_slow=300.0,
            coupling=0.06, u_fast_cap=1.05, cons_thresh=0.290, prune_thresh=0.015, prune_enabled=True,
        )
    elif args.method == "sym_bf_sparse":
        buf = RectifiedBennaFusiBuffer(
            mode="symmetric_bf", tau_fast=5.0, tau_slow=220.0,
            coupling=0.10, u_fast_cap=1.15, cons_thresh=0.35, prune_thresh=0.015, prune_enabled=True,
        )

    param_writes, core_writes, noise_writes = 0, 0, 0
    traj_rows = []

    for step in range(800):
        if buf is not None:
            buf.tick(1.0)
        events = step_events[step]
        if events:
            if args.method == "seq_lora":
                texts = [format_qa(q, a) for _, _, q, a in events]
                enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=192).to(device)
                labels = enc["input_ids"].clone()
                labels[enc["attention_mask"] == 0] = -100
                model.train()
                for _ in range(3):
                    optimizer.zero_grad(set_to_none=True)
                    out = model(**enc, labels=labels)
                    out.loss.backward()
                    optimizer.step()
                param_writes += len(events)
                core_writes += sum(1 for ev in events if ev[0] == "core")
                noise_writes += sum(1 for ev in events if ev[0] != "core")
            elif args.method == "sparse_ft":
                batch_qa = [(q, a) for _, _, q, a in events]
                update_sparse_batch(model, tokenizer, mem_modules, wrappers, batch_qa, optimizer,
                                    key_aligned=False, steps=4, device=device)
                param_writes += len(events)
                core_writes += sum(1 for ev in events if ev[0] == "core")
                noise_writes += sum(1 for ev in events if ev[0] != "core")
            else:
                for kind, kid, q, a in events:
                    buf.observe(kid, q, a, metadata={"kind": kind})

        if buf is not None and ((step + 1) % args.sleep_period == 0):
            batch_entries, _ = buf.sleep_cycle()
            if batch_entries:
                batch_qa = [(e.question, e.answer) for e in batch_entries]
                update_sparse_batch(model, tokenizer, mem_modules, wrappers, batch_qa, optimizer,
                                    key_aligned=True, steps=8, device=device)
                param_writes += len(batch_entries)
                core_writes += sum(1 for e in batch_entries if e.metadata.get("kind") == "core")
                noise_writes += sum(1 for e in batch_entries if e.metadata.get("kind") != "core")

        if (step + 1) % 200 == 0:
            nq_f1 = evaluate_qa_f1(model, tokenizer, nq_eval, device=device)
            core_f1 = evaluate_qa_f1(model, tokenizer, core_qa, device=device)
            early_f1 = evaluate_qa_f1(model, tokenizer, core_qa[:40], device=device)
            row = {
                "step": step + 1, "nq_f1": round(nq_f1, 4), "core_f1": round(core_f1, 4),
                "early_core_f1": round(early_f1, 4), "param_writes": param_writes,
                "core_writes": core_writes, "noise_writes": noise_writes,
                "gate_precision": round(core_writes / max(1, param_writes), 4),
            }
            traj_rows.append(row)
            print(f"[Step {step+1}] {row}")

    rel_forget = max(0.0, (nq_init - traj_rows[-1]["nq_f1"]) / max(nq_init, 1e-6))
    summary = {
        "model_name": args.model_name, "method": args.method, "seed": args.seed,
        "nq_init": round(nq_init, 4), "nq_final": traj_rows[-1]["nq_f1"],
        "rel_forgetting_drop": round(rel_forget, 4),
        "core_final": traj_rows[-1]["core_f1"], "early_core_final": traj_rows[-1]["early_core_f1"],
        "param_writes": param_writes, "noise_writes": noise_writes,
        "gate_precision": traj_rows[-1]["gate_precision"],
    }
    with open(os.path.join(args.output_dir, f"summary_{args.method}_s{args.seed}.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(args.output_dir, f"traj_{args.method}_s{args.seed}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(traj_rows[0].keys()))
        w.writeheader()
        w.writerows(traj_rows)
    print("=== FINAL SUMMARY ===", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
