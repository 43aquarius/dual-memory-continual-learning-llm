# Pre-Registered GPU Experiment Protocol — H1.1: Rectified Asymmetric Benna-Fusi + Key-Aligned Sparse Memory Layer for LLMs

**Status**: LOCKED (Pre-registered prior to GPU execution)
**Date**: 2026-11-20
**Parent Hypothesis**: H1 (Partially refuted in CPU Run 3; refined via Exploratory Run 4)
**Sub-Hypothesis**: H1.1 (`rectified-benna-fusi-llm-gpu`)

## 1. Scientific Rationale
Our 5-seed CPU mechanistic study revealed two failure modes in naive dual-memory consolidation:
1. **Reverse Consolidation Leak**: Standard symmetric Benna-Fusi coupling `c * (u_fast - u_slow)` (Memini, arXiv:2605.05097) drains `u_slow` back out at rate `1/c` during inter-session gaps, causing 0% gate precision under bursty transient distractors.
2. **Random-Key Slot Collisions**: Sequential updates to fixed random sparse keys overwrite earlier consolidated facts.

**H1.1 Hypothesis**: Replacing symmetric coupling with **Rectified Asymmetric Benna-Fusi** (`flow = c * max(0, u_fast - u_slow)` + fast synaptic saturation `u_fast <= u_cap`) and coupling it with **Key-Aligned Sparse Memory Layer Slot Allocation** (injected at mid-to-upper Transformer layers of a 3B–8B LLM) will:
1. Hold **NaturalQuestions (held-out pretraining capability) F1 relative drop ≤ 8%** after 1,000 streaming factual updates (matching or beating direct Sparse Memory Finetuning, Lin et al. 2025);
2. Achieve **≥ 85% Consolidation Gate Precision** on mixed streams containing spaced core facts + short-burst transient distractors (beating symmetric Benna-Fusi and single-timescale decay by ≥ 40 percentage points);
3. Reduce **parametric gradient update steps by ≥ 70%** compared to direct Sparse Memory Finetuning while maintaining **≥ +15 percentage points higher** long-horizon recall on early core facts.

## 2. Experimental Setup (Single-GPU 24GB–80GB)
- **Backbone**: `Qwen/Qwen2.5-3B` (24GB RTX 4090 / A10G in `bf16`) or `meta-llama/Llama-3.1-8B` (40GB–80GB A100/H100).
- **Sparse Memory Injection**: Insert `SparseKeyValueMemoryLayer` ($M=4096$ slots, top-$k=8$, residual gate $\alpha$ initialized to $0.1$) in parallel with the MLP at layers `[L//2, 3*L//4]` (e.g., layers 18 and 27 for a 36-layer 3B model).
- **Background Usage Calibration**: Run 2,000 tokens/samples from WikiText-2 / C4 subset forward (no grad) to record `bg_slot_counts` for TF-IDF slot protection.
- **Continual Stream (800 logical steps)**:
  - 100 spaced core TriviaQA facts (each recurring 4–5 times spaced ≥ 50 steps apart)
  - 160 bursty transient distractor facts (appearing 3× within 5 steps, then never again)
  - 320 one-off noise facts
- **Baselines (3 seeds: 42, 101, 202)**:
  1. `seq_lora`: Sequential LoRA ($r=16$ on `q_proj, v_proj, down_proj`) on every stream batch.
  2. `sparse_ft`: Direct Sparse Memory Finetuning (TF-IDF top-$t$ slot updates on every batch, Lin et al. 2025).
  3. `sym_bf_sparse`: Symmetric Benna-Fusi gate + Key-Aligned Sparse Memory Layer.
  4. `h1_1_rectified_bf`: **Proposed** — Rectified Asymmetric Benna-Fusi + Synaptic Saturation + Key-Aligned Sparse Memory Layer.

## 3. Pre-Registered Falsification Criteria
H1.1 is **REFUTED** at LLM scale if:
- Held-out NaturalQuestions F1 relative drop exceeds 10% (or degrades > 2pp worse than `sparse_ft`), OR
- Consolidation gate precision on bursty streams falls below 70%, OR
- Early core fact EM/F1 at step 800 fails to beat `sparse_ft` by at least 8 percentage points.
