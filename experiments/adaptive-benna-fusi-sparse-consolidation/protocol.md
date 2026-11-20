# Experiment Protocol — H1: Benna-Fusi Consolidation Gate + Async Sparse Slot Migration

**Status**: LOCKED (Pre-registered before execution)
**Date**: 2026-11-20
**Hypothesis**: H1 (`adaptive-benna-fusi-sparse-consolidation`)

## 1. Research Question & Mechanistic Rationale
External episodic stores avoid parametric overwriting but accumulate transient noise and stale entries, causing **functional forgetting** (retrieval rank degradation). Conversely, direct **Sparse Memory Finetuning** (Lin et al., 2025) drastically reduces catastrophic forgetting but performs parametric updates on every incoming item, including one-off transient noise, wasting slot capacity and causing gradual interference over long streams.

**Hypothesis (H1)**: Coupling a **Benna-Fusi fast/slow synaptic consolidation gate** on the external episodic buffer with periodic asynchronous migration ("sleep consolidation") into **TF-IDF-gated sparse memory slots** (plus external pruning of unconsolidated transient noise) will:
1. Maintain **Old Pretraining Knowledge Retention** (forgetting drop ≤ 10%, matching or beating direct Sparse Memory Finetuning);
2. Reduce **Long-Horizon Functional Forgetting** on consolidated episodic facts by **≥ 25% relative** compared to RAG-only external storage under high-noise streaming;
3. Reduce **Parametric Write Steps** by **≥ 50%** compared to direct Sparse Memory Finetuning by filtering out one-off transient distractors.

## 2. Controlled Mechanistic Benchmark (CPU Prototype)
- **Task**: Streaming associative key-value fact recall ($d=64$ unit-normalized embeddings, 200 pretraining facts + 800-step continual stream containing 120 core recurring facts with Zipfian/repeated exposure + 480 one-off transient distractor/noise facts + 200 near-neighbor confusable facts).
- **Model Architecture**:
  - Pretrained 2-layer Dense MLP + Sparse Key-Value Memory Layer ($M=256$ memory slots, top-$k=4$ sparse routing, exact gradient descent in NumPy).
  - Pretraining sanity check: Model must achieve **≥ 95% Top-1 Recall** on the 200 pretraining facts before entering the continual stream.
- **Methods Evaluated (5 random seeds: 42, 101, 202, 303, 404)**:
  1. `full_ft`: Full dense parameter fine-tuning on every stream batch.
  2. `seq_lora`: Frozen dense backbone + shared rank-8 LoRA adapter ($BA$) updated on every stream batch.
  3. `rag_only`: Frozen backbone + growing external cosine-similarity episodic store (top-1 retrieval with realistic embedding drift/noise).
  4. `sparse_ft`: Direct Sparse Memory Finetuning (updating top-$t$ TF-IDF-ranked memory slots on every stream batch, Lin et al., 2025).
  5. `h1_benna_fusi_sparse`: **Proposed** — External episodic buffer with Benna-Fusi coupled variables ($\tau_{\text{fast}}=4, \tau_{\text{slow}}=40, c=0.18$); every 50 steps, items with $u_{\text{slow}} \ge \theta_{\text{cons}}$ migrate to TF-IDF-gated sparse slots and are removed from external buffer; transient items with $u_{\text{fast}}, u_{\text{slow}} < \theta_{\text{prune}}$ are pruned.
  6. `h1_ablation_single_tau`: Ablation replacing Benna-Fusi coupled dynamics with single-timescale exponential decay ($\tau=10$).
  7. `h1_ablation_no_prune`: Ablation keeping Benna-Fusi consolidation but disabling external buffer pruning.

## 3. Pre-Registered Primary Metrics (Confirmatory)
1. **Pretraining Retention (Old Acc)** & **Relative Forgetting Drop (%)** after 800 stream steps.
2. **Core Continual Fact Recall (New Plasticity Acc)** on the 120 recurring core facts.
3. **Combined Harmonic Mean (H-Mean)** of Old Retention and New Core Plasticity.
4. **External Functional Forgetting Rate (%)**: Drop in retrieval recall of early core facts (steps 1–200) by step 800 due to distractor accumulation.
5. **Parametric Write Count**: Total number of fact-level gradient updates written to parametric memory.

## 4. Falsification Criteria
H1 is **REFUTED** if:
- `h1_benna_fusi_sparse` fails to beat `rag_only` on early-core-fact retention by at least 10 percentage points, OR
- Its pretraining forgetting drop exceeds 10% (or is worse than `sparse_ft` by > 2 percentage points), OR
- `h1_ablation_single_tau` matches or beats `h1_benna_fusi_sparse` on Combined H-Mean (meaning multi-timescale coupling adds no real value).
