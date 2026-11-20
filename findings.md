# Findings — Dual-Memory Continual Learning for LLMs

## Current Understanding (Bootstrap)
- Dual-memory architectures inspired by Complementary Learning Systems (CLS) have bifurcated into two disconnected tracks in 2024–2026: (a) **non-parametric / external episodic stores** (Larimar, SEA, OpsMem, Memini) that avoid weight overwriting but suffer *functional forgetting* (retrieval rank decay, stale conflicts, noise), and (b) **parametric fast/slow or sparse memory modules** (I-LoRA, Titans, Sparse Memory Finetuning, HSE) that achieve high read efficiency and low forgetting (e.g., 11% vs 89% NQ F1 drop in Sparse Memory FT) but rely on static/heuristic routing and fail at multi-event episodic binding.
- No existing system closes the biological hippocampal-to-neocortical consolidation loop with empirical validation: Memini (2026) proposes Benna-Fusi multi-timescale consolidation on an external graph but lacks experiments and does not consolidate into sparse parametric weights.

## Open Questions
1. Can Benna-Fusi slow-variable thresholds reliably gate which episodic memories graduate from external storage into sparse parametric memory slots?
2. Does combining LRP-guided subspace protection with Generative Cued Replay (GCR) simultaneously eliminate catastrophic forgetting and episodic binding failure?
3. Can online surprise + interference-entropy gating outperform fixed EMA (I-LoRA) and static TF-IDF (Sparse Memory FT) under non-stationary task streams?

## Inner Loop 1 + Outer Loop 1 Synthesis (2026-11-20)
- **Key Discovery (Exploratory)**: Standard symmetric Benna-Fusi coupling (as sketched in Memini, arXiv:2605.05097) suffers from **reverse consolidation leak** between spaced sessions (`u_slow` drains back at rate `1/c`), causing it to tie single-timescale decay on uniform streams (55.0% vs 55.0% H-Mean) and fail completely (0.0% gate precision) on bursty transient distractors.
- **Mechanistic Fix (H1.1)**: Rectified forward-only coupling `c * max(0, u_fast - u_slow)` with synaptic saturation (`u_fast_cap`) + key-aligned sparse slot allocation restores the biological spacing effect, achieving **100.0% gate precision** (0 noise writes), **0.6% pretraining forgetting** (vs 9.3% direct sparse FT), and **99.7% Combined H-Mean** (vs 53.8% direct sparse FT) with **93.1% fewer parametric writes** on the 5-seed CPU mechanistic benchmark.
- **Lessons and Constraints**:
  - Never use symmetric diffusive coupling for multi-timescale consolidation gates when inter-session intervals exceed `1/c`.
  - Never prune an episodic buffer entry before verifying key-aligned slot convergence in parametric memory.
  - Current results are on a 64-dim NumPy neural memory-layer prototype (CPU); GPU validation on real Transformer hidden states + TriviaQA/NQ is required before claiming LLM-scale generality.
