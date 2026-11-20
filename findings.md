# Findings — Dual-Memory Continual Learning for LLMs

## Current Understanding (Bootstrap)
- Dual-memory architectures inspired by Complementary Learning Systems (CLS) have bifurcated into two disconnected tracks in 2024–2026: (a) **non-parametric / external episodic stores** (Larimar, SEA, OpsMem, Memini) that avoid weight overwriting but suffer *functional forgetting* (retrieval rank decay, stale conflicts, noise), and (b) **parametric fast/slow or sparse memory modules** (I-LoRA, Titans, Sparse Memory Finetuning, HSE) that achieve high read efficiency and low forgetting (e.g., 11% vs 89% NQ F1 drop in Sparse Memory FT) but rely on static/heuristic routing and fail at multi-event episodic binding.
- No existing system closes the biological hippocampal-to-neocortical consolidation loop with empirical validation: Memini (2026) proposes Benna-Fusi multi-timescale consolidation on an external graph but lacks experiments and does not consolidate into sparse parametric weights.

## Open Questions
1. Can Benna-Fusi slow-variable thresholds reliably gate which episodic memories graduate from external storage into sparse parametric memory slots?
2. Does combining LRP-guided subspace protection with Generative Cued Replay (GCR) simultaneously eliminate catastrophic forgetting and episodic binding failure?
3. Can online surprise + interference-entropy gating outperform fixed EMA (I-LoRA) and static TF-IDF (Sparse Memory FT) under non-stationary task streams?
