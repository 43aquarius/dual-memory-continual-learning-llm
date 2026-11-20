# Analysis — H1: Benna-Fusi Consolidation Gate + Async Sparse Slot Migration

## 1. Confirmatory Results (Locked Protocol — Run 3, 5 Seeds)
- `full_ft`: OldAcc 4.2±1.6% (Forget 95.8%), CoreAcc 20.0±4.6%, H-Mean 6.7±2.3%, Writes 1,280.
- `seq_lora`: OldAcc 80.4±2.0% (Forget 19.5%), CoreAcc 5.2±0.6%, H-Mean 9.7±1.1%, Writes 1,280.
- `sparse_ft`: OldAcc 90.6±1.1% (Forget 9.3%), CoreAcc 34.5±4.0%, Early800 2.5±2.7%, H-Mean 49.8±3.9%, Writes 1,280.
- `h1_benna_fusi_sparse` (Symmetric Benna-Fusi + random keys): OldAcc 98.3±0.4% (Forget 1.6%), CoreAcc 38.5±6.1%, Early800 29.0±4.9%, H-Mean 55.0±6.5%, Writes 77 (-94.0% writes), ExtBuf 56 (-93.0% storage vs RAG).
- `h1_ablation_single_tau`: OldAcc 98.3±0.5% (Forget 1.6%), CoreAcc 38.3±4.5%, Early800 33.0±4.3%, H-Mean 55.0±4.7%, Writes 86.

**Confirmatory Verdict**: **PARTIALLY REFUTED**. While H1 slashed pretraining forgetting (1.6% vs 9.3%) and parametric writes (77 vs 1,280) compared to `sparse_ft`, symmetric Benna-Fusi **tied** the single-timescale ablation (55.0% vs 55.0% H-Mean), and fixed random sparse keys capped CoreAcc at 38.5%.

## 2. Exploratory Mechanistic Diagnosis & Discovery (Run 4, 5 Seeds — Bursty Distractors + Key-Aligned Slots)
We identified two root mathematical flaws in naive H1:
1. **Reverse Consolidation Leak**: Standard symmetric Benna-Fusi coupling `c * (u_fast - u_slow)` drains `u_slow` back out at rate `1/c` whenever `u_fast` drops between spaced sessions, destroying its multi-timescale advantage and causing 0.0% gate precision on bursty distractors.
2. **Random-Key Slot Collisions**: Writing consolidated facts into fixed random Gaussian keys causes overlapping slots to overwrite earlier consolidated facts.

**Refinement (H1.1 — Rectified Asymmetric Benna-Fusi + Synaptic Saturation + Key-Aligned Slot Allocation)**:
- Forward-only consolidation `flow = c * max(0, u_fast - u_slow)` + fast saturation `u_fast <= 1.05` (biological spacing effect) + allocating lowest background-usage sparse slots aligned to consolidated keys:
- `sparse_ft`: OldAcc 90.6±2.1% (Forget 9.3%), CoreAcc 38.4±3.8%, H-Mean 53.8±3.9%, Writes 1,300 (NoiseW 800, GatePrec 38.5%).
- `h1_single_tau_aligned`: OldAcc 99.7±0.2%, CoreAcc 0.0%, H-Mean 0.0%, Writes 160 (NoiseW 160, GatePrec 0.0%).
- `h1_sym_benna_fusi_aligned`: OldAcc 99.9±0.2%, CoreAcc 0.0%, H-Mean 0.0%, Writes 24 (NoiseW 24, GatePrec 0.0%).
- `h1_rect_benna_fusi_aligned` (**H1.1**): OldAcc **99.3±0.5%** (Forget **0.6%**), CoreAcc **100.0±0.0%**, H-Mean **99.7±0.3%**, Writes **90** (NoiseW **0**, GatePrec **100.0%**).

**Outer Loop Direction**: **DEEPEN → H1.1**. Pre-register H1.1 (Rectified Asymmetric Benna-Fusi + Key-Aligned Sparse Memory Layers) for GPU validation on a real Transformer with Product-Key Memory layers (e.g., Qwen/Llama-3 + Memory Layer, Lin et al. 2025 setup).
