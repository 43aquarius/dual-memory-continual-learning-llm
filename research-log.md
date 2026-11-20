# Research Log — Dual-Memory Continual Learning for LLMs

## 2026-11-20 — Bootstrap Complete
- **Scope**: Surveyed 11 primary papers (2024–2026) spanning parametric fast/slow LoRA (I-LoRA), episodic controllers (Larimar), latent memory pools (MemoryLLM, M+, Memorilla), test-time neural memory (Titans), sparse memory finetuning (Meta FAIR 2025), hippocampal sequential editing (HSE, NeurIPS 2025), attribution-guided CL (LRP, 2026), multi-timescale synaptic graph dynamics (Memini, ICML 2026 Workshop), dual-memory reasoning (SEA, OpsMem, 2026), episodic knowledge binding (Mantovani et al.), and 2026 memory-centric CL surveys.
- **Identified 4 Core Gaps**:
  1. External-to-Parametric Consolidation Disconnect (functional forgetting in external stores vs catastrophic forgetting in weights).
  2. Heuristic & Static Routing Bottleneck (fixed EMA in I-LoRA, hand-crafted TF-IDF in Sparse Memory FT, expensive Fisher in HSE).
  3. Episodic Knowledge Binding Failure across sequentially learned events.
  4. Missing Unlearning & Conflict Resolution in Closed-Loop Dual-Memory Systems.
- **Formulated 3 Falsifiable Hypotheses**: H1, H2, H3 locked in `research-state.yaml`.
- **Next**: Await user selection of H1/H2/H3 (or compute budget) to lock `experiments/{slug}/protocol.md` and enter Inner Loop.
