# Literature Survey: Dual-Memory Continual Learning in LLMs (2024–2026)

1. **I-LoRA** (Ren et al., 2024) — https://arxiv.org/abs/2402.18865 | Parametric fast/slow dual-memory LoRA via EMA + mode connectivity interpolation; up to +11% over SOTA across 8 CL benchmarks on Llama-2-7B.
2. **Larimar** (Das et al., 2024) — https://arxiv.org/abs/2403.11901 | Brain-inspired distributed episodic memory controller; 8–10x speed-up for one-shot fact updates and selective forgetting.
3. **MemoryLLM & M+** (Wang et al., 2024–2025) — https://arxiv.org/html/2402.04624v2 ; https://arxiv.org/abs/2502.00592 | Self-updatable latent memory tokens extended with scalable long-term memory.
4. **Titans** (Behrouz, Zhong & Mirrokni, 2024/2025) — https://arxiv.org/abs/2501.00663 | Attention as short-term memory + test-time neural long-term memory module; scales past 2M context.
5. **Continual Learning via Sparse Memory Finetuning** (Lin et al., Meta FAIR, Oct 2025) — https://arxiv.org/abs/2510.15103 | TF-IDF-ranked sparse memory layer slot updates cut NaturalQuestions F1 forgetting from 89% (full FT) and 71% (LoRA) to 11%.
6. **Hippocampal-like Sequential Editing (HSE)** (NeurIPS 2025) — https://neurips.cc/virtual/2025/poster/115548 | Trisynaptic-inspired unlearning + Fisher-guided domain separation + parametric replay.
7. **Attribution-Guided Continual Learning** (Jul 2026) — https://arxiv.org/html/2605.05285v2 | Layer-wise Relevance Propagation (LRP) parameter importance constraints.
8. **Memini: Multi-Timescale Memory Dynamics** (Pattichis & Dovrolis, ICML 2026 Workshop) — https://arxiv.org/abs/2605.05097 | Benna-Fusi coupled fast/slow edge dynamics on external associative graph (conceptual, no experiments yet).
9. **SEA** (Aug 2026) — https://arxiv.org/html/2604.07269v2 | Joint reasoning + plug-and-play external dual-memory (Qwen-8B 0.72 final acc, +0.35 long-horizon gain; GPT-5.2 0.53 -> 0.69).
10. **Episodic Knowledge Binding** (Mantovani et al., OpenReview) — https://openreview.net/forum?id=0gDKeKwFj6 | Formalizes multi-event retrieval failure distinct from catastrophic forgetting; introduces Generative Cued Replay (GCR).
11. **Memory-Centric Continual Learning for AI Agents** (Oct 2026) — https://arxiv.org/html/2610.29357v1 & **Memory for Large Language Models** (Jul 2026) — https://arxiv.org/html/2607.25380v1 | Unified taxonomies contrasting external functional forgetting vs parametric catastrophic forgetting.
