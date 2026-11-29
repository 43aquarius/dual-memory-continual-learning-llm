# KAIS Submission Revision Changelog (`kais-submission` branch)

Base Frozen Version: `v6.6` (`master` commit `dedbea6`)
Target Journal: *Knowledge and Information Systems* (KAIS, Springer)
Author Identity for Git Commits: `43aquarius`

## Phase 1–3: Completed & Approved
- Phase 1: Audited `v6.6` repository and KAIS Aims & Scope.
- Phase 2: Designed KAIS structure, RQ1-RQ5 mapping, and `BP-Hard` `v6_0`-only policy.
- Phase 3: Drafted and verified `paper_kais/sec1_title_abstract_intro.tex`.

## Phase 4: Related Work & Verified `references.bib`
- Drafted `paper_kais/sec2_related_work.tex` and `paper_kais/references.bib` (`20d6538`).

## Phase 4 Independent Audit: Minimal Necessary Fixes

| 文件位置 | 原内容 | 修改后内容 | 修改原因 | 证据 |
| :--- | :--- | :--- | :--- | :--- |
| `paper_kais/references.bib` (`behrouz2024titans`) | `year={2024}` | `year={2025}` | `arXiv:2501.00663` 为 2025 年 1 月公告号 | arXiv `2501.00663` 官方页面 |
| `paper_kais/sec2_related_work.tex` (§2.3 Titans) | `using gradient-based surprise metrics and momentum` | 补充 attention 短期记忆 + surprise、momentum、adaptive weight-decay forgetting 与 MAC/MAG/MAL 变体 | 避免将 Titans 过度简化为单一指标 | arXiv `2501.00663` 摘要与结构说明 |
| `paper_kais/sec2_related_work.tex` (§2.3 M+) | `extends this pool with a co-trained per-layer long-term memory retriever` | 补充将短期池移除向量保存至每层 LTM（至多 150k 向量）并检索 | 避免遗漏 M+ 保留驱逐向量至 LTM 的机制 | arXiv `2502.00592` 方法摘要 |
| `paper_kais/sec2_related_work.tex` (§2.5) | `None of these mechanisms explicitly models...` | `To our knowledge, these cited works do not explicitly formulate...` | 消除不可证伪的全称否定 | 文献审慎表述原则 |
| `paper_kais/sec2_related_work.tex` (`tab:related_comparison`) | 多处 `Every batch` / `None` / `N/A` | 改为中性表述 `Not explicitly characterized` 及准确机制描述 | 区分“未报告/未研究”与“不具备” | 独立审计标准 |

## Phase 5.1: Problem Formulation (Pending User Review)
- Verified branch `kais-submission`, HEAD `d0253a6`, `origin/kais-submission` not yet pushed (remote untouched), and `v6.6` frozen files unchanged.
- Drafted `paper_kais/sec3_problem_formulation.tex` covering continual fact acquisition, exact mathematical stream definitions (Core/Burst/Stale/One-off + cohorts matching `build_independent_cohort_stream`), fast episodic memory, sparse parametric memory, evaluation/retention objectives, explicit assumptions, and `tab:notation`.
- Verified independent compilation (`pdflatex + bibtex`): only forward reference `sec:theory` (Phase 5.4) pending.
