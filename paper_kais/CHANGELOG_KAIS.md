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

## Phase 5.1 Independent Cross-Audit: Minimal Necessary Fixes

| 文件位置 | 原内容 | 修改后内容 | 修改原因 | 证据 |
| :--- | :--- | :--- | :--- | :--- |
| `paper_kais/sec3_problem_formulation.tex` (§3.4, `tab:notation`) | `top-$k = 8$` 与重复次数共用 `$k$` | `top-$k_{\mathrm{top}} = 8$` | 消除 $k$（重复次数）与 $k_{\mathrm{top}}$（稀疏路由）符号冲突 | `sec3` L15 vs L30 |
| `paper_kais/sec3_problem_formulation.tex` (§3.2) | 仅简述合成压力测试 | 显式区分 5-seed 主流、3-seed 探索流与门控合成压力模拟 | 避免混淆真实 QA 流与门控模拟流 | `build_independent_cohort_stream` vs `verify_v4_1` |
| `paper_kais/sec3_problem_formulation.tex` (§3.3) | 未说明推理期是否查询 $\mathcal{B}_t$ | 明确声明 $\mathcal{B}_t$ 仅用于训练准入，不参与推理检索，并写明 `tick -> observe -> sleep_cycle` | 防止误读为推理期检索缓存 | `h1_1_kaggle_run.py` L652–682, L844–849 |
| `paper_kais/sec3_problem_formulation.tex` (§3.5) | 仅列评估指标 | 明确区分答案掩码交叉熵训练目标、测试期 F1/Acc 指标与事后统计指标 | 避免把 F1 误解为直接优化目标 | `make_answer_masked_batch` L431–445 |

## Phase 5.2: Methodology (`sec4_methodology.tex`, Pending User Review)
- Verified `kais-submission` HEAD `61b75df` and `v6.6` frozen files untouched.
- Drafted `paper_kais/sec4_methodology.tex` (§4.1 Overall Architecture + Fig. 1 diagram, §4.2 RSC Gate, §4.3 Fast Episodic Memory, §4.4 Strictly Masked Sparse Parametric Memory, §4.5 Sleep-Interleaved Archive Replay).
- Documented 100% code-to-formula correspondence in `paper_kais/PHASE5_2_IMPLEMENTATION_AUDIT.md`.
- Verified independent compilation (`sec1..sec4`) with zero errors and only expected forward references (`sec:theory`, `sec:setup`).

## Phase 5.2 Targeted Revision (Pending User Review)
- Applied 5 targeted fixes to `paper_kais/sec4_methodology.tex` and `paper_kais/PHASE5_2_IMPLEMENTATION_AUDIT.md`:
  1. Major 1: Corrected first-arrival `observe()` behavior ($u_f=1, u_s=\eta, c=1$ immediately upon creation).
  2. Major 2: Replaced `ceil` with $n_{\mathrm{keep}} = \max(1, \operatorname{round}(\rho_{\mathrm{keep}} |\mathcal{S}_{\mathrm{act}}|))$ matching `select_tfidf_slots` L313.
  3. Major 3: Clarified `h1_1_kaggle_run.py` loads `config/v6_3_config.json` / `DEFAULT_CONFIG` (identical hyperparameters to `config/v6_6_config.json`).
  4. Minor 4: Specified `EpisodicEntry` has `key_id`, 8 core fields, and 2 provenance sets (`true_fact_ids`, `true_kinds`).
  5. Minor 5: Updated `fig:kais_arch` to show RSC gate embedded inside `Fast Episodic Buffer`.

## Phase 5.3: Algorithm 1 & Computational Complexity Analysis (Pending User Review)
- Appended §4.6 (`Algorithm 1: Continual Fact Consolidation with RSC Gating and Sleep-Interleaved Sparse Memory`) and §4.7 (`Computational Complexity Analysis`: Time & Space Complexity) to `paper_kais/sec4_methodology.tex`.
- Verified every pseudocode step and complexity bound against `kaggle_run/h1_1_kaggle_run.py` in `paper_kais/PHASE5_3_IMPLEMENTATION_AUDIT.md`.
- Verified independent compilation (`sec1..sec4`) with zero errors and only expected forward references (`sec:theory`, `sec:setup`).

## Phase 5.3 Targeted Complexity Revision (Pending User Review)
- Revised §4.7 (`Computational Complexity Analysis`) in `paper_kais/sec4_methodology.tex` (leaving Algorithm 1 unchanged):
  - Separated persistent storage vs. transient peak training space (adding $\nabla \mathbf{V}_\ell$, `mem_vals.data[inactive].clone()`, and parameterized $A_{\mathrm{backbone}}(B_{\mathrm{sub}}, S_{\mathrm{seq}})$).
  - Clarified `strict_sparse_adam_step` executes 5 dense-tensor $O(L_m M d)$ operations (not hardware-sparse gather/scatter).
  - Added bounded-length assumption vs. explicit string payload bound for $\mathcal{B}_t \cup \mathcal{A}_{\mathrm{arch}}$.
  - Introduced $n_{\mathrm{mb}}(t)$ distinct from $B_{\mathrm{sub}}$ and implementation-dependent $T_{\mathrm{topk}}(\cdot)$.

## Phase 5.3 Final Minimal Revision (Pending User Review)
- Updated `paper_kais/sec4_methodology.tex` §4.7 Space Complexity:
  1. Corrected transient hidden-state capture across all $L_m$ `MemoryAugmentedMLPWrapper` instances to $O(L_m S d)$ (totaling $O(L_m S M + L_m S d)$).
  2. Added `true_fact_ids` and `true_kinds` provenance sets (without cardinality=1 assumption) and $\mathcal{I}_{\mathrm{cons}}$ to the unbounded CPU payload expression.

## Phase 5.4: Theoretical Analysis & Appendix Proofs (Pending User Review)
- Added `paper_kais/sec5_theoretical_analysis.tex` (§5.1 Continuous-Time Autonomous Motivation / Theorem 1, §5.2 Discrete Hit-Update Dynamics & Band-Pass Condition / Theorem 2, §5.3 Theoretical Scope & Failure Boundaries / Scenario C) and `paper_kais/appendix_proofs.tex` (complete proofs of Theorems 1–2).
- Copied `fig1_v4_1_theory_and_stress.pdf` into `paper_kais/figures/` without modifying `paper/`.
- Documented strict analytical vs. numerical boundaries in `paper_kais/PHASE5_4_THEORY_AUDIT.md`.

## Phase 5.4 Minimal Theory Revision (Pending Independent Review)
- Updated `paper_kais/sec5_theoretical_analysis.tex`, `paper_kais/appendix_proofs.tex`, and `paper_kais/PHASE5_4_THEORY_AUDIT.md`:
  1. Distinguished continuous real-gap analytical continuation $\Delta \in (0,\infty)$ from implemented integer steps $\Delta \in \mathbb{N}^+$ (sufficient on $\mathbb{N}^+$, not claimed necessary on $\mathbb{N}^+$).
  2. Corrected burst threshold discussion on $\Delta \in [1,4]$: $k=3,5$ stay below $0.45$, whereas $k=7$ crosses $0.45$ at $\Delta \approx 3.8611$ ($0.4557$ at $\Delta=4$).
  3. Corrected peak positions ($\Delta^*(3)=39.4115, \Delta^*(5)=32.1716, \Delta^*(7)=27.2638 \approx 27$–$39$ steps) relative to Core $[45, 105]$ (located past the peaks).

## Phase 5.4 Final Consistency Revision (Pending Independent Review)
- Updated `paper_kais/sec5_theoretical_analysis.tex` and `paper_kais/PHASE5_4_THEORY_AUDIT.md`:
  1. Explicitly restricted $u_s(k;\Delta) > \eta \iff \tau_s \ge \tau_f/(1-\eta)$ in `PHASE5_4_THEORY_AUDIT.md` Section B to the continuous domain $\Delta \in (0,\infty)$, noting sufficiency (without claiming necessity) on $\mathbb{N}^+$.
  2. Clarified that $\Delta \approx 3.8611$ ($k=7$ crossing) and $\Delta^*(3)=39.4115, \Delta^*(5)=32.1716, \Delta^*(7)=27.2638$ are points on the continuous analytical-continuation curves $\Delta \in (0,\infty)$, whereas the actual discrete implementation only executes integer steps $\Delta \in \mathbb{N}^+$ ($\Delta=3$ below threshold, $\Delta=4$ crossing with $u_s(7;4)=0.4557$).

## Phase 6: Experimental Setup, Results & Discussion (Pending Independent Review)
- Added `paper_kais/sec6_experimental_setup.tex` (Section 6: Backbone Models & Datasets, Continual Stream Construction, Baselines & Ablations, Metrics & Statistical Protocol, Implementation & Config Provenance).
- Added `paper_kais/sec7_experimental_results.tex` (Section 7: §7.1 Main Results, §7.2 Replay Effects, §7.3 Gate×Replay $2\times 2$ Interaction, §7.4 Pruning Ablation, §7.5 Computational Efficiency, §7.6 BP-Hard Comparison, §7.7 Exploratory Transfer, §7.8 Human Annotation Audit).
- Added `paper_kais/sec8_discussion.tex` (Section 8: Interpretation, Gate×Replay Synergy, Efficiency Trade-offs, 8 Explicit Limitations, Practical Implications & Future Directions).
- Verified all statistics directly against raw JSONs and `scripts/verify_v6_6_all.py` in `paper_kais/PHASE6_IMPLEMENTATION_AUDIT.md`.
- Verified full compilation (`sec1`–`sec8` + Appendix A + Bibliography): 26 pages, exit code 0, zero LaTeX/BibTeX warnings, zero duplicate labels/keys, and zero changes to `v6.6` frozen files.

## Phase 7: Conclusion Section (Pending Independent Review)
- Added `paper_kais/sec9_conclusion.tex` (Section 9: 6-paragraph restrained academic Conclusion summarizing framework, representative 5-seed/3-seed findings, theoretical scope boundaries, 8 limitations, and future directions).
- Added `paper_kais/PHASE7_IMPLEMENTATION_AUDIT.md` verifying 100% traceability to Sections 1–8 and Appendix A.
- Verified full compilation (`sec1`–`sec9` + Appendix A + Bibliography): 28 pages, exit code 0, zero LaTeX/BibTeX warnings, 71 labels with zero duplicates, and zero changes to `v6.6` frozen files or Sections 1–8.

## Phase 8: Springer KAIS Submission Template Assembly (Pending Independent Review)
- Downloaded and integrated the official Springer Nature LaTeX Authoring Template Version 3.1 (December 2024, `sn-jnl.cls` + `sn-basic.bst`) under `paper_kais/springer_submission/`.
- Assembled flat single-file `paper_kais/springer_submission/main.tex` integrating Title, Abstract, Keywords, Sections 1–9, Acknowledgements, 8 Springer Declarations, Appendix A, and `references.bib`, with explicit `[TO BE COMPLETED BY AUTHOR]` / `[TO BE CONFIRMED BY AUTHOR]` placeholders for missing author metadata.
- Adapted wide Section 7 tables to `sidewaystable`, split `eq:total_neural_cost` via `multline`, and adjusted Algorithm 1 float sizing without altering any content, numbers, or proofs.
- Added `paper_kais/springer_submission/README_SUBMISSION.md` and `paper_kais/PHASE8_IMPLEMENTATION_AUDIT.md`.
- Verified clean `pdflatex → bibtex → pdflatex → pdflatex` build (35 pages A4, exit code 0, zero undefined references, zero BibTeX warnings) and visual PNG inspection.

## Phase 8.1: Independent Audit Remediation & Submission Compliance Fixes (Pending Independent Review)
- Eliminated all remaining `confirmatory` wording across `sec1_title_abstract_intro.tex`, `sec3_problem_formulation.tex`, and `springer_submission/main.tex` (`grep` = 0).
- Compressed Abstract to 220 raw / 228 plain-text words (within KAIS 150–250 word limit) while preserving all core statistics, scope boundaries, and limitations.
- Verified all 20 BibTeX entries via Crossref/OpenAlex/OpenReview: updated `ren2024ilora` (ICASSP 2025, `10.1109/ICASSP49660.2025.10889361`), `behrouz2024titans` (NeurIPS 2025), `pattichis2026memini` (ICML 2026 Workshop), and added DOIs for `joshi2017triviaqa` and `kwiatkowski2019nq`.
- Converted all 13 `\paragraph{}` headings in `main.tex` to `\noindent\textbf{}` (max 3 numbered levels).
- Added `Use of AI-assisted tools` disclosure and updated `Declarations` (replacing unverified human-subject exemption, funding, and COI assertions with explicit `[TO BE CONFIRMED BY AUTHOR]` placeholders; removed undergraduate label from `Author contribution`).
- Verified clean `pdflatex → bibtex → pdflatex → pdflatex` build in `/tmp/kais_p8_1_build/main.pdf` (35 pages A4, exit code 0) and visual PNG inspection.

## Phase 8.2: Methods AI Disclosure & Bibliography Corrections (Pending Independent Review)
- Added `\subsection{Researcher Attribution and AI-Assisted Tooling}` (`\label{subsec:meth_ai}`) to `paper_kais/sec4_methodology.tex` and `paper_kais/springer_submission/main.tex`, consistent with the end-matter `Use of AI-assisted tools` declaration.
- Reverted `pattichis2026memini` from `@inproceedings` to `@misc` in both `references.bib` files to accurately reflect ICML 2026 Workshop presentation + `arXiv:2605.05097` without assuming formal proceedings publication.
- Added verified NeurIPS 2025 pages (`125925--125962`) and DOI (`10.52202/085713-3786`) to `behrouz2024titans` in both `references.bib` files.
- Verified clean 4-pass compilation in `/tmp/kais_p8_2_build/main.pdf` (35 pages A4, exit code 0, zero BibTeX warnings) and visual PNG inspection.

## Final Submission Assembly (Author-Confirmed Details Applied)
- Added `LICENSE` (MIT License, Copyright 2026 Chang Tan) to repository root.
- Applied author-confirmed details to `paper_kais/springer_submission/main.tex` and `paper_kais/sec4_methodology.tex`: Chang Tan (`aquars43@foxmail.com`), School of Economics and Management, Dalian University of Technology, Dalian, 116024, China (no ORCID), Gemini AI disclosure, Funding (none), Competing Interests (none), Ethics/Annotator consent/unpaid details, and MIT License availability.
- Redacted personal email from `paper_kais/PHASE8_2_REMEDIATION_AUDIT.md`.
- Verified clean 4-pass compilation (`35` pages A4, zero remaining placeholders, zero undefined references/citations).
