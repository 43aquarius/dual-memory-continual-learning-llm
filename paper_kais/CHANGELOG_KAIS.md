# KAIS Submission Revision Changelog (`kais-submission` branch)

Base Frozen Version: `v6.6` (`master` commit `dedbea6`)
Target Journal: *Knowledge and Information Systems* (KAIS, Springer)
Author Identity for Git Commits: `43aquarius`

## Phase 1: Full Repository & KAIS Fit Audit (Completed)
- Audited `paper/main.tex`, `paper/references.bib`, `README_AUDIT.md`, `config/v6_6_config.json`, `data/v6_6_verified_stats.json`, `kaggle_out_v6_0/`, `kaggle_out_v6_1/`, `kaggle_out_v6_3/`, `kaggle_out_v6_6/`, and `kaggle_run/h1_1_kaggle_run.py`.
- Identified cross-version BP-Hard comparison mismatch in `paper/main.tex` line 136 (`0.8339 Core, 0.3314 SemPara, p_holm=0.0899` from `v6_1` unfiltered paraphrases vs. `0.3259` from `v6_3` 765-item clean paraphrases).

## Phase 2: Structure Design, Narrative, RQ1-RQ5 Mapping & BP-Hard Resolution (Approved)
- Created isolated branch `kais-submission` and directory `paper_kais/`.
- Approved Title Candidate 1, Problem Formulation math definitions, RQ1-RQ5 split, and BP-Hard `v6_0` 3-seed-only comparison.

## Phase 3: Title, Abstract, Keywords & Introduction (Pending User Review)
- Drafted `paper_kais/sec1_title_abstract_intro.tex` with:
  - Approved Title Candidate 1 (*Selective Continual Fact Consolidation in Large Language Models via Band-Pass Temporal Gating and Sleep-Interleaved Sparse Memory*).
  - Structured KAIS Abstract covering problem, method, 3-seed ablation (`12.45m` vs `100.34m`, `8.1x`, `p=0.3110` vs BP-Hard), 5-seed confirmatory replay (`+48.78 pp`, `p_holm=0.0125`), 2x2 synergy (`+32.92 pp`, `p_holm=0.0055`), pruning/generalization (`+17.07 pp` wrapper `p_holm=0.0221`; `0.4064` SemPara `p_holm=0.0579`), exploratory 3-seed SciQ/SmolLM2, and explicit limitations.
  - Reframed Introduction around the scientific tension of selective knowledge acquisition in non-stationary streams, clearly separating theoretical, algorithmic, empirical, and exploratory/audit contributions.
