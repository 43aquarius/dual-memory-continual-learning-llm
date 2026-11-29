# KAIS Submission Revision Changelog (`kais-submission` branch)

Base Frozen Version: `v6.6` (`master` commit `dedbea6`)
Target Journal: *Knowledge and Information Systems* (KAIS, Springer)
Author Identity for Git Commits: `43aquarius`

## Phase 1: Full Repository & KAIS Fit Audit (Completed)
- Audited `paper/main.tex`, `paper/references.bib`, `README_AUDIT.md`, `config/v6_6_config.json`, `data/v6_6_verified_stats.json`, `kaggle_out_v6_0/`, `kaggle_out_v6_1/`, `kaggle_out_v6_3/`, `kaggle_out_v6_6/`, and `kaggle_run/h1_1_kaggle_run.py`.
- Identified cross-version BP-Hard comparison mismatch in `paper/main.tex` line 136 (`0.8339 Core, 0.3314 SemPara, p_holm=0.0899` from `v6_1` unfiltered paraphrases vs. `0.3259` from `v6_3` 765-item clean paraphrases).
- Verified KAIS Aims & Scope and submission structure requirements.

## Phase 2: Structure Design, Narrative, RQ1-RQ5 Mapping & BP-Hard Resolution (Pending User Confirmation)
- Created isolated branch `kais-submission` and directory `paper_kais/` without modifying `v6.6` files.
- Verified `v6_0` 3-seed (`df=2`) BP-Hard vs. RSC stats (`0.7658` vs `0.7464` Core-80, `mean_diff=+0.0194`, `t=1.34`, `raw_p=0.3110`).
- Designed full KAIS section outline (Sections 1-9 + Appendix A), RQ1-RQ5 experiment mapping, verified citation plan, and 3 English title candidates.
