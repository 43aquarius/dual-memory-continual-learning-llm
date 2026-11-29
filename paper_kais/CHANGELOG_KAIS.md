# KAIS Submission Revision Changelog (`kais-submission` branch)

Base Frozen Version: `v6.6` (`master` commit `dedbea6`)
Target Journal: *Knowledge and Information Systems* (KAIS, Springer)
Author Identity for Git Commits: `43aquarius`

## Phase 1: Full Repository & KAIS Fit Audit (Completed)
- Audited `paper/main.tex`, `paper/references.bib`, `README_AUDIT.md`, `config/v6_6_config.json`, `data/v6_6_verified_stats.json`, `kaggle_out_v6_0/`, `kaggle_out_v6_1/`, `kaggle_out_v6_3/`, `kaggle_out_v6_6/`, and `kaggle_run/h1_1_kaggle_run.py`.

## Phase 2: Structure Design, Narrative, RQ1-RQ5 Mapping & BP-Hard Resolution (Approved)
- Created isolated branch `kais-submission` and directory `paper_kais/`.
- Approved Title Candidate 1, Problem Formulation math definitions, RQ1-RQ5 split, and BP-Hard `v6_0` 3-seed-only comparison.

## Phase 3: Title, Abstract, Keywords & Introduction (Approved)
- Drafted and revised `paper_kais/sec1_title_abstract_intro.tex`, verified `NQ-512` `0.1709` within `v6_0`, reordered abstract hierarchy, and scoped 5 contributions.

## Phase 4: Related Work & Verified `references.bib` (Pending User Review)
- Verified full arXiv/conference/journal metadata for all 20 entries in `paper_kais/references.bib` (fixed `hu2022lora` -> ICLR 2022, `rolnick2019clear` -> NeurIPS 2019, `wang2024memoryllm` -> ICML 2024, `wang2025mplus` -> ICML 2025, `delange2022survey` -> IEEE TPAMI 2022, `wang2024clsurvey` -> IEEE TPAMI 2024, `parisi2019continual` -> Neural Networks 2019).
- Drafted `paper_kais/sec2_related_work.tex` (Sections 2.1–2.5 + Table 1 structured comparison across 9 prior methods vs. ours).
- Passed standalone LaTeX + BibTeX compilation check (zero warnings/errors, zero duplicate keys).
