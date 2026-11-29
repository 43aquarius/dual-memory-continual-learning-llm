# v6.6 Self-Contained Reproducibility & Audit Package

## 1. Environment & Dependencies
- **Python**: `3.11.2` (tested on Python 3.11+)
- **Offline Verification Dependencies** (no GPU required):
  - `numpy` (`2.1.3`)
  - `torch` (`2.8.0+cu128`, CPU only sufficient for unit tests)
- **Full GPU Training Dependencies** (`kaggle_run/h1_1_kaggle_run.py`, NVIDIA T4 16GB):
  - `torch`, `transformers`, `datasets`, `huggingface_hub`, `numpy`
  - Install minimal offline verification env: `pip install numpy torch`

## 2. Offline Verification Commands & Expected Outputs
Run from the root of the unpacked archive:
```bash
python3 scripts/verify_v6_6_all.py
python3 scripts/test_v4_sparse_adamw_and_metrics.py
```
- **Expected `verify_v6_6_all.py` output** (exit code `0`, raw log archived in `logs/v6_6_verify_all_output.txt`):
  - `Consensus equivalent n = 72 F1 = {"v6_rsc_unmatched_norep": 0.3792, "v6_rsc_periodic": 0.4366, "v6_rsc_periodic_no_tfidf": 0.5009}`
  - `3-class kappa = 0.6583 | Binary kappa = 0.7506`
  - `V6.6 100% INDEPENDENT RAW-JSON VERIFY PASS`
- **Expected `test_v4_sparse_adamw_and_metrics.py` output** (exit code `0`, raw log archived in `logs/v6_6_sparse_adamw_test_output.txt`).

## 3. Scope Distinction: Offline Audit vs. Full GPU Re-Training
- **Offline Closed-Loop Audit (`verify_v6_6_all.py`)**: Independently recomputes all reported metrics, paired $t$-tests, within-family Holm corrections, SHA-256 manifests, per-question F1s, and dual-annotator Cohen's $\kappa$ directly from the archived raw JSONs (`kaggle_out_v5_*`, `kaggle_out_v6_0`, `kaggle_out_v6_3`, `kaggle_out_v6_6`).
- **Full End-to-End GPU Re-Training**: Requires running `kaggle_run/h1_1_kaggle_run.py` with `config/v6_6_config.json` on GPU (`Qwen/Qwen2.5-1.5B` commit `8faed761d45a263340a0528343f099c05c9a4323`, `Qwen/Qwen2.5-1.5B-Instruct` commit `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`).

## 4. Dual-Annotator Blind Audit Protocol
- `kaggle_out_v6_6/v6_6_paraphrase_100_audit_dual.json` records 100/100 field-matched annotations against `kaggle_out_v6_3/sample_100_filtered.json`.
- **Blinding**: Annotator 2 (anonymized) evaluated only `(seed, orig_question, paraphrase, answer)` without seeing Annotator 1's labels or notes, using the fixed 3-class rubric (`equivalent`, `meaning_drift`, `ambiguous`) + `answer_leak`.
- **Agreement**: 87.0% 3-class agreement ($\kappa = 0.6583$), 91.0% binary equivalence agreement ($\kappa = 0.7506$), 0 answer leaks.

## 5. Archive Provenance
- `config/v6_6_config.json`: Pinned model revisions, stream schedule, RSC & sparse-memory hyperparameters.
- `kaggle_out_v6_3/`: 5-seed closed-loop results (`v6_3_results.json`), per-question predictions (`v6_3_per_question_predictions.json`), clean paraphrases (`semantic_paraphrases_clean/seed_*.json` + `sha256_manifest.json`), and `sample_100_filtered.json`.
- `kaggle_out_v5_2` – `kaggle_out_v6_0`: Historical confirmatory 5-seed, $2\times 2$, SciQ, SmolLM2, and same-pipeline gate ablation raw JSONs.
- `paper/`: `main.tex`, `references.bib`, vector figures, and `rectified-consolidation-dual-memory-llm-v6.6.pdf`.
