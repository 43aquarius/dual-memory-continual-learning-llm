"""
Build a clean, self-contained, zero-secrets v3.0 Audit Package ZIP for independent peer review.
Includes: exact Kaggle Version 7 code, local verification scripts, raw JSON + CSV results,
raw Kaggle stdout/stderr log, LaTeX source, BibTeX, and compiled v3.0 PDF.
"""

import csv
import json
import os
import zipfile

ROOT = "/working_dir/c_88578b026e4bb3f4/autoresearch_dual_memory_cl"
OUT_ZIP = "/working_dir/c_88578b026e4bb3f4/artifacts/file_generation/ttl=63d/output/v3.0-audit-package.zip"
PDF_SRC = "/working_dir/c_88578b026e4bb3f4/artifacts/file_generation/ttl=63d/output/rectified-consolidation-dual-memory-llm-v3.0.pdf"

os.chdir(ROOT)

# Generate CSV from raw v3_equal_hit_results.json
json_path = "kaggle_out_v3/v3_equal_hit_results.json"
csv_path = "kaggle_out_v3/v3_equal_hit_results.csv"
rows = json.load(open(json_path, encoding="utf-8"))
fieldnames = list(rows[0].keys())
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fieldnames)
    w.writeheader()
    w.writerows(rows)

readme_audit = """# v3.0 Independent Audit Package
Band-Pass Synaptic Consolidation and Sleep-Interleaved Sparse Memory for Continual Learning in LLMs

## Directory Structure
- `code/h1_1_kaggle_run.py`: Exact Version 7 experiment script executed on Kaggle Tesla T4 GPU.
- `code/verify_v3_dynamics.py`: Theorem 1 (exact 2x2 eigenvalue = 20.1967) and Theorem 2 closed-form verification.
- `code/build_v3_gate_suite.py`: 5-seed equal-hit-count gate evaluation + cosine paraphrase deduplication.
- `code/build_v3_0_final.py`: Reproducible builder script that parses `v3_equal_hit_results.json`, plots Figure 2, populates `paper/main.tex`, and compiles the PDF.
- `results/v3_equal_hit_results.json` & `.csv`: Unmodified raw outputs from all 8 experimental arms on Kaggle Version 7.
- `results/v3_dynamics_verification.json` & `v3_gate_5seed_summary.json`: Local theoretical & 5-seed gate metrics.
- `logs/h1-1-rectified-benna-fusi-sparse-memory-llm.log`: Complete raw Kaggle Version 7 execution log.
- `paper/main.tex`, `paper/references.bib`, `paper/rectified-consolidation-dual-memory-llm-v3.0.pdf`: Manuscript source and compiled PDF.

## Audit Notes
- All Table 1 metrics (`gate_precision`, `gate_recall`, `gate_f1`, `core_final`, `early_core_final`, `nq_final`, `arc_final`, `grad_steps`, `wall_min`) are injected programmatically from `v3_equal_hit_results.json`.
- Zero credentials, tokens, or private environment variables are included in this archive.
"""

files_to_pack = [
    ("code/h1_1_kaggle_run.py", "kaggle_run/h1_1_kaggle_run.py"),
    ("code/verify_v3_dynamics.py", "scripts/verify_v3_dynamics.py"),
    ("code/build_v3_gate_suite.py", "scripts/build_v3_gate_suite.py"),
    ("code/build_v3_0_final.py", "scripts/build_v3_0_final.py"),
    ("results/v3_equal_hit_results.json", "kaggle_out_v3/v3_equal_hit_results.json"),
    ("results/v3_equal_hit_results.csv", "kaggle_out_v3/v3_equal_hit_results.csv"),
    ("results/v3_dynamics_verification.json", "data/v3_dynamics_verification.json"),
    ("results/v3_gate_5seed_summary.json", "data/v3_gate_5seed_summary.json"),
    ("logs/h1-1-rectified-benna-fusi-sparse-memory-llm.log", "kaggle_out_v3/h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("paper/main.tex", "paper/main.tex"),
    ("paper/references.bib", "paper/references.bib"),
    ("paper/rectified-consolidation-dual-memory-llm-v3.0.pdf", PDF_SRC),
]

os.makedirs(os.path.dirname(OUT_ZIP), exist_ok=True)
with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_AUDIT.md", readme_audit)
    for arcname, src in files_to_pack:
        if os.path.exists(src):
            zf.write(src, arcname)
        else:
            print(f"WARNING: missing {src}")

print(f"AUDIT ZIP CREATED: {OUT_ZIP} ({os.path.getsize(OUT_ZIP)} bytes)")
