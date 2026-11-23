"""
Kaggle Version 9 (v5.0 Incremental Completion) Status Checker & Downloader.
"""

import json
import os
import subprocess
from pathlib import Path

os.environ.setdefault("REQUESTS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
os.environ["PATH"] = os.path.expanduser("~/.local/bin") + ":" + os.environ.get("PATH", "")

ROOT = Path(__file__).resolve().parent.parent
SLUG = "aquars/h1-1-rectified-benna-fusi-sparse-memory-llm"
OUT_DIR = ROOT / "kaggle_out_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)

st = subprocess.run(["kaggle", "kernels", "status", SLUG], capture_output=True, text=True)
status_line = (st.stdout + st.stderr).strip()
print("STATUS:", status_line)

if "COMPLETE" in status_line.upper() or "ERROR" in status_line.upper():
    dl = subprocess.run(["kaggle", "kernels", "output", SLUG, "-p", str(OUT_DIR)], capture_output=True, text=True)
    print(dl.stdout)
    if dl.stderr.strip():
        print("STDERR:", dl.stderr.strip())
    for fname in ["v5_bge_dedup.json", "v5_incremental_results.json"]:
        p = OUT_DIR / fname
        if p.exists():
            print(f"=== {fname} ===")
            print(p.read_text(encoding="utf-8"))
