"""
Kaggle Version 10 (v5.1 Replay Decomposition, CL Retention Curves & E2E BGE) Status Checker & Downloader.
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
OUT_DIR = ROOT / "kaggle_out_v5_1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

st = subprocess.run(["kaggle", "kernels", "status", SLUG], capture_output=True, text=True)
status_line = (st.stdout + st.stderr).strip()
print("STATUS:", status_line)

if "COMPLETE" in status_line.upper() or "ERROR" in status_line.upper():
    dl = subprocess.run(["kaggle", "kernels", "output", SLUG, "-p", str(OUT_DIR)], capture_output=True, text=True)
    print(dl.stdout)
    if dl.stderr.strip():
        print("STDERR:", dl.stderr.strip())
    res_p = OUT_DIR / "v5_1_cl_dynamics_results.json"
    if res_p.exists():
        data = json.loads(res_p.read_text(encoding="utf-8"))
        print(f"=== V5.1 CL DYNAMICS RESULTS ({len(data)} runs) ===")
        for r in data:
            print(f"{r['arm']:25s} s={r['seed']:3d} | Core={r['seen_core_final']:.4f} Early={r['seen_early_final']:.4f} Forg={r['early_forgetting_drop']} NQ={r['nq_final']:.4f} ARC={r['arc_final']:.4f} grad={r['grad_steps']} wall={r['wall_min']}m")
