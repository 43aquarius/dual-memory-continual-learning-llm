"""
Kaggle Version 12 (v5.3 Convergence Suite: Budget-Matched Replay, Suite B 2x2, SmolLM2 Cross-Family) Status Checker & Downloader.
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
OUT_DIR = ROOT / "kaggle_out_v5_3"
OUT_DIR.mkdir(parents=True, exist_ok=True)

st = subprocess.run(["kaggle", "kernels", "status", SLUG], capture_output=True, text=True)
status_line = (st.stdout + st.stderr).strip()
print("STATUS:", status_line)

if "COMPLETE" in status_line.upper() or "ERROR" in status_line.upper():
    dl = subprocess.run(["kaggle", "kernels", "output", SLUG, "-p", str(OUT_DIR)], capture_output=True, text=True)
    print(dl.stdout)
    if dl.stderr.strip():
        print("STDERR:", dl.stderr.strip())
    res_p = OUT_DIR / "v5_3_convergence_results.json"
    if res_p.exists():
        data = json.loads(res_p.read_text(encoding="utf-8"))
        print(f"=== V5.3 CONVERGENCE RESULTS ({len(data)} runs) ===")
        for r in data:
            t1100 = r["retention_curve"][1]["early_f1"] if len(r.get("retention_curve", [])) > 1 else 0.0
            print(f"{r['model_key']:18s} | {r['arm']:34s} s={r['seed']:3d} | Core={r['seen_core_final']:.4f} Early={r['seen_early_final']:.4f} t1100={t1100:.4f} BWT={r['bwt_early_600_to_2500']:+.4f} grad={r['grad_steps']} wall={r['wall_min']}m")
