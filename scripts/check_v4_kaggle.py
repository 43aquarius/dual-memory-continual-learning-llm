"""
Clean Kaggle Version 8 (v4.0) Status Checker & Output Downloader.
Downloads v4_results.json, v4_dedup_real_llm.json, v4_metadata.json, and raw log into kaggle_out_v4/.
"""

import json
import os
import subprocess

os.environ.setdefault("REQUESTS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
os.environ["PATH"] = os.path.expanduser("~/.local/bin") + ":" + os.environ.get("PATH", "")

ROOT = "/working_dir/c_88578b026e4bb3f4/autoresearch_dual_memory_cl"
SLUG = "aquars/h1-1-rectified-benna-fusi-sparse-memory-llm"
OUT_DIR = os.path.join(ROOT, "kaggle_out_v4")

os.chdir(ROOT)
os.makedirs(OUT_DIR, exist_ok=True)

st = subprocess.run(["kaggle", "kernels", "status", SLUG], capture_output=True, text=True)
status_line = (st.stdout + st.stderr).strip()
print("STATUS:", status_line)

if "COMPLETE" in status_line.upper() or "ERROR" in status_line.upper():
    dl = subprocess.run(["kaggle", "kernels", "output", SLUG, "-p", OUT_DIR], capture_output=True, text=True)
    print(dl.stdout)
    if dl.stderr.strip():
        print("STDERR:", dl.stderr.strip())
    res_p = os.path.join(OUT_DIR, "v4_results.json")
    if os.path.exists(res_p):
        data = json.load(open(res_p, encoding="utf-8"))
        print(f"=== V4.0 RESULTS DOWNLOADED ({len(data)} runs) ===")
        print(json.dumps(data, indent=2))
    dedup_p = os.path.join(OUT_DIR, "v4_dedup_real_llm.json")
    if os.path.exists(dedup_p):
        print("=== V4.0 REAL LLM EMBEDDING DEDUP ===")
        print(open(dedup_p, encoding="utf-8").read())
