"""
Clean zero-export Python script to check Kaggle Version 7 status and download
v3_equal_hit_results.json if complete.
"""

import json
import os
import subprocess

os.environ.setdefault("REQUESTS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
local_bin = os.path.expanduser("~/.local/bin")
if local_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{local_bin}:{os.environ.get('PATH', '')}"

KERNEL_REF = "aquars/h1-1-rectified-benna-fusi-sparse-memory-llm"
OUT_DIR = "kaggle_out_v3"


def run_kaggle(args):
    return subprocess.run(["kaggle"] + args, capture_output=True, text=True, env=os.environ)


def main():
    st = run_kaggle(["kernels", "status", KERNEL_REF])
    status_line = (st.stdout or st.stderr).strip()
    print("STATUS:", status_line)

    if "COMPLETE" in status_line or "ERROR" in status_line:
        os.makedirs(OUT_DIR, exist_ok=True)
        dl = run_kaggle(["kernels", "output", KERNEL_REF, "-p", OUT_DIR])
        print((dl.stdout or dl.stderr).strip())
        res_file = os.path.join(OUT_DIR, "v3_equal_hit_results.json")
        if os.path.exists(res_file):
            data = json.load(open(res_file))
            print(f"=== V3 EQUAL-HIT RESULTS ({len(data)} arms) ===")
            print(json.dumps(data, indent=2))
        log_file = os.path.join(OUT_DIR, "h1-1-rectified-benna-fusi-sparse-memory-llm.log")
        if os.path.exists(log_file) and "ERROR" in status_line:
            print("=== ERROR LOG TAIL ===")
            print(open(log_file).read()[-2000:])


if __name__ == "__main__":
    main()
