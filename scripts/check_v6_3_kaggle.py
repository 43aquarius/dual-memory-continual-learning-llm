import os
import subprocess
from pathlib import Path

os.environ.setdefault("REQUESTS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
local_bin = os.path.expanduser("~/.local/bin")
if local_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{local_bin}:{os.environ.get('PATH', '')}"

KERNEL = "merivirrat/h1-1-rectified-benna-fusi-sparse-memory-llm"
OUT_DIR = Path("kaggle_out_v6_3")

st = subprocess.run(["kaggle", "kernels", "status", KERNEL], capture_output=True, text=True, env=os.environ)
status_str = (st.stdout or st.stderr).strip()
print("STATUS:", status_str)

if "COMPLETE" in status_str:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = subprocess.run(["kaggle", "kernels", "output", KERNEL, "-p", str(OUT_DIR)], capture_output=True, text=True, env=os.environ)
    print((out.stdout or out.stderr).strip())
    for f in sorted(OUT_DIR.iterdir()):
        if f.is_file():
            print("FILE:", f.name, f.stat().st_size)
