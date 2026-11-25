"""Clean zero-export Python wrapper to syntax-check, commit, push, and check Kaggle kernel."""
import os
import py_compile
import subprocess
import time

os.environ.setdefault("REQUESTS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
local_bin = os.path.expanduser("~/.local/bin")
if local_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{local_bin}:{os.environ.get('PATH', '')}"

py_compile.compile("kaggle_run/h1_1_kaggle_run.py", doraise=True)
print("SYNTAX OK")

subprocess.run(["git", "add", "kaggle_run/h1_1_kaggle_run.py"], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(protocol): v2.0 expanded NQ-256 + ARC-128 + fair ER/RAG baselines + ablations + Qwen2.5-3B"], check=False)

p = subprocess.run(["kaggle", "kernels", "push", "-p", "kaggle_run"], capture_output=True, text=True, env=os.environ)
print((p.stdout or p.stderr).strip())
time.sleep(6)
s = subprocess.run(["kaggle", "kernels", "status", "merivirrat/h1-1-rectified-benna-fusi-sparse-memory-llm"], capture_output=True, text=True, env=os.environ)
print((s.stdout or s.stderr).strip())
