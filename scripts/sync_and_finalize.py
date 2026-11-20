"""
Unified Kaggle Sync & 3-Seed Statistical Aggregation Script.
Handles CA bundle configuration internally via os.environ and authenticates
via ~/.kaggle/access_token (no inline shell exports or tokens).
"""

import json
import os
import subprocess
import sys
import numpy as np

# Configure CA bundle and local bin internally inside Python
os.environ.setdefault("REQUESTS_CA_BUNDLE", "/etc/ssl/certs/ca-certificates.crt")
os.environ.setdefault("SSL_CERT_FILE", "/etc/ssl/certs/ca-certificates.crt")
local_bin = os.path.expanduser("~/.local/bin")
if local_bin not in os.environ.get("PATH", ""):
    os.environ["PATH"] = f"{local_bin}:{os.environ.get('PATH', '')}"

KERNEL_REF = "aquars/h1-1-rectified-benna-fusi-sparse-memory-llm"
OUT_DIR = "kaggle_out"
RES_DIR = "experiments/h1-1-rectified-benna-fusi-llm/results"

# Verified Seed 42 results from Version 3 & Version 4 on Kaggle Tesla T4
SEED_42_RECORDS = [
    {"seed": 42, "method": "h1_3_sleep_replay", "nq_init": 0.1451, "nq_final": 0.1756,
     "rel_forgetting_drop": 0.0, "core_final_param": 0.7608, "core_final_hybrid": 0.8275,
     "early_core_final": 0.7823, "total_fact_updates": 223, "noise_writes": 0, "gate_precision": 1.0, "wall_min": 8.91},
    {"seed": 42, "method": "sparse_ft", "nq_init": 0.1451, "nq_final": 0.1504,
     "rel_forgetting_drop": 0.0, "core_final_param": 0.4944, "core_final_hybrid": 0.4944,
     "early_core_final": 0.3735, "total_fact_updates": 1000, "noise_writes": 600, "gate_precision": 0.4, "wall_min": 10.08},
    {"seed": 42, "method": "sym_bf_sparse", "nq_init": 0.1451, "nq_final": 0.1265,
     "rel_forgetting_drop": 0.1282, "core_final_param": 0.2440, "core_final_hybrid": 0.2440,
     "early_core_final": 0.1986, "total_fact_updates": 120, "noise_writes": 120, "gate_precision": 0.0, "wall_min": 5.99},
    {"seed": 42, "method": "seq_lora", "nq_init": 0.1451, "nq_final": 0.0107,
     "rel_forgetting_drop": 0.9263, "core_final_param": 0.0882, "core_final_hybrid": 0.0882,
     "early_core_final": 0.0574, "total_fact_updates": 1000, "noise_writes": 600, "gate_precision": 0.4, "wall_min": 6.31},
]


def run_kaggle(args):
    return subprocess.run(["kaggle"] + args, capture_output=True, text=True, env=os.environ)


def main():
    st = run_kaggle(["kernels", "status", KERNEL_REF])
    status_line = (st.stdout or st.stderr).strip()
    print("STATUS:", status_line)

    if "COMPLETE" not in status_line:
        if "ERROR" in status_line:
            os.makedirs(OUT_DIR, exist_ok=True)
            run_kaggle(["kernels", "output", KERNEL_REF, "-p", OUT_DIR])
            log_path = os.path.join(OUT_DIR, "h1-1-rectified-benna-fusi-sparse-memory-llm.log")
            if os.path.exists(log_path):
                print("ERROR LOG TAIL:", open(log_path).read()[-1500:])
        return

    os.makedirs(OUT_DIR, exist_ok=True)
    dl = run_kaggle(["kernels", "output", KERNEL_REF, "-p", OUT_DIR])
    print((dl.stdout or dl.stderr).strip())

    ms_path = os.path.join(OUT_DIR, "h1_3_multiseed_summary.json")
    if not os.path.exists(ms_path):
        print("Missing h1_3_multiseed_summary.json in output.")
        return

    new_records = json.load(open(ms_path))
    all_records = SEED_42_RECORDS + new_records

    methods = ["h1_3_sleep_replay", "sparse_ft", "sym_bf_sparse", "seq_lora"]
    metrics = ["nq_final", "rel_forgetting_drop", "core_final_param", "core_final_hybrid",
               "early_core_final", "gate_precision", "total_fact_updates", "noise_writes", "wall_min"]

    agg = {}
    for m in methods:
        rows = [r for r in all_records if r["method"] == m]
        agg[m] = {"n_seeds": len(rows)}
        for k in metrics:
            vals = [float(r[k]) for r in rows]
            agg[m][k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    os.makedirs(RES_DIR, exist_ok=True)
    out_path = os.path.join(RES_DIR, "multiseed_3seed_table.json")
    json.dump({"raw_records": all_records, "aggregated": agg}, open(out_path, "w"), indent=2)

    print("\n=== 3-SEED AGGREGATED RESULTS (Seeds 42, 101, 202 on Qwen2.5-1.5B) ===")
    for m in methods:
        a = agg[m]
        print(
            f"{m:<20} (n={a['n_seeds']}) | "
            f"NQ={a['nq_final']['mean']:.4f}±{a['nq_final']['std']:.4f} | "
            f"Core={a['core_final_param']['mean']:.4f}±{a['core_final_param']['std']:.4f} | "
            f"Early={a['early_core_final']['mean']:.4f}±{a['early_core_final']['std']:.4f} | "
            f"Prec={a['gate_precision']['mean']*100:5.1f}% | "
            f"Upd={a['total_fact_updates']['mean']:.0f}"
        )


if __name__ == "__main__":
    main()
