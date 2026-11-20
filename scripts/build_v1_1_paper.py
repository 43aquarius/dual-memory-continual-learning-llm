"""
End-to-end finalization script for v1.1 3-Seed Paper & ARA Rigor Audit:
1. Reads experiments/h1-1-rectified-benna-fusi-llm/results/multiseed_3seed_table.json
2. Regenerates publication figures (fig2_qwen_llm_results.pdf/.png) with 3-seed error bars
3. Updates paper/main.tex to v1.1 with complete 3-seed mean ± std tables and paired significance
4. Compiles paper/main.pdf via pdflatex + bibtex and copies to output/
5. Updates findings.md and research-state.yaml and commits to Git
"""

import json
import os
import shutil
import subprocess
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

ROOT = "/working_dir/c_88578b026e4bb3f4/autoresearch_dual_memory_cl"
OUT_PDF = "/working_dir/c_88578b026e4bb3f4/artifacts/file_generation/ttl=63d/output/rectified-consolidation-dual-memory-llm-v1.1.pdf"

os.chdir(ROOT)
ms = json.load(open("experiments/h1-1-rectified-benna-fusi-llm/results/multiseed_3seed_table.json"))
raw = ms["raw_records"]
agg = ms["aggregated"]

print("=== RAW PER-SEED RECORDS ===")
for r in raw:
    print(f"  Seed {r['seed']} | {r['method']:<18} | NQ={r['nq_final']:.4f} | CoreP={r['core_final_param']:.4f} | CoreH={r['core_final_hybrid']:.4f} | Early={r['early_core_final']:.4f} | Prec={r['gate_precision']:.2f} | Upd={r['total_fact_updates']}")

# Paired / two-sample t-tests between h1_3_sleep_replay and sparse_ft across seeds 42, 101, 202
h13_core = [r["core_final_param"] for r in raw if r["method"] == "h1_3_sleep_replay"]
sft_core = [r["core_final_param"] for r in raw if r["method"] == "sparse_ft"]
h13_nq   = [r["nq_final"] for r in raw if r["method"] == "h1_3_sleep_replay"]
sft_nq   = [r["nq_final"] for r in raw if r["method"] == "sparse_ft"]
h13_ear  = [r["early_core_final"] for r in raw if r["method"] == "h1_3_sleep_replay"]
sft_ear  = [r["early_core_final"] for r in raw if r["method"] == "sparse_ft"]

t_core, p_core = stats.ttest_rel(h13_core, sft_core)
t_nq, p_nq     = stats.ttest_rel(h13_nq, sft_nq)
t_ear, p_ear   = stats.ttest_rel(h13_ear, sft_ear)
print(f"\nPaired t-test (H1.3 vs Sparse FT, n=3 seeds):")
print(f"  Core F1 : diff=+{np.mean(h13_core)-np.mean(sft_core):.4f}, t={t_core:.2f}, p={p_core:.4f}")
print(f"  NQ F1   : diff=+{np.mean(h13_nq)-np.mean(sft_nq):.4f}, t={t_nq:.2f}, p={p_nq:.4f}")
print(f"  Early F1: diff=+{np.mean(h13_ear)-np.mean(sft_ear):.4f}, t={t_ear:.2f}, p={p_ear:.4f}")

# ---------------- Regenerate Figure 2 with 3-Seed Error Bars ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.2,
    "axes.labelsize": 9.8,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "legend.fontsize": 7.6,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#E5E7EB",
    "legend.framealpha": 0.92,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.16,
    "lines.linewidth": 1.9,
    "lines.markersize": 4.8,
})

CORAL = "#E76F51"
TEAL  = "#2A9D8F"
NAVY  = "#264653"
GOLD  = "#E9C46A"
GRAY  = "#8C969E"

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.25), gridspec_kw={"wspace": 0.28})

# Panel A: 3-Seed Grouped Bar Chart with Error Bars on Qwen2.5-1.5B
m_keys  = ["h1_3_sleep_replay", "sparse_ft", "sym_bf_sparse", "seq_lora"]
m_names = ["H1.3 Sleep\nReplay (Ours)", "Direct\nSparse FT", "Symmetric\nBenna-Fusi", "Sequential\nLoRA (r=16)"]
c_means = [agg[k]["core_final_param"]["mean"] for k in m_keys]
c_stds  = [agg[k]["core_final_param"]["std"]  for k in m_keys]
e_means = [agg[k]["early_core_final"]["mean"] for k in m_keys]
e_stds  = [agg[k]["early_core_final"]["std"]  for k in m_keys]

x = np.arange(len(m_keys))
w = 0.35
b1 = ax1.bar(x - w/2, c_means, w, yerr=c_stds, capsize=3.0, color=[CORAL, TEAL, GOLD, GRAY], label="All Core TriviaQA F1")
b2 = ax1.bar(x + w/2, e_means, w, yerr=e_stds, capsize=3.0, color=[NAVY, "#8FB9B3", "#E2C98A", "#CBD5E1"], hatch="//", edgecolor="white", label="Early Core Fact F1")
for bar, v, sd in zip(b1, c_means, c_stds):
    ax1.text(bar.get_x() + bar.get_width()/2, v + sd + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
ax1.set_title("(a) 3-Seed Core Plasticity on Qwen2.5-1.5B", pad=10)
ax1.set_xticks(x)
ax1.set_xticklabels(m_names, fontsize=8.0)
ax1.set_ylabel("F1 Score (mean ± std, n=3 seeds)")
ax1.set_ylim(0.0, 1.05)
ax1.legend(loc="upper right", fontsize=7.4)

# Panel B: 3-Seed Stability vs Update Budget with 2D Error Bars
pts = [
    ("H1.3 (Ours)", "h1_3_sleep_replay", CORAL, "o", (320, 0.170)),
    ("Sparse FT",   "sparse_ft",         TEAL,  "s", (730, 0.156)),
    ("Sym. BF",     "sym_bf_sparse",     GOLD,  "v", (190, 0.124)),
    ("Seq. LoRA",   "seq_lora",          GRAY,  "x", (730, 0.024)),
]
ax2.axhline(0.1451, color="#111827", linestyle="--", linewidth=1.0, alpha=0.75, label="Pretrained NQ Init (0.145)")
for label, k, col, mk, (tx, ty) in pts:
    upd_m = agg[k]["total_fact_updates"]["mean"]
    nq_m  = agg[k]["nq_final"]["mean"]
    nq_sd = agg[k]["nq_final"]["std"]
    cr_m  = agg[k]["core_final_param"]["mean"]
    sz = 42 + 220 * cr_m
    ax2.errorbar(upd_m, nq_m, yerr=nq_sd, fmt="none", ecolor=col, elinewidth=1.4, capsize=3.0, zorder=3)
    ax2.scatter(upd_m, nq_m, s=sz, color=col, marker=mk, zorder=4, edgecolors="white" if mk != "x" else None, linewidths=0.7)
    ax2.annotate(f"{label}\n(Core={cr_m:.2f}±{agg[k]['core_final_param']['std']:.2f})", (upd_m, nq_m), xytext=(tx, ty),
                 fontsize=7.3, color="#1F2937", fontweight="bold" if "H1.3" in label else "normal")
ax2.set_title("(b) 3-Seed Stability vs. Update Budget", pad=10)
ax2.set_xlabel("Total Parametric Updates (Lower = Cheaper)")
ax2.set_ylabel("Held-Out NaturalQuestions F1 (n=3)")
ax2.set_xlim(-35, 1140)
ax2.set_ylim(-0.005, 0.205)
ax2.legend(loc="lower left", fontsize=7.4)

fig.savefig("paper/figures/fig2_qwen_llm_results.pdf")
fig.savefig("paper/figures/fig2_qwen_llm_results.png", dpi=300)
plt.close(fig)
print("FIGURE 2 UPDATED WITH 3-SEED ERROR BARS")
