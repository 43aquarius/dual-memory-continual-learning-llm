"""
Generates Figure 3 (v2.0 Expanded Fair Baselines, Component Ablations & Qwen2.5-3B Scale-Up),
compiles paper/main.pdf (v2.0), archives results, updates findings.md, and commits to Git.
"""

import json
import os
import shutil
import subprocess
import numpy as np
import matplotlib.pyplot as plt

ROOT = "/working_dir/c_88578b026e4bb3f4/autoresearch_dual_memory_cl"
OUT_PDF = "/working_dir/c_88578b026e4bb3f4/artifacts/file_generation/ttl=63d/output/rectified-consolidation-dual-memory-llm-v2.0.pdf"

os.chdir(ROOT)
shutil.copy2("kaggle_out_v2/v2_expanded_results.json",
             "experiments/h1-1-rectified-benna-fusi-llm/results/v2_expanded_results.json")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "legend.fontsize": 7.4,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#E5E7EB",
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.16,
})

CORAL = "#E76F51"
TEAL  = "#2A9D8F"
NAVY  = "#264653"
GOLD  = "#E9C46A"
GRAY  = "#8C969E"

# ---------------- Figure 3: v2.0 Ablations, Fair ER Baselines & 3B Scale-Up ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.9, 3.25), gridspec_kw={"wspace": 0.30})

# Panel A: Qwen2.5-1.5B Expanded Benchmark (Core-120 F1 & Gate Precision)
labels = ["H1.3\nFull", "w/o\nTF-IDF", "15%\nReplay", "w/o\nSat.", "Sparse\n+ER", "LoRA\n+ER"]
core_f1 = [0.7326, 0.7877, 0.7046, 0.6225, 0.5897, 0.1394]
prec    = [1.00,   1.00,   1.00,   0.3793, 0.40,   0.40]
x = np.arange(len(labels))
w = 0.38
b1 = ax1.bar(x - w/2, core_f1, w, color=[CORAL, NAVY, "#5E81AC", GOLD, TEAL, GRAY], label="Core-120 F1")
b2 = ax1.bar(x + w/2, prec,    w, color="#CBD5E1", hatch="//", edgecolor="#475569", linewidth=0.5, label="Gate Precision")
for bar, v in zip(b1, core_f1):
    ax1.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
ax1.set_title("(a) Fair ER Baselines & Ablations (1.5B)", pad=10)
ax1.set_xticks(x)
ax1.set_xticklabels(labels, fontsize=7.8)
ax1.set_ylabel("Score (0.0 - 1.0)")
ax1.set_ylim(0.0, 1.15)
ax1.legend(loc="upper right", fontsize=7.2)

# Panel B: Cross-Scale Comparison (1.5B vs 3B) — Core F1 & Updates
scales = ["Qwen2.5-1.5B\n(120 Core)", "Qwen2.5-3B\n(120 Core)"]
h13_c  = [0.7326, 0.5296]
sft_c  = [0.5897, 0.5516]
h13_nq = [0.1606, 0.1998]
sft_nq = [0.1512, 0.2140]
xs = np.arange(len(scales))
wb = 0.32
r1 = ax2.bar(xs - wb/2, h13_c, wb, color=CORAL, label="H1.3 Full (362 updates)")
r2 = ax2.bar(xs + wb/2, sft_c, wb, color=TEAL,  label="Sparse FT + ER (2,210 updates)")
for bar, v in zip(r1, h13_c):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold")
for bar, v in zip(r2, sft_c):
    ax2.text(bar.get_x() + bar.get_width()/2, v + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
ax2.set_title("(b) Cross-Scale: 1.5B vs. 3B (6.1x Fewer Updates)", pad=10)
ax2.set_xticks(xs)
ax2.set_xticklabels(scales, fontsize=8.4)
ax2.set_ylabel("Core TriviaQA F1 (Expanded Stream)")
ax2.set_ylim(0.0, 0.92)
ax2.legend(loc="upper right", fontsize=7.2)

fig.savefig("paper/figures/fig3_v2_ablations_and_3b.pdf")
fig.savefig("paper/figures/fig3_v2_ablations_and_3b.png", dpi=300)
plt.close(fig)
print("FIGURE 3 GENERATED OK")

# ---------------- Compile v2.0 LaTeX PDF ----------------
os.chdir(os.path.join(ROOT, "paper"))
for cmd in [
    ["pdflatex", "-interaction=nonstopmode", "main.tex"],
    ["bibtex", "main"],
    ["pdflatex", "-interaction=nonstopmode", "main.tex"],
    ["pdflatex", "-interaction=nonstopmode", "main.tex"],
]:
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and cmd[0] == "pdflatex":
        print("LATEX ERROR:", res.stdout[-1200:])
        raise SystemExit(1)

shutil.copy2("main.pdf", OUT_PDF)
print("COMPILED V2.0 PDF SIZE:", os.path.getsize(OUT_PDF))

# Count pages via pdfinfo or pypdf if available
pg = subprocess.run(["pdfinfo", "main.pdf"], capture_output=True, text=True)
for line in pg.stdout.splitlines():
    if "Pages:" in line:
        print(line)

os.chdir(ROOT)
subprocess.run(["git", "add", "."], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(paper): v2.0 journal-grade manuscript with Proposition 2, Algorithm 1, NQ-256/ARC-128, ER/RAG baselines, ablations, and Qwen2.5-3B"], check=False)
print("V2.0 FINALIZED AND COMMITTED")
