import json
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.2,
    "axes.labelsize": 9.8,
    "axes.titlesize": 9.6,
    "axes.titleweight": "bold",
    "legend.fontsize": 7.8,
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

# ---------------- Figure 1 ----------------
phase = json.load(open("data/phase_diagram_benna_fusi.json"))
deltas = phase["deltas"]
rect_06 = phase["rectified"]["0.06"]
sym_06  = phase["symmetric"]["0.06"]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.6, 3.05), gridspec_kw={"wspace": 0.28})

ax1.plot(deltas, rect_06, color=CORAL, marker="o", label="Rectified BF (Ours, c=0.06)")
ax1.plot(deltas, sym_06,  color=NAVY,  marker="s", linestyle="--", label="Symmetric BF (Memini, c=0.06)")
ax1.axvspan(55, 120, color=TEAL, alpha=0.10, label="Inter-session spacing zone")
ax1.set_title("(a) Reverse-Consolidation Leak vs. Spacing", pad=10)
ax1.set_xlabel(r"Inter-Hit Spacing $\Delta$ (steps)")
ax1.set_ylabel(r"Peak Slow Variable $u_{\mathrm{slow}}$")
ax1.set_ylim(0.10, 0.48)
ax1.legend(loc="upper right", fontsize=7.5)

methods = ["Rectified\n(H1.1)", "Direct\nSparse FT", "Symmetric\nBF", "Single-Tau\nAblation"]
hmeans  = [99.7, 53.8, 0.0, 0.0]
hstds   = [0.3,  3.9,  0.0, 0.0]
precs   = [100.0, 38.5, 0.0, 0.0]
x = np.arange(len(methods))
w = 0.35
b1 = ax2.bar(x - w/2, hmeans, w, yerr=hstds, capsize=2.8, color=[CORAL, TEAL, GRAY, GRAY], label="Combined H-Mean (%)")
b2 = ax2.bar(x + w/2, precs,  w, color=[NAVY, "#8FB9B3", "#CBD5E1", "#CBD5E1"], hatch="//", edgecolor="white", label="Gate Precision (%)")
for bar, v, sd in zip(b1, hmeans, hstds):
    ax2.text(bar.get_x() + bar.get_width()/2, v + sd + 2.5, f"{v:.1f}", ha="center", va="bottom", fontsize=7.5)
ax2.set_title("(b) 5-Seed CPU Bursty-Stream Benchmark", pad=10)
ax2.set_xticks(x)
ax2.set_xticklabels(methods, fontsize=8.3)
ax2.set_ylabel("Score (%)")
ax2.set_ylim(0, 124)
ax2.legend(loc="upper right", fontsize=7.5)

fig.savefig("paper/figures/fig1_phase_and_cpu.pdf")
fig.savefig("paper/figures/fig1_phase_and_cpu.png", dpi=300)
plt.close(fig)

# ---------------- Figure 2 ----------------
steps = [0, 200, 400, 600, 800]
h13_param = [0.1032, 0.1032, 0.3647, 0.7750, 0.7608]
h13_hyb   = [0.1032, 0.8843, 0.8411, 0.8292, 0.8275]
sparse_ft = [0.1032, 0.3400, 0.5807, 0.5823, 0.4944]
h12_norep = [0.1032, 0.1032, 0.2159, 0.3379, 0.3379]
sym_bf    = [0.1032, 0.1957, 0.2311, 0.2561, 0.2440]
seq_lora  = [0.1032, 0.0800, 0.1534, 0.1521, 0.0882]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.8, 3.25), gridspec_kw={"wspace": 0.28})

ax1.plot(steps, h13_param, color=CORAL, marker="o", linewidth=2.3, label="H1.3 Sleep Replay (Param)")
ax1.plot(steps, h13_hyb,   color=CORAL, marker="^", linestyle=":", linewidth=1.6, alpha=0.85, label="H1.3 Dual-Read (Hybrid)")
ax1.plot(steps, sparse_ft, color=TEAL,  marker="s", label="Direct Sparse FT (Lin 2025)")
ax1.plot(steps, h12_norep, color=NAVY,  marker="D", linestyle="--", label="H1.2 No-Replay")
ax1.plot(steps, sym_bf,    color=GOLD,  marker="v", linestyle="-.", label="Symmetric BF")
ax1.plot(steps, seq_lora,  color=GRAY,  marker="x", linestyle=":", label="Seq. LoRA (r=16)")
ax1.set_title("(a) Core TriviaQA F1 Over 800 Steps", pad=10)
ax1.set_xlabel("Continual Stream Step")
ax1.set_ylabel("Core TriviaQA F1")
ax1.set_ylim(0.0, 1.15)
ax1.legend(loc="upper center", ncol=2, fontsize=6.8, columnspacing=0.8, handlelength=1.8)

pts = [
    ("H1.3 (Ours)",  223,  0.1756, 0.7608, CORAL, "o", (310, 0.176)),
    ("H1.2",         74,   0.1688, 0.3379, NAVY,  "D", (10,  0.188)),
    ("Sparse FT",    1000, 0.1504, 0.4944, TEAL,  "s", (760, 0.167)),
    ("Sym. BF",      120,  0.1265, 0.2440, GOLD,  "v", (180, 0.114)),
    ("Seq. LoRA",    1000, 0.0107, 0.0882, GRAY,  "x", (740, 0.025)),
]
ax2.axhline(0.1451, color="#111827", linestyle="--", linewidth=1.0, alpha=0.75, label="Pretrained NQ Init (0.145)")
for name, upd, nq, core, col, mk, (tx, ty) in pts:
    sz = 38 + 210 * core
    ax2.scatter(upd, nq, s=sz, color=col, marker=mk, zorder=4, edgecolors="white" if mk != "x" else None, linewidths=0.7)
    ax2.annotate(f"{name}\n(F1={core:.2f})", (upd, nq), xytext=(tx, ty),
                 fontsize=7.3, color="#1F2937", fontweight="bold" if "H1.3" in name else "normal")
ax2.set_title("(b) Stability vs. Update Budget", pad=10)
ax2.set_xlabel("Total Parametric Updates (Lower = Cheaper)")
ax2.set_ylabel("Held-Out NaturalQuestions F1")
ax2.set_xlim(-35, 1140)
ax2.set_ylim(-0.01, 0.215)
ax2.legend(loc="lower left", fontsize=7.5)

fig.savefig("paper/figures/fig2_qwen_llm_results.pdf")
fig.savefig("paper/figures/fig2_qwen_llm_results.png", dpi=300)
plt.close(fig)
print("FIGURES REGENERATED OK")
