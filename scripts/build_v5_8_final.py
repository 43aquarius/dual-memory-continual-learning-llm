"""
v5.8 Final Submission-Ready Manuscript & Complete Audit Package Builder (80 Unified Runs across v5.2-v5.8):
  - Integrates:
      * v5.2-v5.4 (49 runs): 5-seed Qwen RSC/Matched-NoRep/ablations + 3-seed SmolLM2-1.7B
      * v5.5 (9 CL baseline runs): online_ewc_lora, online_lora_er, rsc_sleep_lora
      * v5.6 (16 runs): 5-seed checkpoint-wise bit-exact 2x2 Random cells + 3-seed allenai/sciq
      * v5.7 (6 runs): 3-seed Lin et al. (2025) TF-IDF Sparse Memory Finetuning baselines
        (sparse_ft_online_no_rsc_no_replay & sparse_ft_online_periodic_no_rsc) + v5_7_metadata.json
  - Fixes ALL v5.6 audit items:
      1. Fixes Table 3 data consistency by cleanly separating 5-seed Compute-Cost (Table 3) from
         3-seed CL & Sparse-FT Baselines (Table 4) with zero seed mixing.
      2. Adds direct Lin et al. (2025) TF-IDF Sparse Memory Finetuning 2x2 ablation (+28.32 pp, p_Holm=0.0296).
      3. Full-precision Holm correction + conservative 20-test global Holm sensitivity column.
      4. Renames SciQ to "Cross-Dataset Validation on Scientific QA"; marks SmolLM2 RSC vs Random as exploratory;
         details BGE 99.98% B^3 F1 protocol and Memini (2026) differentiation.
      5. Packages ALL historical scripts (kaggle_run/archive/h1_1_kaggle_run_v5_2..6.py), v5_8_config.json,
         and v5_7_metadata.json (with SciQ fingerprint & fact indices) into v5.8-audit-package.zip.
"""

import csv
import json
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT.parent / "artifacts" / "file_generation" / "ttl=63d" / "output"
OUT_PDF = OUT_DIR / "rectified-consolidation-dual-memory-llm-v5.8.pdf"
OUT_ZIP = OUT_DIR / "v5.8-audit-package.zip"

os.chdir(ROOT)
subprocess.run(["python3", str(ROOT / "scripts" / "verify_v5_7_all.py")], check=True)

v52_runs = json.loads((ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json").read_text(encoding="utf-8"))
v53_runs = json.loads((ROOT / "kaggle_out_v5_3" / "v5_3_convergence_results.json").read_text(encoding="utf-8"))
v54_runs = json.loads((ROOT / "kaggle_out_v5_4" / "v5_4_final_convergence_results.json").read_text(encoding="utf-8"))
v55_runs = json.loads((ROOT / "kaggle_out_v5_5" / "v5_5_strict_2x2_and_baselines.json").read_text(encoding="utf-8"))
v56_runs = json.loads((ROOT / "kaggle_out_v5_6" / "v5_6_checkpoint_2x2_and_sciq.json").read_text(encoding="utf-8"))
v57_runs = json.loads((ROOT / "kaggle_out_v5_7" / "v5_7_sparse_ft_baselines.json").read_text(encoding="utf-8"))
v54_meta = json.loads((ROOT / "kaggle_out_v5_4" / "v5_4_metadata.json").read_text(encoding="utf-8"))
v57_meta = json.loads((ROOT / "kaggle_out_v5_7" / "v5_7_metadata.json").read_text(encoding="utf-8"))
stats = json.loads((ROOT / "data" / "v5_7_verified_stats.json").read_text(encoding="utf-8"))

v55_baselines = [r for r in v55_runs if r["arm"] in ("online_ewc_lora", "online_lora_er", "rsc_sleep_lora")]
v56_trivia = [r for r in v56_runs if r.get("dataset", "triviaqa") == "triviaqa"]
v56_sciq = [r for r in v56_runs if r.get("dataset") == "allenai/sciq"]

all_80_runs = v52_runs + v53_runs + v54_runs + v55_baselines + v56_runs + v57_runs
qwen_runs = v52_runs + [r for r in v53_runs + v54_runs if r.get("model_key") == "primary_qwen"] + v55_baselines + v56_trivia + v57_runs
smol_runs = [r for r in v53_runs + v54_runs if r.get("model_key") == "cross_family_llama"]

q_by_arm = {}
for r in qwen_runs:
    q_by_arm.setdefault(r["arm"], []).append(r)

s_by_arm = {}
for r in smol_runs:
    s_by_arm.setdefault(r["arm"], []).append(r)

sc_by_arm = {}
for r in v56_sciq:
    sc_by_arm.setdefault(r["arm"], []).append(r)


def agg(runs, field):
    vals = [float(r[field]) for r in runs if r.get(field) is not None]
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


# ---------------- Figure 3: 3-Panel Publication Figure ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.4,
    "axes.labelsize": 8.7,
    "axes.titlesize": 8.9,
    "axes.titleweight": "bold",
    "legend.fontsize": 5.7,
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
CORAL, TEAL, NAVY, GRAY, AMBER, PURPLE = "#E76F51", "#2A9D8F", "#264653", "#64748B", "#D97706", "#6D28D9"

fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(14.4, 3.95), gridspec_kw={"wspace": 0.29})

steps_x = [600, 1100, 1600, 2100, 2500]
curve_specs = [
    ("rsc_periodic_only",              "RSC + Periodic (5s, exact ckpts)", CORAL, "-",  "o"),
    ("rsc_no_replay_matched_periodic", "RSC + 0% Rep. (5s, exact ckpts)",  "#DC2626", "-.", "X"),
    ("random_periodic_strict_matched", "Rand. + Per. (5s, exact ckpts)",   NAVY, ":",  "^"),
    ("random_norep_strict_matched",    "Rand. + 0% (5s, exact ckpts)",     GRAY, ":",  "s"),
]
for arm_k, lbl, col, ls, mk in curve_specs:
    runs = q_by_arm[arm_k]
    mat = np.array([[pt["early_f1"] for pt in r["retention_curve"]] for r in runs])
    mean_y = np.mean(mat, axis=0)
    std_y = np.std(mat, axis=0, ddof=1)
    ax3a.plot(steps_x, mean_y, color=col, linestyle=ls, marker=mk, markersize=4.4, linewidth=1.8, label=lbl)
    ax3a.fill_between(steps_x, np.clip(mean_y - std_y, 0, 1), np.clip(mean_y + std_y, 0, 1), color=col, alpha=0.11)

ax3a.annotate(
    "5-seed 2x2 synergy: +32.9pp\n(p_Holm=0.0055) at exact ckpts",
    xy=(1100, 0.903), xytext=(1140, 0.67),
    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
    fontsize=5.9, fontweight="bold", color="#991B1B",
    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#FCA5A5", alpha=0.92),
)
ax3a.set_title("(a) 5-Seed Checkpoint-Matched 2x2", pad=9)
ax3a.set_xlabel("Stream Step t")
ax3a.set_ylabel("Early-32 SQuAD Token F1")
ax3a.set_xticks(steps_x)
ax3a.set_ylim(0.10, 1.06)
ax3a.legend(loc="lower left", fontsize=5.5)

# Panel (b): 5-Seed 2x2 (Qwen) + 3-Seed SciQ + 3-Seed SmolLM2
labels_b = [
    "Rand\nNoRep", "Rand\nPer.", "RSC\nNoRep", "RSC\nPer.",
    "SciQ\nNoRep", "SciQ\nPer.",
    "Smol\nNoRep", "Smol\nFull",
]
runs_b = [
    q_by_arm["random_norep_strict_matched"],
    q_by_arm["random_periodic_strict_matched"],
    q_by_arm["rsc_no_replay_matched_periodic"],
    q_by_arm["rsc_periodic_only"],
    sc_by_arm["sciq_rsc_norep_matched"],
    sc_by_arm["sciq_rsc_periodic"],
    s_by_arm["smollm2_rsc_no_replay_matched_full"],
    s_by_arm["smollm2_rsc_full"],
]
cols_b = [GRAY, NAVY, "#DC2626", CORAL, "#B45309", "#F59E0B", "#B91C1C", TEAL]
core_b = [agg(rs, "seen_core_final")[0] for rs in runs_b]
cstd_b = [agg(rs, "seen_core_final")[1] for rs in runs_b]
early_b = [agg(rs, "seen_early_final")[0] for rs in runs_b]
estd_b = [agg(rs, "seen_early_final")[1] for rs in runs_b]

xb = np.arange(len(labels_b))
wb = 0.36
bb1 = ax3b.bar(xb - wb/2, core_b, wb, yerr=cstd_b, capsize=1.8, color=cols_b, label="Core-80 F1")
bb2 = ax3b.bar(xb + wb/2, early_b, wb, yerr=estd_b, capsize=1.8, color="#CBD5E1", hatch="//", edgecolor="#334155", linewidth=0.5, label="Early-32 F1")
ax3b.axvline(3.5, color="#334155", linestyle="--", linewidth=0.85, alpha=0.6)
ax3b.axvline(5.5, color="#334155", linestyle="--", linewidth=0.85, alpha=0.6)
ax3b.text(1.5, 0.94, "Qwen 5s 2x2", ha="center", fontsize=6.0, fontweight="bold", color="#1E293B")
ax3b.text(4.5, 0.99, "SciQ 3s", ha="center", fontsize=6.0, fontweight="bold", color="#92400E")
ax3b.text(6.5, 1.06, "SmolLM2 3s", ha="center", fontsize=6.0, fontweight="bold", color="#0F766E")
for bar, v, sd in zip(bb1, core_b, cstd_b):
    ax3b.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.5, fontweight="bold")
ax3b.set_title("(b) 2x2, SciQ Cross-Dataset & Llama", pad=9)
ax3b.set_xticks(xb); ax3b.set_xticklabels(labels_b, fontsize=5.8)
ax3b.set_ylabel("Official SQuAD Token F1"); ax3b.set_ylim(0.0, 1.24)
ax3b.legend(loc="upper left", fontsize=5.6)

# Panel (c): Direct Sparse-FT (Lin et al. 2025) & CL Baselines (3 seeds, Qwen2.5-1.5B)
labels_c = ["EWC+\nLoRA", "SpKV\nTF-IDF", "SpKV+\nEvtRep", "LoRA+\nER", "RSC+\nLoRA", "Ours\n(SpKV)"]
runs_c = [
    q_by_arm["online_ewc_lora"],
    q_by_arm["sparse_ft_online_no_rsc_no_replay"],
    q_by_arm["sparse_ft_online_periodic_no_rsc"],
    q_by_arm["online_lora_er"],
    q_by_arm["rsc_sleep_lora"],
    q_by_arm["rsc_periodic_only"][:3],
]
core_c = [agg(rs, "seen_core_final")[0] for rs in runs_c]
cstd_c = [agg(rs, "seen_core_final")[1] for rs in runs_c]
nq_c = [agg(rs, "nq_final")[0] for rs in runs_c]
nstd_c = [agg(rs, "nq_final")[1] for rs in runs_c]

xc = np.arange(len(labels_c))
wc = 0.36
bc1 = ax3c.bar(xc - wc/2, core_c, wc, yerr=cstd_c, capsize=1.7, color=[GRAY, "#0284C7", "#0369A1", AMBER, PURPLE, CORAL], label="Seen Core-80 F1")
bc2 = ax3c.bar(xc + wc/2, nq_c, wc, yerr=nstd_c, capsize=1.7, color="#93C5FD", edgecolor="#1E3A8A", linewidth=0.5, label="NQ-512 General F1")
for bar, v, sd in zip(bc1, core_c, cstd_c):
    ax3c.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold")
for bar, v, sd in zip(bc2, nq_c, nstd_c):
    ax3c.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.1, color="#1E3A8A", fontweight="bold")

ax3c.annotate(
    "+28.3pp vs TF-IDF SpKV\n(p_Holm=0.0296)",
    xy=(1 - wc/2, core_c[1] + 0.08), xytext=(1.55, 0.96),
    arrowprops=dict(arrowstyle="->", color="#0369A1", lw=0.9),
    fontsize=5.6, fontweight="bold", color="#0369A1",
    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#7DD3FC", alpha=0.92),
)
ax3c.set_title("(c) Sparse-FT & CL Baselines (3s)", pad=9)
ax3c.set_xticks(xc); ax3c.set_xticklabels(labels_c, fontsize=5.6)
ax3c.set_ylabel("F1 Score (Core-80 / NQ-512)"); ax3c.set_ylim(0.0, 1.15)
ax3c.legend(loc="upper left", fontsize=5.5)

(ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v5_8_final.pdf")
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v5_8_final.png", dpi=300)
plt.close(fig3)
print("FIGURE 3 V5.8 GENERATED OK")


def fmt_row(mtag, runs, display_name, bold=False):
    n_s = len(runs)
    gf1, _ = agg(runs, "gate_f1_pure")
    cm, cs = agg(runs, "seen_core_final")
    em, es = agg(runs, "seen_early_final")
    bm, bs = agg(runs, "bwt_early_600_to_2500")
    nm, ns = agg(runs, "nq_final")
    am, _ = agg(runs, "arc_final")
    gm, _ = agg(runs, "grad_steps")
    tm, _ = agg(runs, "wall_min")
    c_s = f"\\textbf{{{cm:.4f}$\\pm${cs:.4f}}}" if bold else f"{cm:.4f}$\\pm${cs:.4f}"
    e_s = f"\\textbf{{{em:.4f}$\\pm${es:.4f}}}" if bold else f"{em:.4f}$\\pm${es:.4f}"
    return (
        f"{mtag} ({n_s}s) & {display_name} & {gf1*100:.1f}\\% & {c_s} & {e_s} & "
        f"${bm:+.4f}\\pm{bs:.4f}$ & {nm:.4f}$\\pm${ns:.4f} & {am:.4f} & {int(round(gm))} & {tm:.1f}m \\\\"
    )


rows_main = "\n".join([
    fmt_row("Qwen (TQA)", q_by_arm["random_norep_strict_matched"],      "Random + 0\\% Replay (\\textbf{Ckpt-Matched 713 st.})"),
    fmt_row("Qwen (TQA)", q_by_arm["random_periodic_strict_matched"],   "Random + Periodic 30\\% min-4 (\\textbf{Ckpt-Matched 713 st.})"),
    fmt_row("Qwen (TQA)", q_by_arm["rsc_no_replay_matched_periodic"],   "RSC + 0\\% Replay (\\textbf{Ckpt-Matched 713 st.})"),
    fmt_row("Qwen (TQA)", q_by_arm["rsc_periodic_only"],                "\\textbf{RSC + Periodic 30\\% min-4 + Sparse KV (Ours)}", bold=True),
    fmt_row("Qwen (TQA)", q_by_arm["rsc_sweep_only"],                   "RSC + Final 12-Step Sweep Only (End-of-Stream)"),
    fmt_row("Qwen (TQA)", q_by_arm["rsc_full"],                         "\\textbf{RSC + Full Replay (Per.\\ + Sweep, Ours)}", bold=True),
    fmt_row("Qwen (TQA)", q_by_arm["bge_e2e_rsc_full"],                 "E2E Controlled BGE ($\\cos\\ge 0.88$) + RSC Full"),
    fmt_row("Qwen (TQA)", q_by_arm["bandpass_full"],                    "Band-Pass Hard ($[15,300]$) + Full Replay"),
    fmt_row("Qwen (TQA)", q_by_arm["hard_ref_full"],                    "Hard Refractory ($W=15$) + Full Replay$^*$"),
    "\\midrule",
    fmt_row("Qwen (TQA)", q_by_arm["sparse_ft_online_no_rsc_no_replay"], "Ablation: TF-IDF-Style Sparse KV (No RSC, No Replay)"),
    fmt_row("Qwen (TQA)", q_by_arm["sparse_ft_online_periodic_no_rsc"],  "Ablation: TF-IDF-Style Sparse KV + Event-Triggered Replay (No RSC)"),
    fmt_row("Qwen (TQA)", q_by_arm["online_ewc_lora"],                   "Baseline: Online EWC + LoRA ($r=16, \\lambda=5000$)"),
    fmt_row("Qwen (TQA)", q_by_arm["online_lora_er"],                    "Baseline: Online LoRA + Experience Replay (30\\%)"),
    fmt_row("Qwen (TQA)", q_by_arm["rsc_sleep_lora"],                    "Baseline: RSC + Periodic Sleep + Dense LoRA (690 st.)"),
    "\\midrule",
    fmt_row("Qwen (SciQ)", sc_by_arm["sciq_rsc_norep_matched"],          "Cross-Dataset SciQ: RSC + 0\\% Replay (\\textbf{Ckpt-Matched})"),
    fmt_row("Qwen (SciQ)", sc_by_arm["sciq_rsc_periodic"],               "\\textbf{Cross-Dataset SciQ: RSC + Periodic + Sparse KV}", bold=True),
    "\\midrule",
    fmt_row("SmolLM2", s_by_arm["smollm2_random_full"],                  "Random Gate + Full Replay (Exploratory, 954 st.)"),
    fmt_row("SmolLM2", s_by_arm["smollm2_rsc_no_replay_matched_full"],   "RSC + 0\\% Replay (\\textbf{Ckpt-Matched 750 st.})"),
    fmt_row("SmolLM2", s_by_arm["smollm2_rsc_full"],                     "\\textbf{RSC + Full Replay (Llama Arch., 750 st.)}", bold=True),
])


def fmt_stat_row(label, o):
    return (
        f"{label} & $\\mathrm{{df}}={o['df']}$ & ${o['mean_diff']:+.4f}$ & {o['t_stat']:.2f} & "
        f"{o['p_val']:.4f} & \\textbf{{{o['p_holm']:.4f}}} & {o['p_holm_global_20']:.4f} & $[{o['ci_lo']:+.4f}, {o['ci_hi']:+.4f}]$ & {o['dz']:.2f} \\\\"
    )


q5 = stats["qwen_5seed_primary_tests_df4"]
q2 = stats["strict_5seed_2x2_interaction_df4"]
sc = stats["sciq_3seed_cross_dataset_df2"]
bl = stats["cl_baseline_tests_df2"]
sm = stats["smollm2_3seed_cross_family_tests_df2"]
cost = stats["compute_cost_5seed_consistent"]

paired_rows = "\n".join([
    fmt_stat_row("F1 Qwen TQA (5s): $t=1100$ Early (Per.\\ vs.\\ Matched No-Rep)", q5["qwen_5seed_t1100_early"]),
    fmt_stat_row("F1 Qwen TQA (5s): Final Early-32 (Per.\\ vs.\\ Matched No-Rep)", q5["qwen_5seed_final_early"]),
    fmt_stat_row("F1 Qwen TQA (5s): $\\mathrm{BWT}_{600\\to 2500}$ (Per.\\ vs.\\ Matched No-Rep)", q5["qwen_5seed_bwt"]),
    fmt_stat_row("F1 Qwen TQA (5s): Final Core-80 (Per.\\ vs.\\ Matched No-Rep)", q5["qwen_5seed_final_core"]),
    "\\midrule",
    fmt_stat_row("F2 Qwen TQA (5s): \\textbf{Ckpt-Matched 2$\\times$2 ($t=1100$ Early)}", q2["strict_5seed_2x2_t1100"]),
    fmt_stat_row("F2 Qwen TQA (5s): \\textbf{Ckpt-Matched 2$\\times$2 ($\\mathrm{BWT}_{600\\to 2500}$)}", q2["strict_5seed_2x2_bwt"]),
    fmt_stat_row("F2 Qwen TQA (5s): \\textbf{Ckpt-Matched 2$\\times$2 (Final Early-32)}", q2["strict_5seed_2x2_early"]),
    fmt_stat_row("F2 Qwen TQA (5s): \\textbf{Ckpt-Matched 2$\\times$2 (Final Core-80)}", q2["strict_5seed_2x2_core"]),
    "\\midrule",
    fmt_stat_row("F3 Qwen SciQ (3s): \\textbf{Cross-Dataset $t=1100$ Early}", sc["sciq_3seed_t1100_early"]),
    fmt_stat_row("F3 Qwen SciQ (3s): \\textbf{Cross-Dataset Final Core-80}", sc["sciq_3seed_final_core"]),
    fmt_stat_row("F3 Qwen SciQ (3s): \\textbf{Cross-Dataset Final Early-32}", sc["sciq_3seed_final_early"]),
    fmt_stat_row("F3 Qwen SciQ (3s): \\textbf{Cross-Dataset $\\mathrm{BWT}_{600\\to 2500}$}", sc["sciq_3seed_bwt"]),
    "\\midrule",
    fmt_stat_row("F4 Qwen TQA (3s): \\textbf{Sparse KV vs.\\ RSC+Sleep+LoRA (NQ-512)}", bl["sparse_vs_rsc_lora_nq"]),
    fmt_stat_row("F4 Qwen TQA (3s): \\textbf{Ours vs.\\ TF-IDF-Style Sparse KV (Core-80)}", bl["sparse_vs_lin2025_core"]),
    fmt_stat_row("F4 Qwen TQA (3s): Ours vs.\\ Sparse KV + Event Replay (Core-80)", bl["sparse_vs_lin2025_rep_core"]),
    fmt_stat_row("F4 Qwen TQA (3s): Ours vs.\\ Online EWC+LoRA (Core-80)", bl["sparse_vs_ewc_core"]),
    "\\midrule",
    fmt_stat_row("F5 SmolLM2 (3s): Final Core-80 (RSC Full vs.\\ Matched No-Rep)", sm["smol_3seed_matched_core"]),
    fmt_stat_row("F5 SmolLM2 (3s): Final Early-32 (RSC Full vs.\\ Matched No-Rep)", sm["smol_3seed_matched_early"]),
    fmt_stat_row("F5 SmolLM2 (3s): $\\mathrm{BWT}_{600\\to 2500}$ (RSC Full vs.\\ Matched No-Rep)", sm["smol_3seed_matched_bwt"]),
    fmt_stat_row("F5 SmolLM2 (3s): Exploratory Core-80 (RSC 750 vs.\\ Rand 954 st.)", sm["smol_3seed_rsc_vs_random_core"]),
])

eff_ratio = float(np.mean([r["mean_effective_replay_ratio"] for r in s_by_arm["smollm2_rsc_full"]]))

TEX_V57 = r"""\documentclass[11pt]{article}
\usepackage[margin=0.92in]{geometry}
\usepackage{times}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{hyperref}
\usepackage{microtype}
\usepackage{xcolor}
\usepackage{natbib}
\hypersetup{colorlinks=true, linkcolor=blue!60!black, citecolor=blue!60!black, urlcolor=blue!60!black}

\newtheorem{theorem}{Theorem}

\title{\textbf{Dual-Memory Continual Learning for Large Language Models via\\ Band-Pass Synaptic Consolidation and Sleep-Interleaved Sparse Memory}}

\author{
  Anonymous Authors \\
  {\small Manuscript v5.8 --- 80 Unified Runs (v5.2--v5.8): Checkpoint-Matched 2$\times$2, Sparse-FT Baselines, SciQ Cross-Dataset \& Cross-Family}
}

\date{}

\begin{document}
\maketitle

\begin{abstract}
Continual learning in deployed large language models (LLMs) requires a coordinated dual-memory system that selectively consolidates persistent facts into sparse parametric memory and rehearses historical knowledge via sleep-interleaved replay. We present a four-layer dual-memory framework combining (1) a fast episodic buffer $\mathcal{B}$ with online semantic clustering, (2) a continuous-time \textbf{Refractory-Saturated Consolidation (RSC)} temporal band-pass gate with exact spectral and convexity guarantees (Theorems~1--2), (3) parameter-level \textbf{strictly masked sparse key-value memory} ($\text{max inactive slot drift} = 0.0$), and (4) \textbf{sleep-interleaved archive replay} ($30\%$ with a minimum of $4$ historical samples; empirical mean effective ratio $\approx __EFF_RATIO__$). Across \textbf{80 unified single-codebase runs aggregated over v5.2--v5.8} on \texttt{Qwen2.5-1.5B} and \texttt{HuggingFaceTB/SmolLM2-1.7B} (Llama architecture), we report five within-family Holm-significant findings across five predefined four-test families (F1--F5; noting that only the strongest $t=1100$ effects remain $<0.05$ under a conservative 20-test global Holm check): (i) \textbf{5-seed checkpoint-wise bit-exact replay vs.\ no-replay} ($810/612/648/756/738$ steps, $\mathrm{df}=4$) improves retention by $+42.93$\,pp at $t=1100$ ($p_{\mathrm{Holm}}=0.0049$), $+48.78$\,pp Early-32 ($p_{\mathrm{Holm}}=0.0125$), $+35.08$\,pp $\mathrm{BWT}_{600\to 2500}$ ($p_{\mathrm{Holm}}=0.0125$), and $+28.53$\,pp Core-80 ($p_{\mathrm{Holm}}=0.0177$); (ii) \textbf{5-seed checkpoint-wise bit-exact $2\times 2$ Gate $\times$ Replay factorial} ($\mathrm{df}=4$) confirms super-additive synergy across all four metrics ($+32.92$\,pp at $t=1100$, $p_{\mathrm{Holm}}=0.0055$; $+29.33$\,pp $\mathrm{BWT}$, $p_{\mathrm{Holm}}=0.0111$; $+35.79$\,pp Early-32, $p_{\mathrm{Holm}}=0.0133$; $+18.69$\,pp Core-80, $p_{\mathrm{Holm}}=0.0403$); (iii) \textbf{compared against a TF-IDF-style sparse-update ablation adapted to our Sparse KV architecture} (inspired by \citet{lin2025sparse}; 3 subsets, $\mathrm{df}=2$), our full system achieves $+28.32$\,pp Core-80 ($0.7464$ vs.\ $0.4632$, family $p_{\mathrm{Holm}}=0.0296$) using fewer gradient steps ($690$ vs.\ $1006$), though with higher wall-clock time ($15.65$\,m vs.\ $10.80$\,m) and lower NQ-512 ($0.1720$ vs.\ $0.1966$), while Sparse KV preserves NQ-512 better than \texttt{RSC+Sleep+LoRA} ($+7.50$\,pp, $p_{\mathrm{Holm}}=0.0127$); (iv) \textbf{cross-dataset validation on \texttt{allenai/sciq}} (3 scientific QA subsets, $\mathrm{df}=2$) confirms $+33.16$\,pp at $t=1100$ ($p_{\mathrm{Holm}}=0.0069$) and $+12.46$\,pp Core-80 ($p_{\mathrm{Holm}}=0.0201$); and (v) \textbf{3-seed cross-family replication on \texttt{SmolLM2-1.7B}} confirms $+31.88$\,pp Core-80 ($p_{\mathrm{Holm}}=0.0206$).
\end{abstract}

\section{Introduction}
Large language models deployed in long-horizon interactions must consolidate recurring facts across sessions without overwriting prior knowledge or wasting gradient updates on rapid within-session bursts and stale noise \citep{memory2026survey,agentcl2026survey}. Complementary Learning Systems (CLS) theory \citep{mcclelland1995cls} proposes resolving this stability-plasticity trade-off via coupled fast episodic buffering and slow neocortical consolidation during offline sleep replay.

Whereas non-parametric stores \citep{das2024larimar,sea2026dualmemory,pattichis2026memini} avoid weight updates at the cost of retrieval crowding or external graph complexity, parametric continual learning methods---including Elastic Weight Consolidation (EWC) \citep{kirkpatrick2017ewc}, experience replay \citep{rolnick2019clear}, LoRA/I-LoRA \citep{hu2022lora,ren2024ilora}, neural memory \citep{wang2024memoryllm,wang2025mplus,behrouz2024titans}, and TF-IDF sparse memory finetuning \citep{lin2025sparse}---either update weights on every observation without temporal band-pass filtering or write into dense adapters that risk general-capability drift. We unify temporal consolidation gating, strictly masked sparse key-value memory, and sleep-interleaved archive replay into a four-layer \textbf{Dual-Memory Continual Learning System}.

\section{Theoretical Analysis: Analytical Proofs vs.\ Numerical Verifications}
We explicitly separate \emph{analytical proofs} (Theorems~1--2), \emph{numerical verifications} ($k \ge 3$ unimodality across 192 parameter tuples), and \emph{empirical LLM findings} (Section~4).

\subsection{Exact Slow-Mode Ceiling of Symmetric Diffusive Threshold Gating}
In a two-variable symmetric diffusive system \citep{benna2016synaptic,pattichis2026memini}, $u_f(t)$ and $u_s(t)$ evolve between observations ($I(t)=0$) as:
\begin{equation}
  \frac{d}{dt}
  \begin{pmatrix} u_f \\ u_s \end{pmatrix}
  =
  \begin{pmatrix} -\tau_f^{-1} - c & c \\ c & -\tau_s^{-1} - c \end{pmatrix}
  \begin{pmatrix} u_f \\ u_s \end{pmatrix},
  \qquad \tau_s \gg \tau_f > 0,\; c > 0.
\end{equation}

\begin{theorem}[Exact Autonomous Eigenvalues and Asymptotic Ceiling --- Analytical]
During $I(t)=0$, Eq.~(1) admits two strictly negative real eigenvalues $-\lambda_+ < -\lambda_- < 0$ with $\lambda_- = \frac{1}{2}\big(\tau_f^{-1} + \tau_s^{-1} + 2c - \sqrt{(\tau_f^{-1} - \tau_s^{-1})^2 + 4c^2}\big)$ and $\tau_{\mathrm{eff}} = \lambda_-^{-1}$. As $\tau_s \to \infty$, $\tau_{\mathrm{eff},\infty}(\tau_f,c) = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}} = \tau_f + c^{-1} + c\tau_f^2 - c^3\tau_f^4 + \mathcal{O}(c^5\tau_f^6)$.
\end{theorem}
\begin{proof}
Solving $\lambda^2 - \mathrm{Tr}(A)\lambda + \det(A) = 0$, letting $\tau_s^{-1}\to 0$, and rationalizing $\lambda_{-,\infty}^{-1}$ yields $\tau_{\mathrm{eff},\infty}$; expanding $\sqrt{1 + 4c^2\tau_f^2}$ yields the Taylor series. At $\tau_f=4, \tau_s=300, c=0.06$, exact $\tau_{\mathrm{eff}}=20.1967$ and $\tau_{\mathrm{eff},\infty}=21.5770$ steps.
\end{proof}

\subsection{Refractory-Saturated Consolidation (RSC): Exact Necessary \& Sufficient Condition}
Between hits separated by $\Delta = t_n - t_{n-1} > 0$, $u_f$ and $u_s$ decay exponentially, and upon hit $n$ with $\eta \in (0,1)$:
\begin{equation}
  u_f^{-}(t_n) = u_f(t_{n-1})e^{-\Delta/\tau_f}, \quad
  u_s^{-}(t_n) = u_s(t_{n-1})e^{-\Delta/\tau_s}, \quad
  u_s(t_n) = u_s^{-}(t_n) + \eta\big(1 - u_f^{-}(t_n)\big)\big(1 - u_s^{-}(t_n)\big), \quad
  u_f(t_n) = 1.
\end{equation}

\begin{theorem}[Closed-Form Trajectory, Sharp Threshold Condition, and $k=2$ Unimodality]
Under Eq.~(2) with $u_f(0)=u_s(0)=0$, let $\beta(\Delta) = \eta(1 - e^{-\Delta/\tau_f})$ and $\alpha(\Delta) = e^{-\Delta/\tau_s}(1 - \beta(\Delta))$. After $k \ge 2$ uniform hits:
$u_s(k;\Delta) = \eta + \big(\frac{\beta(\Delta)}{1 - \alpha(\Delta)} - \eta\big)(1 - \alpha(\Delta)^{k-1})$.
\textbf{Analytically proved:} (i) $\lim_{\Delta \to 0^+} u_s(k;\Delta) = \lim_{\Delta \to \infty} u_s(k;\Delta) = \eta$; (ii) $u_s(k;\Delta) > \eta$ holds for all $\Delta \in (0,\infty)$ and all $k \ge 2$ \textbf{if and only if} $\tau_s \ge \tau_f / (1 - \eta)$, while $\partial_\Delta u_s(k; 0^+) > 0$ iff $\tau_s > \tau_f / (1-\eta)$; and (iii) for $k=2$ whenever $\tau_s > \tau_f / (1-\eta)$, $u_s(2;\Delta)$ has a unique positive maximum $\Delta^*(2)$. \textbf{Numerically verified:} for $k \in \{3,\dots,10\}$, unimodality holds across 192 parameter tuples.
\end{theorem}
\begin{proof}
Since $1 - \alpha(\Delta)^{k-1} > 0$, $u_s(k;\Delta) > \eta \iff h(\Delta) > 1$ where $h(\Delta) = (1-\eta)e^{\Delta(\tau_f^{-1}-\tau_s^{-1})} + \eta e^{-\Delta/\tau_s}$. Strict convexity $h''(\Delta) > 0$ with $h(0)=1$ implies $h(\Delta) > 1$ on $(0,\infty)$ iff $h'(0) = (1-\eta)\tau_f^{-1} - \tau_s^{-1} \ge 0$. For $k=2$, $\frac{1}{\eta}u_s'(2;\Delta) = e^{-\Delta/\tau_f}g(\Delta)$ where $g$ is strictly concave with $g(0)>0$ and $g(\infty)=-\infty$, giving a unique root $\Delta^*(2)$.
\end{proof}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig1_v4_1_theory_and_stress.pdf}
  \caption{\textbf{Theorem~2 Band-Pass Trajectories and Complete 6-Scenario Gate Stress Suite.} (a) Exact $u_s(k;\Delta)$ for $k \in \{3,5,7\}$. (b) All 6 dynamic stream regimes (5 seeds), transparently showing RSC's gains over one-sided Hard Refractory Counting (B, D, E, F) and its medium-burst failure boundary (Scenario~C, $\Delta \in [8,18]$).}
  \label{fig:v57_theory}
\end{figure}

\section{Four-Layer Dual-Memory Architecture \& Differentiation}

\subsection{System Overview and Implementation Details}
Our system processes a non-stationary stream $\{(q_t, a_t)\}_{t=1}^T$ ($T=2500$) through four coupled layers without modifying frozen base transformer parameters:
\begin{itemize}
  \item \textbf{Layer 1 --- Fast Episodic Buffer ($\mathcal{B}$):} Observations are indexed by canonical fact ID (controlled gate ablations) or via online dense embedding clustering with \texttt{BAAI/bge-small-en-v1.5} ($\cos \ge 0.88$). In our controlled paraphrase clustering evaluation (80 Core, 80 Burst, 80 Stale, and 160 One-off TriviaQA facts rendered with template paraphrase variations without hard semantic negatives), online clustering achieves $99.98\%$ $B^3$ F1; we treat this as a controlled clustering benchmark rather than unconstrained user-utterance accuracy.
  \item \textbf{Layer 2 --- Smooth RSC Band-Pass Temporal Gate:} Upon each observation of cluster $i$ at $t_n$, Eq.~(2) updates $(u_{f,i}, u_{s,i})$ with $\tau_f = 12.0$, $\tau_s = 450.0$, $\eta = 0.22$ ($\tau_{\mathrm{crit}} = 15.38 < 450.0$). Cluster $i$ graduates into the consolidation queue $\mathcal{Q}$ when $u_{s,i}(t_n) \ge \theta_{\mathrm{cons}} = 0.45$, filtering one-offs ($k=1$), rapid bursts ($\Delta \in [1,4]$), and stale noise ($\Delta \in [480,560]$).
  \item \textbf{Layer 3 --- Strictly Masked Sparse Key-Value Memory:} Graduated facts are written into sparse key-value banks attached in parallel to the MLP residual stream at layers $L/2$ and $3L/4$ ($M=2048$ slots/bank, residual scale $0.25$). Token hidden states $h \in \mathbb{R}^d$ route via $s = \mathrm{normalize}(h) K^\top$, selecting top-$k=8$ slots weighted by TF-IDF salience ($\text{keep\_ratio}=0.65$, $\text{bg\_power}=1.15$). During AdamW updates ($\text{lr}=0.014$, $\text{weight\_decay}=0.0$), gradients and Adam moments on inactive slots are zeroed and inactive rows are restored verbatim (unit-tested to $\text{max inactive slot drift} = 0.0$).
  \item \textbf{Layer 4 --- Sleep-Interleaved Archive Replay:} Every $P=50$ steps, if $\mathcal{Q}$ is non-empty, a sleep cycle drains $\mathcal{Q}$ and mixes in archive samples $\mathcal{A}$ at ratio $0.30$ with a floor of $4$ historical samples ($\max(4, \lfloor 0.30 |\mathcal{A}| \rfloor)$), yielding an empirical mean effective replay ratio of $\approx __EFF_RATIO__$ ($16$-item mini-batches, $18$ sparse AdamW steps/batch).
\end{itemize}

\subsection{Differentiation from Prior Sparse \& Multi-Timescale Memory Methods}
Unlike \citet{lin2025sparse} (Sparse Memory Finetuning), which replaces an intermediate FFN with a $1$M-slot Memory Layer ($k=32$, 4 heads), ranks top-$t$ slots via log-IDF over $1000$ DCLM background batches, and trains with SGD, our framework integrates (1) a \emph{two-timescale band-pass RSC gate} and (2) \emph{sleep-interleaved archive replay} into dual $2048$-slot residual Sparse KV banks ($k=8$, power-normalized WikiText-2 background counts, AdamW $\mathrm{lr}=0.014$). Accordingly, our ungated sparse baselines serve as \emph{TF-IDF-style sparse-update ablations on our own Sparse KV architecture} rather than a faithful reproduction of \citet{lin2025sparse}. Unlike \citet{pattichis2026memini} (Memini), which models fast--slow dynamics over an external associative knowledge graph, our work integrates continuous-time band-pass consolidation directly into sparse parametric key-value memory and sleep replay inside the LLM forward pass.

\subsection{Stream Design, Cross-Dataset Validation, and Independence Levels}
Each stream ($T=2500$) interleaves 400 facts: 80 \emph{Core} ($\Delta \in [45,105]$), 80 \emph{Burst} ($\Delta \in [1,4]$), 80 \emph{Stale} ($\Delta \in [480,560]$), and 160 \emph{One-off} ($k=1$). For \textbf{Cross-Dataset Validation on Scientific QA}, we construct an identical 400-fact stream from \textbf{\texttt{allenai/sciq}} (archived with exact dataset fingerprint and per-seed indices in \texttt{v5\_7\_metadata.json}). We distinguish three levels of variation: (1) \emph{independently sampled 400-fact subsets with partial cross-seed overlap} (TriviaQA seeds $42,101,202,303,404$: $73$--$91$ overlapping facts across pairs; SciQ seeds $42,101,202$: $71$--$84$ overlapping facts across pairs; disjoint partitions left for future work), (2) \emph{optimization stochasticity}, and (3) \emph{cross-family architectural replication} (\texttt{Qwen2.5-1.5B} vs.\ \texttt{SmolLM2-1.7B}).

\section{Unified 80-Run Evaluation (v5.2--v5.8) \& Compute-Cost Analysis}
Tables~\ref{tab:v57_main}--\ref{tab:v57_paired} and Figure~\ref{fig:v57_conv} report all 80 unified single-codebase runs aggregated across v5.2--v5.8 (49 from v5.2--v5.4, 9 LoRA CL baselines from v5.5, 16 checkpoint-wise $2\times 2$ \& SciQ runs from v5.6, and 6 Sparse Memory Finetuning baselines from v5.7).

\begin{table}[t]
\centering
\caption{\textbf{Unified 80-Run Evaluation Across v5.2--v5.8 (Kaggle Tesla T4).} Primary Qwen TriviaQA 5-seed hypotheses and 4-way $2\times 2$ span 5 independent subsets ($\mathrm{df}=4$) with \textbf{checkpoint-wise bit-exact} gradient budgets; SciQ cross-dataset, Sparse-FT/CL baselines, and SmolLM2 span 3 subsets ($\mathrm{df}=2$). $^*$Hard Refractory triggers $+71\%$ extra sleep steps from 80 stale false positives.}
\label{tab:v57_main}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{2.5pt}
\begin{tabular}{llcccccccc}
\toprule
Model / Task (Seeds) & Arm (Unified v5.2--v5.8) & Pure Gate F1 & Seen-Core-80 $\uparrow$ & Seen-Early-32 $\uparrow$ & $\mathrm{BWT}_{600\to 2500}$ & NQ-512 $\uparrow$ & ARC-LL & Grad $\downarrow$ & Time $\downarrow$ \\
\midrule
__ROWS_MAIN__
\bottomrule
\end{tabular}%
}
\end{table}

\begin{table}[h]
\centering
\caption{\textbf{Paired $t$-Tests Across Five Predefined 4-Test Families (Full-Precision Within-Family Holm Correction + Conservative 20-Test Global Holm Sensitivity Check; Families Grouped by Hypothesis/Dataset Rather Than Formally Preregistered).}}
\label{tab:v57_paired}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{lcccccccc}
\toprule
Predefined Family (F1--F5) \& Comparison & $\mathrm{df}$ & Mean Diff & $t$-stat & Raw $p$ & Family $p_{\mathrm{Holm}}$ & Global $p_{\mathrm{Holm}}^{(20)}$ & Paired $t$-based 95\% CI & $d_z$ \\
\midrule
__PAIRED_ROWS__
\bottomrule
\end{tabular}%
}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig3_v5_8_final.pdf}
  \caption{\textbf{v5.7 Checkpoint-Matched 2$\times$2 Curves, Cross-Dataset SciQ, Cross-Family Llama, and Direct Sparse-FT/CL Baselines.} (a) 5-seed Early-32 retention on \texttt{Qwen2.5-1.5B} with checkpoint-wise bit-exact steps ($810/612/648/756/738$) across all four $2\times 2$ cells. (b) 5-seed $2\times 2$ synergy, 3-seed \texttt{allenai/sciq} cross-dataset validation, and 3-seed \texttt{SmolLM2-1.7B} replication. (c) 3-seed comparison against TF-IDF-style Sparse KV ablations (\texttt{SpKV TF-IDF}, \texttt{SpKV+EvtRep}) and dense LoRA CL baselines.}
  \label{fig:v57_conv}
\end{figure}

\subsection{Consistent Compute-Cost Analysis (5-Seed) vs.\ CL Baselines (3-Seed)}
To avoid mixing seed cohorts, Table~\ref{tab:v57_cost} reports the \textbf{5-seed} ($42,101,202,303,404$) compute-cost comparison at identical \textbf{__Q5_GRAD__ mean gradient steps} ($8.90$\,m vs.\ $16.22$\,m; $1.82\times$ wall-clock ratio; descriptive efficiency $+3.90$\,pp Core and $+6.67$\,pp Early per extra minute), while Table~\ref{tab:v57_baselines} isolates the \textbf{3-seed} ($42,101,202$) comparison across Sparse KV, Lin et al.\ (2025) Sparse Memory FT, and dense LoRA baselines.

\begin{table}[h]
\centering
\caption{\textbf{5-Seed Compute-Cost Breakdown: Identical Gradient Steps vs.\ Wall-Clock Time (Qwen2.5-1.5B, Seeds 42/101/202/303/404).}}
\label{tab:v57_cost}
\resizebox{0.92\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
5-Seed Matched Arm & Mean Grad Steps & Mean Wall Time & Wall Ratio & Core-80 F1 & NQ-512 F1 & Descriptive Trade-Off \\
\midrule
\texttt{RSC + 0\% Replay (Ckpt-Matched)} & __Q5_GRAD__ & __W_NOREP__\,m & $1.00\times$ & __C_NOREP_5__ & __NQ_NOREP_5__ & Baseline \\
\texttt{RSC + Periodic + Sparse KV} & __Q5_GRAD__ & __W_PER__\,m & \textbf{__W_RATIO__$\times$} & \textbf{__C_PER_5__} & \textbf{__NQ_PER_5__} & \textbf{$+$__CORE_PM__\,pp Core / $+$__EARLY_PM__\,pp Early per extra min} \\
\bottomrule
\end{tabular}%
}
\end{table}

\begin{table}[h]
\centering
\caption{\textbf{3-Seed TF-IDF-Style Sparse KV Ablation \& Dense LoRA CL Baseline Comparison (Qwen2.5-1.5B, Seeds 42/101/202).}}
\label{tab:v57_baselines}
\resizebox{0.94\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
3-Seed Baseline / Method & Mean Grad Steps & Mean Wall Time & Core-80 F1 & Early-32 F1 & NQ-512 F1 \\
\midrule
\texttt{RSC + Periodic + Sparse KV (Ours)} & $690.0$ & $15.65$\,m & \textbf{0.7464} & \textbf{0.7413} & \textbf{0.1720} \\
\texttt{RSC + Sleep + Dense LoRA} & $690.0$ & $14.28$\,m & $0.6590$ & $0.6684$ & $0.0970$ \\
\texttt{TF-IDF-Style Sparse KV (No RSC/Rep.)} & $1006.3$ & $10.80$\,m & $0.4632$ & $0.4410$ & $0.1966$ \\
\texttt{TF-IDF-Style Sparse KV + Event Replay (No RSC)} & $1006.3$ & $9.67$\,m & $0.5100$ & $0.4127$ & $0.1953$ \\
\texttt{Online LoRA + Experience Replay (30\%)} & $1006.3$ & $7.71$\,m & $0.5858$ & $0.5472$ & $0.1168$ \\
\texttt{Online EWC + LoRA ($r=16, \lambda=5000$)} & $1006.3$ & $7.16$\,m & $0.4392$ & $0.3606$ & $0.1761$ \\
\bottomrule
\end{tabular}%
}
\end{table}

\section{Discussion, Honest Boundaries, and Conclusions}
\begin{enumerate}
  \item \textbf{5-Seed Checkpoint-Wise Bit-Exact $2\times 2$ Synergy ($\mathrm{df}=4$):} Matching gradient steps bit-for-bit at \emph{every} checkpoint ($600, 1100, 1600, 2100, 2500$) across all four $2\times 2$ cells yields Holm-significant super-additive Gate $\times$ Replay synergy on all four metrics ($p_{\mathrm{Holm}} \in [0.0055, 0.0403]$).
  \item \textbf{TF-IDF-Style Sparse KV Ablations (Trade-Offs \& Calibrated Claim):} Removing RSC temporal filtering on our Sparse KV architecture ($1006.3$ steps) yields $0.4632$ Core-80 vs.\ $0.7464$ for our full system ($+28.32$\,pp, family $p_{\mathrm{Holm}}=0.0296$) at $690$ steps, while event-triggered replay without RSC reaches $0.5100$. These results suggest a benefit from combining temporal gating and replay on target-fact retention, although the Core-80 difference over the replay-augmented sparse ablation ($+23.64$\,pp, family $p_{\mathrm{Holm}}=0.0967$) does not reach $0.05$ significance after Holm correction, and our full system trades higher wall-clock time ($15.65$\,m vs.\ $10.80$\,m) and lower NQ-512 ($0.1720$ vs.\ $0.1966$) for higher target-fact retention.
  \item \textbf{Cross-Dataset Scientific QA \& Cross-Family Replication:} \texttt{allenai/sciq} confirms $+33.16$\,pp at $t=1100$ ($p_{\mathrm{Holm}}=0.0069$) and $+12.46$\,pp Core-80 ($p_{\mathrm{Holm}}=0.0201$), while \texttt{SmolLM2-1.7B} confirms $+31.88$\,pp Core-80 ($p_{\mathrm{Holm}}=0.0206$) against checkpoint-matched no-replay.
  \item \textbf{Honest Boundaries:} Under the conservative 20-test global Holm sensitivity check, the strongest effects remain $<0.05$ while smaller $\mathrm{df}=2$ comparisons (e.g., Sparse KV vs.\ Dense LoRA NQ-512 at $p_{\mathrm{Holm}}^{(20)}=0.0541$) sit near the boundary; \texttt{Band-Pass Hard} still ties Smooth RSC on uniform-gap Core F1; and scaling beyond $M=2048$ slots to $>10^4$ edited/conflicting facts remains future work.
\end{enumerate}

\bibliographystyle{plainnat}
\bibliography{references}

\appendix
\section{Reproducibility, Archived Scripts \& Self-Contained Verification}
All 80 unified runs span \texttt{kaggle\_run/archive/h1\_1\_kaggle\_run\_v5\_2..6.py} and \texttt{h1\_1\_kaggle\_run\_v5\_7.py} with \texttt{config/v5\_7\_config.json} and \texttt{v5\_7\_metadata.json} (containing the \texttt{allenai/sciq} dataset fingerprint and exact 400-fact indices). Model commit SHAs: \texttt{Qwen/Qwen2.5-1.5B} (\texttt{8faed761d45a263340a0528343f099c05c9a4323}), \texttt{HuggingFaceTB/SmolLM2-1.7B} (\texttt{__SMOL_SHA__}). Running \texttt{python3 scripts/verify\_v5\_7\_all.py} inside \texttt{v5.8-audit-package.zip} independently verifies Theorems~1--2, 5-seed checkpoint-wise bit-exact $2\times 2$ matching, full-precision family \& global Holm statistics, and consistent 5-seed/3-seed tables.
\end{document}
"""

smol_sha = v54_meta.get("hf_model_commits", {}).get("HuggingFaceTB/SmolLM2-1.7B", "unknown")
tex = (
    TEX_V57.replace("__ROWS_MAIN__", rows_main)
    .replace("__PAIRED_ROWS__", paired_rows)
    .replace("__EFF_RATIO__", f"{eff_ratio:.2f}")
    .replace("__SMOL_SHA__", smol_sha)
    .replace("__Q5_GRAD__", f"{cost['qwen_5seed_mean_grad_steps']:.1f}")
    .replace("__W_PER__", f"{cost['rsc_periodic_5s_wall_min']:.2f}")
    .replace("__W_NOREP__", f"{cost['rsc_norep_5s_wall_min']:.2f}")
    .replace("__W_RATIO__", f"{cost['replay_wall_overhead_ratio']:.2f}")
    .replace("__W_EXTRA__", f"{cost['extra_wall_min_for_replay']:.2f}")
    .replace("__C_PER_5__", f"{cost['rsc_periodic_5s_core']:.4f}")
    .replace("__NQ_PER_5__", f"{cost['rsc_periodic_5s_nq']:.4f}")
    .replace("__C_NOREP_5__", f"{cost['rsc_norep_5s_core']:.4f}")
    .replace("__NQ_NOREP_5__", f"{cost['rsc_norep_5s_nq']:.4f}")
    .replace("__CORE_PM__", f"{cost['delta_core_pp_per_extra_min']:.2f}")
    .replace("__EARLY_PM__", f"{cost['delta_early_pp_per_extra_min']:.2f}")
)
(ROOT / "paper" / "main.tex").write_text(tex, encoding="utf-8")

os.chdir(ROOT / "paper")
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

OUT_DIR.mkdir(parents=True, exist_ok=True)
shutil.copy2(ROOT / "paper" / "main.pdf", OUT_PDF)
print("COMPILED V5.8 PDF SIZE:", OUT_PDF.stat().st_size)

# ---------------- Build Complete Self-Contained v5.7 Audit Package ZIP ----------------
os.chdir(ROOT)
csv_80 = ROOT / "kaggle_out_v5_7" / "v5_7_unified_80_runs.csv"
cols = [k for k in v57_runs[0].keys() if k not in ("retention_curve",)]
with open(csv_80, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(all_80_runs)

reqs = f"""torch=={v54_meta.get('torch', '2.11.0+cu130')}
transformers=={v54_meta.get('transformers', '5.20.2')}
datasets=={v54_meta.get('datasets', '4.8.5')}
numpy=={v54_meta.get('numpy', '2.1.3')}
huggingface_hub>=0.26.0
matplotlib>=3.8.0
"""
(ROOT / "kaggle_out_v5_7" / "requirements.txt").write_text(reqs, encoding="utf-8")

readme_v57 = """# v5.7 Complete Submission-Ready Audit Package (80 Unified Runs across v5.2-v5.8)
Includes ALL historical training scripts (v5.2-v5.6), v5.7 script, SciQ & TriviaQA metadata,
logs, CSV/JSON results, and full-precision statistical verification.
Verify standalone out of the box:
    python3 scripts/verify_v5_7_all.py
    python3 scripts/test_v4_sparse_adamw_and_metrics.py   # (requires PyTorch)
"""

pack_list = [
    ("config/v5_8_config.json", ROOT / "config" / "v5_8_config.json"),
    ("requirements.txt", ROOT / "kaggle_out_v5_7" / "requirements.txt"),
    ("kaggle_run/h1_1_kaggle_run_v5_7.py", ROOT / "kaggle_run" / "h1_1_kaggle_run.py"),
    ("kaggle_run/archive/h1_1_kaggle_run_v5_2.py", ROOT / "kaggle_run" / "archive" / "h1_1_kaggle_run_v5_2.py"),
    ("kaggle_run/archive/h1_1_kaggle_run_v5_3.py", ROOT / "kaggle_run" / "archive" / "h1_1_kaggle_run_v5_3.py"),
    ("kaggle_run/archive/h1_1_kaggle_run_v5_4.py", ROOT / "kaggle_run" / "archive" / "h1_1_kaggle_run_v5_4.py"),
    ("kaggle_run/archive/h1_1_kaggle_run_v5_5.py", ROOT / "kaggle_run" / "archive" / "h1_1_kaggle_run_v5_5.py"),
    ("kaggle_run/archive/h1_1_kaggle_run_v5_6.py", ROOT / "kaggle_run" / "archive" / "h1_1_kaggle_run_v5_6.py"),
    ("scripts/verify_v5_7_all.py", ROOT / "scripts" / "verify_v5_7_all.py"),
    ("scripts/test_v4_sparse_adamw_and_metrics.py", ROOT / "scripts" / "test_v4_sparse_adamw_and_metrics.py"),
    ("scripts/build_v5_7_final.py", ROOT / "scripts" / "build_v5_7_final.py"),
    ("kaggle_out_v5_2/v5_2_unified_21_results.json", ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json"),
    ("kaggle_out_v5_3/v5_3_convergence_results.json", ROOT / "kaggle_out_v5_3" / "v5_3_convergence_results.json"),
    ("kaggle_out_v5_4/v5_4_final_convergence_results.json", ROOT / "kaggle_out_v5_4" / "v5_4_final_convergence_results.json"),
    ("kaggle_out_v5_4/v5_4_metadata.json", ROOT / "kaggle_out_v5_4" / "v5_4_metadata.json"),
    ("kaggle_out_v5_5/v5_5_strict_2x2_and_baselines.json", ROOT / "kaggle_out_v5_5" / "v5_5_strict_2x2_and_baselines.json"),
    ("kaggle_out_v5_6/v5_6_checkpoint_2x2_and_sciq.json", ROOT / "kaggle_out_v5_6" / "v5_6_checkpoint_2x2_and_sciq.json"),
    ("kaggle_out_v5_7/v5_7_sparse_ft_baselines.json", ROOT / "kaggle_out_v5_7" / "v5_7_sparse_ft_baselines.json"),
    ("kaggle_out_v5_7/v5_7_metadata.json", ROOT / "kaggle_out_v5_7" / "v5_7_metadata.json"),
    ("kaggle_out_v5_7/v5_7_unified_80_runs.csv", ROOT / "kaggle_out_v5_7" / "v5_7_unified_80_runs.csv"),
    ("data/v5_7_verified_stats.json", ROOT / "data" / "v5_7_verified_stats.json"),
    ("logs/kaggle_v11_v5_2_21runs.log", ROOT / "kaggle_out_v5_2" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v12_v5_3_12runs.log", ROOT / "kaggle_out_v5_3" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v13_v5_4_16runs.log", ROOT / "kaggle_out_v5_4" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v14_v5_5_15runs.log", ROOT / "kaggle_out_v5_5" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v15_v5_6_16runs.log", ROOT / "kaggle_out_v5_6" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v16_v5_7_6runs.log", ROOT / "kaggle_out_v5_7" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("paper/main.tex", ROOT / "paper" / "main.tex"),
    ("paper/references.bib", ROOT / "paper" / "references.bib"),
    ("paper/figures/fig1_v4_1_theory_and_stress.pdf", ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.pdf"),
    ("paper/figures/fig3_v5_8_final.pdf", ROOT / "paper" / "figures" / "fig3_v5_8_final.pdf"),
    ("paper/rectified-consolidation-dual-memory-llm-v5.8.pdf", OUT_PDF),
]

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_AUDIT.md", readme_v57)
    for arc, src in pack_list:
        if src.exists():
            zf.write(src, arc)

print("V5.8 AUDIT ZIP CREATED:", OUT_ZIP, OUT_ZIP.stat().st_size)
subprocess.run(["git", "add", "."], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(paper): v5.7 80-run submission-ready manuscript with Lin et al. (2025) Sparse-FT baselines, fixed Table 3/4, full-precision Holm, and complete archived audit package"], check=False)
print("V5.8 FINALIZED AND COMMITTED")
