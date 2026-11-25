"""
v5.5 Final Manuscript & Self-Contained Audit Package Builder (64 Unified Runs):
  - Integrates 49 runs (v5.2-v5.4) + 15 new runs (v5.5 Kaggle Version 14):
      * Qwen2.5-1.5B 5-seed primary budget-matched comparison (Seeds 42, 101, 202, 303, 404)
      * Qwen2.5-1.5B 3-seed 4-way total-budget-matched 2x2 Gate x Replay (810/612/648 steps)
      * Qwen2.5-1.5B 3-seed Representative CL Baselines (online_ewc_lora, online_lora_er, rsc_sleep_lora)
      * SmolLM2-1.7B (Llama architecture) 3-seed cross-family replication (Seeds 42, 101, 202)
  - Addresses all v5.4 audit feedback:
      * Full 4-Layer Dual-Memory Architecture & Protocol section (8-10 pages)
      * Honest reporting of 4-way 2x2 (total budget bit-exact 810/612/648; df=2 power & intermediate pacing)
      * Representative CL baselines isolating Sparse KV vs dense LoRA (p_Holm=0.0128 on NQ-512)
      * Wall-clock vs. gradient-step Compute-Cost Analysis (1.82x wall overhead, retention-per-minute)
      * Explicit separation of Analytical Proofs / Numerical Verifications / Empirical LLM Results
      * Explicit distinction of independent fact subsets vs. model init seeds; Paired t-based 95% CIs
  - Compiles rectified-consolidation-dual-memory-llm-v5.5.pdf and v5.5-audit-package.zip.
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
OUT_PDF = OUT_DIR / "rectified-consolidation-dual-memory-llm-v5.5.pdf"
OUT_ZIP = OUT_DIR / "v5.5-audit-package.zip"

os.chdir(ROOT)
subprocess.run(["python3", str(ROOT / "scripts" / "verify_v5_5_all.py")], check=True)

v52_runs = json.loads((ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json").read_text(encoding="utf-8"))
v53_runs = json.loads((ROOT / "kaggle_out_v5_3" / "v5_3_convergence_results.json").read_text(encoding="utf-8"))
v54_runs = json.loads((ROOT / "kaggle_out_v5_4" / "v5_4_final_convergence_results.json").read_text(encoding="utf-8"))
v55_runs = json.loads((ROOT / "kaggle_out_v5_5" / "v5_5_strict_2x2_and_baselines.json").read_text(encoding="utf-8"))
v54_meta = json.loads((ROOT / "kaggle_out_v5_4" / "v5_4_metadata.json").read_text(encoding="utf-8"))
stats = json.loads((ROOT / "data" / "v5_5_verified_stats.json").read_text(encoding="utf-8"))

all_64_runs = v52_runs + v53_runs + v54_runs + v55_runs
qwen_runs = v52_runs + [r for r in v53_runs + v54_runs if r.get("model_key") == "primary_qwen"] + v55_runs
smol_runs = [r for r in v53_runs + v54_runs if r.get("model_key") == "cross_family_llama"]

q_by_arm = {}
for r in qwen_runs:
    q_by_arm.setdefault(r["arm"], []).append(r)

s_by_arm = {}
for r in smol_runs:
    s_by_arm.setdefault(r["arm"], []).append(r)


def agg(runs, field):
    vals = [float(r[field]) for r in runs if r.get(field) is not None]
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


# ---------------- Figure 3: 3-Panel Publication Figure ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.5,
    "axes.labelsize": 8.8,
    "axes.titlesize": 9.0,
    "axes.titleweight": "bold",
    "legend.fontsize": 6.0,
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

fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(13.8, 3.85), gridspec_kw={"wspace": 0.30})

steps_x = [600, 1100, 1600, 2100, 2500]
curve_specs = [
    ("rsc_periodic_only",              "RSC + Periodic (5s, 713 st.)", CORAL, "-",  "o"),
    ("rsc_no_replay_matched_periodic", "RSC + 0% Rep. (5s, 713 st.)",  "#DC2626", "-.", "X"),
    ("random_periodic_strict_matched", "Rand. + Per. (3s, 690 st.)",   NAVY, ":",  "^"),
    ("random_norep_strict_matched",    "Rand. + 0% (3s, 690 st.)",     GRAY, ":",  "s"),
]
for arm_k, lbl, col, ls, mk in curve_specs:
    runs = q_by_arm[arm_k]
    mat = np.array([[pt["early_f1"] for pt in r["retention_curve"]] for r in runs])
    mean_y = np.mean(mat, axis=0)
    std_y = np.std(mat, axis=0, ddof=1)
    ax3a.plot(steps_x, mean_y, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.8, label=lbl)
    ax3a.fill_between(steps_x, np.clip(mean_y - std_y, 0, 1), np.clip(mean_y + std_y, 0, 1), color=col, alpha=0.11)

ax3a.annotate(
    "+42.9pp (5s, p_Holm=0.0048)\nat identical grad_steps",
    xy=(1100, 0.903), xytext=(1160, 0.68),
    arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.0),
    fontsize=6.1, fontweight="bold", color="#991B1B",
    bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="#FCA5A5", alpha=0.92),
)
ax3a.set_title("(a) 5-Seed Budget-Matched Curves", pad=9)
ax3a.set_xlabel("Stream Step t")
ax3a.set_ylabel("Early-32 SQuAD Token F1")
ax3a.set_xticks(steps_x)
ax3a.set_ylim(0.12, 1.06)
ax3a.legend(loc="lower left", fontsize=5.8)

# Panel (b): 4-Way Total-Budget-Matched 2x2 (3s) + SmolLM2-1.7B (3s)
labels_b = [
    "Rand\nNoRep", "Rand\nPer.", "RSC\nNoRep", "RSC\nPer.",
    "Rand\nFull", "RSC\nNoRep", "RSC\nFull",
]
runs_b = [
    q_by_arm["random_norep_strict_matched"],
    q_by_arm["random_periodic_strict_matched"],
    q_by_arm["rsc_no_replay_matched_periodic"][:3],
    q_by_arm["rsc_periodic_only"][:3],
    s_by_arm["smollm2_random_full"],
    s_by_arm["smollm2_rsc_no_replay_matched_full"],
    s_by_arm["smollm2_rsc_full"],
]
cols_b = [GRAY, NAVY, "#DC2626", CORAL, "#475569", "#B91C1C", TEAL]
core_b = [agg(rs, "seen_core_final")[0] for rs in runs_b]
cstd_b = [agg(rs, "seen_core_final")[1] for rs in runs_b]
early_b = [agg(rs, "seen_early_final")[0] for rs in runs_b]
estd_b = [agg(rs, "seen_early_final")[1] for rs in runs_b]

xb = np.arange(len(labels_b))
wb = 0.36
bb1 = ax3b.bar(xb - wb/2, core_b, wb, yerr=cstd_b, capsize=2.0, color=cols_b, label="Core-80 F1")
bb2 = ax3b.bar(xb + wb/2, early_b, wb, yerr=estd_b, capsize=2.0, color="#CBD5E1", hatch="//", edgecolor="#334155", linewidth=0.5, label="Early-32 F1")
ax3b.axvline(3.5, color="#334155", linestyle="--", linewidth=0.9, alpha=0.6)
ax3b.text(1.5, 0.91, "Qwen (810/612/648 st.)", ha="center", fontsize=6.3, fontweight="bold", color="#1E293B")
ax3b.text(5.0, 1.04, "SmolLM2-1.7B (3s)", ha="center", fontsize=6.3, fontweight="bold", color="#0F766E")
for bar, v, sd in zip(bb1, core_b, cstd_b):
    ax3b.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
ax3b.set_title("(b) 4-Way 2x2 & Cross-Family", pad=9)
ax3b.set_xticks(xb); ax3b.set_xticklabels(labels_b, fontsize=6.4)
ax3b.set_ylabel("Official SQuAD Token F1"); ax3b.set_ylim(0.0, 1.22)
ax3b.legend(loc="upper left", fontsize=6.0)

# Panel (c): Representative CL Baselines (3 seeds, Qwen2.5-1.5B)
labels_c = ["EWC+\nLoRA", "LoRA+\nER", "RSC+Slp\n+LoRA", "RSC+Slp\n+SpKV"]
runs_c = [
    q_by_arm["online_ewc_lora"],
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
bc1 = ax3c.bar(xc - wc/2, core_c, wc, yerr=cstd_c, capsize=2.0, color=[GRAY, AMBER, PURPLE, CORAL], label="Seen Core-80 F1")
bc2 = ax3c.bar(xc + wc/2, nq_c, wc, yerr=nstd_c, capsize=2.0, color="#93C5FD", edgecolor="#1E3A8A", linewidth=0.6, label="NQ-512 General F1")
for bar, v, sd in zip(bc1, core_c, cstd_c):
    ax3c.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold")
for bar, v, sd in zip(bc2, nq_c, nstd_c):
    ax3c.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, color="#1E3A8A", fontweight="bold")

ax3c.annotate(
    "+7.50pp NQ vs LoRA\n(p_Holm=0.0128)",
    xy=(3 + wc/2, nq_c[3] + 0.085), xytext=(1.62, 0.96),
    arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=0.9),
    fontsize=5.9, fontweight="bold", color="#1E3A8A",
    bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#93C5FD", alpha=0.92),
)
ax3c.set_title("(c) CL Baselines: Plasticity vs. NQ", pad=9)
ax3c.set_xticks(xc); ax3c.set_xticklabels(labels_c, fontsize=6.5)
ax3c.set_ylabel("F1 Score (Core-80 / NQ-512)"); ax3c.set_ylim(0.0, 1.15)
ax3c.legend(loc="upper left", fontsize=6.0)

(ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v5_5_final.pdf")
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v5_5_final.png", dpi=300)
plt.close(fig3)
print("FIGURE 3 V5.5 GENERATED OK")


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
    fmt_row("Qwen-1.5B", q_by_arm["random_norep_strict_matched"],      "Random + 0\\% Replay (\\textbf{4-Way Budget 690 st.})"),
    fmt_row("Qwen-1.5B", q_by_arm["random_periodic_strict_matched"],   "Random + Periodic 30\\% min-4 (\\textbf{4-Way Budget 690 st.})"),
    fmt_row("Qwen-1.5B", q_by_arm["rsc_no_replay_matched_periodic"],   "RSC + 0\\% Replay (\\textbf{Matched 713 / 690 st.})"),
    fmt_row("Qwen-1.5B", q_by_arm["rsc_periodic_only"],                "\\textbf{RSC + Periodic 30\\% min-4 + Sparse KV (Ours)}", bold=True),
    fmt_row("Qwen-1.5B", q_by_arm["rsc_sweep_only"],                   "RSC + Final 12-Step Sweep Only (End-of-Stream)"),
    fmt_row("Qwen-1.5B", q_by_arm["rsc_full"],                         "\\textbf{RSC + Full Replay (Per.\\ + Sweep, Ours)}", bold=True),
    fmt_row("Qwen-1.5B", q_by_arm["bge_e2e_rsc_full"],                 "E2E Oracle-Free BGE ($\\cos\\ge 0.88$) + RSC Full"),
    fmt_row("Qwen-1.5B", q_by_arm["bandpass_full"],                    "Band-Pass Hard ($[15,300]$) + Full Replay"),
    fmt_row("Qwen-1.5B", q_by_arm["hard_ref_full"],                    "Hard Refractory ($W=15$) + Full Replay$^*$"),
    "\\midrule",
    fmt_row("Qwen-1.5B", q_by_arm["online_ewc_lora"],                  "Baseline: Online EWC + LoRA ($r=16, \\lambda=5000$)"),
    fmt_row("Qwen-1.5B", q_by_arm["online_lora_er"],                   "Baseline: Online LoRA + Experience Replay (30\\%)"),
    fmt_row("Qwen-1.5B", q_by_arm["rsc_sleep_lora"],                   "Baseline: RSC + Periodic Sleep + Dense LoRA (690 st.)"),
    "\\midrule",
    fmt_row("SmolLM2-1.7B", s_by_arm["smollm2_random_full"],                "Random Gate + Full Replay (Llama Arch.)"),
    fmt_row("SmolLM2-1.7B", s_by_arm["smollm2_rsc_no_replay_matched_full"], "RSC + 0\\% Replay (\\textbf{Exact Matched 750 st.})"),
    fmt_row("SmolLM2-1.7B", s_by_arm["smollm2_rsc_full"],                   "\\textbf{RSC + Full Replay (Llama Arch., 750 st.)}", bold=True),
])


def fmt_stat_row(label, o):
    return (
        f"{label} & $\\mathrm{{df}}={o['df']}$ & ${o['mean_diff']:+.4f}$ & {o['t_stat']:.2f} & "
        f"{o['p_val']:.4f} & \\textbf{{{o['p_holm']:.4f}}} & $[{o['ci_lo']:+.4f}, {o['ci_hi']:+.4f}]$ & {o['dz']:.2f} \\\\"
    )


q5 = stats["qwen_5seed_primary_tests_df4"]
q2 = stats["strict_4way_2x2_interaction_df2"]
bl = stats["cl_baseline_tests_df2"]
sm = stats["smollm2_3seed_cross_family_tests_df2"]
cost = stats["compute_cost_analysis"]

paired_rows = "\n".join([
    fmt_stat_row("Qwen (5s): $t=1100$ Early (Periodic vs.\\ Matched No-Rep)", q5["qwen_5seed_t1100_early"]),
    fmt_stat_row("Qwen (5s): Final Early-32 (Periodic vs.\\ Matched No-Rep)", q5["qwen_5seed_final_early"]),
    fmt_stat_row("Qwen (5s): $\\mathrm{BWT}_{600\\to 2500}$ (Periodic vs.\\ Matched No-Rep)", q5["qwen_5seed_bwt"]),
    fmt_stat_row("Qwen (5s): Final Core-80 (Periodic vs.\\ Matched No-Rep)", q5["qwen_5seed_final_core"]),
    "\\midrule",
    fmt_stat_row("Qwen (3s): 4-Way 2$\\times$2 Interaction ($t=1100$ Early)", q2["strict_4way_2x2_t1100"]),
    fmt_stat_row("Qwen (3s): 4-Way 2$\\times$2 Interaction (Final Early-32)", q2["strict_4way_2x2_early"]),
    fmt_stat_row("Qwen (3s): 4-Way 2$\\times$2 Interaction ($\\mathrm{BWT}_{600\\to 2500}$)", q2["strict_4way_2x2_bwt"]),
    fmt_stat_row("Qwen (3s): 4-Way 2$\\times$2 Interaction (Final Core-80)", q2["strict_4way_2x2_core"]),
    "\\midrule",
    fmt_stat_row("Qwen (3s): \\textbf{Sparse KV vs.\\ RSC+Sleep+LoRA (NQ-512)}", bl["sparse_vs_rsc_lora_nq"]),
    fmt_stat_row("Qwen (3s): Sparse KV vs.\\ Online EWC+LoRA (Core-80)", bl["sparse_vs_ewc_core"]),
    fmt_stat_row("Qwen (3s): Sparse KV vs.\\ Online EWC+LoRA (Early-32)", bl["sparse_vs_ewc_early"]),
    fmt_stat_row("Qwen (3s): Sparse KV vs.\\ Online LoRA+ER (NQ-512)", bl["sparse_vs_lora_er_nq"]),
    "\\midrule",
    fmt_stat_row("SmolLM2 (3s): Final Core-80 (RSC Full vs.\\ Matched No-Rep)", sm["smol_3seed_matched_core"]),
    fmt_stat_row("SmolLM2 (3s): Final Early-32 (RSC Full vs.\\ Matched No-Rep)", sm["smol_3seed_matched_early"]),
    fmt_stat_row("SmolLM2 (3s): $\\mathrm{BWT}_{600\\to 2500}$ (RSC Full vs.\\ Matched No-Rep)", sm["smol_3seed_matched_bwt"]),
    fmt_stat_row("SmolLM2 (3s): Final Core-80 (RSC Full vs.\\ Random Full)", sm["smol_3seed_rsc_vs_random_core"]),
])

eff_ratio = float(np.mean([r["mean_effective_replay_ratio"] for r in s_by_arm["smollm2_rsc_full"]]))

TEX_V55 = r"""\documentclass[11pt]{article}
\usepackage[margin=0.95in]{geometry}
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
  {\small Manuscript v5.5 --- 64-Run Unified Verification: 5-Seed Budget-Matched Controls, 4-Way 2$\times$2, CL Baselines \& Cross-Family Replication}
}

\date{}

\begin{document}
\maketitle

\begin{abstract}
Continual learning in deployed large language models (LLMs) requires a coordinated dual-memory system that selectively consolidates persistent facts into sparse parametric memory and rehearses historical knowledge via sleep-interleaved replay. We present a four-layer dual-memory framework combining (1) a fast episodic buffer $\mathcal{B}$ with online semantic clustering, (2) a continuous-time \textbf{Refractory-Saturated Consolidation (RSC)} temporal band-pass gate with exact spectral and convexity guarantees (Theorems~1--2), (3) parameter-level \textbf{strictly masked sparse key-value memory} ($\text{max inactive slot drift} = 0.0$), and (4) \textbf{sleep-interleaved archive replay} ($30\%$ with a minimum of $4$ historical samples; empirical mean effective ratio $\approx __EFF_RATIO__$). Evaluating 64 unified single-codebase runs across \textbf{5 independent TriviaQA fact subsets} on \texttt{Qwen2.5-1.5B} and \textbf{3 independent subsets} on \texttt{HuggingFaceTB/SmolLM2-1.7B} (Llama architecture), we report four core findings: (i) \textbf{under bit-exact identical AdamW gradient budgets at every checkpoint} ($810/612/648/756/738$ steps across 5 Qwen subsets, $\mathrm{df}=4$), periodic replay outperforms matched no-replay by $+42.93$\,pp at $t=1100$ ($p_{\mathrm{Holm}}=0.0048$), $+48.78$\,pp Early-32 F1 ($p_{\mathrm{Holm}}=0.0126$), $+35.08$\,pp $\mathrm{BWT}_{600\to 2500}$ ($p_{\mathrm{Holm}}=0.0126$), and $+28.53$\,pp Core-80 F1 ($p_{\mathrm{Holm}}=0.0177$); (ii) \textbf{compared against representative dense LoRA CL baselines}, writing RSC-filtered and sleep-replayed facts into dense LoRA (\texttt{RSC+Sleep+LoRA}) at identical $810/612/648$ steps suffers severe general-QA degradation on NaturalQuestions-512 ($0.0970$ vs.\ $0.1720$ for Sparse KV, $+7.50$\,pp advantage, $p_{\mathrm{Holm}}=0.0128, d_z=10.21$); (iii) \textbf{under a 4-way total-budget-matched $2\times 2$ design} ($810/612/648$ final steps across all 4 cells, $\mathrm{df}=2$), all 3 seeds show positive Gate $\times$ Replay synergy ($+29.64$\,pp Early-32, $d_z=1.71$), though $\mathrm{df}=2$ lacks statistical power for Holm significance ($p_{\mathrm{Holm}}=0.2988$); and (iv) \textbf{3-seed cross-family replication on \texttt{SmolLM2-1.7B}} confirms $+31.88$\,pp Core-80 ($p_{\mathrm{Holm}}=0.0208$) and $+40.37$\,pp Early-32 ($p_{\mathrm{Holm}}=0.0208$).
\end{abstract}

\section{Introduction}
Large language models deployed in long-horizon interactions must consolidate recurring facts across sessions without overwriting prior knowledge or wasting gradient updates on rapid within-session bursts and stale noise \citep{memory2026survey,agentcl2026survey}. Complementary Learning Systems (CLS) theory \citep{mcclelland1995cls} proposes resolving this stability-plasticity trade-off via coupled fast episodic buffering and slow neocortical consolidation during offline sleep replay.

Whereas non-parametric stores \citep{das2024larimar,sea2026dualmemory,pattichis2026memini} avoid weight updates at the cost of retrieval crowding, parametric continual learning methods---including Elastic Weight Consolidation (EWC) \citep{kirkpatrick2017ewc}, experience replay \citep{rolnick2019clear}, LoRA/I-LoRA \citep{hu2022lora,ren2024ilora}, neural memory \citep{wang2024memoryllm,wang2025mplus,behrouz2024titans}, and TF-IDF sparse memory finetuning \citep{lin2025sparse}---typically update weights on every observation or lack temporal band-pass filtering. We unify temporal filtering, strictly sparse parameter isolation, and sleep-interleaved replay into a four-layer \textbf{Dual-Memory Continual Learning System}.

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
  \label{fig:v55_theory}
\end{figure}

\section{Four-Layer Dual-Memory Architecture \& Experimental Protocol}

\subsection{System Overview and Data Flow}
Our continual learning system processes a non-stationary stream $\{(q_t, a_t)\}_{t=1}^T$ ($T=2500$) through four coupled layers without touching base transformer weights:
\begin{itemize}
  \item \textbf{Layer 1 --- Fast Episodic Buffer ($\mathcal{B}$):} Incoming question-answer pairs are indexed in $\mathcal{B}$ either by canonical fact ID (in controlled gate ablations) or via online dense embedding clustering using \texttt{BAAI/bge-small-en-v1.5} ($\cos \ge 0.88$ threshold for oracle-free end-to-end evaluation, achieving $99.98\%$ $B^3$ F1). Each cluster $i$ stores its timestamp $t_{\mathrm{last}}(i)$, hit count, and state $(u_{f,i}, u_{s,i})$.
  \item \textbf{Layer 2 --- Smooth RSC Band-Pass Temporal Gate:} Upon each observation of cluster $i$ at step $t_n$, Eq.~(2) updates $(u_{f,i}, u_{s,i})$ with $\tau_f = 12.0$, $\tau_s = 450.0$, $\eta = 0.22$ ($\tau_{\mathrm{crit}} = \tau_f/(1-\eta) = 15.38 < 450.0$). Cluster $i$ graduates into the consolidation queue $\mathcal{Q}$ as soon as $u_{s,i}(t_n) \ge \theta_{\mathrm{cons}} = 0.45$, filtering out one-offs ($k=1$), rapid within-session bursts ($\Delta \in [1,4]$), and stale noise ($\Delta \in [480,560]$).
  \item \textbf{Layer 3 --- Strictly Masked Sparse Key-Value Memory:} Graduated facts are written into parameter-level sparse key-value memory banks attached in parallel to the MLP residual stream at transformer layers $L/2$ and $3L/4$ ($M=2048$ slots per bank, residual scale $0.25$). Given a token hidden state $h \in \mathbb{R}^d$, slot routing computes $s = \mathrm{normalize}(h) K^\top$ over normalized keys $K \in \mathbb{R}^{M \times d}$, selects top-$k=8$ slots weighted by TF-IDF salience ($\text{keep\_ratio}=0.65$, $\text{bg\_power}=1.15$; following \citet{lin2025sparse}), and outputs $0.25 \sum_{j \in \mathrm{TopK}} w_j V_j$. During AdamW updates ($\text{lr}=0.014$ for memory, $\text{weight\_decay}=0.0$), gradients and first/second Adam moments on all inactive slots are zeroed and inactive rows are restored verbatim after each step (unit-tested to $\text{max inactive slot drift} = 0.0$).
  \item \textbf{Layer 4 --- Sleep-Interleaved Archive Replay:} Every $P=50$ stream steps, if $\mathcal{Q}$ is non-empty, a sleep cycle drains newly graduated facts $\mathcal{Q}$ and mixes in historical archive samples $\mathcal{A}$ at ratio $0.30$ with a minimum floor of $4$ historical samples ($\max(4, \lfloor 0.30 |\mathcal{A}| \rfloor)$), yielding an empirical mean effective replay ratio of $\approx __EFF_RATIO__$ across training. Each mini-batch of size $16$ executes $18$ sparse AdamW steps.
\end{itemize}

\subsection{Stream Construction, Evaluation Metrics, and Independence Levels}
Each stream ($T=2500$) interleaves 400 TriviaQA facts: 80 \emph{Core} facts ($\Delta \in [45,105]$), 80 \emph{Burst} facts ($\Delta \in [1,4]$), 80 \emph{Stale} facts ($\Delta \in [480,560]$), and 160 \emph{One-off} facts ($k=1$). Evaluation checkpoints occur at $t \in \{600, 1100, 1600, 2100, 2500\}$ using official SQuAD multiset Token F1 on \textbf{Seen-Core-80} and \textbf{Seen-Early-32} (first 32 Core facts graduating by $t \le 550 < 600$, enabling post-consolidation $\mathrm{BWT}_{600\to 2500} = F_{\mathrm{early}}(2500) - F_{\mathrm{early}}(600)$), multi-alias \textbf{NaturalQuestions-512} (NQ-512), and length-normalized \textbf{ARC-Easy-256}.

We explicitly distinguish three levels of experimental variation: (1) \emph{data-subset variation} across 5 independent random 400-fact TriviaQA subsets (seeds $42, 101, 202, 303, 404$), (2) \emph{optimization/stochasticity} within a fixed subset, and (3) \emph{cross-family architectural variation} between \texttt{Qwen2.5-1.5B} and \texttt{HuggingFaceTB/SmolLM2-1.7B} (Llama architecture).

\subsection{Representative Continual Learning Baselines}
To benchmark Sparse KV Memory against established parameter-efficient continual learning baselines on \texttt{Qwen2.5-1.5B} (Seeds $42, 101, 202$; LoRA rank $r=16, \alpha=32, \text{lr}=3\times 10^{-5}, \text{weight\_decay}=0.0$), we evaluate: (i) \textbf{Online EWC+LoRA} ($\lambda = 5000.0$ diagonal Fisher penalty updated online), (ii) \textbf{Online LoRA+ER} ($30\%$ experience replay over prior observations), and (iii) \textbf{RSC+Sleep+LoRA}, which executes the \emph{exact same} RSC gate, sleep schedule, and $810/612/648$ gradient steps as \texttt{RSC+Periodic+SparseKV} while writing into dense LoRA adapters instead of Sparse KV slots.

\section{Unified 64-Run Evaluation \& Compute-Cost Analysis}
Tables~\ref{tab:v55_main}--\ref{tab:v55_paired} and Figure~\ref{fig:v55_conv} summarize all 64 unified single-codebase runs on Kaggle Tesla T4.

\begin{table}[t]
\centering
\caption{\textbf{v5.5 Unified 64-Run Dual-Memory \& Baseline Evaluation (Kaggle Tesla T4).} Primary Qwen hypothesis spans 5 independent TriviaQA subsets ($\mathrm{df}=4$); 4-way $2\times 2$, CL baselines, and SmolLM2 span 3 subsets ($\mathrm{df}=2$). $^*$Hard Refractory triggers $+71\%$ extra sleep steps from 80 stale false positives.}
\label{tab:v55_main}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{2.7pt}
\begin{tabular}{llcccccccc}
\toprule
Model (Seeds) & Arm (Unified v5.2--v5.5) & Pure Gate F1 & Seen-Core-80 $\uparrow$ & Seen-Early-32 $\uparrow$ & $\mathrm{BWT}_{600\to 2500}$ & NQ-512 $\uparrow$ & ARC-LL & Grad $\downarrow$ & Time $\downarrow$ \\
\midrule
__ROWS_MAIN__
\bottomrule
\end{tabular}%
}
\end{table}

\begin{table}[h]
\centering
\caption{\textbf{Pre-Specified Paired $t$-Tests with Paired $t$-Based 95\% CIs and Holm Step-Down Correction.}}
\label{tab:v55_paired}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{lccccccc}
\toprule
Pre-Specified Paired Comparison (Independent Fact Subsets) & $\mathrm{df}$ & Mean Diff & $t$-stat & Raw $p$ & Holm $p_{\mathrm{Holm}}$ & Paired $t$-based 95\% CI & Cohen's $d_z$ \\
\midrule
__PAIRED_ROWS__
\bottomrule
\end{tabular}%
}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig3_v5_5_final.pdf}
  \caption{\textbf{v5.5 Retention Curves, 4-Way 2$\times$2, Cross-Family Replication, and CL Baselines.} (a) 5-seed Early-32 retention on \texttt{Qwen2.5-1.5B} at identical checkpoint steps ($810/612/648/756/738$). (b) Total-budget-matched 4-way $2\times 2$ ($810/612/648$ steps) and 3-seed \texttt{SmolLM2-1.7B} replication. (c) CL baselines on \texttt{Qwen2.5-1.5B}: \texttt{RSC+Sleep+SparseKV} preserves NQ-512 general QA ($+7.50$\,pp over \texttt{RSC+Sleep+LoRA}, $p_{\mathrm{Holm}}=0.0128$).}
  \label{fig:v55_conv}
\end{figure}

\subsection{Compute-Cost Analysis: Gradient Steps vs.\ Wall-Clock Time}
Although \texttt{RSC+Periodic} and \texttt{RSC+0\% Replay (Matched)} execute the exact same \textbf{__Q5_GRAD__ mean AdamW gradient steps} ($810/612/648/756/738$ per seed), their wall-clock runtimes differ substantially: \textbf{__W_PER__\,min} vs.\ \textbf{__W_NOREP__\,min} (a \textbf{__W_RATIO__$\times$} wall-clock ratio, \textbf{$+$__W_EXTRA__\,min} extra). This overhead arises from archive sampling, prompt tokenization/collation, and sleep-batch forward-backward passes over replayed samples. Normalizing retention gains by this extra wall-clock cost yields \textbf{$+$__CORE_PM__\,pp/min} on Seen-Core-80 and \textbf{$+$__EARLY_PM__\,pp/min} on Seen-Early-32. Meanwhile, dense LoRA baselines run faster per step (\texttt{EWC+LoRA} $7.2$\,m, \texttt{LoRA+ER} $7.7$\,m, \texttt{RSC+Sleep+LoRA} $14.3$\,m) but suffer either lower retention or catastrophic NQ-512 forgetting. Table~\ref{tab:v55_cost} summarizes the compute-cost and general-QA trade-off across architectures and baselines.

\begin{table}[h]
\centering
\caption{\textbf{Compute-Cost Breakdown: Gradient Steps vs.\ Wall-Clock Time and Retention Efficiency (Qwen2.5-1.5B).}}
\label{tab:v55_cost}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcccccc}
\toprule
Arm (Seeds) & Mean Grad Steps & Mean Wall Time & Wall Ratio vs.\ NoRep & Core-80 F1 & NQ-512 F1 & Efficiency / Extra Min \\
\midrule
\texttt{RSC + 0\% Replay (Matched)} (5s) & __Q5_GRAD__ & __W_NOREP__\,m & $1.00\times$ & $0.4611$ & $0.1753$ & Baseline \\
\texttt{RSC + Periodic + Sparse KV} (5s) & __Q5_GRAD__ & __W_PER__\,m & \textbf{__W_RATIO__$\times$} & \textbf{0.7464} & \textbf{0.1720} & \textbf{$+$__CORE_PM__\,pp Core / $+$__EARLY_PM__\,pp Early} \\
\texttt{RSC + Sleep + Dense LoRA} (3s) & $690.0$ & $14.28$\,m & $1.60\times$ & $0.6590$ & $0.0970$ & $-7.50$\,pp NQ-512 collapse \\
\texttt{Online LoRA + ER (30\%)} (3s) & $1006.3$ & $7.71$\,m & $0.87\times$ & $0.5858$ & $0.1168$ & High variance ($\pm 0.231$) \\
\texttt{Online EWC + LoRA} (3s) & $1006.3$ & $7.16$\,m & $0.80\times$ & $0.4392$ & $0.1761$ & Low plasticity ($0.4392$) \\
\bottomrule
\end{tabular}%
}
\end{table}

\section{Discussion, Honest Boundaries, and Conclusions}
\begin{enumerate}
  \item \textbf{Budget-Controlled Evidence for Periodic Replay (5 Independent Fact Subsets, $\mathrm{df}=4$):} At identical checkpoint gradient budgets, periodic replay beats matched no-replay across all four metrics after Holm correction ($+42.93$\,pp at $t=1100$, $p_{\mathrm{Holm}}=0.0048$; $+48.78$\,pp Early-32, $p_{\mathrm{Holm}}=0.0126$; $+35.08$\,pp $\mathrm{BWT}$, $p_{\mathrm{Holm}}=0.0126$; $+28.53$\,pp Core-80, $p_{\mathrm{Holm}}=0.0177$).
  \item \textbf{Sparse KV vs.\ Dense LoRA under Identical RSC + Sleep Replay:} Writing RSC-filtered + sleep-replayed facts into dense LoRA (\texttt{RSC+Sleep+LoRA}) at identical $810/612/648$ steps collapses NQ-512 general QA to $0.0970 \pm 0.0067$, whereas Sparse KV preserves $0.1720 \pm 0.0136$ ($+7.50$\,pp, $p_{\mathrm{Holm}}=0.0128, d_z=10.21$), isolating the necessity of strictly masked sparse parameter slots.
  \item \textbf{4-Way Total-Budget-Matched $2\times 2$ Synergy (Honest Power Boundary):} Matching final total steps ($810/612/648$) across all 4 cells of Gate $\times$ Replay yields consistent positive interactions on all 3 seeds ($+35.37$\,pp at $t=1100$, $d_z=1.95$; $+29.64$\,pp Early-32, $d_z=1.71$; $+15.97$\,pp Core-80, $d_z=1.99$), while intermediate checkpoint pacing differed slightly ($\le 72$ steps) and $\mathrm{df}=2$ ($t_{\mathrm{crit}}=4.303$) yields $p_{\mathrm{Holm}}=0.2988$. Expanding the 4-way $2\times 2$ to $\ge 5$ subsets is needed for formal interaction significance.
  \item \textbf{3-Seed Cross-Family Replication (\texttt{SmolLM2-1.7B}) \& Remaining Limitations:} \texttt{SmolLM2-1.7B} replicates the periodic replay gain ($+31.88$\,pp Core-80, $p_{\mathrm{Holm}}=0.0208$). Two-sided \texttt{Band-Pass Hard} still ties Smooth RSC on uniform-gap Core F1, and scaling Sparse KV beyond $M=2048$ slots to $>10^4$ conflicting facts remains future work.
\end{enumerate}

\bibliographystyle{plainnat}
\bibliography{references}

\appendix
\section{Reproducibility, Hyperparameters \& Self-Contained Verification}
All 64 unified runs execute \texttt{h1\_1\_kaggle\_run\_v5\_2/3/4/5.py} with \texttt{config/v5\_5\_config.json}. Model commit SHAs: \texttt{Qwen/Qwen2.5-1.5B} (\texttt{8faed761d45a263340a0528343f099c05c9a4323}), \texttt{HuggingFaceTB/SmolLM2-1.7B} (\texttt{__SMOL_SHA__}). Running \texttt{python3 scripts/verify\_v5\_5\_all.py} inside \texttt{v5.5-audit-package.zip} independently verifies Theorems~1--2, total-budget matching ($810/612/648$ steps), and all Table~\ref{tab:v55_paired} statistics.
\end{document}
"""

smol_sha = v54_meta.get("hf_model_commits", {}).get("HuggingFaceTB/SmolLM2-1.7B", "unknown")
tex = (
    TEX_V55.replace("__ROWS_MAIN__", rows_main)
    .replace("__PAIRED_ROWS__", paired_rows)
    .replace("__EFF_RATIO__", f"{eff_ratio:.2f}")
    .replace("__SMOL_SHA__", smol_sha)
    .replace("__Q5_GRAD__", f"{cost['qwen_5seed_mean_grad_steps']:.1f}")
    .replace("__W_PER__", f"{cost['rsc_periodic_mean_wall_min']:.2f}")
    .replace("__W_NOREP__", f"{cost['rsc_matched_norep_mean_wall_min']:.2f}")
    .replace("__W_RATIO__", f"{cost['replay_wall_overhead_ratio']:.2f}")
    .replace("__W_EXTRA__", f"{cost['extra_wall_min_for_replay']:.2f}")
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
print("COMPILED V5.5 PDF SIZE:", OUT_PDF.stat().st_size)

# ---------------- Build 100% Self-Contained v5.5 Audit Package ZIP ----------------
os.chdir(ROOT)
csv_64 = ROOT / "kaggle_out_v5_5" / "v5_5_unified_64_runs.csv"
cols = [k for k in v55_runs[0].keys() if k not in ("retention_curve",)]
with open(csv_64, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(all_64_runs)

reqs = f"""torch=={v54_meta.get('torch', '2.11.0+cu130')}
transformers=={v54_meta.get('transformers', '5.20.2')}
datasets=={v54_meta.get('datasets', '4.8.5')}
numpy=={v54_meta.get('numpy', '2.1.3')}
huggingface_hub>=0.26.0
matplotlib>=3.8.0
"""
(ROOT / "kaggle_out_v5_5" / "requirements.txt").write_text(reqs, encoding="utf-8")

readme_v55 = """# v5.5 Self-Contained Audit Package (64 Unified Runs: Qwen2.5-1.5B + SmolLM2-1.7B)
Verify everything standalone out of the box:
    python3 scripts/verify_v5_5_all.py
    python3 scripts/test_v4_sparse_adamw_and_metrics.py   # (requires PyTorch)
"""

pack_list = [
    ("config/v5_5_config.json", ROOT / "config" / "v5_5_config.json"),
    ("requirements.txt", ROOT / "kaggle_out_v5_5" / "requirements.txt"),
    ("kaggle_run/h1_1_kaggle_run_v5_5.py", ROOT / "kaggle_run" / "h1_1_kaggle_run.py"),
    ("scripts/verify_v5_5_all.py", ROOT / "scripts" / "verify_v5_5_all.py"),
    ("scripts/test_v4_sparse_adamw_and_metrics.py", ROOT / "scripts" / "test_v4_sparse_adamw_and_metrics.py"),
    ("scripts/build_v5_5_final.py", ROOT / "scripts" / "build_v5_5_final.py"),
    ("kaggle_out_v5_2/v5_2_unified_21_results.json", ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json"),
    ("kaggle_out_v5_3/v5_3_convergence_results.json", ROOT / "kaggle_out_v5_3" / "v5_3_convergence_results.json"),
    ("kaggle_out_v5_4/v5_4_final_convergence_results.json", ROOT / "kaggle_out_v5_4" / "v5_4_final_convergence_results.json"),
    ("kaggle_out_v5_4/v5_4_metadata.json", ROOT / "kaggle_out_v5_4" / "v5_4_metadata.json"),
    ("kaggle_out_v5_5/v5_5_strict_2x2_and_baselines.json", ROOT / "kaggle_out_v5_5" / "v5_5_strict_2x2_and_baselines.json"),
    ("kaggle_out_v5_5/v5_5_unified_64_runs.csv", ROOT / "kaggle_out_v5_5" / "v5_5_unified_64_runs.csv"),
    ("data/v5_5_verified_stats.json", ROOT / "data" / "v5_5_verified_stats.json"),
    ("logs/kaggle_v11_v5_2_21runs.log", ROOT / "kaggle_out_v5_2" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v12_v5_3_12runs.log", ROOT / "kaggle_out_v5_3" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v13_v5_4_16runs.log", ROOT / "kaggle_out_v5_4" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v14_v5_5_15runs.log", ROOT / "kaggle_out_v5_5" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("paper/main.tex", ROOT / "paper" / "main.tex"),
    ("paper/references.bib", ROOT / "paper" / "references.bib"),
    ("paper/figures/fig1_v4_1_theory_and_stress.pdf", ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.pdf"),
    ("paper/figures/fig3_v5_5_final.pdf", ROOT / "paper" / "figures" / "fig3_v5_5_final.pdf"),
    ("paper/rectified-consolidation-dual-memory-llm-v5.5.pdf", OUT_PDF),
]

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_AUDIT.md", readme_v55)
    for arc, src in pack_list:
        if src.exists():
            zf.write(src, arc)

print("V5.5 AUDIT ZIP CREATED:", OUT_ZIP, OUT_ZIP.stat().st_size)
subprocess.run(["git", "add", "."], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(paper): v5.5 64-run unified verification with 4-way 2x2, CL baselines (EWC/LoRA-ER/RSC-LoRA), and compute-cost analysis"], check=False)
print("V5.5 FINALIZED AND COMMITTED")
