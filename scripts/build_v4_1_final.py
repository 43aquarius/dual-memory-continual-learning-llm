"""
v4.1 Self-Contained Manuscript & Audit Package Builder (100% Relative Paths):
  - Fixes Theorem 1 asymptotic closed form (21.5770) and Taylor expansion (+ c*tau_f^2)
  - Fixes Theorem 2 sharp necessary & sufficient condition (tau_s >= tau_f / (1 - eta))
  - Plots ALL 6 adversarial stress scenarios (A, B, C, D, E, F) transparently in Figure 1(b)
  - Injects exact paired t-tests (df=2, exact t_crit=4.3027) & Cohen's d_z
  - Reports true B-cubed (B^3) metrics (0.83% P / 100% R / 1.65% F1) for raw Qwen dedup
  - Restores full Algorithm 1 pseudocode (including final 12-step archive sweep) in Appendix A
  - Compiles rectified-consolidation-dual-memory-llm-v4.1.pdf and packages v4.1-audit-package.zip
"""

import csv
import json
import math
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT.parent / "artifacts" / "file_generation" / "ttl=63d" / "output"
OUT_PDF = OUT_DIR / "rectified-consolidation-dual-memory-llm-v4.1.pdf"
OUT_ZIP = OUT_DIR / "v4.1-audit-package.zip"

os.chdir(ROOT)

# Ensure v4.1 mathematical & paired statistical audit JSON is up to date
subprocess.run(["python3", str(ROOT / "scripts" / "verify_v4_1_theory_and_stress.py")], check=True)

results = json.loads((ROOT / "kaggle_out_v4" / "v4_results.json").read_text(encoding="utf-8"))
cfg = json.loads((ROOT / "config" / "v4_config.json").read_text(encoding="utf-8"))
stress_data = json.loads((ROOT / "data" / "v4_theorem2_and_stress_5seed.json").read_text(encoding="utf-8"))
v41 = json.loads((ROOT / "data" / "v4_1_audit_fixes.json").read_text(encoding="utf-8"))
meta_data = json.loads((ROOT / "kaggle_out_v4" / "v4_metadata.json").read_text(encoding="utf-8"))

grouped = {}
for r in results:
    grouped.setdefault((r["model_tag"], r["arm"]), []).append(r)


def agg_metric(runs, field):
    vals = [float(r[field]) for r in runs]
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean, std


# ---------------- Figure 1 (ALL 6 Scenarios A-F Transparently!) ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "legend.fontsize": 7.0,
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

CORAL, TEAL, NAVY, GRAY = "#E76F51", "#2A9D8F", "#264653", "#8C969E"

fig1, (ax1a, ax1b) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"wspace": 0.24})

deltas = np.logspace(0, 3.2, 400)
def rsc_cf(k, d, tf=12.0, ts=450.0, eta=0.22):
    ef, es = np.exp(-d / tf), np.exp(-d / ts)
    b = eta * (1.0 - ef)
    a = es * (1.0 - b)
    return eta * (a ** (k - 1)) + b * (1.0 - a ** (k - 1)) / np.maximum(1e-12, 1.0 - a)

for k_val, col, ls in [(3, TEAL, "--"), (5, CORAL, "-"), (7, NAVY, "-.")]:
    ax1a.plot(deltas, rsc_cf(k_val, deltas), color=col, linestyle=ls, linewidth=2.0, label=f"Smooth RSC ($k={k_val}$)")
ax1a.axhline(0.45, color="#334155", linestyle=":", linewidth=1.2, label=r"Threshold $\theta_{\mathrm{cons}}=0.45$")
ax1a.axvspan(45, 105, color=CORAL, alpha=0.12, label="Spaced Core [45, 105]")
ax1a.axvspan(480, 560, color=GRAY, alpha=0.16, label="Stale Noise [480, 560]")
ax1a.set_xscale("log")
ax1a.set_xlabel(r"Inter-Hit Spacing $\Delta$ (steps, log scale)")
ax1a.set_ylabel(r"Slow Consolidation State $u_s(k;\Delta)$")
ax1a.set_title("(a) Theorem 2 Exact Band-Pass Trajectory", pad=10)
ax1a.set_ylim(0.18, 0.78)
ax1a.legend(loc="upper right", fontsize=6.6)

# ALL 6 SCENARIOS (A, B, C, D, E, F) — zero omission!
sc_keys = [
    "A_clean_equal_k5",
    "B_stale_overlong_noise",
    "C_boundary_medium_bursts",
    "D_nonuniform_mixed_sessions",
    "E_varying_hit_counts_k3_to_k7",
    "F_high_noise_1to5_mixed",
]
sc_labels = ["Clean\n(A)", "Stale\n(B)", "Med.\nBurst (C)", "Non-Unif.\n(D)", "Var. k\n(E)", "1:5 High\nNoise (F)"]
x_sc = np.arange(len(sc_keys))
w_sc = 0.26
st_map = stress_data["adversarial_stress_5seed"]

f1_hard = [st_map[k]["hard_ref_count"]["f1_mean"] for k in sc_keys]
f1_bp   = [st_map[k]["bandpass_hard_count"]["f1_mean"] for k in sc_keys]
f1_rsc  = [st_map[k]["rsc"]["f1_mean"] for k in sc_keys]

ax1b.bar(x_sc - w_sc, f1_hard, w_sc, color=NAVY, label="Hard Refractory ($W=15$)")
ax1b.bar(x_sc,        f1_bp,   w_sc, color=TEAL, label="Band-Pass Hard ([15, 300])")
ax1b.bar(x_sc + w_sc, f1_rsc,  w_sc, color=CORAL, label="Smooth RSC (Ours)")
ax1b.set_xticks(x_sc)
ax1b.set_xticklabels(sc_labels, fontsize=7.5)
ax1b.set_ylabel("5-Seed Gate F1 (%)")
ax1b.set_ylim(0, 118)
ax1b.set_title("(b) All 6 Dynamic Stream Stress Scenarios", pad=10)
ax1b.legend(loc="lower right", fontsize=6.8)

(ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
fig1.savefig(ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.pdf")
fig1.savefig(ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.png", dpi=300)
plt.close(fig1)

# ---------------- Figure 2 (Clean Error-Bar Label Offset) ----------------
fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(9.4, 3.65), gridspec_kw={"wspace": 0.26})

arms_15_plot = ["sleep_rsc_gate", "sleep_rsc_no_replay", "sleep_bandpass_hard", "sleep_hard_ref_count", "sleep_random_gate", "lora_er_tuned"]
lbls_15_plot = ["RSC+Rep\n(Ours)", "RSC\nNo-Rep", "BandPass\nHard", "Hard Ref.\n(W=15)", "Random\nGate", "Tuned\nLoRA+ER"]
cols_15_plot = [CORAL, "#F4A261", TEAL, NAVY, "#64748B", GRAY]

c_means, c_stds, e_means, e_stds = [], [], [], []
for a in arms_15_plot:
    runs = grouped.get(("1.5B", a), [])
    cm, cs = agg_metric(runs, "seen_core_final")
    em, es = agg_metric(runs, "seen_early_final")
    c_means.append(cm); c_stds.append(cs)
    e_means.append(em); e_stds.append(es)

x2 = np.arange(len(arms_15_plot))
w2 = 0.36
b1 = ax2a.bar(x2 - w2/2, c_means, w2, yerr=c_stds, capsize=2.5, color=cols_15_plot, label="Seen Core-80 F1")
b2 = ax2a.bar(x2 + w2/2, e_means, w2, yerr=e_stds, capsize=2.5, color="#CBD5E1", hatch="//", edgecolor="#334155", linewidth=0.5, label="Seen Early-32 F1")
for bar, v, sd in zip(b1, c_means, c_stds):
    ax2a.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
ax2a.set_title("(a) 3-Seed Qwen2.5-1.5B Dynamic Stream", pad=10)
ax2a.set_xticks(x2)
ax2a.set_xticklabels(lbls_15_plot, fontsize=7.6)
ax2a.set_ylabel("Official SQuAD Multiset Token F1")
ax2a.set_ylim(0.0, 1.15)
ax2a.legend(loc="upper right", fontsize=7.0)

for (mtag, a), lbl, col, mk in [
    (("1.5B", "sleep_rsc_gate"),       "1.5B RSC+Replay (3s)", CORAL, "o"),
    (("1.5B", "sleep_rsc_no_replay"),  "1.5B RSC No-Replay (3s)", "#F4A261", "p"),
    (("1.5B", "sleep_bandpass_hard"),  "1.5B BandPass Hard (3s)", TEAL, "s"),
    (("1.5B", "sleep_hard_ref_count"), "1.5B Hard Ref. W=15 (3s)", NAVY, "D"),
    (("1.5B", "sleep_random_gate"),    "1.5B Random Gate (3s)", "#64748B", "^"),
    (("1.5B", "lora_er_tuned"),        "1.5B Tuned LoRA+ER", GRAY, "x"),
    (("3B",   "sleep_rsc_gate"),       "3B RSC+Replay", CORAL, "P"),
    (("3B",   "sleep_bandpass_hard"),  "3B BandPass Hard", TEAL, "X"),
    (("3B",   "sleep_hard_ref_count"), "3B Hard Ref. W=15", NAVY, "*"),
]:
    runs = grouped.get((mtag, a), [])
    if runs:
        gm, _ = agg_metric(runs, "grad_steps")
        cm, _ = agg_metric(runs, "seen_core_final")
        tm, _ = agg_metric(runs, "wall_min")
        kw = {"s": 95 if mtag == "3B" else 75, "color": col, "marker": mk, "zorder": 5, "label": f"{lbl} ({tm:.1f}m)"}
        if mtag == "3B":
            kw["edgecolor"] = "black"
            kw["linewidth"] = 0.8
        ax2b.scatter(gm, cm, **kw)

ax2b.set_title("(b) Seen-Core F1 vs. Strict Sparse AdamW Steps", pad=10)
ax2b.set_xlabel("Exact AdamW Optimizer Steps (grad_steps)")
ax2b.set_ylabel("Seen Core-80 F1")
ax2b.set_ylim(0.0, 1.05)
ax2b.legend(loc="lower right", fontsize=6.4, ncol=1)

fig2.savefig(ROOT / "paper" / "figures" / "fig2_v4_1_multiseed_llm.pdf")
fig2.savefig(ROOT / "paper" / "figures" / "fig2_v4_1_multiseed_llm.png", dpi=300)
plt.close(fig2)
print("FIGURES 1 & 2 V4.1 GENERATED OK")


def fmt_table_row(mtag, arm_key, display_name, bold=False):
    runs = grouped.get((mtag, arm_key), [])
    if not runs:
        return ""
    n_s = len(runs)
    pm, _ = agg_metric(runs, "gate_precision")
    rm, _ = agg_metric(runs, "gate_recall")
    fm, _ = agg_metric(runs, "gate_f1")
    cm, cs = agg_metric(runs, "seen_core_final")
    em, es = agg_metric(runs, "seen_early_final")
    nm, ns = agg_metric(runs, "nq_final")
    am, as_ = agg_metric(runs, "arc_final")
    gm, _ = agg_metric(runs, "grad_steps")
    tm, _ = agg_metric(runs, "wall_min")
    g_str = "--- & --- & ---" if arm_key == "lora_er_tuned" else f"{pm*100:.1f}\\% & {rm*100:.1f}\\% & {fm*100:.1f}\\%"
    if n_s > 1:
        c_str, e_str = f"{cm:.4f}$\\pm${cs:.4f}", f"{em:.4f}$\\pm${es:.4f}"
        n_str, a_str = f"{nm:.4f}$\\pm${ns:.4f}", f"{am:.4f}$\\pm${as_:.4f}"
    else:
        c_str, e_str, n_str, a_str = f"{cm:.4f}", f"{em:.4f}", f"{nm:.4f}", f"{am:.4f}"
    if bold:
        c_str, e_str = f"\\textbf{{{c_str}}}", f"\\textbf{{{e_str}}}"
    return f"{mtag} ({n_s}s) & {display_name} & {g_str} & {c_str} & {e_str} & {n_str} & {a_str} & {int(round(gm))} & {tm:.1f}m \\\\"


rows_15b = "\n".join([
    fmt_table_row("1.5B", "sleep_random_gate",    "Sleep + Random Gate (80 writes)"),
    fmt_table_row("1.5B", "sleep_simple_count",   "Sleep + Simple Count ($\\ge 4$)"),
    fmt_table_row("1.5B", "sleep_hard_ref_count", "Sleep + Hard Refractory ($W=15$)"),
    fmt_table_row("1.5B", "sleep_bandpass_hard",  "Sleep + Band-Pass Hard ($[15,300]$)"),
    fmt_table_row("1.5B", "sleep_rsc_no_replay",  "Sleep + Smooth RSC (0\\% Replay)"),
    fmt_table_row("1.5B", "sleep_rsc_gate",       "\\textbf{Sleep + Smooth RSC + 30\\% Replay (Ours)}", bold=True),
    fmt_table_row("1.5B", "lora_er_tuned",        "Online Tuned LoRA + 30\\% ER ($lr=3\\times 10^{-5}$)"),
])

rows_3b = "\n".join([
    fmt_table_row("3B", "sleep_hard_ref_count", "Sleep + Hard Refractory ($W=15$)"),
    fmt_table_row("3B", "sleep_bandpass_hard",  "Sleep + Band-Pass Hard ($[15,300]$)"),
    fmt_table_row("3B", "sleep_rsc_gate",       "\\textbf{Sleep + Smooth RSC + 30\\% Replay (Ours)}", bold=True),
])

# Paired t-test table rows
pt = v41["paired_t_tests_15b_3seed"]
paired_rows = "\n".join([
    f"RSC vs.\\ Hard Refractory ($W=15$) & $+{pt['rsc_vs_sleep_hard_ref_count']['mean_diff']:.4f}$ & {pt['rsc_vs_sleep_hard_ref_count']['t_stat_df2']:.2f} & {pt['rsc_vs_sleep_hard_ref_count']['p_value_exact_df2']:.4f} & $[{pt['rsc_vs_sleep_hard_ref_count']['ci95_exact_t'][0]:+.4f}, {pt['rsc_vs_sleep_hard_ref_count']['ci95_exact_t'][1]:+.4f}]$ & {pt['rsc_vs_sleep_hard_ref_count']['cohen_dz']:.2f} \\\\",
    f"RSC vs.\\ RSC No-Replay (0\\%) & $+{pt['rsc_vs_sleep_rsc_no_replay']['mean_diff']:.4f}$ & {pt['rsc_vs_sleep_rsc_no_replay']['t_stat_df2']:.2f} & {pt['rsc_vs_sleep_rsc_no_replay']['p_value_exact_df2']:.4f} & $[{pt['rsc_vs_sleep_rsc_no_replay']['ci95_exact_t'][0]:+.4f}, {pt['rsc_vs_sleep_rsc_no_replay']['ci95_exact_t'][1]:+.4f}]$ & {pt['rsc_vs_sleep_rsc_no_replay']['cohen_dz']:.2f} \\\\",
    f"RSC vs.\\ Random Gate (80 writes) & $+{pt['rsc_vs_sleep_random_gate']['mean_diff']:.4f}$ & {pt['rsc_vs_sleep_random_gate']['t_stat_df2']:.2f} & {pt['rsc_vs_sleep_random_gate']['p_value_exact_df2']:.4f} & $[{pt['rsc_vs_sleep_random_gate']['ci95_exact_t'][0]:+.4f}, {pt['rsc_vs_sleep_random_gate']['ci95_exact_t'][1]:+.4f}]$ & {pt['rsc_vs_sleep_random_gate']['cohen_dz']:.2f} \\\\",
    f"RSC vs.\\ Band-Pass Hard ($[15,300]$) & $+{pt['rsc_vs_sleep_bandpass_hard']['mean_diff']:.4f}$ & {pt['rsc_vs_sleep_bandpass_hard']['t_stat_df2']:.2f} & {pt['rsc_vs_sleep_bandpass_hard']['p_value_exact_df2']:.4f} & $[{pt['rsc_vs_sleep_bandpass_hard']['ci95_exact_t'][0]:+.4f}, {pt['rsc_vs_sleep_bandpass_hard']['ci95_exact_t'][1]:+.4f}]$ & {pt['rsc_vs_sleep_bandpass_hard']['cohen_dz']:.2f} \\\\",
])

r15_rsc = grouped[("1.5B", "sleep_rsc_gate")]
r15_hard = grouped[("1.5B", "sleep_hard_ref_count")]
r15_bp = grouped[("1.5B", "sleep_bandpass_hard")]
r15_norep = grouped[("1.5B", "sleep_rsc_no_replay")]
r3_rsc = grouped[("3B", "sleep_rsc_gate")]
r3_hard = grouped[("3B", "sleep_hard_ref_count")]

TEX_V41 = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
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

\title{\textbf{Band-Pass Synaptic Consolidation and Strictly Masked Sparse Memory\\ for Continual Learning in Large Language Models}}

\author{
  Anonymous Authors \\
  {\small Manuscript v4.1 --- Corrected Spectral/Convexity Theory, Complete 6-Scenario Stress Audit \& Paired Statistics}
}

\date{}

\begin{document}
\maketitle

\begin{abstract}
Continual learning in deployed large language models (LLMs) requires consolidating recurring factual knowledge across sessions while filtering out both short-burst repetitions and over-long stale noise. We study explicit temporal consolidation gates connecting a fast episodic buffer to residual sparse key-value memory layers under \emph{equal hit counts} ($k=5$). First, we derive the exact $2\times 2$ autonomous slow-mode time constant of symmetric diffusive Benna-Fusi threshold gating (Theorem~1): $\tau_{\mathrm{eff}} = 20.1967$ steps at $\tau_f=4, \tau_s=300, c=0.06$, with exact $\tau_s\to\infty$ ceiling $\tau_{\mathrm{eff},\infty} = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}} = \tau_f + c^{-1} + c\tau_f^2 + \mathcal{O}(c^3\tau_f^4)$ ($21.5770$ steps). Second, we formulate \textbf{Refractory-Saturated Consolidation (RSC)} and prove via strict convexity (Theorem~2) that $u_s(k;\Delta) > \eta$ holds for all $\Delta \in (0,\infty)$ and all $k \ge 2$ \emph{if and only if} $\tau_s \ge \tau_f / (1-\eta)$ (with strictly positive right-derivative at $0^+$ iff $\tau_s > \tau_f/(1-\eta)$ and analytical unimodality for $k=2$). Third, across a 3-seed dynamic equal-hit stream on \texttt{Qwen2.5-1.5B} (and Seed-42 \texttt{Qwen2.5-3B}) using parameter-level strictly masked AdamW ($\text{max inactive slot drift} = 0.0$), Smooth RSC outperforms one-sided Hard Refractory Counting ($W=15$) by $+14.63$\,pp Seen-Core SQuAD Token F1 ($0.9339$ vs.\ $0.7876$, paired $t=6.69, p=0.0217$) while reducing optimizer steps by $30\%$ ($906$ vs.\ $1290$) and preserving NaturalQuestions-512 and sequence log-likelihood ARC-Easy-256. We also transparently report three honest boundaries: (i) a two-sided Band-Pass Hard Window ($[15,300]$) matches RSC statistically on uniform-gap streams ($0.9265$ vs.\ $0.9339$, $p=0.6940$); (ii) first-order RSC degrades on medium-speed bursts ($\Delta \in [8,18]$, Scenario~C, $57.1\%$ vs.\ $87.3\%$ F1); and (iii) raw \texttt{Qwen2.5-1.5B} mean-pooled hidden states fail at paraphrase deduplication due to anisotropy ($B^3$ Precision $0.83\%$, $B^3$ F1 $1.65\%$).
\end{abstract}

\section{Introduction}
Large language models deployed in long-horizon interactions encounter heterogeneous observation streams: durable facts recur across spaced sessions, transient topics repeat rapidly within a single bursty conversation, and unrelated stale noise occasionally reappears after long gaps \citep{memory2026survey,agentcl2026survey}. Complementary Learning Systems (CLS) theory \citep{mcclelland1995cls} proposes that fast hippocampal buffers filter incoming episodes before slow neocortical consolidation during offline sleep replay.

Existing LLM continual learning methods either retain all episodes externally \citep{das2024larimar,sea2026dualmemory} or update parametric weights on every observation via regularization \citep{kirkpatrick2017ewc}, experience replay \citep{rolnick2019clear}, LoRA \citep{hu2022lora,ren2024ilora}, neural memory \citep{wang2024memoryllm,wang2025mplus,behrouz2024titans}, or TF-IDF sparse memory finetuning \citep{lin2025sparse}. When distractors repeat $k=5$ times in a burst or across stale intervals, naive frequency filters ($\text{count} \ge 4$) and one-sided refractory counters ($t - t_{\mathrm{last}} \ge W$) fail to isolate true inter-session regularities.

To investigate continuous-time consolidation gating with mathematical and empirical transparency, our contributions are:
\begin{itemize}
  \item \textbf{Exact Spectral \& Convexity Theory (Theorems~1--2):} We derive the exact autonomous slow-mode ceiling and Taylor expansion of symmetric diffusive threshold gating (Theorem~1), and prove the exact necessary and sufficient condition $\tau_s \ge \tau_f / (1-\eta)$ for Refractory-Saturated Consolidation (RSC) to exceed its baseline increment $\eta$ across all $\Delta > 0$ (Theorem~2), including exact critical-point verification and analytical $k=2$ unimodality.
  \item \textbf{Strictly Masked Sparse Memory \& Standard Metrics:} We eliminate AdamW decoupled weight-decay and momentum leakage onto inactive memory slots via parameter-level masked updates (verified by automated unit tests to have $0.0$ inactive slot drift), and evaluate using official SQuAD multiset Token F1, multi-alias NaturalQuestions-512, and length-normalized conditional sequence log-likelihood ARC-Easy-256.
  \item \textbf{Multi-Seed Dynamic Evaluation \& Failure-Boundary Audit:} Across 3 seeds on \texttt{Qwen2.5-1.5B} (with exact paired $t$-tests) and Seed-42 \texttt{Qwen2.5-3B}, we evaluate Smooth RSC against one-sided Hard Refractory Counting, two-sided Band-Pass Hard Windows, Random Gating, 0\%-Replay RSC (three-way gate/replay ablation), and Tuned LoRA+ER, while reporting all 6 stress scenarios (including medium-burst Scenario~C) and $B^3$ clustering metrics for raw LLM hidden-state deduplication.
\end{itemize}

\section{Theoretical Analysis: Diffusive Ceiling \& Exact Band-Pass Conditions}

\subsection{Exact Slow-Mode Analysis of Symmetric Diffusive Threshold Gating}
In a two-variable symmetric diffusive system \citep{benna2016synaptic,pattichis2026memini}, an episodic entry's fast state $u_f(t)$ and slow state $u_s(t)$ evolve between observations ($I(t)=0$) as:
\begin{equation}
  \frac{d}{dt}
  \begin{pmatrix} u_f \\ u_s \end{pmatrix}
  =
  \begin{pmatrix} -\tau_f^{-1} - c & c \\ c & -\tau_s^{-1} - c \end{pmatrix}
  \begin{pmatrix} u_f \\ u_s \end{pmatrix},
  \qquad \tau_s \gg \tau_f > 0,\; c > 0.
\end{equation}

\begin{theorem}[Exact Autonomous Eigenvalues and Asymptotic Ceiling]
During any inter-observation interval $I(t)=0$, the linear system in Eq.~(1) has trace $\mathrm{Tr}(A) = -(\tau_f^{-1} + \tau_s^{-1} + 2c) < 0$ and discriminant $D = (\tau_f^{-1} - \tau_s^{-1})^2 + 4c^2 > 0$, yielding two strictly negative eigenvalues $-\lambda_+ < -\lambda_- < 0$:
\begin{equation}
  \lambda_- = \frac{1}{2}\left(\tau_f^{-1} + \tau_s^{-1} + 2c - \sqrt{(\tau_f^{-1} - \tau_s^{-1})^2 + 4c^2}\right), \qquad \tau_{\mathrm{eff}}(\tau_f,\tau_s,c) = \lambda_-^{-1}.
\end{equation}
Furthermore:
(i) in the limit $\tau_s \to \infty$, the exact reciprocal slow-mode time constant is
\begin{equation}
  \tau_{\mathrm{eff},\infty}(\tau_f,c) = \lim_{\tau_s\to\infty}\lambda_-^{-1} = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}};
\end{equation}
(ii) for small dimensionless coupling $c\tau_f \ll 1$, Taylor expansion yields
\begin{equation}
  \tau_{\mathrm{eff},\infty}(\tau_f,c) = \tau_f + \frac{1}{c} + c\tau_f^2 - c^3\tau_f^4 + \mathcal{O}(c^5\tau_f^6).
\end{equation}
\end{theorem}
\begin{proof}
Solving $\lambda^2 - \mathrm{Tr}(A)\lambda + \det(A) = 0$ gives Eq.~(2). Setting $\tau_s^{-1}\to 0$ yields $\lambda_{-,\infty} = \frac{1}{2}(\tau_f^{-1} + 2c - \sqrt{\tau_f^{-2} + 4c^2})$. Rationalizing $\lambda_{-,\infty}^{-1}$ using $(\tau_f^{-1} + 2c)^2 - (\tau_f^{-2} + 4c^2) = 4c\tau_f^{-1}$ gives $\tau_{\mathrm{eff},\infty} = \frac{\tau_f^{-1} + 2c + \sqrt{\tau_f^{-2} + 4c^2}}{2c\tau_f^{-1}} = \frac{1}{2c} + \tau_f + \sqrt{\frac{1}{4c^2} + \tau_f^2}$, proving Eq.~(3). Factoring out $\frac{1}{2c}$ and expanding $\sqrt{1 + 4c^2\tau_f^2} = 1 + 2c^2\tau_f^2 - 2c^4\tau_f^4 + \mathcal{O}(c^6\tau_f^6)$ proves Eq.~(4).
\end{proof}
At $\tau_f=4, \tau_s=300, c=0.06$, Theorem~1 gives exact finite-$\tau_s$ $\tau_{\mathrm{eff}} = 20.1967$ steps, exact $\tau_s\to\infty$ ceiling $\tau_{\mathrm{eff},\infty} = 21.5770$ steps (discrepancy vs.\ $1/\lambda_{-,\infty}$ $< 10^{-14}$), first-order $\tau_f + c^{-1} = 20.6667$, and second-order $\tau_f + c^{-1} + c\tau_f^2 = 21.6267$.

\subsection{Refractory-Saturated Consolidation (RSC): Exact Necessary \& Sufficient Condition}
Between hits separated by $\Delta = t_n - t_{n-1} > 0$, $u_f$ and $u_s$ decay exponentially with time constants $\tau_f, \tau_s > 0$, and upon hit $n$ with learning rate $\eta \in (0,1)$:
\begin{equation}
  u_f^{-}(t_n) = u_f(t_{n-1})e^{-\Delta/\tau_f}, \quad
  u_s^{-}(t_n) = u_s(t_{n-1})e^{-\Delta/\tau_s}, \quad
  u_s(t_n) = u_s^{-}(t_n) + \eta\big(1 - u_f^{-}(t_n)\big)\big(1 - u_s^{-}(t_n)\big), \quad
  u_f(t_n) = 1.
\end{equation}

\begin{theorem}[Closed-Form Trajectory, Sharp Threshold Condition, and $k=2$ Unimodality]
Under Eq.~(5) with $u_f(0)=u_s(0)=0$ and uniform spacing $\Delta > 0$, define $\beta(\Delta) = \eta(1 - e^{-\Delta/\tau_f}) \in (0,\eta)$ and $\alpha(\Delta) = e^{-\Delta/\tau_s}(1 - \beta(\Delta)) \in (0,1)$. After $k \ge 2$ hits:
\begin{equation}
  u_s(k;\Delta) = \eta\,\alpha(\Delta)^{k-1} + \beta(\Delta)\,\frac{1 - \alpha(\Delta)^{k-1}}{1 - \alpha(\Delta)}
  = \eta + \left(\frac{\beta(\Delta)}{1 - \alpha(\Delta)} - \eta\right)\big(1 - \alpha(\Delta)^{k-1}\big).
\end{equation}
Then:
(i) \textbf{Boundary Limits:} $\lim_{\Delta \to 0^+} u_s(k;\Delta) = \eta$ and $\lim_{\Delta \to \infty} u_s(k;\Delta) = \eta$ for all $k \ge 2$;
(ii) \textbf{Sharp Necessary and Sufficient Condition:} $u_s(k;\Delta) > \eta$ holds for all $\Delta \in (0,\infty)$ (and all $k \ge 2$) \textbf{if and only if}
\begin{equation}
  \tau_s \ge \frac{\tau_f}{1 - \eta},
\end{equation}
while the right-derivative $\partial_\Delta u_s(k; 0^+) > 0$ holds \textbf{if and only if} $\tau_s > \tau_f / (1-\eta)$;
(iii) \textbf{Analytical Strict Unimodality for $k=2$:} Whenever $\tau_s > \tau_f / (1-\eta)$, $u_s(2;\Delta)$ has a unique stationary point $\Delta^*(2) \in (0,\infty)$, strictly increasing on $(0, \Delta^*(2))$ and strictly decreasing on $(\Delta^*(2), \infty)$.
\end{theorem}
\begin{proof}
Affine induction from $u_s(t_1)=\eta$ yields Eq.~(6) and limits (i). For (ii), since $1 - \alpha(\Delta)^{k-1} > 0$ for all $\Delta > 0$, $u_s(k;\Delta) > \eta \iff h(\Delta) > 1$, where
\[
  h(\Delta) = (1-\eta)e^{\Delta(\tau_f^{-1}-\tau_s^{-1})} + \eta e^{-\Delta/\tau_s}.
\]
Here $h(0) = 1$, $h'(0) = (1-\eta)\tau_f^{-1} - \tau_s^{-1}$, and $h''(\Delta) = (1-\eta)(\tau_f^{-1}-\tau_s^{-1})^2 e^{\Delta(\tau_f^{-1}-\tau_s^{-1})} + \eta\tau_s^{-2}e^{-\Delta/\tau_s} > 0$ for all $\Delta \ge 0$. If $\tau_s \ge \tau_f/(1-\eta)$, then $h'(0) \ge 0$, so strict convexity implies $h'(\Delta) > 0$ and $h(\Delta) > h(0) = 1$ for all $\Delta > 0$. Conversely, if $\tau_s < \tau_f/(1-\eta)$, then $h'(0) < 0$, so $h(\Delta) < 1$ (and $u_s(k;\Delta) < \eta$) on an initial interval $(0,\Delta_0)$ (e.g., at $\tau_f=1, \tau_s=2, \eta=0.9, \Delta=0.01$, $u_s(2;0.01) = 0.8964 < 0.9$). For (iii), $\frac{1}{\eta}u_s'(2;\Delta) = e^{-\Delta/\tau_f}g(\Delta)$ with $g(\Delta) = \tau_f^{-1} - \eta(\tau_f^{-1}+\tau_s^{-1})e^{-\Delta/\tau_s} - (1-\eta)\tau_s^{-1}e^{\Delta(\tau_f^{-1}-\tau_s^{-1})}$. Since $g(0) = (1-\eta)\tau_f^{-1} - \tau_s^{-1} > 0$, $g(\infty) = -\infty$, and $g''(\Delta) < 0$ everywhere, $g(\Delta)=0$ admits a unique positive root $\Delta^*(2)$.
\end{proof}
Numerical checks at $\tau_f=12, \eta=0.22$ ($\tau_{\mathrm{crit}}=15.384615$) confirm the exact transition: at $\tau_s = \tau_{\mathrm{crit}} - 10^{-3}$, $u_s(5;\Delta)$ dips below $\eta$ (2 derivative sign changes), whereas at exact equality $\tau_s = \tau_{\mathrm{crit}}$, $\tau_{\mathrm{crit}}+10^{-4}$, and default $\tau_s=450$, $\partial_\Delta u_s(5;\Delta)$ has exactly 1 sign change ($\Delta^*(5)=32.17$ steps at $\tau_s=450$, Figure~\ref{fig:v41_theory}a).

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig1_v4_1_theory_and_stress.pdf}
  \caption{\textbf{Theorem~2 Band-Pass Trajectories and Complete 6-Scenario Adversarial Stress Suite.} (a) Exact closed-form $u_s(k;\Delta)$ for $k \in \{3,5,7\}$ under $\tau_f=12, \tau_s=450, \eta=0.22$. (b) All 6 dynamic stream stress scenarios (5 seeds), transparently showing both where Smooth RSC outperforms one-sided Hard Refractory Counting (B, D, E, F) and where first-order RSC degrades relative to Band-Pass Hard on medium-speed bursts (Scenario~C, $\Delta \in [8,18]$).}
  \label{fig:v41_theory}
\end{figure}

\section{Experimental Design, Strict Sparse Implementation, and Results}

\subsection{Strictly Masked Sparse Memory \& Dynamic Equal-Hit Benchmark}
To guarantee zero parameter drift on unselected sparse slots, we set $\texttt{weight\_decay}=0.0$, zero $\nabla \mathbf{V}_\ell$ plus Adam state buffers ($\texttt{exp\_avg}, \texttt{exp\_avg\_sq}$) on inactive slots, and restore inactive rows verbatim after each $\texttt{optimizer.step()}$. Startup unit tests confirm $0.0$ drift across both never-active and previously-active (momentum-bearing) slots.

We evaluate on a 2500-step dynamic equal-hit stream: 80 spaced core TriviaQA facts ($k=5, \Delta \sim \mathrm{Uniform}[45,105]$; first 32 designated Early-32), 80 rapid bursts ($k=5, \Delta \sim \mathrm{Uniform}[1,4]$), 80 stale over-long distractors ($k=5, \Delta \sim \mathrm{Uniform}[480,560]$), and 160 one-off distractors ($k=1$). Core retention is explicitly labeled \textbf{Seen-Core-80 / Seen-Early-32 Recall F1} using official SQuAD multiset Token F1 (\texttt{Counter}). General retention is measured on \textbf{NaturalQuestions-512 (max F1 across all gold aliases)} and \textbf{ARC-Easy-256 (length-normalized conditional sequence log-likelihood over full choice texts)}. Table~\ref{tab:v41_main}, Table~\ref{tab:v41_paired}, and Figure~\ref{fig:v41_llm} report all 20 runs and exact paired statistics.

\begin{table}[t]
\centering
\caption{\textbf{v4.1 Multi-Seed Dynamic Equal-Hit Evaluation ($k=5$ Spaced Core vs.\ $k=5$ Bursts + $k=5$ Stale Noise) with Strictly-Masked Sparse AdamW (Kaggle Tesla T4).} Core 1.5B arms report 3-seed $\text{mean}\pm\text{std}$ (Seeds 42, 101, 202). Pretrained init: \texttt{1.5B} NQ-512 $=0.1709$, ARC-SeqLL-256 $=0.6875$, Seen-Core-80 $=0.1083$; \texttt{3B} NQ-512 $=0.2162$, ARC-SeqLL-256 $=0.6992$, Seen-Core-80 $=0.1660$.}
\label{tab:v41_main}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{3.6pt}
\begin{tabular}{llccccccccc}
\toprule
Model & Pipeline \& Gate Variant & Gate P $\uparrow$ & Gate R $\uparrow$ & Gate F1 $\uparrow$ & Seen-Core-80 $\uparrow$ & Seen-Early-32 $\uparrow$ & NQ-512 $\uparrow$ & ARC-SeqLL $\uparrow$ & Grad $\downarrow$ & Time $\downarrow$ \\
\midrule
__ROWS_15B__
\midrule
__ROWS_3B__
\bottomrule
\end{tabular}%
}
\end{table}

\begin{table}[h]
\centering
\caption{\textbf{Exact Paired $t$-Tests on 3-Seed \texttt{Qwen2.5-1.5B} Seen-Core-80 F1 ($\mathrm{df}=2$, $t_{0.025,2}=4.3027$).}}
\label{tab:v41_paired}
\small
\begin{tabular}{lccccc}
\toprule
Paired Comparison (Seeds 42, 101, 202) & Mean Diff & $t$-stat ($\mathrm{df}=2$) & Exact $p$-value & Exact 95\% CI & Cohen's $d_z$ \\
\midrule
__PAIRED_ROWS__
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig2_v4_1_multiseed_llm.pdf}
  \caption{\textbf{v4.1 Multi-Seed LLM Results and Compute-Quality Trade-off.} (a) 3-seed \texttt{Qwen2.5-1.5B} Seen-Core-80 and Seen-Early-32 SQuAD Token F1 ($\pm 1\,\text{std}$). (b) Seen-Core-80 F1 vs.\ exact strictly masked AdamW optimizer steps across \texttt{Qwen2.5-1.5B} and \texttt{Qwen2.5-3B}.}
  \label{fig:v41_llm}
\end{figure}

\subsection{Exploratory Failure Analysis: Raw LLM Hidden-State Paraphrase Deduplication}
Replacing oracle \texttt{key\_id} matching with online cosine clustering over mean-pooled last-layer \texttt{Qwen2.5-1.5B} hidden states across 5 paraphrased templates per TriviaQA fact (60 core + 60 burst, 3 seeds) reveals a clear negative result: because raw decoder-only hidden states are severely anisotropic (pairwise cosines $>0.92$ across unrelated questions), all 120 distinct facts collapse into a single cluster across $\cos \in \{0.75, 0.80, 0.85, 0.90\}$. Evaluated with true observation-level \textbf{$B^3$ clustering metrics}, this yields \textbf{$B^3$ Precision $= 0.83\%$}, \textbf{$B^3$ Recall $= 100.0\%$}, and \textbf{$B^3$ F1 $= 1.65\%$}. We treat this as a negative exploratory finding establishing that oracle-free semantic deduplication requires a dedicated contrastive sentence encoder (e.g., BGE/E5) rather than raw decoder states.

\section{Discussion, Honest Boundaries, and Limitations}
Our audited v4.1 results establish three supported conclusions alongside three explicit boundaries:
\begin{enumerate}
  \item \textbf{One-Sided Refractory Counting Fails Under Stale Noise:} Without an upper decay $\tau_s$, Hard Refractory Counting ($W=15$) drops to $50.0\%$ gate precision on stale $k=5$ distractors, increasing optimizer steps by $42\%$ and trailing Smooth RSC by $-14.63$\,pp on 1.5B ($p=0.0217$, $d_z=3.86$) and $-3.97$\,pp on 3B.
  \item \textbf{Three-Way Gate/Replay Ablation:} Removing replay from RSC drops Seen-Core-80 by $-41.49$\,pp ($p=0.0243$), while pairing 30\% replay with a budget-matched Random Gate drops it by $-66.45$\,pp ($p=0.0004$), confirming that selective gating and sleep replay are both necessary (note: a fourth Random + 0\% Replay arm is deferred to future work).
  \item \textbf{Honest Comparison vs.\ Band-Pass Hard Window ($[15,300]$) \& Scenario~C Failure Boundary:} On uniform-gap LLM streams, two-sided Band-Pass Hard matches RSC statistically ($0.9265$ vs.\ $0.9339$, paired $p=0.6940$, 95\% CI $[-0.0624,+0.0771]$) and runs faster ($13.1$ vs.\ $15.8$\,min). Moreover, in our 6-scenario stress suite (Figure~\ref{fig:v41_theory}b), first-order RSC degrades to $57.1\%$ F1 on medium-speed bursts ($\Delta \in [8,18]$, Scenario~C; threshold-free PR-AUC $70.4\%$) vs.\ $87.3\%$ for Band-Pass Hard because a single-pole exponential refractory kernel rolls off more gradually than a step cliff. In Scenario~E (varying $k \in \{3,4,5,7\}$), RSC raises recall from $75.0\%$ to $97.0\%$ by admitting $k=3$ well-spaced facts, but at lower precision ($65.0\%$ vs.\ $100.0\%$, F1 $77.9\%$ vs.\ $85.7\%$). Thus, RSC is best positioned as a smooth, differentiable dynamical gate whose advantage over hard boxcar windows lies in continuous state integration rather than sharper binary cutoffs.
\end{enumerate}

\bibliographystyle{plainnat}
\bibliography{references}

\appendix
\section{Algorithm Pseudocode and Unified Configuration}
\begin{figure}[h]
\centering
\small
\begin{tabular}{p{0.96\linewidth}}
\toprule
\textbf{Algorithm 1:} Refractory-Saturated Consolidation (RSC) + Strictly Masked Sleep-Interleaved Sparse Memory \\
\midrule
\textbf{Require:} Frozen LLM $\mathcal{M}$ with sparse memory layers $\{(\mathbf{K}_\ell, \mathbf{V}_\ell)\}$ at layers $L/2, 3L/4$ ($M=2048$, top-$k=8$, residual scale $\gamma=0.25$); background counts $b_m$; episodic buffer $\mathcal{B}\leftarrow\emptyset$; consolidated archive $\mathcal{A}\leftarrow\emptyset$; sleep period $P=50$; replay ratio $\rho=0.30$; RSC parameters $(\tau_f=12, \tau_s=450, \eta=0.22, \theta_{\mathrm{cons}}=0.45)$. \\
\textbf{1:} \textbf{for} step $t = 1, \dots, T$ ($T=2500$) \textbf{do} \\
\textbf{2:} \quad \textbf{for each} $e \in \mathcal{B}$ \textbf{do} $e.u_f \leftarrow e.u_f e^{-1/\tau_f}$; $e.u_s \leftarrow e.u_s e^{-1/\tau_s}$. \\
\textbf{3:} \quad \textbf{for each} incoming observation $(id, q, a)$ at step $t$ \textbf{do} \\
\textbf{4:} \qquad \textbf{if} $id \notin \mathcal{A}$ \textbf{then} $e.u_s \leftarrow e.u_s + \eta(1 - e.u_f)(1 - e.u_s)$; $e.u_f \leftarrow 1$; if $e.u_s \ge \theta_{\mathrm{cons}}$ set $e.\text{ready}\leftarrow\text{True}$. \\
\textbf{5:} \quad \textbf{if} $t \bmod P = 0$ \textbf{then} \\
\textbf{6:} \qquad $\mathcal{C}_{\mathrm{new}} \leftarrow \{e \in \mathcal{B} : e.\text{ready}\}$; move $\mathcal{C}_{\mathrm{new}}$ to $\mathcal{A}$; prune $\{e \in \mathcal{B} : e.u_f, e.u_s < 0.015\}$. \\
\textbf{7:} \qquad \textbf{if} $\mathcal{C}_{\mathrm{new}} \neq \emptyset$ \textbf{then} sample $\mathcal{C}_{\mathrm{rep}} \subset \mathcal{A}\setminus\mathcal{C}_{\mathrm{new}}$ of size $\max(4, \lfloor \rho|\mathcal{A}\setminus\mathcal{C}_{\mathrm{new}}|\rfloor)$; $\mathcal{S}\leftarrow\text{Shuffle}(\mathcal{C}_{\mathrm{new}} \cup \mathcal{C}_{\mathrm{rep}})$. \\
\textbf{8:} \qquad For each mini-batch of 16 in $\mathcal{S}$, select top-$65\%$ TF-IDF slots ($f_m/b_m^{1.15}$) over \texttt{Answer:}-span hidden states and run $S_{\mathrm{sleep}}=18$ \textbf{strictly masked} AdamW steps ($\texttt{weight\_decay}=0$, zeroing inactive $\nabla\mathbf{V}_\ell, \texttt{exp\_avg}, \texttt{exp\_avg\_sq}$ and restoring inactive rows). \\
\textbf{9:} \quad \textbf{if} $t = T$ and $\rho > 0$ and $\mathcal{A} \neq \emptyset$ \textbf{then} run a final $S_{\mathrm{final}}=12$-step strictly masked archive sweep over $\text{Shuffle}(\mathcal{A})$. \\
\textbf{10:} \textbf{end for} \\
\bottomrule
\end{tabular}
\end{figure}
All hyperparameters match \texttt{config/v4\_config.json}: memory lr $1.4\times 10^{-2}$ (1.5B) / $1.6\times 10^{-2}$ (3B); LoRA $r=16, \alpha=32$ on \texttt{q\_proj, v\_proj, down\_proj}, lr $=3\times 10^{-5}$, $\texttt{weight\_decay}=0.0$.
\end{document}
"""

tex = TEX_V41.replace("__ROWS_15B__", rows_15b).replace("__ROWS_3B__", rows_3b).replace("__PAIRED_ROWS__", paired_rows)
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
print("COMPILED V4.1 PDF SIZE:", OUT_PDF.stat().st_size)

# ---------------- Build Self-Contained v4.1 Audit Package ZIP ----------------
os.chdir(ROOT)
csv_path = ROOT / "kaggle_out_v4" / "v4_results.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    w.writeheader()
    w.writerows(results)

reqs = f"""torch=={meta_data.get('torch', '2.11.0+cu130')}
transformers=={meta_data.get('transformers', '5.20.2')}
datasets=={meta_data.get('datasets', '4.8.5')}
numpy=={meta_data.get('numpy', '2.1.3')}
matplotlib>=3.8.0
"""
(ROOT / "kaggle_out_v4" / "requirements.txt").write_text(reqs, encoding="utf-8")

readme_v41 = """# v4.1 Self-Contained Reproducible Audit Package
All scripts in `scripts/` use relative paths (`Path(__file__).resolve().parent.parent`) and read directly from `config/v4_config.json`.
To re-verify Theorem 1, Theorem 2 (including exact critical equality), exact df=2 paired t-tests, 6-scenario PR-AUC, and B^3 dedup metrics:
    python3 scripts/verify_v4_1_theory_and_stress.py
To re-run the strict sparse AdamW and SQuAD F1 unit tests (requires PyTorch):
    python3 scripts/test_v4_sparse_adamw_and_metrics.py
"""

pack_list = [
    ("config/v4_config.json", ROOT / "config" / "v4_config.json"),
    ("requirements.txt", ROOT / "kaggle_out_v4" / "requirements.txt"),
    ("kaggle_run/h1_1_kaggle_run.py", ROOT / "kaggle_run" / "h1_1_kaggle_run.py"),
    ("scripts/check_v4_kaggle.py", ROOT / "scripts" / "check_v4_kaggle.py"),
    ("scripts/verify_v4_theorem2_and_stress.py", ROOT / "scripts" / "verify_v4_theorem2_and_stress.py"),
    ("scripts/verify_v4_1_theory_and_stress.py", ROOT / "scripts" / "verify_v4_1_theory_and_stress.py"),
    ("scripts/test_v4_sparse_adamw_and_metrics.py", ROOT / "scripts" / "test_v4_sparse_adamw_and_metrics.py"),
    ("scripts/build_v4_1_final.py", ROOT / "scripts" / "build_v4_1_final.py"),
    ("kaggle_out_v4/v4_results.json", ROOT / "kaggle_out_v4" / "v4_results.json"),
    ("kaggle_out_v4/v4_results.csv", ROOT / "kaggle_out_v4" / "v4_results.csv"),
    ("kaggle_out_v4/v4_dedup_real_llm.json", ROOT / "kaggle_out_v4" / "v4_dedup_real_llm.json"),
    ("kaggle_out_v4/v4_metadata.json", ROOT / "kaggle_out_v4" / "v4_metadata.json"),
    ("data/v4_theorem2_and_stress_5seed.json", ROOT / "data" / "v4_theorem2_and_stress_5seed.json"),
    ("data/v4_1_audit_fixes.json", ROOT / "data" / "v4_1_audit_fixes.json"),
    ("kaggle_out_v4/h1-1-rectified-benna-fusi-sparse-memory-llm.log", ROOT / "kaggle_out_v4" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("paper/main.tex", ROOT / "paper" / "main.tex"),
    ("paper/references.bib", ROOT / "paper" / "references.bib"),
    ("paper/figures/fig1_v4_1_theory_and_stress.pdf", ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.pdf"),
    ("paper/figures/fig2_v4_1_multiseed_llm.pdf", ROOT / "paper" / "figures" / "fig2_v4_1_multiseed_llm.pdf"),
    ("paper/rectified-consolidation-dual-memory-llm-v4.1.pdf", OUT_PDF),
]

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_AUDIT.md", readme_v41)
    for arc, src in pack_list:
        if src.exists():
            zf.write(src, arc)

print("V4.1 AUDIT ZIP CREATED:", OUT_ZIP, OUT_ZIP.stat().st_size)
subprocess.run(["git", "add", "."], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(paper): v4.1 fix Theorem 1/2 math, plot all 6 stress scenarios incl C, add exact paired t-tests, B3 dedup metrics, Algorithm 1, and relative paths"], check=False)
print("V4.1 FINALIZED AND COMMITTED")
