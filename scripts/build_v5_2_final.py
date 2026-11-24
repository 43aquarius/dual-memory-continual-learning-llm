"""
v5.2 Complete Unified Single-Codebase Manuscript & Self-Contained Audit Package Builder:
  - Integrates the unified v5.2 21-run single-codebase suite (7 arms x 3 independent TriviaQA
    fact subsets, Seeds 42/101/202) cleanly separated from the v5.0 29-run dual-scale 1.5B/3B
    & 2x2 Gate x Replay factorial table (ZERO version mixing!).
  - Computes exact df=2 paired t-tests & Holm step-down adjusted p-values for v5.2.
  - Plots Figure 3 with 3-seed mean ± std shaded retention bands across t = [600, 1100, 1600, 2100, 2500].
  - Compiles rectified-consolidation-dual-memory-llm-v5.2.pdf and packages v5.2-audit-package.zip.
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
OUT_PDF = OUT_DIR / "rectified-consolidation-dual-memory-llm-v5.2.pdf"
OUT_ZIP = OUT_DIR / "v5.2-audit-package.zip"

os.chdir(ROOT)
v52_runs = json.loads((ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json").read_text(encoding="utf-8"))
v52_meta = json.loads((ROOT / "kaggle_out_v5_2" / "v5_2_metadata.json").read_text(encoding="utf-8"))
v5_merged = json.loads((ROOT / "kaggle_out_v5" / "v5_merged_29_results.json").read_text(encoding="utf-8"))
stats_v5 = json.loads((ROOT / "data" / "v5_paired_and_2x2_stats.json").read_text(encoding="utf-8"))

grouped_v52 = {}
for r in v52_runs:
    grouped_v52.setdefault(r["arm"], []).append(r)

grouped_v50 = {}
for r in v5_merged:
    grouped_v50.setdefault((r["model_tag"], r["arm"]), []).append(r)


def agg(runs, field):
    vals = [float(r[field]) for r in runs if r.get(field) is not None]
    if not vals:
        return 0.0, 0.0
    return float(np.mean(vals)), (float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)


T_CRIT_DF2 = 4.3026527299


def two_sided_p_df2(t_abs: float) -> float:
    return 1.0 - t_abs / math.sqrt(2.0 + t_abs * t_abs)


def paired_t_df2(runs_a, runs_b, field="seen_core_final"):
    by_a = {r["seed"]: float(r[field]) for r in runs_a}
    by_b = {r["seed"]: float(r[field]) for r in runs_b}
    seeds = sorted(set(by_a) & set(by_b))
    diffs = [by_a[s] - by_b[s] for s in seeds]
    md = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(len(diffs))
    t_stat = md / se if se > 1e-12 else float("inf")
    p_val = two_sided_p_df2(abs(t_stat)) if math.isfinite(t_stat) else 0.0
    return {
        "diffs": [round(d, 4) for d in diffs],
        "mean_diff": round(md, 4),
        "t_stat": round(t_stat, 2),
        "p_val": round(p_val, 4),
        "ci_lo": round(md - T_CRIT_DF2 * se, 4),
        "ci_hi": round(md + T_CRIT_DF2 * se, 4),
        "dz": round(md / sd, 2) if sd > 1e-12 else 0.0,
    }


def paired_t_midstream(runs_a, runs_b, step_idx=1):
    """Paired t-test on Early-Cohort F1 at t=1100 (step_idx=1)."""
    by_a = {r["seed"]: float(r["retention_curve"][step_idx]["early_f1"]) for r in runs_a}
    by_b = {r["seed"]: float(r["retention_curve"][step_idx]["early_f1"]) for r in runs_b}
    seeds = sorted(set(by_a) & set(by_b))
    diffs = [by_a[s] - by_b[s] for s in seeds]
    md = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(len(diffs))
    t_stat = md / se if se > 1e-12 else float("inf")
    p_val = two_sided_p_df2(abs(t_stat)) if math.isfinite(t_stat) else 0.0
    return {
        "diffs": [round(d, 4) for d in diffs],
        "mean_diff": round(md, 4),
        "t_stat": round(t_stat, 2),
        "p_val": round(p_val, 4),
        "ci_lo": round(md - T_CRIT_DF2 * se, 4),
        "ci_hi": round(md + T_CRIT_DF2 * se, 4),
        "dz": round(md / sd, 2) if sd > 1e-12 else 0.0,
    }


v52_stats = {
    "core_rsc_full_vs_no_replay": paired_t_df2(grouped_v52["rsc_full"], grouped_v52["rsc_no_replay"]),
    "core_rsc_sweep_vs_no_replay": paired_t_df2(grouped_v52["rsc_sweep_only"], grouped_v52["rsc_no_replay"]),
    "midstream_t1100_periodic_vs_sweep": paired_t_midstream(grouped_v52["rsc_periodic_only"], grouped_v52["rsc_sweep_only"], 1),
    "core_rsc_full_vs_bandpass": paired_t_df2(grouped_v52["rsc_full"], grouped_v52["bandpass_full"]),
    "core_rsc_full_vs_hard_ref": paired_t_df2(grouped_v52["rsc_full"], grouped_v52["hard_ref_full"]),
    "nq_rsc_sweep_vs_hard_ref": paired_t_df2(grouped_v52["rsc_sweep_only"], grouped_v52["hard_ref_full"], "nq_final"),
}
(ROOT / "data" / "v5_2_unified_paired_stats.json").write_text(json.dumps(v52_stats, indent=2), encoding="utf-8")
print("=== V5.2 UNIFIED PAIRED STATS ===")
print(json.dumps(v52_stats, indent=2))

# ---------------- Figure 3 (3-Seed Shaded Retention Curves & Unified Replay 2x2) ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "legend.fontsize": 6.4,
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
CORAL, TEAL, NAVY, GRAY = "#E76F51", "#2A9D8F", "#264653", "#64748B"

fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(10.2, 3.75), gridspec_kw={"wspace": 0.28})

steps_x = [600, 1100, 1600, 2100, 2500]
curve_arms = [
    ("rsc_full",          "RSC + Per. + Sweep (3s)", CORAL, "-",  "o"),
    ("rsc_periodic_only", "RSC + Periodic 30% Only (3s)", "#F4A261", "--", "s"),
    ("bandpass_full",     "Band-Pass Hard [15,300] (3s)", TEAL, "-.", "^"),
    ("hard_ref_full",     "Hard Ref. W=15 (+71% steps)", NAVY, "--", "D"),
    ("rsc_sweep_only",    "RSC + Final Sweep Only (3s)", "#10B981", ":", "v"),
    ("rsc_no_replay",     "RSC No-Replay (0%, 3s)", GRAY, "-.", "x"),
]

for arm_k, lbl, col, ls, mk in curve_arms:
    runs = grouped_v52[arm_k]
    mat = np.array([[pt["early_f1"] for pt in r["retention_curve"]] for r in runs])
    mean_y = np.mean(mat, axis=0)
    std_y = np.std(mat, axis=0, ddof=1)
    ax3a.plot(steps_x, mean_y, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.85, label=lbl)
    ax3a.fill_between(steps_x, np.clip(mean_y - std_y, 0, 1), np.clip(mean_y + std_y, 0, 1), color=col, alpha=0.11)

ax3a.set_title("(a) 3-Seed Early-Cohort Retention (Independent Fact Sets)", pad=10)
ax3a.set_xlabel("Stream Step t (Post-Consolidation Checkpoints)")
ax3a.set_ylabel("Early-Cohort (0..31) SQuAD Token F1")
ax3a.set_xticks(steps_x)
ax3a.set_ylim(0.25, 1.04)
ax3a.legend(loc="lower right", fontsize=6.2)

bar_specs = [
    ("No Replay\n(438 st)",    "rsc_no_replay",     GRAY),
    ("Sweep Only\n(498 st)",   "rsc_sweep_only",    "#10B981"),
    ("Periodic\n(690 st)",     "rsc_periodic_only", "#F4A261"),
    ("RSC Full\n(750 st)",     "rsc_full",          CORAL),
    ("BandPass\n(774 st)",     "bandpass_full",     TEAL),
    ("Hard W=15\n(1284 st)",   "hard_ref_full",     NAVY),
]
xb = np.arange(len(bar_specs))
wb = 0.36
cm_b = [agg(grouped_v52[k], "seen_core_final")[0] for _, k, _ in bar_specs]
cs_b = [agg(grouped_v52[k], "seen_core_final")[1] for _, k, _ in bar_specs]
em_b = [agg(grouped_v52[k], "seen_early_final")[0] for _, k, _ in bar_specs]
es_b = [agg(grouped_v52[k], "seen_early_final")[1] for _, k, _ in bar_specs]

bb1 = ax3b.bar(xb - wb/2, cm_b, wb, yerr=cs_b, capsize=2.5, color=[c for _, _, c in bar_specs], label="Seen Core-80 F1")
bb2 = ax3b.bar(xb + wb/2, em_b, wb, yerr=es_b, capsize=2.5, color="#CBD5E1", hatch="//", edgecolor="#334155", linewidth=0.5, label="Seen Early-32 F1")
for bar, v, sd in zip(bb1, cm_b, cs_b):
    ax3b.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.8, fontweight="bold")

ax3b.set_title("(b) Unified v5.2 3-Seed Final Recall & Grad Budget", pad=10)
ax3b.set_xticks(xb); ax3b.set_xticklabels([l for l, _, _ in bar_specs], fontsize=7.0)
ax3b.set_ylabel("Official SQuAD Multiset Token F1"); ax3b.set_ylim(0.0, 1.15)
ax3b.legend(loc="upper left", fontsize=6.8)

(ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v5_2_unified_curves.pdf")
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v5_2_unified_curves.png", dpi=300)
plt.close(fig3)
print("FIGURE 3 V5.2 GENERATED OK")


def fmt_v52_row(arm_key, display_name, bold=False):
    runs = grouped_v52[arm_key]
    gf1, _ = agg(runs, "gate_f1_pure")
    cm, cs = agg(runs, "seen_core_final")
    em, es = agg(runs, "seen_early_final")
    bm, bs = agg(runs, "bwt_early_600_to_2500")
    dm, ds = agg(runs, "peak_to_final_early_drop")
    nm, ns = agg(runs, "nq_final")
    am, as_ = agg(runs, "arc_final")
    gm, _ = agg(runs, "grad_steps")
    tm, _ = agg(runs, "wall_min")
    c_s = f"\\textbf{{{cm:.4f}$\\pm${cs:.4f}}}" if bold else f"{cm:.4f}$\\pm${cs:.4f}"
    e_s = f"\\textbf{{{em:.4f}$\\pm${es:.4f}}}" if bold else f"{em:.4f}$\\pm${es:.4f}"
    return (
        f"{display_name} & {gf1*100:.1f}\\% & {c_s} & {e_s} & "
        f"${bm:+.4f}\\pm{bs:.4f}$ & {dm:.4f} & {nm:.4f}$\\pm${ns:.4f} & {am:.4f} & {int(round(gm))} & {tm:.1f}m \\\\"
    )


rows_v52 = "\n".join([
    fmt_v52_row("rsc_no_replay",     "RSC + No Replay (0\\%, No Sweep)"),
    fmt_v52_row("rsc_sweep_only",    "RSC + Final 12-Step Sweep Only", bold=True),
    fmt_v52_row("rsc_periodic_only", "RSC + Periodic 30\\% Replay Only"),
    fmt_v52_row("rsc_full",          "\\textbf{RSC + Periodic 30\\% + Final Sweep (Ours)}", bold=True),
    fmt_v52_row("bge_e2e_rsc_full",  "E2E Oracle-Free BGE ($\\cos\\ge 0.88$) + RSC Full"),
    fmt_v52_row("bandpass_full",     "Band-Pass Hard ($[15,300]$) + Per.\\ + Sweep"),
    fmt_v52_row("hard_ref_full",     "Hard Refractory ($W=15$) + Per.\\ + Sweep$^*$"),
])

# Compute Holm correction for v5.2 6 paired tests
v52_test_list = [
    ("Mid-Stream $t=1100$: Periodic Replay vs.\\ Sweep Only", v52_stats["midstream_t1100_periodic_vs_sweep"]),
    ("Final Core: RSC Sweep Only vs.\\ No Replay",            v52_stats["core_rsc_sweep_vs_no_replay"]),
    ("Final Core: RSC Full vs.\\ No Replay",                  v52_stats["core_rsc_full_vs_no_replay"]),
    ("NQ-512: RSC Sweep Only vs.\\ Hard Refractory",          v52_stats["nq_rsc_sweep_vs_hard_ref"]),
    ("Final Core: RSC Full vs.\\ Hard Refractory (+71\\% st.)", v52_stats["core_rsc_full_vs_hard_ref"]),
    ("Final Core: RSC Full vs.\\ Band-Pass Hard ($[15,300]$)", v52_stats["core_rsc_full_vs_bandpass"]),
]
idx_sorted = sorted(enumerate(v52_test_list), key=lambda x: x[1][1]["p_val"])
m_t = len(v52_test_list)
holm_v52 = [0.0] * m_t
rmax = 0.0
for rk, (oi, (_, obj)) in enumerate(idx_sorted):
    rmax = max(rmax, min(1.0, obj["p_val"] * (m_t - rk)))
    holm_v52[oi] = round(rmax, 4)

paired_v52_rows = "\n".join([
    f"{lbl} & ${obj['mean_diff']:+.4f}$ & {obj['t_stat']:.2f} & {obj['p_val']:.4f} & {holm_v52[i]:.4f} & $[{obj['ci_lo']:+.4f}, {obj['ci_hi']:+.4f}]$ & {obj['dz']:.2f} \\\\"
    for i, (lbl, obj) in enumerate(v52_test_list)
])

# Format v5.0 Dual-Scale 2x2 Reference Table (strictly labeled as Suite A: Fixed-Fact-Set Dual-Scale)
def fmt_v50_row(mtag, arm_key, name, bold=False):
    runs = grouped_v50[(mtag, arm_key)]
    cm, cs = agg(runs, "seen_core_final")
    em, es = agg(runs, "seen_early_final")
    nm, ns = agg(runs, "nq_final")
    gm, _ = agg(runs, "grad_steps")
    c_s = f"\\textbf{{{cm:.4f}$\\pm${cs:.4f}}}" if bold else f"{cm:.4f}$\\pm${cs:.4f}"
    return f"{mtag} (3s) & {name} & {c_s} & {em:.4f}$\\pm${es:.4f} & {nm:.4f}$\\pm${ns:.4f} & {int(round(gm))} \\\\"

rows_v50_ref = "\n".join([
    fmt_v50_row("1.5B", "sleep_random_no_replay", "Random Gate + 0\\% Replay (No Sweep)"),
    fmt_v50_row("1.5B", "sleep_random_gate",      "Random Gate + Full Replay (30\\% Per.\\ + Sweep)"),
    fmt_v50_row("1.5B", "sleep_rsc_no_replay",    "Smooth RSC + 0\\% Replay (No Sweep)"),
    fmt_v50_row("1.5B", "sleep_rsc_gate",         "\\textbf{Smooth RSC + Full Replay (30\\% Per.\\ + Sweep)}", bold=True),
    "\\midrule",
    fmt_v50_row("3B",   "sleep_hard_ref_count",   "Hard Refractory ($W=15$) + Full Replay"),
    fmt_v50_row("3B",   "sleep_bandpass_hard",    "Band-Pass Hard ($[15,300]$) + Full Replay"),
    fmt_v50_row("3B",   "sleep_rsc_gate",         "\\textbf{Smooth RSC + Full Replay}", bold=True),
])

TEX_V52 = r"""\documentclass[11pt]{article}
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

\title{\textbf{Dual-Memory Continual Learning for Large Language Models via\\ Band-Pass Synaptic Consolidation and Sleep-Interleaved Sparse Memory}}

\author{
  Anonymous Authors \\
  {\small Manuscript v5.2 --- Unified Single-Codebase Cross-Fact-Subset Verification, 3-Seed Retention Curves \& Full Audit}
}

\date{}

\begin{document}
\maketitle

\begin{abstract}
Continual learning in deployed large language models (LLMs) requires a coordinated dual-memory architecture that buffers incoming episodes, filters short-burst repetitions and stale noise, consolidates persistent facts into strictly masked sparse parametric memory ($\text{max inactive slot drift} = 0.0$), and rehearses consolidated knowledge via offline sleep replay. First, we establish exact spectral and convexity guarantees for temporal consolidation gates: symmetric diffusive Benna-Fusi threshold gating is limited to an autonomous slow-mode ceiling $\tau_{\mathrm{eff},\infty} = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}} = 21.5770$ steps ($20.1967$ at $\tau_s=300$, Theorem~1), whereas \textbf{Refractory-Saturated Consolidation (RSC)} satisfies $u_s(k;\Delta) > \eta$ for all $\Delta > 0$ and $k \ge 2$ \emph{if and only if} $\tau_s \ge \tau_f / (1-\eta)$ (Theorem~2). Second, on a fixed-fact-set dual-scale benchmark (\textbf{Suite~A}, 29 runs across \texttt{Qwen2.5-1.5B} and \texttt{Qwen2.5-3B}), a complete $2\times 2$ Gate $\times$ Replay factorial establishes a super-additive $+38.23$\,pp synergy between selective gating and full sleep replay ($p=0.0051, p_{\mathrm{Holm}}=0.0306$). Third, to eliminate version mixing and test generalization across distinct fact populations, we execute a \textbf{single-codebase unified verification suite} (\textbf{Suite~B}, 21 runs on \texttt{Qwen2.5-1.5B}) where each of 3 seeds draws an \emph{independent} TriviaQA fact subset and tracks post-consolidation Early-cohort retention across $t \in \{600, 1100, 1600, 2100, 2500\}$. Suite~B reveals three sharp empirical insights: (i) \textbf{periodic 30\% interleaved sleep replay is essential for live mid-stream retention}, outperforming final-sweep-only consolidation by $+41.27$\,pp Early-cohort F1 at $t=1100$ ($0.909$ vs.\ $0.497$, $t=30.27, p=0.0011, p_{\mathrm{Holm}}=0.0066$), whereas final sweep alone is optimal for end-of-stream compute efficiency ($0.8079$ Core F1 and $0.1944$ NQ-512 in $498$ steps); (ii) \textbf{unmatched replay-trigger budgets confound naive gate comparisons}: when stale false positives trigger extra sleep cycles in one-sided Hard Refractory Counting ($W=15$), it executes $+71\%$ more AdamW updates ($1284$ vs.\ $750$, $29.2$ vs.\ $18.2$\,min), inflating final Core F1 ($0.8393$ vs.\ $0.7809$) despite $50.0\%$ gate precision; and (iii) online \texttt{BAAI/bge-small-en-v1.5} clustering ($\cos \ge 0.88$) achieves $99.98\%$ $B^3$ F1 and $100.0\%$ pure-cluster Fact-ID Gate F1 across all 3 independent fact subsets.
\end{abstract}

\section{Introduction: A Four-Layer Dual-Memory Continual Learning System}
Large language models deployed in long-horizon environments face a continual stability-plasticity trade-off: interaction streams mix durable facts recurring across distinct sessions with rapid within-session bursts and over-long stale noise \citep{memory2026survey,agentcl2026survey}. Complementary Learning Systems (CLS) theory \citep{mcclelland1995cls} posits that biological brains solve this via coupled fast episodic buffering and slow neocortical consolidation during offline sleep replay.

Existing LLM continual learning methods either retain all episodes externally \citep{das2024larimar,sea2026dualmemory,pattichis2026memini} or update parameters on every observation via regularization \citep{kirkpatrick2017ewc}, experience replay \citep{rolnick2019clear}, LoRA/I-LoRA \citep{hu2022lora,ren2024ilora}, neural memory \citep{wang2024memoryllm,wang2025mplus,behrouz2024titans}, or TF-IDF sparse memory finetuning \citep{lin2025sparse}. We unify episodic temporal filtering and parametric sparse retention into a four-layer \textbf{Dual-Memory Continual Learning System}: (1) a fast episodic buffer $\mathcal{B}$ with optional \texttt{BAAI/bge-small-en-v1.5} online paraphrase clustering, (2) an \textbf{RSC} band-pass temporal consolidation gate (Theorems~1--2), (3) parameter-level \textbf{strictly masked sparse key-value memory} at layers $L/2$ and $3L/4$ ($\text{weight\_decay}=0$, zeroed inactive gradients and Adam moments, verbatim inactive-row restoration; verified $0.0$ inactive drift), and (4) \textbf{sleep-interleaved archive replay}.

\section{Theoretical Analysis: Diffusive Ceiling \& Exact Band-Pass Conditions}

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

\begin{theorem}[Exact Autonomous Eigenvalues and Asymptotic Ceiling]
During $I(t)=0$, Eq.~(1) admits two strictly negative real eigenvalues $-\lambda_+ < -\lambda_- < 0$ with $\lambda_- = \frac{1}{2}\big(\tau_f^{-1} + \tau_s^{-1} + 2c - \sqrt{(\tau_f^{-1} - \tau_s^{-1})^2 + 4c^2}\big)$ and $\tau_{\mathrm{eff}} = \lambda_-^{-1}$. As $\tau_s \to \infty$, $\tau_{\mathrm{eff},\infty}(\tau_f,c) = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}} = \tau_f + c^{-1} + c\tau_f^2 - c^3\tau_f^4 + \mathcal{O}(c^5\tau_f^6)$.
\end{theorem}
\begin{proof}
Solving $\lambda^2 - \mathrm{Tr}(A)\lambda + \det(A) = 0$, letting $\tau_s^{-1}\to 0$, and rationalizing $\lambda_{-,\infty}^{-1}$ using $(\tau_f^{-1} + 2c)^2 - (\tau_f^{-2} + 4c^2) = 4c\tau_f^{-1}$ yields $\tau_{\mathrm{eff},\infty}$; expanding $\sqrt{1 + 4c^2\tau_f^2}$ yields the Taylor series. At $\tau_f=4, \tau_s=300, c=0.06$, exact $\tau_{\mathrm{eff}}=20.1967$ and $\tau_{\mathrm{eff},\infty}=21.5770$ steps.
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
Then: (i) $\lim_{\Delta \to 0^+} u_s(k;\Delta) = \lim_{\Delta \to \infty} u_s(k;\Delta) = \eta$; (ii) $u_s(k;\Delta) > \eta$ holds for all $\Delta \in (0,\infty)$ (and all $k \ge 2$) \textbf{if and only if} $\tau_s \ge \tau_f / (1 - \eta)$, while $\partial_\Delta u_s(k; 0^+) > 0$ iff $\tau_s > \tau_f / (1-\eta)$; and (iii) whenever $\tau_s > \tau_f / (1-\eta)$, $u_s(2;\Delta)$ has a unique positive maximum $\Delta^*(2)$ (with general $k \ge 3$ unimodality verified numerically across 192 parameter tuples).
\end{theorem}
\begin{proof}
Since $1 - \alpha(\Delta)^{k-1} > 0$, $u_s(k;\Delta) > \eta \iff h(\Delta) > 1$ where $h(\Delta) = (1-\eta)e^{\Delta(\tau_f^{-1}-\tau_s^{-1})} + \eta e^{-\Delta/\tau_s}$. Strict convexity $h''(\Delta) > 0$ with $h(0)=1$ implies $h(\Delta) > 1$ on $(0,\infty)$ iff $h'(0) = (1-\eta)\tau_f^{-1} - \tau_s^{-1} \ge 0$. For $k=2$, $\frac{1}{\eta}u_s'(2;\Delta) = e^{-\Delta/\tau_f}g(\Delta)$ where $g$ is strictly concave with $g(0)>0$ and $g(\infty)=-\infty$, giving a unique root $\Delta^*(2)$.
\end{proof}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig1_v4_1_theory_and_stress.pdf}
  \caption{\textbf{Theorem~2 Band-Pass Trajectories and Complete 6-Scenario Gate Stress Suite.} (a) Exact $u_s(k;\Delta)$ for $k \in \{3,5,7\}$. (b) All 6 dynamic stream regimes (5 seeds), transparently showing RSC's gains over one-sided Hard Refractory Counting (B, D, E, F) and its medium-burst failure boundary (Scenario~C, $\Delta \in [8,18]$).}
  \label{fig:v52_theory}
\end{figure}

\section{Experiments: Suite A (Dual-Scale 2$\times$2 Synergy) \& Suite B (Unified Single-Codebase Verification)}

To guarantee zero cross-version mixing, we strictly separate our two experimental suites:
\textbf{Suite~A (29 runs, Fixed 80-Fact Subset across 1.5B and 3B)} establishes the complete $2\times 2$ Gate $\times$ Replay factorial and 3B scaling (Table~\ref{tab:v52_suiteA}), while \textbf{Suite~B (21 runs, Single Unified \texttt{v5.2} Codebase on 1.5B)} evaluates 7 arms across 3 \emph{independent} random TriviaQA fact subsets (Seeds 42, 101, 202; indices archived in \texttt{v5\_2\_metadata.json}) with full 3-seed post-consolidation retention curves at $t \in \{600, 1100, 1600, 2100, 2500\}$ (Tables~\ref{tab:v52_suiteB}--\ref{tab:v52_paired}, Figure~\ref{fig:v52_curves}). Because all 32 Early-cohort facts complete their 5th hit by $t \le 539$ and graduate by $t \le 550 < 600$, $\mathrm{BWT}_{\mathrm{early}} = F_{\mathrm{early}}(2500) - F_{\mathrm{early}}(600)$ measures true post-consolidation Backward Transfer, reported alongside Peak-to-Final Retention Drop ($\max_t F_{\mathrm{early}}(t) - F_{\mathrm{early}}(2500)$). All runs use official SQuAD multiset Token F1, multi-alias NaturalQuestions-512, and sequence log-likelihood ARC-Easy-256.

\begin{table}[t]
\centering
\caption{\textbf{Suite~A (Fixed-Fact-Set Dual-Scale Benchmark, 3 Seeds on Both 1.5B and 3B):} Full $2\times 2$ Gate $\times$ Replay Factorial on \texttt{Qwen2.5-1.5B} ($+38.23$\,pp super-additive synergy, $t=13.99, p=0.0051, p_{\mathrm{Holm}}=0.0306$) and 3-Seed \texttt{Qwen2.5-3B} Scaling.}
\label{tab:v52_suiteA}
\small
\begin{tabular}{llcccc}
\toprule
Model & Suite~A Variant (Fixed 80-Fact Set) & Seen-Core-80 $\uparrow$ & Seen-Early-32 $\uparrow$ & NQ-512 $\uparrow$ & Grad $\downarrow$ \\
\midrule
__ROWS_V50_REF__
\bottomrule
\end{tabular}
\end{table}

\begin{table}[t]
\centering
\caption{\textbf{Suite~B (Unified Single-Codebase \texttt{v5.2} Cross-Fact-Subset Verification on \texttt{Qwen2.5-1.5B}, 7 Arms $\times$ 3 Independent Fact Subsets = 21 Runs):} All arms execute identical \texttt{v5.2} code with 3-seed post-consolidation curves ($t=600..2500$). $^*$Note: \texttt{Hard Refractory (W=15)} triggers extra sleep cycles from 80 stale false positives ($50\%$ precision), inadvertently receiving $+71\%$ more AdamW replay steps ($1284$ vs.\ $750$).}
\label{tab:v52_suiteB}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{lccccccccc}
\toprule
Suite~B Unified Arm (3 Independent Fact Sets) & Pure Gate F1 & Seen-Core-80 $\uparrow$ & Seen-Early-32 $\uparrow$ & $\mathrm{BWT}_{600\to 2500}$ & Peak Drop $\downarrow$ & NQ-512 $\uparrow$ & ARC-LL & Grad $\downarrow$ & Time $\downarrow$ \\
\midrule
__ROWS_V52__
\bottomrule
\end{tabular}%
}
\end{table}

\begin{table}[h]
\centering
\caption{\textbf{Suite~B Exact Paired $t$-Tests ($\mathrm{df}=2$) with Holm Step-Down Multiple-Testing Correction (6 Comparisons).}}
\label{tab:v52_paired}
\footnotesize
\setlength{\tabcolsep}{4.0pt}
\begin{tabular}{lcccccc}
\toprule
Suite~B Paired Comparison (3 Independent Fact Sets) & Mean Diff & $t$-stat & Raw $p$ & Holm $p_{\mathrm{Holm}}$ & Exact 95\% CI & Cohen's $d_z$ \\
\midrule
__PAIRED_V52__
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig3_v5_2_unified_curves.pdf}
  \caption{\textbf{Suite~B Unified 3-Seed Continual Learning Retention Curves (Shaded $\pm 1\,\text{std}$ Bands across 3 Independent Fact Subsets).} (a) Post-consolidation Early-cohort F1 at $t \in \{600, 1100, 1600, 2100, 2500\}$: periodic 30\% RSC replay sustains $0.909 \pm 0.016$ at $t=1100$ ($+41.27$\,pp over Final Sweep Only, $p_{\mathrm{Holm}}=0.0066$), whereas Final Sweep Only remains starved throughout $t \le 2100$. (b) Final 3-seed Core/Early F1 alongside exact AdamW gradient budgets.}
  \label{fig:v52_curves}
\end{figure}

\section{Key Findings, Budget-Confounding Audit, and Honest Boundaries}
\begin{enumerate}
  \item \textbf{Periodic Interleaved Replay Prevents Mid-Stream Starvation (Holm-Significant):} Across 3 independent TriviaQA fact subsets (Figure~\ref{fig:v52_curves}a, Table~\ref{tab:v52_paired}), periodic 30\% RSC replay lifts live mid-stream Early-cohort retention at $t=1100$ from $0.497 \pm 0.026$ (Final Sweep Only) to \textbf{$0.909 \pm 0.016$} ($+41.27$\,pp, $t=30.27, p=0.0011, p_{\mathrm{Holm}}=0.0066$). Conversely, if only end-of-stream offline recall matters, Final Sweep Only achieves the highest compute-normalized Core F1 ($0.8079 \pm 0.0218$) and highest general NQ-512 retention ($0.1944 \pm 0.0050$) in just $498$ gradient steps ($7.3$\,min).
  \item \textbf{Critical Audit Finding --- Why Unmatched Sleep-Trigger Budgets Confound Gate Comparisons:} In Suite~B, one-sided \texttt{Hard Refractory (W=15)} achieves $0.8393 \pm 0.0792$ Core F1 vs.\ $0.7809 \pm 0.0503$ for \texttt{RSC Full} ($p=0.4994$, non-significant). Inspecting exact optimizer counts reveals the mechanism: because \texttt{Hard Refractory} admits 80 stale false positives ($66.7\%$ Gate F1), those spurious graduations trigger additional sleep cycles during $t \in [1500, 2500]$ that also rehearse $30\%$ of archived core facts, giving it \textbf{$+71\%$ more AdamW steps ($1284$ vs.\ $750$) and $+60\%$ longer runtime ($29.2$ vs.\ $18.2$\,min)}. Future continual learning benchmarks must strictly decouple sleep-trigger frequency from gate false-positive volume to evaluate gates under matched gradient budgets.
  \item \textbf{3-Seed Oracle-Free End-to-End BGE + RSC Verification:} Across all 3 independent fact subsets, online \texttt{BAAI/bge-small-en-v1.5} dynamic-centroid clustering ($\cos \ge 0.88$) achieves observation-level $B^3$ F1 of $99.94\%, 100.0\%, 100.0\%$ (mean \textbf{$99.98\%$}) and $100.0\%$ strict pure-cluster Fact-ID Gate F1. Because the first occurrence of each fact uses the canonical question template and all core clusters remain pure, \texttt{bge\_e2e\_rsc\_full} reproduces the exact oracle trajectory ($0.7809 \pm 0.0503$ Core F1) without oracle IDs; testing harder non-template paraphrases and semantically close negative distractors remains important future work.
  \item \textbf{Parity with Band-Pass Hard ($[15,300]$) \& Limitations:} Across both Suite~A and Suite~B, two-sided Band-Pass Hard statistically ties Smooth RSC on Seen-Core F1 ($p=0.8131$ in Suite~B) and outperforms first-order RSC on medium-speed bursts (Scenario~C, Figure~\ref{fig:v52_theory}b). Smooth RSC's value lies in providing a continuous, differentiable synaptic consolidation state with closed-form threshold guarantees (Theorem~2) inside a unified dual-memory loop; extending validation to a second model family (e.g., Llama-3 / Gemma) and matched-budget sleep scheduling are clear next steps.
\end{enumerate}

\bibliographystyle{plainnat}
\bibliography{references}

\appendix
\section{Algorithm Pseudocode and Exact Reproducibility Locks}
All Suite~B experiments execute \texttt{kaggle\_run/h1\_1\_kaggle\_run\_v5\_2.py} with \texttt{config/v5\_2\_config.json}. Exact HuggingFace commit SHAs (\texttt{v5\_2\_metadata.json}): \texttt{Qwen/Qwen2.5-1.5B} (\texttt{8faed761d45a263340a0528343f099c05c9a4323}), \texttt{BAAI/bge-small-en-v1.5} (\texttt{5c38ec7c405ec4b44b94cc5a9bb96e735b38267a}); strict sparse AdamW unit test drift $= 0.0$ across both phases; all per-seed TriviaQA fact indices and raw logs from Versions 8--11 are archived in \texttt{v5.2-audit-package.zip}.
\end{document}
"""

tex = TEX_V52.replace("__ROWS_V50_REF__", rows_v50_ref).replace("__ROWS_V52__", rows_v52).replace("__PAIRED_V52__", paired_v52_rows)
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
print("COMPILED V5.2 PDF SIZE:", OUT_PDF.stat().st_size)

# ---------------- Build Complete Self-Contained v5.2 Audit Package ZIP ----------------
os.chdir(ROOT)
csv_v52 = ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.csv"
cols = [k for k in v52_runs[0].keys() if k not in ("retention_curve", "bge_b3")]
with open(csv_v52, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    w.writerows(v52_runs)

reqs = f"""torch=={v52_meta.get('torch', '2.11.0+cu130')}
transformers=={v52_meta.get('transformers', '5.20.2')}
datasets=={v52_meta.get('datasets', '4.8.5')}
numpy=={v52_meta.get('numpy', '2.1.3')}
huggingface_hub>=0.26.0
matplotlib>=3.8.0
"""
(ROOT / "kaggle_out_v5_2" / "requirements.txt").write_text(reqs, encoding="utf-8")

readme_v52 = """# v5.2 Complete Unified Single-Codebase Audit Package
- Suite B (Unified Single Codebase, 21 runs across 3 independent TriviaQA fact subsets):
    `kaggle_out_v5_2/v5_2_unified_21_results.json` & `.csv`, `kaggle_out_v5_2/v5_2_metadata.json`,
    `config/v5_2_config.json`, `kaggle_run/h1_1_kaggle_run_v5_2.py`, `logs/kaggle_v11_v5_2_21runs.log`.
- Suite A (Dual-Scale 1.5B/3B 2x2 Gate x Replay Factorial, 29 runs):
    `kaggle_out_v5/v5_merged_29_results.json`, `logs/kaggle_v8_20runs.log`, `logs/kaggle_v9_9runs_bge.log`.
- All mathematical, statistical (Holm-corrected paired t-tests), and unit test scripts use relative paths.
"""

pack_list = [
    ("config/v5_2_config.json", ROOT / "config" / "v5_2_config.json"),
    ("requirements.txt", ROOT / "kaggle_out_v5_2" / "requirements.txt"),
    ("kaggle_run/h1_1_kaggle_run_v5_2.py", ROOT / "kaggle_run" / "h1_1_kaggle_run.py"),
    ("scripts/check_v5_2_kaggle.py", ROOT / "scripts" / "check_v5_2_kaggle.py"),
    ("scripts/verify_v4_1_theory_and_stress.py", ROOT / "scripts" / "verify_v4_1_theory_and_stress.py"),
    ("scripts/test_v4_sparse_adamw_and_metrics.py", ROOT / "scripts" / "test_v4_sparse_adamw_and_metrics.py"),
    ("scripts/build_v5_2_final.py", ROOT / "scripts" / "build_v5_2_final.py"),
    ("kaggle_out_v5_2/v5_2_unified_21_results.json", ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json"),
    ("kaggle_out_v5_2/v5_2_unified_21_results.csv", ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.csv"),
    ("kaggle_out_v5_2/v5_2_metadata.json", ROOT / "kaggle_out_v5_2" / "v5_2_metadata.json"),
    ("kaggle_out_v5/v5_merged_29_results.json", ROOT / "kaggle_out_v5" / "v5_merged_29_results.json"),
    ("data/v4_theorem2_and_stress_5seed.json", ROOT / "data" / "v4_theorem2_and_stress_5seed.json"),
    ("data/v4_1_audit_fixes.json", ROOT / "data" / "v4_1_audit_fixes.json"),
    ("data/v5_paired_and_2x2_stats.json", ROOT / "data" / "v5_paired_and_2x2_stats.json"),
    ("data/v5_2_unified_paired_stats.json", ROOT / "data" / "v5_2_unified_paired_stats.json"),
    ("logs/kaggle_v8_20runs.log", ROOT / "kaggle_out_v4" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v9_9runs_bge.log", ROOT / "kaggle_out_v5" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v10_11runs_curves_e2e.log", ROOT / "kaggle_out_v5_1" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v11_v5_2_21runs.log", ROOT / "kaggle_out_v5_2" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("paper/main.tex", ROOT / "paper" / "main.tex"),
    ("paper/references.bib", ROOT / "paper" / "references.bib"),
    ("paper/figures/fig1_v4_1_theory_and_stress.pdf", ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.pdf"),
    ("paper/figures/fig3_v5_2_unified_curves.pdf", ROOT / "paper" / "figures" / "fig3_v5_2_unified_curves.pdf"),
    ("paper/rectified-consolidation-dual-memory-llm-v5.2.pdf", OUT_PDF),
]

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_AUDIT.md", readme_v52)
    for arc, src in pack_list:
        if src.exists():
            zf.write(src, arc)

print("V5.2 AUDIT ZIP CREATED:", OUT_ZIP, OUT_ZIP.stat().st_size)
subprocess.run(["git", "add", "."], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(paper): v5.2 unified single-codebase 21-run cross-fact-subset verification, 3-seed retention curves, Holm stats, and complete audit package"], check=False)
print("V5.2 FINALIZED AND COMMITTED")
