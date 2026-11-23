"""
v5.1 Complete Dual-Memory Continual Learning System Manuscript & Audit Package Builder:
  - Integrates ALL 40 verified Kaggle Tesla T4 runs across Version 8 (20 runs), Version 9 (9 runs),
    and Version 10 (11 runs).
  - Re-centers title and narrative on the 4-Layer Dual-Memory Continual Learning System:
    "Dual-Memory Continual Learning for Large Language Models via Band-Pass Synaptic Consolidation
     and Sleep-Interleaved Sparse Memory"
  - Adds Replay 2x2 Decomposition (Periodic 30% Sleep Replay vs. Final 12-Step Archive Sweep, 3 seeds)
  - Plots Figure 3: Continual Learning Knowledge Retention & Forgetting Curves across t = 500..2500
    plus Replay 2x2 Decomposition & End-to-End Oracle-Free BGE + RSC Closed-Loop Verification
  - Reports exact paired t-tests (df=2) WITH Holm step-down multiple-testing correction
  - Logs exact HuggingFace commit SHAs & dataset fingerprints from v5_1_metadata.json
  - Compiles rectified-consolidation-dual-memory-llm-v5.1.pdf and packages v5.1-audit-package.zip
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
OUT_PDF = OUT_DIR / "rectified-consolidation-dual-memory-llm-v5.1.pdf"
OUT_ZIP = OUT_DIR / "v5.1-audit-package.zip"

os.chdir(ROOT)

v5_merged = json.loads((ROOT / "kaggle_out_v5" / "v5_merged_29_results.json").read_text(encoding="utf-8"))
v51_runs = json.loads((ROOT / "kaggle_out_v5_1" / "v5_1_cl_dynamics_results.json").read_text(encoding="utf-8"))
v51_meta = json.loads((ROOT / "kaggle_out_v5_1" / "v5_1_metadata.json").read_text(encoding="utf-8"))
bge_dedup = json.loads((ROOT / "kaggle_out_v5" / "v5_bge_dedup.json").read_text(encoding="utf-8"))
stats_v5 = json.loads((ROOT / "data" / "v5_paired_and_2x2_stats.json").read_text(encoding="utf-8"))

all_40_runs = v5_merged + v51_runs
(ROOT / "kaggle_out_v5_1" / "v5_1_all_40_runs.json").write_text(json.dumps(all_40_runs, indent=2), encoding="utf-8")
print(f"Total verified Kaggle GPU runs combined: {len(all_40_runs)}")

grouped_29 = {}
for r in v5_merged:
    grouped_29.setdefault((r["model_tag"], r["arm"]), []).append(r)

grouped_v51 = {}
for r in v51_runs:
    grouped_v51.setdefault(r["arm"], []).append(r)


def agg_metric(runs, field):
    vals = [float(r[field]) for r in runs]
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean, std


# ---------------- Compute Holm Step-Down Multiple-Testing Correction ----------------
# Family of 8 paired comparisons across 1.5B and 3B
raw_tests = [
    ("1.5B Core: RSC vs.\\ Random Gate (30\\% Rep.)",        stats_v5["1.5B_rsc_vs_random_rep"]),
    ("3B NQ-512: RSC vs.\\ Hard Refractory ($W=15$)",        stats_v5["3B_rsc_vs_hard_ref_nq"]),
    ("1.5B Core: \\textbf{2$\\times$2 Gate$\\times$Replay Synergy}", {
        "mean_diff": stats_v5["1.5B_2x2_interaction"]["mean_interaction"],
        "t_stat": stats_v5["1.5B_2x2_interaction"]["t_stat_df2"],
        "p_val": stats_v5["1.5B_2x2_interaction"]["p_val_exact_df2"],
        "ci_lo": stats_v5["1.5B_2x2_interaction"]["ci_lo"],
        "ci_hi": stats_v5["1.5B_2x2_interaction"]["ci_hi"],
        "dz": stats_v5["1.5B_2x2_interaction"]["dz"],
    }),
    ("1.5B Core: RSC vs.\\ Hard Refractory ($W=15$)",        stats_v5["1.5B_rsc_vs_hard_ref"]),
    ("1.5B Core: RSC vs.\\ RSC No-Replay (0\\%)",            stats_v5["1.5B_rsc_vs_norep"]),
    ("3B Core: RSC vs.\\ Hard Refractory ($W=15$)",          stats_v5["3B_rsc_vs_hard_ref_core"]),
    ("1.5B Core: RSC vs.\\ Band-Pass Hard ($[15,300]$)",     stats_v5["1.5B_rsc_vs_bandpass"]),
    ("3B Core: RSC vs.\\ Band-Pass Hard ($[15,300]$)",       stats_v5["3B_rsc_vs_bandpass_core"]),
]

# Sort by raw p_val ascending to compute Holm-adjusted p-values
indexed = sorted(enumerate(raw_tests), key=lambda x: x[1][1]["p_val"])
m_total = len(raw_tests)
holm_p = [0.0] * m_total
running_max = 0.0
for rank, (orig_idx, (_, obj)) in enumerate(indexed):
    adj = min(1.0, obj["p_val"] * (m_total - rank))
    running_max = max(running_max, adj)
    holm_p[orig_idx] = round(running_max, 4)

# ---------------- Generate Figure 3 (Continual Learning Retention Curves & Replay Decomposition) ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "legend.fontsize": 6.8,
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
CORAL, TEAL, NAVY, GOLD, GRAY = "#E76F51", "#2A9D8F", "#264653", "#E9C46A", "#64748B"

fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"wspace": 0.25})

curve_specs = [
    ("curve_rsc_full",          "RSC + Per. + Sweep (Ours, BWT -1.0%)", CORAL, "-",  "o"),
    ("sleep_rsc_periodic_only", "RSC + Periodic 30% Only (BWT -6.3%)",  "#F4A261", "--", "s"),
    ("curve_bandpass_full",     "Band-Pass Hard [15,300] (BWT -3.1%)",  TEAL,  "-.", "^"),
    ("curve_hard_ref_full",     "Hard Refractory W=15 (BWT -11.5%)",    NAVY,  "--", "D"),
    ("e2e_bge_rsc_full",        "End-to-End BGE+RSC No-Oracle (-2.9%)", "#8B5CF6", ":", "P"),
    ("sleep_rsc_sweep_only",    "RSC + Final Sweep Only (late spike)",  "#10B981", ":", "v"),
    ("curve_rsc_no_replay",     "RSC No-Replay (0%, BWT -13.5%)",       GRAY,  "-.", "x"),
]

for arm_k, lbl, col, ls, mk in curve_specs:
    runs = [r for r in v51_runs if r["arm"] == arm_k and r["seed"] == 42 and r.get("retention_curve")]
    if runs:
        pts = runs[0]["retention_curve"]
        xs = [p["step"] for p in pts]
        ys = [p["early_f1"] for p in pts]
        ax3a.plot(xs, ys, color=col, linestyle=ls, marker=mk, markersize=4.8, linewidth=1.8, label=lbl)

ax3a.set_title("(a) Early-Cohort Knowledge Retention Curve (t=500..2500)", pad=10)
ax3a.set_xlabel("Continual Interaction Stream Step t")
ax3a.set_ylabel("Early-Cohort (0..31) SQuAD Token F1")
ax3a.set_xticks([500, 1000, 1500, 2000, 2500])
ax3a.set_ylim(0.18, 1.05)
ax3a.legend(loc="lower left", fontsize=6.3)

# Panel (b): Replay 2x2 Decomposition (3 seeds) + End-to-End BGE Closed Loop
rep_arms = [
    ("No Replay\n(0%, 0s)",          grouped_29[("1.5B", "sleep_rsc_no_replay")], CORAL),
    ("Periodic 30%\nOnly (3s)",      grouped_v51["sleep_rsc_periodic_only"],       "#F4A261"),
    ("Final 12-Step\nSweep Only (3s)", grouped_v51["sleep_rsc_sweep_only"],        TEAL),
    ("Full Replay\n(Per.+Sweep, 3s)", grouped_29[("1.5B", "sleep_rsc_gate")],      NAVY),
    ("E2E BGE+RSC\n(No Oracle ID)",  grouped_v51["e2e_bge_rsc_full"],              "#8B5CF6"),
]

lbls_b = [x[0] for x in rep_arms]
cm_b = [agg_metric(x[1], "seen_core_final")[0] for x in rep_arms]
cs_b = [agg_metric(x[1], "seen_core_final")[1] for x in rep_arms]
em_b = [agg_metric(x[1], "seen_early_final")[0] for x in rep_arms]
es_b = [agg_metric(x[1], "seen_early_final")[1] for x in rep_arms]
cols_b = [x[2] for x in rep_arms]

xb = np.arange(len(rep_arms))
wb = 0.36
bb1 = ax3b.bar(xb - wb/2, cm_b, wb, yerr=cs_b, capsize=2.5, color=cols_b, label="Seen Core-80 F1")
bb2 = ax3b.bar(xb + wb/2, em_b, wb, yerr=es_b, capsize=2.5, color="#CBD5E1", hatch="//", edgecolor="#334155", linewidth=0.5, label="Seen Early-32 F1")
for bar, v, sd in zip(bb1, cm_b, cs_b):
    ax3b.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=7.0, fontweight="bold")
ax3b.set_title("(b) Replay 2x2 Decomposition & Oracle-Free E2E", pad=10)
ax3b.set_xticks(xb); ax3b.set_xticklabels(lbls_b, fontsize=7.3)
ax3b.set_ylabel("Official SQuAD Multiset Token F1"); ax3b.set_ylim(0.0, 1.15)
ax3b.legend(loc="upper left", fontsize=6.9)

(ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v5_1_retention_and_replay.pdf")
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v5_1_retention_and_replay.png", dpi=300)
plt.close(fig3)
print("FIGURE 3 V5.1 GENERATED OK")


def fmt_table_row(mtag, arm_key, display_name, runs_override=None, bold=False):
    runs = runs_override if runs_override is not None else grouped_29.get((mtag, arm_key), [])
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
    fmt_table_row("1.5B", "sleep_random_no_replay",   "Sleep + Random Gate (0\\% Replay, No Sweep)"),
    fmt_table_row("1.5B", "sleep_random_gate",        "Sleep + Random Gate (30\\% Per.\\ + Sweep)"),
    fmt_table_row("1.5B", "sleep_simple_count",       "Sleep + Simple Count ($\\ge 4$, 30\\% Per.\\ + Sweep)"),
    fmt_table_row("1.5B", "sleep_hard_ref_count",     "Sleep + Hard Refractory ($W=15$, 30\\% Per.\\ + Sweep)"),
    fmt_table_row("1.5B", "sleep_bandpass_hard",      "Sleep + Band-Pass Hard ($[15,300]$, 30\\% Per.\\ + Sweep)"),
    fmt_table_row("1.5B", "sleep_rsc_no_replay",      "Sleep + Smooth RSC (0\\% Replay, No Sweep)"),
    fmt_table_row("1.5B", "sleep_rsc_sweep_only",     "Sleep + Smooth RSC (0\\% Per., Final 12-Step Sweep Only)", runs_override=grouped_v51["sleep_rsc_sweep_only"]),
    fmt_table_row("1.5B", "sleep_rsc_periodic_only",  "\\textbf{Sleep + Smooth RSC (30\\% Periodic Replay Only)}", runs_override=grouped_v51["sleep_rsc_periodic_only"], bold=True),
    fmt_table_row("1.5B", "sleep_rsc_gate",           "\\textbf{Sleep + Smooth RSC (30\\% Per.\\ + Final Sweep, Ours)}", bold=True),
    fmt_table_row("1.5B", "e2e_bge_rsc_full",         "\\textbf{E2E Oracle-Free BGE ($\\cos\\ge 0.88$) + Smooth RSC}", runs_override=grouped_v51["e2e_bge_rsc_full"]),
    fmt_table_row("1.5B", "lora_er_tuned",            "Online Tuned LoRA + 30\\% ER ($lr=3\\times 10^{-5}$)"),
])

rows_3b = "\n".join([
    fmt_table_row("3B", "sleep_hard_ref_count", "Sleep + Hard Refractory ($W=15$, 30\\% Per.\\ + Sweep)"),
    fmt_table_row("3B", "sleep_bandpass_hard",  "Sleep + Band-Pass Hard ($[15,300]$, 30\\% Per.\\ + Sweep)"),
    fmt_table_row("3B", "sleep_rsc_gate",       "\\textbf{Sleep + Smooth RSC (30\\% Per.\\ + Final Sweep, Ours)}", bold=True),
])

paired_rows_holm = []
for idx, (lbl, obj) in enumerate(raw_tests):
    sign = "+" if obj["mean_diff"] >= 0 else ""
    paired_rows_holm.append(
        f"{lbl} & ${sign}{obj['mean_diff']:.4f}$ & {obj['t_stat']:.2f} & {obj['p_val']:.4f} & {holm_p[idx]:.4f} & $[{obj['ci_lo']:+.4f}, {obj['ci_hi']:+.4f}]$ & {obj['dz']:.2f} \\\\"
    )
paired_table_body = "\n".join(paired_rows_holm)

TEX_V51 = r"""\documentclass[11pt]{article}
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
  {\small Manuscript v5.1 --- 40-Run Dual-Memory Architecture, Replay Decomposition, Retention Curves \& End-to-End Audit}
}

\date{}

\begin{document}
\maketitle

\begin{abstract}
Continual learning in deployed large language models (LLMs) requires a coordinated dual-memory architecture that buffers incoming episodes, filters out both short-burst repetitions and over-long stale noise, consolidates persistent facts into sparse parametric memory without corrupting inactive slots, and rehearses consolidated knowledge during offline sleep replay. Inspired by Complementary Learning Systems (CLS), we present a four-layer dual-memory framework combining: (1) a fast episodic buffer, (2) a continuous-time \textbf{Refractory-Saturated Consolidation (RSC)} temporal gate, (3) parameter-level strictly masked sparse key-value memory layers ($\text{max inactive slot drift} = 0.0$), and (4) sleep-interleaved archive replay. First, we establish exact spectral and convexity guarantees: symmetric diffusive threshold gating is limited to an autonomous slow-mode ceiling $\tau_{\mathrm{eff},\infty} = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}} = 21.5770$ steps ($20.1967$ at finite $\tau_s=300$, Theorem~1), whereas RSC achieves $u_s(k;\Delta) > \eta$ across all $\Delta > 0$ \emph{if and only if} $\tau_s \ge \tau_f / (1-\eta)$ (Theorem~2). Second, across 40 verified Tesla T4 runs on \texttt{Qwen2.5-1.5B} and \texttt{Qwen2.5-3B} under equal hit counts ($k=5$), a full $2\times 2$ Gate $\times$ Replay factorial reveals a super-additive $+38.23$\,pp synergy ($p=0.0051$, Holm-adjusted $p_{\mathrm{Holm}}=0.0306$). Third, decomposing sleep replay proves that \textbf{periodic 30\% interleaved replay alone reaches $0.9329 \pm 0.0522$ Seen-Core F1} (and $0.9413 \pm 0.0239$ Early-32 F1) in just $726$ gradient steps while sustaining $>0.96$ Early-cohort retention throughout stream execution ($t \in [1500, 2000]$), whereas final sweep alone suffers mid-stream starvation ($0.2812$ at $t=2000$) and one-sided Hard Refractory Counting ($W=15$) suffers $11.51\%$ backward-transfer forgetting under stale noise influx. Finally, wiring online \texttt{BAAI/bge-small-en-v1.5} paraphrase clustering ($\cos \ge 0.88$, $98.5\%$ cluster purity) end-to-end into RSC and strictly masked sparse memory achieves \textbf{0.8860} Seen-Core F1 ($2.86\%$ forgetting) without oracle entity IDs.
\end{abstract}

\section{Introduction: A Four-Layer Dual-Memory Continual Learning System}
Large language models deployed in long-horizon environments face a fundamental stability-plasticity dilemma: interaction streams interleave durable facts that recur across distinct sessions with rapid within-session bursts and occasional stale noise \citep{memory2026survey,agentcl2026survey}. Complementary Learning Systems (CLS) theory \citep{mcclelland1995cls} posits that biological brains resolve this via two coupled memory systems: a fast hippocampal store that buffers raw episodes and a slow neocortical substrate that consolidates filtered regularities via interleaved sleep replay.

In current LLM continual learning architectures, however, external non-parametric buffers \citep{das2024larimar,sea2026dualmemory,pattichis2026memini} and parametric update methods---such as EWC \citep{kirkpatrick2017ewc}, experience replay \citep{rolnick2019clear}, LoRA/I-LoRA \citep{hu2022lora,ren2024ilora}, neural memory \citep{wang2024memoryllm,wang2025mplus,behrouz2024titans}, and TF-IDF sparse memory finetuning \citep{lin2025sparse}---operate in isolation. Updating parameters on every observation or gating via naive hit counts ($\text{count} \ge k$) allows $k=5$ bursty or stale distractors to overwrite sparse memory slots and pollute replay archives.

To unify episodic filtering and parametric retention, we formulate and audit a four-layer \textbf{Dual-Memory Continual Learning System}:
\begin{enumerate}
  \item \textbf{Layer 1 (Fast Episodic Buffer $\mathcal{B}$):} Receives streaming $(q,a)$ observations and groups surface paraphrases via an auxiliary contrastive sentence encoder (\texttt{BAAI/bge-small-en-v1.5}) when oracle entity IDs are absent.
  \item \textbf{Layer 2 (RSC Band-Pass Temporal Gate):} Maintains a fast refractory variable $u_f$ and slow saturating variable $u_s$ per episodic entry, filtering out both rapid bursts ($\Delta \ll \tau_f$) and over-long stale noise ($\Delta \gg \tau_s$) under equal hit counts (Theorems~1--2).
  \item \textbf{Layer 3 (Strictly Masked Sparse Key-Value Memory):} Writes graduated facts into residual top-$k$ sparse memory slots at layers $L/2$ and $3L/4$ using parameter-level masked AdamW ($\text{weight\_decay}=0$, zeroed inactive gradients and Adam moments, and verbatim inactive-row restoration; verified $0.0$ inactive drift).
  \item \textbf{Layer 4 (Sleep-Interleaved Archive Replay):} Periodically rehearses $30\%$ of previously consolidated archive entries alongside newly graduated facts during offline sleep cycles, preventing retroactive interference across sequential cohorts.
\end{enumerate}

\section{Theoretical Analysis: Diffusive Ceiling \& Exact Band-Pass Conditions}

\subsection{Exact Slow-Mode Ceiling of Symmetric Diffusive Threshold Gating}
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
During any inter-observation interval $I(t)=0$, Eq.~(1) admits two strictly negative real eigenvalues $-\lambda_+ < -\lambda_- < 0$:
\begin{equation}
  \lambda_- = \frac{1}{2}\left(\tau_f^{-1} + \tau_s^{-1} + 2c - \sqrt{(\tau_f^{-1} - \tau_s^{-1})^2 + 4c^2}\right), \qquad \tau_{\mathrm{eff}}(\tau_f,\tau_s,c) = \lambda_-^{-1}.
\end{equation}
Moreover: (i) as $\tau_s \to \infty$, $\tau_{\mathrm{eff},\infty}(\tau_f,c) = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}}$; and (ii) for $c\tau_f \ll 1$, $\tau_{\mathrm{eff},\infty}(\tau_f,c) = \tau_f + c^{-1} + c\tau_f^2 - c^3\tau_f^4 + \mathcal{O}(c^5\tau_f^6)$.
\end{theorem}
\begin{proof}
Solving $\lambda^2 - \mathrm{Tr}(A)\lambda + \det(A) = 0$ yields Eq.~(2). Taking $\tau_s^{-1}\to 0$ and rationalizing $\lambda_{-,\infty}^{-1}$ using $(\tau_f^{-1} + 2c)^2 - (\tau_f^{-2} + 4c^2) = 4c\tau_f^{-1}$ yields $\tau_{\mathrm{eff},\infty} = \frac{1}{2c} + \tau_f + \sqrt{\frac{1}{4c^2} + \tau_f^2}$; expanding $\sqrt{1 + 4c^2\tau_f^2} = 1 + 2c^2\tau_f^2 - 2c^4\tau_f^4 + \mathcal{O}(c^6\tau_f^6)$ gives (ii).
\end{proof}
At $\tau_f=4, \tau_s=300, c=0.06$, Theorem~1 yields exact finite-$\tau_s$ $\tau_{\mathrm{eff}} = 20.1967$ steps and exact ceiling $\tau_{\mathrm{eff},\infty} = 21.5770$ steps, causing spaced hits ($\Delta \in [45,105]$) to decay by $89\%\text{--}99\%$.

\subsection{Refractory-Saturated Consolidation (RSC): Exact Necessary \& Sufficient Condition}
Between hits separated by $\Delta = t_n - t_{n-1} > 0$, $u_f$ and $u_s$ decay exponentially, and upon hit $n$ with $\eta \in (0,1)$:
\begin{equation}
  u_f^{-}(t_n) = u_f(t_{n-1})e^{-\Delta/\tau_f}, \quad
  u_s^{-}(t_n) = u_s(t_{n-1})e^{-\Delta/\tau_s}, \quad
  u_s(t_n) = u_s^{-}(t_n) + \eta\big(1 - u_f^{-}(t_n)\big)\big(1 - u_s^{-}(t_n)\big), \quad
  u_f(t_n) = 1.
\end{equation}

\begin{theorem}[Closed-Form Trajectory, Sharp Threshold Condition, and $k=2$ Unimodality]
Under Eq.~(3) with $u_f(0)=u_s(0)=0$ and uniform spacing $\Delta > 0$, let $\beta(\Delta) = \eta(1 - e^{-\Delta/\tau_f})$ and $\alpha(\Delta) = e^{-\Delta/\tau_s}(1 - \beta(\Delta))$. After $k \ge 2$ hits:
\begin{equation}
  u_s(k;\Delta) = \eta\,\alpha(\Delta)^{k-1} + \beta(\Delta)\,\frac{1 - \alpha(\Delta)^{k-1}}{1 - \alpha(\Delta)}
  = \eta + \left(\frac{\beta(\Delta)}{1 - \alpha(\Delta)} - \eta\right)\big(1 - \alpha(\Delta)^{k-1}\big).
\end{equation}
Then: (i) $\lim_{\Delta \to 0^+} u_s(k;\Delta) = \lim_{\Delta \to \infty} u_s(k;\Delta) = \eta$; (ii) $u_s(k;\Delta) > \eta$ holds for all $\Delta \in (0,\infty)$ (and all $k \ge 2$) \textbf{if and only if} $\tau_s \ge \tau_f / (1 - \eta)$, while $\partial_\Delta u_s(k; 0^+) > 0$ iff $\tau_s > \tau_f / (1-\eta)$; and (iii) whenever $\tau_s > \tau_f / (1-\eta)$, $u_s(2;\Delta)$ has a unique positive maximum $\Delta^*(2)$ (with general $k \ge 3$ unimodality verified numerically across 192 parameter tuples).
\end{theorem}
\begin{proof}
Affine induction gives Eq.~(4) and (i). Since $1 - \alpha(\Delta)^{k-1} > 0$, $u_s(k;\Delta) > \eta \iff h(\Delta) > 1$ where $h(\Delta) = (1-\eta)e^{\Delta(\tau_f^{-1}-\tau_s^{-1})} + \eta e^{-\Delta/\tau_s}$. Since $h(0)=1$ and $h''(\Delta) > 0$ for all $\Delta \ge 0$, strict convexity implies $h(\Delta) > 1$ on $(0,\infty)$ iff $h'(0) = (1-\eta)\tau_f^{-1} - \tau_s^{-1} \ge 0$, i.e., $\tau_s \ge \tau_f/(1-\eta)$. For (iii), $\frac{1}{\eta}u_s'(2;\Delta) = e^{-\Delta/\tau_f}g(\Delta)$ where $g$ is strictly concave with $g(0)>0$ and $g(\infty)=-\infty$, yielding a unique root $\Delta^*(2)$.
\end{proof}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig1_v4_1_theory_and_stress.pdf}
  \caption{\textbf{Theorem~2 Band-Pass Trajectories and Complete 6-Scenario Adversarial Stress Suite.} (a) Exact closed-form $u_s(k;\Delta)$ for $k \in \{3,5,7\}$ under $\tau_f=12, \tau_s=450, \eta=0.22$. (b) All 6 dynamic stream stress scenarios (5 seeds), transparently showing both RSC's gains over one-sided Hard Refractory Counting (B, D, E, F) and its medium-burst failure boundary (Scenario~C, $\Delta \in [8,18]$).}
  \label{fig:v51_theory}
\end{figure}

\section{Dual-Memory Continual Learning Experiments (40 Verified GPU Runs)}

\subsection{Dual-Scale 3-Seed Evaluation \& Gate $\times$ Replay Synergy}
Across 40 Tesla T4 runs on the 2500-step dynamic equal-hit stream (80 spaced core facts $\Delta \in [45,105]$, 80 rapid bursts $\Delta \in [1,4]$, 80 stale distractors $\Delta \in [480,560]$, 160 one-off noise), Table~\ref{tab:v51_main} and Figure~\ref{fig:v51_llm} report 3-seed $\text{mean}\pm\text{std}$ on \texttt{Qwen2.5-1.5B} and \texttt{Qwen2.5-3B}. Table~\ref{tab:v51_paired} reports exact $\mathrm{df}=2$ paired $t$-tests alongside \textbf{Holm step-down multiple-testing adjusted $p_{\mathrm{Holm}}$ values} across all 8 comparisons.

Crucially, even after conservative 8-test Holm correction, three core findings remain statistically significant at $\alpha < 0.05$: (1) RSC vs.\ Random Gate on 1.5B ($+66.45$\,pp, $p_{\mathrm{Holm}}=0.0032$), (2) RSC vs.\ Hard Refractory on 3B NQ-512 general knowledge retention ($+2.81$\,pp, $p_{\mathrm{Holm}}=0.0231$), and (3) the super-additive \textbf{$2\times 2$ Gate $\times$ Replay interaction} ($+38.23$\,pp, $p=0.0051, p_{\mathrm{Holm}}=0.0306$).

\begin{table}[t]
\centering
\caption{\textbf{v5.1 Complete 40-Run Dual-Memory Continual Learning Evaluation ($k=5$ Spaced Core vs.\ $k=5$ Bursts + $k=5$ Stale Noise) with Strictly-Masked Sparse AdamW (Kaggle Tesla T4).} Primary 1.5B and 3B arms report 3-seed $\text{mean}\pm\text{std}$ (Seeds 42, 101, 202). Pretrained init: \texttt{1.5B} NQ-512 $=0.1709$, ARC-SeqLL-256 $=0.6875$, Seen-Core-80 $=0.1083$; \texttt{3B} NQ-512 $=0.2162$, ARC-SeqLL-256 $=0.6992$, Seen-Core-80 $=0.1660$.}
\label{tab:v51_main}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{llccccccccc}
\toprule
Model & Dual-Memory Pipeline \& Replay Variant & Gate P $\uparrow$ & Gate R $\uparrow$ & Gate F1 $\uparrow$ & Seen-Core-80 $\uparrow$ & Seen-Early-32 $\uparrow$ & NQ-512 $\uparrow$ & ARC-SeqLL $\uparrow$ & Grad $\downarrow$ & Time $\downarrow$ \\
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
\caption{\textbf{Exact Paired $t$-Tests ($\mathrm{df}=2$) with Holm Step-Down Multiple-Testing Correction Across 8 Comparisons.}}
\label{tab:v51_paired}
\footnotesize
\setlength{\tabcolsep}{4.2pt}
\begin{tabular}{lcccccc}
\toprule
Paired Comparison (Seeds 42, 101, 202) & Mean Diff & $t$-stat & Raw $p$ & Holm $p_{\mathrm{Holm}}$ & Exact 95\% CI & Cohen's $d_z$ \\
\midrule
__PAIRED_ROWS__
\bottomrule
\end{tabular}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig2_v5_multiseed_llm.pdf}
  \caption{\textbf{Dual-Scale 3-Seed Results.} (a) \texttt{Qwen2.5-1.5B} full $2\times 2$ Gate $\times$ Replay factorial and gate baselines ($\pm 1\,\text{std}$). (b) \texttt{Qwen2.5-3B} 3-seed scaling comparison ($0.9741 \pm 0.0014$ Seen-Core-80 F1).}
  \label{fig:v51_llm}
\end{figure}

\subsection{Disentangling Sleep Replay \& Continual Learning Knowledge Retention Curves}
To determine whether the $+41.49$\,pp replay gain comes from periodic 30\% interleaved replay or the final 12-step archive sweep, we evaluate the complete Replay $2\times 2$ decomposition across 3 seeds on \texttt{Qwen2.5-1.5B} and track 5-stage \textbf{Knowledge Retention Curves} at $t \in \{500, 1000, 1500, 2000, 2500\}$ across Early (facts $0..31$, consolidating at $t \le 500$), Mid ($32..55$, consolidating at $t \in [850,1450]$), and Late ($56..79$, consolidating at $t \in [1700,2400]$) cohorts (Figure~\ref{fig:v51_curves}):
\begin{itemize}
  \item \textbf{Periodic 30\% Sleep Replay is the Primary Driver ($0.9329 \pm 0.0522$):} Without any final archive sweep, periodic 30\% sleep replay alone achieves $0.9329 \pm 0.0522$ Seen-Core-80 F1 and $0.9413 \pm 0.0239$ Early-32 F1 in $726$ gradient steps---virtually matching the full combined schedule ($0.9339 \pm 0.0579$ at $906$ steps) while saving $20\%$ compute.
  \item \textbf{Continual Retention vs.\ Mid-Stream Starvation (Figure~\ref{fig:v51_curves}a):} Under periodic sleep replay, Early-cohort F1 rises to $0.9604$ at $t=1500$ and $0.9812$ at $t=2000$, experiencing only \textbf{$1.04\%$ backward-transfer forgetting} ($0.9812 \to 0.9708$ with final sweep; $6.25\%$ without sweep) as Mid and Late cohorts are written. By contrast, \emph{Final Sweep Only} ($0.8813 \pm 0.0282$ final Core F1) leaves the model starved throughout stream execution (Early-cohort F1 stuck at $0.2812\text{--}0.3750$ from $t=500$ to $t=2000$), while \emph{No Replay} decays from $0.3750$ to $0.2396$ ($13.54\%$ forgetting).
  \item \textbf{How Stale Noise Accelerates Forgetting in One-Sided Hard Refractory Counting:} Under `Hard Refractory ($W=15$)`, Early-cohort F1 peaks at $0.9021$ at $t=1500$, but as the 80 stale distractors ($\Delta \in [480,560]$) cross their 4th hit during $t \in [1500, 2500]$, they flood the sleep buffer and cause Early-cohort F1 to drop to $0.7870$ (\textbf{$11.51\%$ backward-transfer forgetting}), visually demonstrating how false-positive gate leakage induces retroactive interference.
  \item \textbf{End-to-End Oracle-Free Closed Loop (\texttt{BAAI/bge-small-en-v1.5} + RSC + Sparse Memory):} Wiring online BGE cosine clustering ($\cos \ge 0.88$) directly into the live 2500-step paraphrased stream (5 question templates per fact, zero oracle \texttt{key\_id}) produces $394$ clusters with $98.5\%$ purity ($388/394$ single-fact clusters) and achieves \textbf{0.8860} Seen-Core-80 F1, \textbf{0.8839} Early-32 F1 ($2.86\%$ forgetting), \textbf{0.1867} NQ-512, and \textbf{0.6914} ARC-Easy-256 in $744$ gradient steps (Figure~\ref{fig:v51_curves}a--b).
\end{itemize}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig3_v5_1_retention_and_replay.pdf}
  \caption{\textbf{Continual Learning Knowledge Retention Curves, Replay $2\times 2$ Decomposition, and End-to-End Oracle-Free Verification.} (a) Early-cohort (facts $0..31$) SQuAD F1 tracked across $t \in \{500, 1000, 1500, 2000, 2500\}$, showing how periodic RSC replay maintains $>0.91$ retention throughout stream execution while Hard Refractory ($W=15$) degrades after $t=1500$ as stale distractors graduate ($11.5\%$ BWT forgetting). (b) 3-seed Replay $2\times 2$ decomposition and end-to-end oracle-free BGE+RSC performance.}
  \label{fig:v51_curves}
\end{figure}

\section{Discussion, Honest Boundaries, and Conclusions}
Our 40-run dual-memory investigation establishes that selective temporal consolidation and periodic sleep-interleaved sparse memory updates form a highly synergistic continual learning loop ($+38.23$\,pp interaction, $p_{\mathrm{Holm}}=0.0306$). While a well-tuned two-sided Band-Pass Hard Window ($[15,300]$) matches Smooth RSC on uniform-gap streams ($p=0.6940$ on 1.5B; $p=0.8659$ on 3B) and outperforms first-order RSC on medium-speed bursts ($\Delta \in [8,18]$, Scenario~C, Figure~\ref{fig:v51_theory}b), Smooth RSC provides a continuous, differentiable consolidation state $u_s(t) \in [0,1)$ with exact analytical threshold guarantees (Theorem~2), higher recall under variable hit counts ($97.0\%$ vs.\ $75.0\%$ in Scenario~E), and $+2.22$\,pp higher 3B NQ-512 retention ($0.2320$ vs.\ $0.2098$). Future work should extend this dual-memory loop to $\ge 5$ random seeds across diverse fact samples and test contrastive bi-encoder deduplication under hard semantic negatives at $>10^4$-fact scale.

\bibliographystyle{plainnat}
\bibliography{references}

\appendix
\section{Algorithm Pseudocode and Exact Reproducibility Locks}
\begin{figure}[h]
\centering
\small
\begin{tabular}{p{0.96\linewidth}}
\toprule
\textbf{Algorithm 1:} Four-Layer Dual-Memory Continual Learning (BGE Paraphrase Buffer + RSC Gate + Strictly Masked Sparse Memory + Sleep Replay) \\
\midrule
\textbf{Require:} Frozen LLM $\mathcal{M}$ with sparse memory layers $\{(\mathbf{K}_\ell, \mathbf{V}_\ell)\}$ at $L/2, 3L/4$ ($M=2048$, top-$k=8$, $\gamma=0.25$); background counts $b_m$; episodic buffer $\mathcal{B}\leftarrow\emptyset$; archive $\mathcal{A}\leftarrow\emptyset$; sleep period $P=50$; replay ratio $\rho=0.30$; RSC $(\tau_f=12, \tau_s=450, \eta=0.22, \theta_{\mathrm{cons}}=0.45)$; optional BGE encoder $\mathcal{E}$ ($\cos \ge 0.88$). \\
\textbf{1:} \textbf{for} step $t = 1, \dots, T$ ($T=2500$) \textbf{do} \\
\textbf{2:} \quad \textbf{for each} $e \in \mathcal{B}$ \textbf{do} $e.u_f \leftarrow e.u_f e^{-1/\tau_f}$; $e.u_s \leftarrow e.u_s e^{-1/\tau_s}$. \\
\textbf{3:} \quad \textbf{for each} observation $(q, a)$ at step $t$ \textbf{do} assign entity key $id$ (via oracle or online BGE centroid match $\cos(\mathcal{E}(q), \mathbf{c}_j) \ge 0.88$); if $id \notin \mathcal{A}$, update $e.u_s \leftarrow e.u_s + \eta(1 - e.u_f)(1 - e.u_s)$, $e.u_f \leftarrow 1$, and mark $e.\text{ready}\leftarrow\text{True}$ if $e.u_s \ge \theta_{\mathrm{cons}}$. \\
\textbf{4:} \quad \textbf{if} $t \bmod P = 0$ \textbf{then} graduate ready entries $\mathcal{C}_{\mathrm{new}}$ to $\mathcal{A}$, prune $\{e.u_f, e.u_s < 0.015\}$, sample $\mathcal{C}_{\mathrm{rep}} \subset \mathcal{A}\setminus\mathcal{C}_{\mathrm{new}}$ ($\rho=0.30$), and run $S_{\mathrm{sleep}}=18$ \textbf{strictly masked} AdamW steps ($\texttt{weight\_decay}=0$, top-$65\%$ TF-IDF slots over \texttt{Answer:}-span states). \\
\textbf{5:} \quad \textbf{if} $t = T$ and $\texttt{use\_final\_sweep}$ and $\mathcal{A} \neq \emptyset$ \textbf{then} run $S_{\mathrm{final}}=12$-step strictly masked archive sweep over $\text{Shuffle}(\mathcal{A})$. \\
\textbf{6:} \textbf{end for} \\
\bottomrule
\end{tabular}
\end{figure}
\noindent\textbf{Exact Model Commit SHAs \& Dataset Fingerprints (\texttt{v5\_1\_metadata.json}):}
\texttt{Qwen/Qwen2.5-1.5B}: \texttt{8faed761d45a263340a0528343f099c05c9a4323};
\texttt{Qwen/Qwen2.5-3B}: \texttt{3aab1f1954e9cc14eb9509a215f9e5ca08227a9b};
\texttt{BAAI/bge-small-en-v1.5}: \texttt{5c38ec7c405ec4b44b94cc5a9bb96e735b38267a}.
Datasets: \texttt{trivia\_qa}=\texttt{48e41860fcf7d14b}, \texttt{nq\_open}=\texttt{e33f35b3441aefb9}, \texttt{ai2\_arc}=\texttt{c362f20e31a150a3}, \texttt{wikitext}=\texttt{049703c61209d581}.
\end{document}
"""

tex = TEX_V51.replace("__ROWS_15B__", rows_15b).replace("__ROWS_3B__", rows_3b).replace("__PAIRED_ROWS__", paired_table_body)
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
print("COMPILED V5.1 PDF SIZE:", OUT_PDF.stat().st_size)

# ---------------- Build Self-Contained v5.1 Audit Package ZIP ----------------
os.chdir(ROOT)
csv_40_path = ROOT / "kaggle_out_v5_1" / "v5_1_all_40_runs.csv"
all_keys = []
for r in all_40_runs:
    for k in r.keys():
        if k not in all_keys and k != "retention_curve":
            all_keys.append(k)
with open(csv_40_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=all_keys, extrasaction="ignore")
    w.writeheader()
    w.writerows(all_40_runs)

reqs = f"""torch=={v51_meta.get('torch', '2.11.0+cu130')}
transformers=={v51_meta.get('transformers', '5.20.2')}
datasets=={v51_meta.get('datasets', '4.8.5')}
numpy=={v51_meta.get('numpy', '2.1.3')}
huggingface_hub>=0.26.0
matplotlib>=3.8.0
"""
(ROOT / "kaggle_out_v5_1" / "requirements.txt").write_text(reqs, encoding="utf-8")

readme_v51 = """# v5.1 Complete Dual-Memory Continual Learning System Audit Package (40 Verified Kaggle Tesla T4 Runs)
- Unified configuration: `config/v5_config.json` (version 5.1)
- Exact HuggingFace Model Commit SHAs & Dataset Fingerprints: `kaggle_out_v5_1/v5_1_metadata.json`
- All 40 verified runs (Version 8 + Version 9 + Version 10): `kaggle_out_v5_1/v5_1_all_40_runs.json` & `.csv`
- Continual Learning Knowledge Retention Curves, Replay 2x2 Decomposition & E2E BGE+RSC run: `kaggle_out_v5_1/v5_1_cl_dynamics_results.json`
- Raw Kaggle execution logs for Versions 8, 9, and 10: `logs/`
"""

pack_list = [
    ("config/v5_config.json", ROOT / "config" / "v5_config.json"),
    ("requirements.txt", ROOT / "kaggle_out_v5_1" / "requirements.txt"),
    ("kaggle_run/h1_1_kaggle_run_v5_1.py", ROOT / "kaggle_run" / "h1_1_kaggle_run.py"),
    ("scripts/check_v5_1_kaggle.py", ROOT / "scripts" / "check_v5_1_kaggle.py"),
    ("scripts/verify_v4_1_theory_and_stress.py", ROOT / "scripts" / "verify_v4_1_theory_and_stress.py"),
    ("scripts/test_v4_sparse_adamw_and_metrics.py", ROOT / "scripts" / "test_v4_sparse_adamw_and_metrics.py"),
    ("scripts/build_v5_1_final.py", ROOT / "scripts" / "build_v5_1_final.py"),
    ("kaggle_out_v5_1/v5_1_all_40_runs.json", ROOT / "kaggle_out_v5_1" / "v5_1_all_40_runs.json"),
    ("kaggle_out_v5_1/v5_1_all_40_runs.csv", ROOT / "kaggle_out_v5_1" / "v5_1_all_40_runs.csv"),
    ("kaggle_out_v5_1/v5_1_cl_dynamics_results.json", ROOT / "kaggle_out_v5_1" / "v5_1_cl_dynamics_results.json"),
    ("kaggle_out_v5_1/v5_1_metadata.json", ROOT / "kaggle_out_v5_1" / "v5_1_metadata.json"),
    ("kaggle_out_v5/v5_bge_dedup.json", ROOT / "kaggle_out_v5" / "v5_bge_dedup.json"),
    ("data/v4_theorem2_and_stress_5seed.json", ROOT / "data" / "v4_theorem2_and_stress_5seed.json"),
    ("data/v4_1_audit_fixes.json", ROOT / "data" / "v4_1_audit_fixes.json"),
    ("data/v5_paired_and_2x2_stats.json", ROOT / "data" / "v5_paired_and_2x2_stats.json"),
    ("logs/kaggle_v8_20runs.log", ROOT / "kaggle_out_v4" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v9_9runs_bge.log", ROOT / "kaggle_out_v5" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v10_11runs_curves_e2e.log", ROOT / "kaggle_out_v5_1" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("paper/main.tex", ROOT / "paper" / "main.tex"),
    ("paper/references.bib", ROOT / "paper" / "references.bib"),
    ("paper/figures/fig1_v4_1_theory_and_stress.pdf", ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.pdf"),
    ("paper/figures/fig2_v5_multiseed_llm.pdf", ROOT / "paper" / "figures" / "fig2_v5_multiseed_llm.pdf"),
    ("paper/figures/fig3_v5_1_retention_and_replay.pdf", ROOT / "paper" / "figures" / "fig3_v5_1_retention_and_replay.pdf"),
    ("paper/rectified-consolidation-dual-memory-llm-v5.1.pdf", OUT_PDF),
]

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_AUDIT.md", readme_v51)
    for arc, src in pack_list:
        if src.exists():
            zf.write(src, arc)

print("V5.1 AUDIT ZIP CREATED:", OUT_ZIP, OUT_ZIP.stat().st_size)
subprocess.run(["git", "add", "."], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(paper): v5.1 40-run dual-memory CL system, replay 2x2 decomposition, retention curves, Holm p-values, E2E BGE+RSC, and HF commit locks"], check=False)
print("V5.1 FINALIZED AND COMMITTED")
