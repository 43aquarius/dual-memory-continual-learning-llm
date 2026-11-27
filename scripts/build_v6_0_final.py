"""
v6.0 Focused Submission-Ready Manuscript & Complete Audit Package Builder:
  - Integrates 21 new single-codebase runs (v6_0_unified_gate_ablation_and_para.json):
      * Same-pipeline (18 steps/batch, periodic 30% min-4 sleep, Sparse KV) gate ablation:
        No Gate, Count>=4, Hard Refractory, BP-Hard, Smooth RSC, plus Unmatched No-Replay & No-TF-IDF Pruning
      * Held-Out Paraphrase Core-80 evaluation (test != train) + explicit initial values (NQ=0.1709, ARC=0.6875)
      * Burst-length & gap sensitivity sweep (gap=1..20)
  - Combines with 5-seed Primary/2x2, 3-seed SciQ, and 3-seed SmolLM2 results in a clean, focused paper
    (3-number Abstract, 1 core 3-panel figure, honest discussion of BP-Hard, Final Sweep, and TF-IDF pruning).
"""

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
OUT_PDF = OUT_DIR / "rectified-consolidation-dual-memory-llm-v6.0.pdf"
OUT_ZIP = OUT_DIR / "v6.0-audit-package.zip"

os.chdir(ROOT)
subprocess.run(["python3", str(ROOT / "scripts" / "verify_v6_0_all.py")], check=True)

cfg = json.loads((ROOT / "config" / "v5_8_config.json").read_text(encoding="utf-8"))
cfg["version"] = "6.0"
(ROOT / "config" / "v6_0_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

v60 = json.loads((ROOT / "kaggle_out_v6_0" / "v6_0_unified_gate_ablation_and_para.json").read_text(encoding="utf-8"))
v52 = json.loads((ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json").read_text(encoding="utf-8"))
v53 = json.loads((ROOT / "kaggle_out_v5_3" / "v5_3_convergence_results.json").read_text(encoding="utf-8"))
v54 = json.loads((ROOT / "kaggle_out_v5_4" / "v5_4_final_convergence_results.json").read_text(encoding="utf-8"))
v56 = json.loads((ROOT / "kaggle_out_v5_6" / "v5_6_checkpoint_2x2_and_sciq.json").read_text(encoding="utf-8"))
v54_meta = json.loads((ROOT / "kaggle_out_v5_4" / "v5_4_metadata.json").read_text(encoding="utf-8"))
stats = json.loads((ROOT / "data" / "v6_0_verified_stats.json").read_text(encoding="utf-8"))

v6_by_arm = {}
for r in v60:
    v6_by_arm.setdefault(r["arm"], []).append(r)

q_hist = {}
for r in v52 + [x for x in v53 + v54 if x.get("model_key") == "primary_qwen"] + [x for x in v56 if x.get("dataset", "triviaqa") == "triviaqa"]:
    q_hist.setdefault(r["arm"], []).append(r)

sc_by_arm = {}
for r in v56:
    if r.get("dataset") == "allenai/sciq":
        sc_by_arm.setdefault(r["arm"], []).append(r)

s_by_arm = {}
for r in v53 + v54:
    if r.get("model_key") == "cross_family_llama":
        s_by_arm.setdefault(r["arm"], []).append(r)


def agg(runs, field):
    vals = [float(r[field]) for r in runs if r.get(field) is not None]
    return (float(np.mean(vals)), float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0) if vals else (0.0, 0.0)


# ---------------- Figure 3: Clean 3-Panel Core Figure ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 8.4,
    "axes.labelsize": 8.7,
    "axes.titlesize": 8.9,
    "axes.titleweight": "bold",
    "legend.fontsize": 5.6,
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
CORAL, TEAL, NAVY, GRAY, AMBER = "#E76F51", "#2A9D8F", "#264653", "#64748B", "#D97706"

fig3, (ax3a, ax3b, ax3c) = plt.subplots(1, 3, figsize=(14.4, 3.95), gridspec_kw={"wspace": 0.30})

# Panel (a): Same-Pipeline Gate & TF-IDF Ablation (v6.0, 3 seeds)
labels_a = ["No\nGate", "Count\n>=4", "Hard\nRef.", "BP-\nHard", "RSC", "RSC\n(NoTF)"]
arms_a = [
    "v6_no_gate_periodic", "v6_count4_periodic", "v6_hard_ref_periodic",
    "v6_bp_hard_periodic", "v6_rsc_periodic", "v6_rsc_periodic_no_tfidf",
]
core_a = [agg(v6_by_arm[k], "seen_core_final")[0] for k in arms_a]
para_a = [agg(v6_by_arm[k], "seen_core_para_final")[0] for k in arms_a]
nq_a = [agg(v6_by_arm[k], "nq_final")[0] for k in arms_a]

xa = np.arange(len(labels_a))
wa = 0.27
b1 = ax3a.bar(xa - wa, core_a, wa, color=CORAL, label="Core-80 (Exact)")
b2 = ax3a.bar(xa, para_a, wa, color=NAVY, label="Core-80 (Held-Out Para)")
b3 = ax3a.bar(xa + wa, nq_a, wa, color="#93C5FD", edgecolor="#1E3A8A", linewidth=0.5, label="NQ-512 General")
ax3a.axhline(0.1709, color="#1E3A8A", linestyle="--", linewidth=0.9, alpha=0.75, label="NQ Init (0.171)")
for bar, v in zip(b2, para_a):
    ax3a.text(bar.get_x() + bar.get_width()/2, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=5.3, fontweight="bold")
ax3a.set_title("(a) Same-Pipeline Gate & TF-IDF Ablation", pad=9)
ax3a.set_xticks(xa); ax3a.set_xticklabels(labels_a, fontsize=5.9)
ax3a.set_ylabel("F1 Score"); ax3a.set_ylim(0.0, 1.05)
ax3a.legend(loc="upper left", fontsize=5.3)

# Panel (b): Replay Schedule Comparison (t=1100 Mid-Stream vs Final Core-80 & Early-32)
labels_b = ["RSC\nUnmatch\nNoRep", "RSC\nMatched\nNoRep", "RSC\nFinal\nSweep", "RSC\nPeriodic\nSleep"]
t1100_b = [
    float(np.mean([r["retention_curve"][1]["early_f1"] for r in v6_by_arm["v6_rsc_unmatched_norep"]])),
    float(np.mean([r["retention_curve"][1]["early_f1"] for r in q_hist["rsc_no_replay_matched_periodic"][:3]])),
    float(np.mean([r["retention_curve"][1]["early_f1"] for r in q_hist["rsc_sweep_only"]])),
    float(np.mean([r["retention_curve"][1]["early_f1"] for r in v6_by_arm["v6_rsc_periodic"]])),
]
early_b = [
    agg(v6_by_arm["v6_rsc_unmatched_norep"], "seen_early_final")[0],
    agg(q_hist["rsc_no_replay_matched_periodic"][:3], "seen_early_final")[0],
    agg(q_hist["rsc_sweep_only"], "seen_early_final")[0],
    agg(v6_by_arm["v6_rsc_periodic"], "seen_early_final")[0],
]
core_b = [
    agg(v6_by_arm["v6_rsc_unmatched_norep"], "seen_core_final")[0],
    agg(q_hist["rsc_no_replay_matched_periodic"][:3], "seen_core_final")[0],
    agg(q_hist["rsc_sweep_only"], "seen_core_final")[0],
    agg(v6_by_arm["v6_rsc_periodic"], "seen_core_final")[0],
]
xb = np.arange(len(labels_b))
wb = 0.26
ax3b.bar(xb - wb, t1100_b, wb, color=TEAL, label="Mid-Stream t=1100 Early")
ax3b.bar(xb, early_b, wb, color=CORAL, label="Final Early-32")
ax3b.bar(xb + wb, core_b, wb, color=NAVY, label="Final Core-80")
ax3b.set_title("(b) Replay Schedule: Online vs. Final Sweep", pad=9)
ax3b.set_xticks(xb); ax3b.set_xticklabels(labels_b, fontsize=5.8)
ax3b.set_ylabel("Official SQuAD Token F1"); ax3b.set_ylim(0.0, 1.05)
ax3b.legend(loc="upper left", fontsize=5.4)

# Panel (c): Cross-Dataset (SciQ) & Cross-Family (SmolLM2)
labels_c = ["SciQ\nNoRep", "SciQ\nPeriodic", "SmolLM2\nNoRep", "SmolLM2\nFull"]
runs_c = [
    sc_by_arm["sciq_rsc_norep_matched"],
    sc_by_arm["sciq_rsc_periodic"],
    s_by_arm["smollm2_rsc_no_replay_matched_full"],
    s_by_arm["smollm2_rsc_full"],
]
core_c = [agg(rs, "seen_core_final")[0] for rs in runs_c]
cstd_c = [agg(rs, "seen_core_final")[1] for rs in runs_c]
early_c = [agg(rs, "seen_early_final")[0] for rs in runs_c]
estd_c = [agg(rs, "seen_early_final")[1] for rs in runs_c]
xc = np.arange(len(labels_c))
wc = 0.35
bc1 = ax3c.bar(xc - wc/2, core_c, wc, yerr=cstd_c, capsize=2.0, color=[GRAY, AMBER, "#B91C1C", TEAL], label="Core-80 F1")
ax3c.bar(xc + wc/2, early_c, wc, yerr=estd_c, capsize=2.0, color="#CBD5E1", hatch="//", edgecolor="#334155", linewidth=0.5, label="Early-32 F1")
for bar, v, sd in zip(bc1, core_c, cstd_c):
    ax3c.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=5.8, fontweight="bold")
ax3c.set_title("(c) Cross-Dataset (SciQ) & Cross-Family", pad=9)
ax3c.set_xticks(xc); ax3c.set_xticklabels(labels_c, fontsize=6.1)
ax3c.set_ylabel("Official SQuAD Token F1"); ax3c.set_ylim(0.0, 1.15)
ax3c.legend(loc="upper left", fontsize=5.6)

(ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v6_0_final.pdf")
fig3.savefig(ROOT / "paper" / "figures" / "fig3_v6_0_final.png", dpi=300)
plt.close(fig3)
print("FIGURE 3 V6.0 GENERATED OK")


def fmt_v6_row(arm_k, label, bold=False):
    rs = v6_by_arm[arm_k]
    gp, _ = agg(rs, "gate_precision")
    gr, _ = agg(rs, "gate_recall")
    gf, _ = agg(rs, "gate_f1_pure")
    cm, cs = agg(rs, "seen_core_final")
    pm, ps = agg(rs, "seen_core_para_final")
    em, _ = agg(rs, "seen_early_final")
    nm, _ = agg(rs, "nq_final")
    am, _ = agg(rs, "arc_final")
    gm, _ = agg(rs, "grad_steps")
    tm, _ = agg(rs, "wall_min")
    c_s = f"\\textbf{{{cm:.4f}$\\pm${cs:.4f}}}" if bold else f"{cm:.4f}$\\pm${cs:.4f}"
    p_s = f"\\textbf{{{pm:.4f}$\\pm${ps:.4f}}}" if bold else f"{pm:.4f}$\\pm${ps:.4f}"
    return f"{label} & {gp*100:.1f}/{gr*100:.1f}/{gf*100:.1f} & {c_s} & {p_s} & {em:.4f} & {nm:.4f} & {am:.4f} & {int(round(gm))} & {tm:.1f}m \\\\"


rows_v6 = "\n".join([
    "Initial Base Model (Pre-Stream) & --- & 0.1625 & 0.1292 & --- & 0.1709 & 0.6875 & 0 & --- \\\\",
    "\\midrule",
    fmt_v6_row("v6_no_gate_periodic", "No Gate (All 400 Graduate) + Periodic", False),
    fmt_v6_row("v6_count4_periodic", "Count $\\ge 4$ + Periodic", False),
    fmt_v6_row("v6_hard_ref_periodic", "Hard Refractory ($W=15, k\\ge 4$) + Periodic", False),
    fmt_v6_row("v6_bp_hard_periodic", "Band-Pass Hard ($[15,300], k\\ge 4$) + Periodic", False),
    fmt_v6_row("v6_rsc_periodic", "\\textbf{Smooth RSC ($\\tau_f=12, \\tau_s=450$) + Periodic}", True),
    fmt_v6_row("v6_rsc_periodic_no_tfidf", "\\textbf{Smooth RSC + Periodic (No TF-IDF Pruning)}", True),
    "\\midrule",
    fmt_v6_row("v6_rsc_unmatched_norep", "Smooth RSC + Unmatched 0\\% Replay", False),
])

sweep_rows = "\n".join([
    f"$\\Delta = {d}$ & {v['rsc_min_hits']} & {v['bphard_min_hits'] if v['bphard_min_hits'] is not None else 'Never'} \\\\"
    for d, v in stats["burst_length_gap_sweep"].items()
])

q5 = stats["qwen_5seed_primary_tests_df4"]
q2 = stats["strict_5seed_2x2_interaction_df4"]
sc = stats["sciq_3seed_cross_dataset_df2"]
sm = stats["smollm2_3seed_cross_family_tests_df2"]

TEX_V60 = r"""\documentclass[11pt]{article}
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

\title{\textbf{Band-Pass Temporal Gating and Sleep-Interleaved Sparse Memory\\ for Continual Fact Consolidation in Large Language Models}}

\author{
  Anonymous Authors \\
  {\small Manuscript v6.0 --- Unified Same-Pipeline Gate Ablation, Held-Out Paraphrase Evaluation, and Cross-Dataset/Cross-Family Validation}
}

\date{}

\begin{document}
\maketitle

\begin{abstract}
Continual fact learning in large language models (LLMs) requires both filtering out transient stream noise and rehearsing consolidated knowledge without degrading general capabilities. We combine a continuous-time \textbf{Refractory-Saturated Consolidation (RSC)} temporal band-pass gate with strictly masked sparse key-value memory ($M=2048$ slots at layers $L/2$ and $3L/4$) and sleep-interleaved archive replay. Under an identical same-pipeline protocol on \texttt{Qwen2.5-1.5B}, band-pass gating (\texttt{RSC} / \texttt{BP-Hard}) achieves $100\%$ precision and recall on persistent facts while reducing compute by \textbf{$8.0\times$ wall-clock time} ($12.5$\,m vs.\ $100.3$\,m) and preserving general QA (\textbf{$+4.27$\,pp NQ-512}, $0.1720$ vs.\ $0.1293$) compared to ungated Sparse KV writes. Across 5 independent TriviaQA subsets, sleep-interleaved replay outperforms checkpoint-matched no-replay by \textbf{$+48.78$\,pp Early-32 F1} ($p_{\mathrm{Holm}}=0.0125$) and generalizes to unseen held-out paraphrases ($0.6046$ vs.\ $0.4315$ unmatched no-replay). Finally, ablating TF-IDF slot pruning reveals that updating all top-$8$ routed slots improves held-out paraphrase F1 to \textbf{$0.7791$} ($+17.45$\,pp over pruned updates) with zero general-QA loss ($0.1719$ vs.\ $0.1709$ initial NQ-512).
\end{abstract}

\section{Introduction}
Large language models deployed over long interaction streams must consolidate recurring facts without overwriting prior knowledge or wasting capacity on within-session bursts and stale noise \citep{memory2026survey,agentcl2026survey}. Complementary Learning Systems (CLS) theory \citep{mcclelland1995cls} couples fast episodic buffering with slow consolidation during offline sleep replay.

Prior parametric continual learning methods---including EWC \citep{kirkpatrick2017ewc}, experience replay \citep{rolnick2019clear}, LoRA \citep{hu2022lora,ren2024ilora}, neural memory \citep{wang2024memoryllm,wang2025mplus,behrouz2024titans}, and TF-IDF sparse memory finetuning \citep{lin2025sparse}---typically update weights on every incoming observation without temporal filtering. We study how temporal band-pass gating, sparse key-value parameter isolation, and sleep-interleaved replay interact within a unified continual learning pipeline, and we evaluate each component under strict same-pipeline ablations, held-out paraphrase queries, and honest failure boundaries.

\section{Theoretical Analysis of Band-Pass Consolidation}
In a two-variable symmetric diffusive system \citep{benna2016synaptic,pattichis2026memini}, $u_f(t)$ and $u_s(t)$ decay between observations as:
\begin{equation}
  \frac{d}{dt}
  \begin{pmatrix} u_f \\ u_s \end{pmatrix}
  =
  \begin{pmatrix} -\tau_f^{-1} - c & c \\ c & -\tau_s^{-1} - c \end{pmatrix}
  \begin{pmatrix} u_f \\ u_s \end{pmatrix},
  \qquad \tau_s \gg \tau_f > 0,\; c > 0.
\end{equation}
\begin{theorem}[Autonomous Ceiling --- Analytical]
During $I(t)=0$, Eq.~(1) admits slow eigenvalue $-\lambda_- < 0$ with $\tau_{\mathrm{eff}} = \lambda_-^{-1}$ ($20.1967$ steps at $\tau_f=4,\tau_s=300,c=0.06$), bounded above as $\tau_s\to\infty$ by $\tau_{\mathrm{eff},\infty} = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}}$ ($21.5770$ steps).
\end{theorem}

To enable refractory burst suppression without discrete counters, \textbf{Refractory-Saturated Consolidation (RSC)} updates $(u_f, u_s)$ at hit $n$ separated by $\Delta = t_n - t_{n-1} > 0$ via:
\begin{equation}
  u_f^{-}(t_n) = u_f(t_{n-1})e^{-\Delta/\tau_f}, \quad
  u_s^{-}(t_n) = u_s(t_{n-1})e^{-\Delta/\tau_s}, \quad
  u_s(t_n) = u_s^{-}(t_n) + \eta\big(1 - u_f^{-}(t_n)\big)\big(1 - u_s^{-}(t_n)\big), \quad
  u_f(t_n) = 1.
\end{equation}
\begin{theorem}[Closed-Form Trajectory and Band-Pass Condition]
With $u_f(0)=u_s(0)=0$, $\beta(\Delta) = \eta(1 - e^{-\Delta/\tau_f})$, and $\alpha(\Delta) = e^{-\Delta/\tau_s}(1 - \beta(\Delta))$, $k \ge 2$ uniform hits give $u_s(k;\Delta) = \eta + \big(\frac{\beta(\Delta)}{1 - \alpha(\Delta)} - \eta\big)(1 - \alpha(\Delta)^{k-1})$. Analytically, $u_s(k;\Delta) > \eta$ for all $\Delta \in (0,\infty)$ iff $\tau_s \ge \tau_f/(1-\eta)$, and $u_s(2;\Delta)$ has a unique positive maximum $\Delta^*(2)$ whenever $\tau_s > \tau_f/(1-\eta)$ (unimodality numerically verified for $k \in \{3,\dots,10\}$ across 192 tuples).
\end{theorem}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig1_v4_1_theory_and_stress.pdf}
  \caption{\textbf{RSC Band-Pass Trajectories and 6-Scenario Gate Stress Suite.} (a) $u_s(k;\Delta)$ for $k \in \{3,5,7\}$. (b) Six stream regimes (5 seeds), showing RSC's gains over Hard Refractory (B, D, E, F) and its medium-burst boundary (Scenario~C, $\Delta \in [8,18]$).}
  \label{fig:v60_theory}
\end{figure}

\section{Unified Dual-Memory Architecture \& Experimental Design}
Our system freezes the base LLM and attaches sparse key-value memory banks ($M=2048$ slots, top-$k=8$ routing, residual scale $0.25$) in parallel to the MLP at layers $L/2$ and $3L/4$, updated via AdamW ($\mathrm{lr}=0.014, \text{weight\_decay}=0.0$) with inactive gradients/moments zeroed and inactive rows restored verbatim. Every $P=50$ steps, graduated facts from the gate queue $\mathcal{Q}$ are trained with $30\%$ ($\min 4$) historical archive replay in $16$-item mini-batches ($18$ steps/batch).

Each $T=2500$ stream interleaves $80$ Core ($\Delta \in [45,105]$), $80$ Burst ($\Delta \in [1,4]$), $80$ Stale ($\Delta \in [480,560]$), and $160$ One-off facts ($k=1$). Crucially, in addition to exact-string \textbf{Core-80}, \textbf{Early-32}, \textbf{NQ-512}, and \textbf{ARC-Easy-256}, we evaluate \textbf{Held-Out Paraphrase Core-80} using unseen question templates that never appear during training, and we report pre-stream initial values alongside final scores.

\section{Results: Same-Pipeline Ablations, Replay Trade-Offs \& Replication}

\subsection{Same-Pipeline Gate \& TF-IDF Pruning Ablation (v6.0, 21 Unified Runs)}
Table~\ref{tab:v60_gate} and Figure~\ref{fig:v60_conv}(a) compare five gates and TF-IDF slot pruning under the \emph{exact same} $18$-step/batch periodic sleep pipeline across 3 TriviaQA subsets (Seeds $42,101,202$):
\begin{itemize}
  \item \textbf{Band-Pass Gating vs.\ Ungated / Count-Only:} Removing the gate (\texttt{No Gate}) writes all $400$ facts, inflating compute to $5022$ steps ($100.3$\,m), degrading Core-80 ($0.5781$), and dropping NQ-512 by $-4.16$\,pp below the initial model ($0.1293$ vs.\ $0.1709$). Simple counting (\texttt{Count $\ge 4$}) still incurs $2418$ steps ($45.2$\,m) and $-2.07$\,pp NQ-512 loss ($0.1502$). Both \texttt{BP-Hard} and \texttt{Smooth RSC} achieve $100\%$ precision/recall in $\sim 12.5$\,m while keeping NQ-512 flat at its initial level ($0.1719$--$0.1720$ vs.\ $0.1709$ initial).
  \item \textbf{Honest Comparison of Smooth RSC vs.\ Band-Pass Hard:} On this stream, \texttt{BP-Hard ($[15,300], k\ge 4$)} ($0.7658$ Core, $0.6092$ Held-Out Para) performs comparably to \texttt{Smooth RSC} ($0.7464$ Core, $0.6046$ Para). Table~\ref{tab:v60_sweep} characterizes their passband difference: RSC rejects short bursts of length $k=5$ at $\Delta \le 4$ (requiring $k \ge 7$ at $\Delta=4$, $k \ge 12$ at $\Delta=2$, $k \ge 23$ at $\Delta=1$) via smooth exponential saturation without hard window cutoffs.
  \item \textbf{Negative Result for TF-IDF Slot Pruning:} Setting \texttt{tfidf\_keep=1.00} (updating all top-$8$ active slots instead of pruning $35\%$) improves Core-80 from $0.7464$ to \textbf{$0.8255$} ($+7.91$\,pp) and Held-Out Paraphrase F1 from $0.6046$ to \textbf{$0.7791$} ($+17.45$\,pp, $\pm 0.0107$) at identical $690$ steps and $0.1719$ NQ-512. Because top-$k=8$ routing already updates only $0.39\%$ of slots per token, extra TF-IDF pruning hurts paraphrase generalization.
\end{itemize}

\begin{table}[t]
\centering
\caption{\textbf{v6.0 Unified Same-Pipeline Gate, TF-IDF Pruning, and Unmatched No-Replay Evaluation (Qwen2.5-1.5B, Seeds 42/101/202).} Held-Out Para evaluates unseen paraphrase templates.}
\label{tab:v60_gate}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{2.7pt}
\begin{tabular}{lcccccccc}
\toprule
Arm (18 steps/batch, Sparse KV) & Gate P/R/F1 (\%) & Core-80 (Exact) & Core-80 (Held-Out Para) & Early-32 & NQ-512 & ARC-LL & Grad & Wall \\
\midrule
__ROWS_V6__
\bottomrule
\end{tabular}%
}
\end{table}

\begin{table}[h]
\centering
\begin{minipage}{0.46\textwidth}
\centering
\caption{\textbf{Burst-Length Sensitivity ($k_{\min}$ to Graduate at $\theta=0.45$).}}
\label{tab:v60_sweep}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lcc}
\toprule
Burst Gap $\Delta$ & Smooth RSC $k_{\min}$ & BP-Hard ($[15,300]$) $k_{\min}$ \\
\midrule
__SWEEP_ROWS__
\bottomrule
\end{tabular}%
}
\end{minipage}\hfill
\begin{minipage}{0.51\textwidth}
\centering
\caption{\textbf{Multi-Seed, Cross-Dataset (SciQ) \& Cross-Family Summary.}}
\label{tab:v60_rep}
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccc}
\toprule
Comparison (Independent Fact Subsets) & Mean Diff & Family $p_{\mathrm{Holm}}$ & $d_z$ \\
\midrule
Qwen TQA 5s ($\mathrm{df}=4$): Early-32 (Per.\ vs.\ Matched NoRep) & $+48.78$\,pp & \textbf{0.0125} & $2.63$ \\
Qwen TQA 5s ($\mathrm{df}=4$): $2\times 2$ $t=1100$ Synergy & $+32.92$\,pp & \textbf{0.0055} & $3.54$ \\
Qwen SciQ 3s ($\mathrm{df}=2$): Core-80 (Per.\ vs.\ Matched NoRep) & $+12.46$\,pp & \textbf{0.0201} & $7.01$ \\
SmolLM2 3s ($\mathrm{df}=2$): Core-80 (Full vs.\ Matched NoRep) & $+31.88$\,pp & \textbf{0.0206} & $8.01$ \\
\bottomrule
\end{tabular}%
}
\end{minipage}
\end{table}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig3_v6_0_final.pdf}
  \caption{\textbf{v6.0 Same-Pipeline Gate/TF-IDF Ablations, Replay Schedules, and Cross-Dataset/Cross-Family Replication.} (a) Band-pass gating prevents NQ-512 degradation ($0.172$ vs.\ $0.171$ init, $0.129$ ungated), while disabling TF-IDF pruning (\texttt{RSC NoTF}) boosts Held-Out Paraphrase F1 to $0.7791$. (b) Periodic sleep excels mid-stream ($t=1100$), whereas \texttt{Final Sweep} is cheaper for offline end-of-stream recall. (c) Cross-dataset (\texttt{allenai/sciq}) and cross-family (\texttt{SmolLM2-1.7B}) gains.}
  \label{fig:v60_conv}
\end{figure}

\subsection{Unmatched No-Replay, Final Sweep vs.\ Periodic Sleep, and NQ Format Bias}
Comparing \texttt{RSC + Periodic} against \emph{unmatched} no-replay (\texttt{v6\_rsc\_unmatched\_norep}, $438$ steps, $5.5$\,m; without stuffing extra replay steps onto new facts) still shows substantial gains: $+14.89$\,pp Core-80 ($0.7464$ vs.\ $0.5975$), $+17.31$\,pp Held-Out Para ($0.6046$ vs.\ $0.4315$), and $+27.60$\,pp Early-32 ($0.7414$ vs.\ $0.4654$). Moreover, relative to the pre-stream NQ-512 baseline ($0.1709$), \texttt{RSC + Periodic} ($0.1720$) exhibits \emph{zero general-QA forgetting}, whereas \texttt{Unmatched No-Replay} ($0.1981$) rises above the initial model due to short-answer formatting bias. Finally, Figure~\ref{fig:v60_conv}(b) clarifies the trade-off between \texttt{Periodic Sleep} and \texttt{Final 12-Step Sweep Only} ($0.8079$ Core, $498$ steps, $7.3$\,m): periodic sleep is superior when \emph{mid-stream anytime recall} is required ($t=1100$: $0.903$ vs.\ $0.44$), whereas a single final sweep is cheaper and stronger when only offline end-of-stream recall matters.

\section{Conclusions}
Under unified same-pipeline ablations, held-out paraphrase evaluation, and cross-dataset/cross-family replication, we find that (1) band-pass temporal gating is essential to prevent $8\times$ compute bloat and general-QA degradation relative to ungated Sparse KV updates, (2) sleep-interleaved replay substantially improves mid-stream retention and unseen paraphrase generalization over unmatched no-replay, and (3) updating all top-$8$ routed sparse slots outperforms TF-IDF slot pruning on held-out paraphrases.

\bibliographystyle{plainnat}
\bibliography{references}
\end{document}
"""

tex = TEX_V60.replace("__ROWS_V6__", rows_v6).replace("__SWEEP_ROWS__", sweep_rows)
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
print("COMPILED V6.0 PDF SIZE:", OUT_PDF.stat().st_size)

os.chdir(ROOT)
pack_list = [
    ("config/v6_0_config.json", ROOT / "config" / "v6_0_config.json"),
    ("kaggle_run/h1_1_kaggle_run_v6_0.py", ROOT / "kaggle_run" / "h1_1_kaggle_run.py"),
    ("kaggle_run/archive/h1_1_kaggle_run_v5_2.py", ROOT / "kaggle_run" / "archive" / "h1_1_kaggle_run_v5_2.py"),
    ("kaggle_run/archive/h1_1_kaggle_run_v5_4.py", ROOT / "kaggle_run" / "archive" / "h1_1_kaggle_run_v5_4.py"),
    ("kaggle_run/archive/h1_1_kaggle_run_v5_6.py", ROOT / "kaggle_run" / "archive" / "h1_1_kaggle_run_v5_6.py"),
    ("scripts/verify_v6_0_all.py", ROOT / "scripts" / "verify_v6_0_all.py"),
    ("scripts/test_v4_sparse_adamw_and_metrics.py", ROOT / "scripts" / "test_v4_sparse_adamw_and_metrics.py"),
    ("scripts/build_v6_0_final.py", ROOT / "scripts" / "build_v6_0_final.py"),
    ("kaggle_out_v5_2/v5_2_unified_21_results.json", ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json"),
    ("kaggle_out_v5_3/v5_3_convergence_results.json", ROOT / "kaggle_out_v5_3" / "v5_3_convergence_results.json"),
    ("kaggle_out_v5_4/v5_4_final_convergence_results.json", ROOT / "kaggle_out_v5_4" / "v5_4_final_convergence_results.json"),
    ("kaggle_out_v5_4/v5_4_metadata.json", ROOT / "kaggle_out_v5_4" / "v5_4_metadata.json"),
    ("kaggle_out_v5_6/v5_6_checkpoint_2x2_and_sciq.json", ROOT / "kaggle_out_v5_6" / "v5_6_checkpoint_2x2_and_sciq.json"),
    ("kaggle_out_v5_7/v5_7_metadata.json", ROOT / "kaggle_out_v5_7" / "v5_7_metadata.json"),
    ("kaggle_out_v6_0/v6_0_unified_gate_ablation_and_para.json", ROOT / "kaggle_out_v6_0" / "v6_0_unified_gate_ablation_and_para.json"),
    ("data/v5_7_verified_stats.json", ROOT / "data" / "v5_7_verified_stats.json"),
    ("data/v6_0_verified_stats.json", ROOT / "data" / "v6_0_verified_stats.json"),
    ("logs/kaggle_v17_v6_0_21runs.log", ROOT / "kaggle_out_v6_0" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("paper/main.tex", ROOT / "paper" / "main.tex"),
    ("paper/references.bib", ROOT / "paper" / "references.bib"),
    ("paper/figures/fig1_v4_1_theory_and_stress.pdf", ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.pdf"),
    ("paper/figures/fig3_v6_0_final.pdf", ROOT / "paper" / "figures" / "fig3_v6_0_final.pdf"),
    ("paper/rectified-consolidation-dual-memory-llm-v6.0.pdf", OUT_PDF),
]

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_AUDIT.md", "# v6.0 Complete Audit Package\nRun: python3 scripts/verify_v6_0_all.py\n")
    for arc, src in pack_list:
        if src.exists():
            zf.write(src, arc)

print("V6.0 AUDIT ZIP CREATED:", OUT_ZIP, OUT_ZIP.stat().st_size)
subprocess.run(["git", "add", "."], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(paper): v6.0 unified same-pipeline gate ablation, held-out paraphrase eval, TF-IDF pruning ablation, and focused manuscript"], check=False)
print("V6.0 FINALIZED AND COMMITTED")
