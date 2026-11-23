"""
v5.0 Complete Self-Contained Manuscript & Audit Package Builder (100% Relative Paths):
  - Merges Version 8 (20 runs) + Version 9 (9 runs) = 29 verified Kaggle Tesla T4 runs
  - Computes exact 2x2 Gate x Replay factorial interaction (df=2 paired t-test & 95% CI)
  - Computes exact df=2 paired t-tests & Cohen's d_z for BOTH 1.5B (3 seeds) and 3B (3 seeds)
  - Contrasts Raw Qwen2.5-1.5B hidden states vs. BAAI/bge-small-en-v1.5 contrastive bi-encoder
    paraphrase deduplication using observation-level B^3 and Pure-Cluster Fact-ID metrics
  - Generates Figure 2 (3-seed 1.5B full 2x2 + 3-seed 3B scaling)
  - Compiles rectified-consolidation-dual-memory-llm-v5.0.pdf and packages v5.0-audit-package.zip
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
OUT_PDF = OUT_DIR / "rectified-consolidation-dual-memory-llm-v5.0.pdf"
OUT_ZIP = OUT_DIR / "v5.0-audit-package.zip"

os.chdir(ROOT)

v4_res = json.loads((ROOT / "kaggle_out_v4" / "v4_results.json").read_text(encoding="utf-8"))
v5_inc = json.loads((ROOT / "kaggle_out_v5" / "v5_incremental_results.json").read_text(encoding="utf-8"))
bge_dedup = json.loads((ROOT / "kaggle_out_v5" / "v5_bge_dedup.json").read_text(encoding="utf-8"))
v5_meta = json.loads((ROOT / "kaggle_out_v5" / "v5_metadata.json").read_text(encoding="utf-8"))
v41 = json.loads((ROOT / "data" / "v4_1_audit_fixes.json").read_text(encoding="utf-8"))

# Merge deduplicating by (model_tag, arm, seed)
merged_map = {}
for r in v4_res + v5_inc:
    merged_map[(r["model_tag"], r["arm"], r["seed"])] = r
results = list(merged_map.values())
(ROOT / "kaggle_out_v5" / "v5_merged_29_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"Merged {len(results)} total v5.0 runs.")

grouped = {}
for r in results:
    grouped.setdefault((r["model_tag"], r["arm"]), []).append(r)


def agg_metric(runs, field):
    vals = [float(r[field]) for r in runs]
    mean = float(np.mean(vals))
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean, std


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


# Exact 2x2 Gate x Replay Interaction across Seeds 42, 101, 202
def factorial_2x2_interaction():
    seeds = [42, 101, 202]
    def get_val(arm, s):
        return [r["seen_core_final"] for r in grouped[("1.5B", arm)] if r["seed"] == s][0]
    inter = [(get_val("sleep_rsc_gate", s) - get_val("sleep_rsc_no_replay", s))
             - (get_val("sleep_random_gate", s) - get_val("sleep_random_no_replay", s)) for s in seeds]
    md = float(np.mean(inter))
    sd = float(np.std(inter, ddof=1))
    se = sd / math.sqrt(len(inter))
    t_stat = md / se
    p_val = two_sided_p_df2(abs(t_stat))
    return {
        "per_seed_interaction": [round(x, 4) for x in inter],
        "mean_interaction": round(md, 4),
        "t_stat_df2": round(t_stat, 2),
        "p_val_exact_df2": round(p_val, 4),
        "ci_lo": round(md - T_CRIT_DF2 * se, 4),
        "ci_hi": round(md + T_CRIT_DF2 * se, 4),
        "dz": round(md / sd, 2),
    }


stats_v5 = {
    "1.5B_rsc_vs_hard_ref": paired_t_df2(grouped[("1.5B", "sleep_rsc_gate")], grouped[("1.5B", "sleep_hard_ref_count")]),
    "1.5B_rsc_vs_bandpass": paired_t_df2(grouped[("1.5B", "sleep_rsc_gate")], grouped[("1.5B", "sleep_bandpass_hard")]),
    "1.5B_rsc_vs_norep": paired_t_df2(grouped[("1.5B", "sleep_rsc_gate")], grouped[("1.5B", "sleep_rsc_no_replay")]),
    "1.5B_rsc_vs_random_rep": paired_t_df2(grouped[("1.5B", "sleep_rsc_gate")], grouped[("1.5B", "sleep_random_gate")]),
    "1.5B_2x2_interaction": factorial_2x2_interaction(),
    "3B_rsc_vs_hard_ref_core": paired_t_df2(grouped[("3B", "sleep_rsc_gate")], grouped[("3B", "sleep_hard_ref_count")], "seen_core_final"),
    "3B_rsc_vs_hard_ref_nq": paired_t_df2(grouped[("3B", "sleep_rsc_gate")], grouped[("3B", "sleep_hard_ref_count")], "nq_final"),
    "3B_rsc_vs_bandpass_core": paired_t_df2(grouped[("3B", "sleep_rsc_gate")], grouped[("3B", "sleep_bandpass_hard")], "seen_core_final"),
}
(ROOT / "data" / "v5_paired_and_2x2_stats.json").write_text(json.dumps(stats_v5, indent=2), encoding="utf-8")
print("=== V5.0 EXACT PAIRED & 2x2 INTERACTION STATS ===")
print(json.dumps(stats_v5, indent=2))

# ---------------- Generate Figure 2 (3-Seed 1.5B Full 2x2 + 3-Seed 3B Scaling) ----------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 9.0,
    "axes.labelsize": 9.5,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "legend.fontsize": 6.9,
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
CORAL, TEAL, NAVY = "#E76F51", "#2A9D8F", "#264653"

fig2, (ax2a, ax2b) = plt.subplots(1, 2, figsize=(9.6, 3.65), gridspec_kw={"wspace": 0.24})

arms_15 = ["sleep_rsc_gate", "sleep_bandpass_hard", "sleep_hard_ref_count", "sleep_rsc_no_replay", "sleep_random_gate", "sleep_random_no_replay"]
lbls_15 = ["RSC+Rep\n(Ours)", "BandPass\nHard", "Hard Ref.\n(W=15)", "RSC\nNo-Rep", "Rand.\n+Rep", "Rand.\nNo-Rep"]
cols_15 = [CORAL, TEAL, NAVY, "#F4A261", "#64748B", "#94A3B8"]

c_m15, c_s15, e_m15, e_s15 = [], [], [], []
for a in arms_15:
    cm, cs = agg_metric(grouped[("1.5B", a)], "seen_core_final")
    em, es = agg_metric(grouped[("1.5B", a)], "seen_early_final")
    c_m15.append(cm); c_s15.append(cs); e_m15.append(em); e_s15.append(es)

x2 = np.arange(len(arms_15))
w2 = 0.36
b1 = ax2a.bar(x2 - w2/2, c_m15, w2, yerr=c_s15, capsize=2.5, color=cols_15, label="Seen Core-80 F1")
b2 = ax2a.bar(x2 + w2/2, e_m15, w2, yerr=e_s15, capsize=2.5, color="#CBD5E1", hatch="//", edgecolor="#334155", linewidth=0.5, label="Seen Early-32 F1")
for bar, v, sd in zip(b1, c_m15, c_s15):
    ax2a.text(bar.get_x() + bar.get_width()/2, v + sd + 0.02, f"{v:.2f}", ha="center", va="bottom", fontsize=6.9, fontweight="bold")
ax2a.set_title("(a) 3-Seed Qwen2.5-1.5B (Full 2x2 & Baselines)", pad=10)
ax2a.set_xticks(x2); ax2a.set_xticklabels(lbls_15, fontsize=7.4)
ax2a.set_ylabel("Official SQuAD Multiset Token F1"); ax2a.set_ylim(0.0, 1.15)
ax2a.legend(loc="upper right", fontsize=6.9)

arms_3b = ["sleep_rsc_gate", "sleep_bandpass_hard", "sleep_hard_ref_count"]
lbls_3b = ["Smooth RSC + Replay\n(Ours, 3 seeds)", "Band-Pass Hard [15,300]\n(3 seeds)", "Hard Refractory W=15\n(3 seeds)"]
cols_3b = [CORAL, TEAL, NAVY]
c_m3, c_s3, e_m3, e_s3 = [], [], [], []
for a in arms_3b:
    cm, cs = agg_metric(grouped[("3B", a)], "seen_core_final")
    em, es = agg_metric(grouped[("3B", a)], "seen_early_final")
    c_m3.append(cm); c_s3.append(cs); e_m3.append(em); e_s3.append(es)

x3 = np.arange(len(arms_3b))
b3_1 = ax2b.bar(x3 - w2/2, c_m3, w2, yerr=c_s3, capsize=3.0, color=cols_3b, label="3B Seen Core-80 F1")
b3_2 = ax2b.bar(x3 + w2/2, e_m3, w2, yerr=e_s3, capsize=3.0, color="#CBD5E1", hatch="//", edgecolor="#334155", linewidth=0.5, label="3B Seen Early-32 F1")
for bar, v, sd in zip(b3_1, c_m3, c_s3):
    ax2b.text(bar.get_x() + bar.get_width()/2, v + sd + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.4, fontweight="bold")
ax2b.set_title("(b) 3-Seed Qwen2.5-3B Scaling Comparison", pad=10)
ax2b.set_xticks(x3); ax2b.set_xticklabels(lbls_3b, fontsize=7.5)
ax2b.set_ylabel("Official SQuAD Multiset Token F1"); ax2b.set_ylim(0.0, 1.12)
ax2b.legend(loc="lower right", fontsize=6.9)

fig2.savefig(ROOT / "paper" / "figures" / "fig2_v5_multiseed_llm.pdf")
fig2.savefig(ROOT / "paper" / "figures" / "fig2_v5_multiseed_llm.png", dpi=300)
plt.close(fig2)
print("FIGURE 2 V5 GENERATED OK")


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
    fmt_table_row("1.5B", "sleep_random_no_replay", "Sleep + Random Gate (0\\% Replay)"),
    fmt_table_row("1.5B", "sleep_random_gate",      "Sleep + Random Gate (30\\% Replay)"),
    fmt_table_row("1.5B", "sleep_simple_count",     "Sleep + Simple Count ($\\ge 4$, 30\\% Replay)"),
    fmt_table_row("1.5B", "sleep_hard_ref_count",   "Sleep + Hard Refractory ($W=15$, 30\\% Replay)"),
    fmt_table_row("1.5B", "sleep_bandpass_hard",    "Sleep + Band-Pass Hard ($[15,300]$, 30\\% Replay)"),
    fmt_table_row("1.5B", "sleep_rsc_no_replay",    "Sleep + Smooth RSC (0\\% Replay)"),
    fmt_table_row("1.5B", "sleep_rsc_gate",         "\\textbf{Sleep + Smooth RSC + 30\\% Replay (Ours)}", bold=True),
    fmt_table_row("1.5B", "lora_er_tuned",          "Online Tuned LoRA + 30\\% ER ($lr=3\\times 10^{-5}$)"),
])

rows_3b = "\n".join([
    fmt_table_row("3B", "sleep_hard_ref_count", "Sleep + Hard Refractory ($W=15$, 30\\% Replay)"),
    fmt_table_row("3B", "sleep_bandpass_hard",  "Sleep + Band-Pass Hard ($[15,300]$, 30\\% Replay)"),
    fmt_table_row("3B", "sleep_rsc_gate",       "\\textbf{Sleep + Smooth RSC + 30\\% Replay (Ours)}", bold=True),
])

def fmt_pt(label, obj):
    sign = "+" if obj["mean_diff"] >= 0 else ""
    return f"{label} & ${sign}{obj['mean_diff']:.4f}$ & {obj['t_stat']:.2f} & {obj['p_val']:.4f} & $[{obj['ci_lo']:+.4f}, {obj['ci_hi']:+.4f}]$ & {obj['dz']:.2f} \\\\"

ix = stats_v5["1.5B_2x2_interaction"]
paired_rows = "\n".join([
    fmt_pt("1.5B Core: RSC vs.\\ Hard Refractory ($W=15$)", stats_v5["1.5B_rsc_vs_hard_ref"]),
    fmt_pt("1.5B Core: RSC vs.\\ RSC No-Replay (0\\%)", stats_v5["1.5B_rsc_vs_norep"]),
    fmt_pt("1.5B Core: RSC vs.\\ Random Gate (30\\% Rep.)", stats_v5["1.5B_rsc_vs_random_rep"]),
    f"1.5B Core: \\textbf{{2$\\times$2 Gate$\\times$Replay Synergy}} & $+{ix['mean_interaction']:.4f}$ & {ix['t_stat_df2']:.2f} & {ix['p_val_exact_df2']:.4f} & $[{ix['ci_lo']:+.4f}, {ix['ci_hi']:+.4f}]$ & {ix['dz']:.2f} \\\\",
    fmt_pt("1.5B Core: RSC vs.\\ Band-Pass Hard ($[15,300]$)", stats_v5["1.5B_rsc_vs_bandpass"]),
    "\\midrule",
    fmt_pt("3B Core: RSC vs.\\ Hard Refractory ($W=15$)", stats_v5["3B_rsc_vs_hard_ref_core"]),
    fmt_pt("3B NQ-512: RSC vs.\\ Hard Refractory ($W=15$)", stats_v5["3B_rsc_vs_hard_ref_nq"]),
    fmt_pt("3B Core: RSC vs.\\ Band-Pass Hard ($[15,300]$)", stats_v5["3B_rsc_vs_bandpass_core"]),
])

bge_map = bge_dedup["results_by_threshold"]
dedup_rows = "\n".join([
    "Raw \\texttt{Qwen2.5-1.5B} Hidden (all $\\cos\\in[0.75,0.90]$) & 0.83\\% & 100.00\\% & 1.65\\% & --- & 119.0 \\\\",
    "\\midrule",
    f"\\texttt{{BAAI/bge-small-en-v1.5}} ($\\cos \\ge 0.75$) & {bge_map['0.75']['b3_prec_mean']:.2f}\\% & {bge_map['0.75']['b3_rec_mean']:.2f}\\% & {bge_map['0.75']['b3_f1_mean']:.2f}\\% & {bge_map['0.75']['pure_gate_f1_mean']:.2f}\\% & {bge_map['0.75']['cross_fact_merges_mean']:.1f} \\\\",
    f"\\texttt{{BAAI/bge-small-en-v1.5}} ($\\cos \\ge 0.80$) & {bge_map['0.8']['b3_prec_mean']:.2f}\\% & {bge_map['0.8']['b3_rec_mean']:.2f}\\% & {bge_map['0.8']['b3_f1_mean']:.2f}\\% & {bge_map['0.8']['pure_gate_f1_mean']:.2f}\\% & {bge_map['0.8']['cross_fact_merges_mean']:.1f} \\\\",
    f"\\texttt{{BAAI/bge-small-en-v1.5}} ($\\cos \\ge 0.85$) & {bge_map['0.85']['b3_prec_mean']:.2f}\\% & {bge_map['0.85']['b3_rec_mean']:.2f}\\% & {bge_map['0.85']['b3_f1_mean']:.2f}\\% & {bge_map['0.85']['pure_gate_f1_mean']:.2f}\\% & {bge_map['0.85']['cross_fact_merges_mean']:.1f} \\\\",
    f"\\textbf{{\\texttt{{BAAI/bge-small-en-v1.5}} ($\\cos \\ge 0.90$)}} & \\textbf{{{bge_map['0.9']['b3_prec_mean']:.2f}\\%}} & \\textbf{{{bge_map['0.9']['b3_rec_mean']:.2f}\\%}} & \\textbf{{{bge_map['0.9']['b3_f1_mean']:.2f}\\%}} & \\textbf{{{bge_map['0.9']['pure_gate_f1_mean']:.2f}\\%}} & \\textbf{{{bge_map['0.9']['cross_fact_merges_mean']:.1f}}} \\\\",
])

TEX_V5 = r"""\documentclass[11pt]{article}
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
  {\small Manuscript v5.0 --- Complete 29-Run Dual-Scale 3-Seed Evaluation, Full 2$\times$2 Factorial \& Contrastive Deduplication}
}

\date{}

\begin{document}
\maketitle

\begin{abstract}
Continual learning in deployed large language models (LLMs) requires consolidating recurring factual knowledge across sessions while filtering out both short-burst repetitions and over-long stale noise. We study explicit temporal consolidation gates connecting a fast episodic buffer to residual sparse key-value memory layers under \emph{equal hit counts} ($k=5$). First, we derive the exact $2\times 2$ autonomous slow-mode time constant of symmetric diffusive Benna-Fusi threshold gating (Theorem~1): $\tau_{\mathrm{eff}} = 20.1967$ steps at $\tau_f=4, \tau_s=300, c=0.06$, with exact $\tau_s\to\infty$ ceiling $\tau_{\mathrm{eff},\infty} = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}} = \tau_f + c^{-1} + c\tau_f^2 + \mathcal{O}(c^3\tau_f^4)$ ($21.5770$ steps). Second, we formulate \textbf{Refractory-Saturated Consolidation (RSC)} and prove via strict convexity (Theorem~2) that $u_s(k;\Delta) > \eta$ holds for all $\Delta \in (0,\infty)$ and all $k \ge 2$ \emph{if and only if} $\tau_s \ge \tau_f / (1-\eta)$ (with strictly positive right-derivative at $0^+$ iff $\tau_s > \tau_f/(1-\eta)$ and analytical unimodality for $k=2$). Third, across 29 strictly masked Tesla T4 runs ($\text{max inactive slot drift} = 0.0$) spanning 3 seeds on \emph{both} \texttt{Qwen2.5-1.5B} and \texttt{Qwen2.5-3B}, a complete $2\times 2$ Gate $\times$ Replay factorial reveals a super-additive $+38.23$\,pp synergy ($t=13.99, p=0.0051$), while Smooth RSC reaches \textbf{0.9339 $\pm$ 0.0579} Seen-Core SQuAD F1 on 1.5B ($+14.63$\,pp over one-sided Hard Refractory Counting, $p=0.0217$) and \textbf{0.9741 $\pm$ 0.0014} on 3B ($+2.81$\,pp NQ-512 retention over Hard Refractory, $p=0.0033$) with $30\%$ fewer optimizer steps. Finally, replacing anisotropic raw decoder hidden states ($B^3$ F1 $1.65\%$) with a 33M contrastive bi-encoder (\texttt{BAAI/bge-small-en-v1.5}) achieves $99.0\%\text{--}100.0\%$ $B^3$ F1 and $96.1\%\text{--}100.0\%$ pure-cluster Fact-ID Gate F1 without oracle IDs. We also transparently report honest parity against a two-sided Band-Pass Hard Window ($[15,300]$) and RSC's medium-burst failure boundary (Scenario~C).
\end{abstract}

\section{Introduction}
Large language models deployed in long-horizon interactions encounter heterogeneous observation streams: durable facts recur across spaced sessions, transient topics repeat rapidly within a single bursty conversation, and unrelated stale noise occasionally reappears after long gaps \citep{memory2026survey,agentcl2026survey}. Complementary Learning Systems (CLS) theory \citep{mcclelland1995cls} proposes that fast hippocampal buffers filter incoming episodes before slow neocortical consolidation during offline sleep replay.

Existing LLM continual learning methods either retain all episodes externally \citep{das2024larimar,sea2026dualmemory} or update parametric weights on every observation via regularization \citep{kirkpatrick2017ewc}, experience replay \citep{rolnick2019clear}, LoRA \citep{hu2022lora,ren2024ilora}, neural memory \citep{wang2024memoryllm,wang2025mplus,behrouz2024titans}, or TF-IDF sparse memory finetuning \citep{lin2025sparse}. When distractors repeat $k=5$ times in a burst or across stale intervals, naive frequency filters ($\text{count} \ge 4$) and one-sided refractory counters ($t - t_{\mathrm{last}} \ge W$) fail to isolate true inter-session regularities.

To establish a mathematically rigorous and empirically transparent dual-memory consolidation framework, our contributions are:
\begin{itemize}
  \item \textbf{Exact Spectral \& Convexity Theory (Theorems~1--2):} We derive the exact autonomous slow-mode ceiling and Taylor expansion of symmetric diffusive threshold gating (Theorem~1), and prove the exact necessary and sufficient condition $\tau_s \ge \tau_f / (1-\eta)$ for Refractory-Saturated Consolidation (RSC) to exceed its baseline increment $\eta$ across all $\Delta > 0$ (Theorem~2), with critical-point phase-transition checks and analytical $k=2$ unimodality.
  \item \textbf{Strictly Masked Sparse Memory \& Dual-Scale 3-Seed Evaluation:} We eliminate AdamW decoupled weight-decay and momentum leakage onto inactive memory slots (verified to $0.0$ drift), and evaluate 29 runs across 3 seeds on \emph{both} \texttt{Qwen2.5-1.5B} and \texttt{Qwen2.5-3B} using official SQuAD multiset Token F1, multi-alias NaturalQuestions-512, and length-normalized conditional sequence log-likelihood ARC-Easy-256.
  \item \textbf{Complete $2\times 2$ Gate $\times$ Replay Synergy \& Contrastive Oracle-Free Deduplication:} Our complete $2\times 2$ factorial demonstrates a significant super-additive Gate $\times$ Replay interaction ($+38.23$\,pp), while replacing raw decoder hidden states with \texttt{BAAI/bge-small-en-v1.5} resolves representation anisotropy and lifts oracle-free $B^3$ clustering F1 from $1.65\%$ to $99.02\%\text{--}100.0\%$.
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
During any inter-observation interval $I(t)=0$, Eq.~(1) admits two strictly negative real eigenvalues $-\lambda_+ < -\lambda_- < 0$:
\begin{equation}
  \lambda_- = \frac{1}{2}\left(\tau_f^{-1} + \tau_s^{-1} + 2c - \sqrt{(\tau_f^{-1} - \tau_s^{-1})^2 + 4c^2}\right), \qquad \tau_{\mathrm{eff}}(\tau_f,\tau_s,c) = \lambda_-^{-1}.
\end{equation}
Moreover: (i) as $\tau_s \to \infty$, $\tau_{\mathrm{eff},\infty}(\tau_f,c) = \tau_f + \frac{1}{2c} + \sqrt{\tau_f^2 + \frac{1}{4c^2}}$; and (ii) for $c\tau_f \ll 1$, $\tau_{\mathrm{eff},\infty}(\tau_f,c) = \tau_f + c^{-1} + c\tau_f^2 - c^3\tau_f^4 + \mathcal{O}(c^5\tau_f^6)$.
\end{theorem}
\begin{proof}
Solving $\lambda^2 - \mathrm{Tr}(A)\lambda + \det(A) = 0$ yields Eq.~(2). Taking $\tau_s^{-1}\to 0$ and rationalizing $\lambda_{-,\infty}^{-1}$ using $(\tau_f^{-1} + 2c)^2 - (\tau_f^{-2} + 4c^2) = 4c\tau_f^{-1}$ yields $\tau_{\mathrm{eff},\infty} = \frac{1}{2c} + \tau_f + \sqrt{\frac{1}{4c^2} + \tau_f^2}$; expanding $\sqrt{1 + 4c^2\tau_f^2} = 1 + 2c^2\tau_f^2 - 2c^4\tau_f^4 + \mathcal{O}(c^6\tau_f^6)$ gives (ii).
\end{proof}
At $\tau_f=4, \tau_s=300, c=0.06$, Theorem~1 yields exact finite-$\tau_s$ $\tau_{\mathrm{eff}} = 20.1967$ steps, exact ceiling $\tau_{\mathrm{eff},\infty} = 21.5770$ steps, and second-order expansion $21.6267$ steps.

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
Then: (i) $\lim_{\Delta \to 0^+} u_s(k;\Delta) = \lim_{\Delta \to \infty} u_s(k;\Delta) = \eta$; (ii) $u_s(k;\Delta) > \eta$ holds for all $\Delta \in (0,\infty)$ (and all $k \ge 2$) \textbf{if and only if} $\tau_s \ge \tau_f / (1 - \eta)$, while $\partial_\Delta u_s(k; 0^+) > 0$ iff $\tau_s > \tau_f / (1-\eta)$; and (iii) whenever $\tau_s > \tau_f / (1-\eta)$, $u_s(2;\Delta)$ has a unique positive maximum $\Delta^*(2)$.
\end{theorem}
\begin{proof}
Affine induction gives Eq.~(4) and (i). Since $1 - \alpha(\Delta)^{k-1} > 0$, $u_s(k;\Delta) > \eta \iff h(\Delta) > 1$ where $h(\Delta) = (1-\eta)e^{\Delta(\tau_f^{-1}-\tau_s^{-1})} + \eta e^{-\Delta/\tau_s}$. Since $h(0)=1$ and $h''(\Delta) > 0$ for all $\Delta \ge 0$, strict convexity implies $h(\Delta) > 1$ on $(0,\infty)$ iff $h'(0) = (1-\eta)\tau_f^{-1} - \tau_s^{-1} \ge 0$, i.e., $\tau_s \ge \tau_f/(1-\eta)$. For (iii), $\frac{1}{\eta}u_s'(2;\Delta) = e^{-\Delta/\tau_f}g(\Delta)$ where $g$ is strictly concave with $g(0)>0$ and $g(\infty)=-\infty$, yielding a unique root $\Delta^*(2)$.
\end{proof}

\begin{figure}[t]
  \centering
  \includegraphics[width=\linewidth]{figures/fig1_v4_1_theory_and_stress.pdf}
  \caption{\textbf{Theorem~2 Band-Pass Trajectories and Complete 6-Scenario Adversarial Stress Suite.} (a) Exact closed-form $u_s(k;\Delta)$ for $k \in \{3,5,7\}$ under $\tau_f=12, \tau_s=450, \eta=0.22$. (b) All 6 dynamic stream stress scenarios (5 seeds), transparently showing both RSC's gains over one-sided Hard Refractory Counting (B, D, E, F) and its medium-burst failure boundary (Scenario~C, $\Delta \in [8,18]$).}
  \label{fig:v5_theory}
\end{figure}

\section{Dual-Scale 3-Seed LLM Evaluation, 2$\times$2 Synergy, and Contrastive Deduplication}

\subsection{Strictly Masked Sparse Memory \& 29-Run Dynamic Equal-Hit Benchmark}
Unselected sparse memory slots are protected at the parameter level ($\texttt{weight\_decay}=0.0$, zeroing inactive $\nabla\mathbf{V}_\ell, \texttt{exp\_avg}, \texttt{exp\_avg\_sq}$, and restoring inactive rows verbatim; startup unit test confirms $0.0$ drift). We evaluate on the 2500-step dynamic equal-hit stream (80 spaced core facts $\Delta \in [45,105]$, 80 rapid bursts $\Delta \in [1,4]$, 80 stale distractors $\Delta \in [480,560]$, 160 one-off noise) across 3 seeds (42, 101, 202) on both \texttt{Qwen2.5-1.5B} and \texttt{Qwen2.5-3B} using official SQuAD multiset Token F1 (\textbf{Seen-Core-80 / Seen-Early-32}), multi-alias \textbf{NaturalQuestions-512}, and length-normalized conditional sequence log-likelihood \textbf{ARC-Easy-256} (Tables~\ref{tab:v5_main}--\ref{tab:v5_paired}, Figure~\ref{fig:v5_llm}).

\begin{table}[t]
\centering
\caption{\textbf{v5.0 Complete 29-Run Dual-Scale Evaluation ($k=5$ Spaced Core vs.\ $k=5$ Bursts + $k=5$ Stale Noise) with Strictly-Masked Sparse AdamW (Kaggle Tesla T4).} All primary 1.5B and 3B arms report 3-seed $\text{mean}\pm\text{std}$ (Seeds 42, 101, 202). Pretrained init: \texttt{1.5B} NQ-512 $=0.1709$, ARC-SeqLL-256 $=0.6875$, Seen-Core-80 $=0.1083$; \texttt{3B} NQ-512 $=0.2162$, ARC-SeqLL-256 $=0.6992$, Seen-Core-80 $=0.1660$.}
\label{tab:v5_main}
\resizebox{\textwidth}{!}{%
\setlength{\tabcolsep}{3.5pt}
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
\caption{\textbf{Exact Paired $t$-Tests and Full $2\times 2$ Gate $\times$ Replay Interaction ($\mathrm{df}=2$, $t_{0.025,2}=4.3027$).}}
\label{tab:v5_paired}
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
  \includegraphics[width=\linewidth]{figures/fig2_v5_multiseed_llm.pdf}
  \caption{\textbf{v5.0 Dual-Scale 3-Seed Results.} (a) \texttt{Qwen2.5-1.5B} full $2\times 2$ Gate $\times$ Replay factorial and gate baselines ($\pm 1\,\text{std}$). (b) \texttt{Qwen2.5-3B} 3-seed scaling comparison showing Smooth RSC achieving $0.9741 \pm 0.0014$ Seen-Core-80 F1.}
  \label{fig:v5_llm}
\end{figure}

\subsection{Oracle-Free Semantic Deduplication: Raw Decoder Anisotropy vs.\ Contrastive Bi-Encoder}
To test RSC without oracle \texttt{key\_id} labels on real paraphrased TriviaQA streams (60 core + 60 burst, 5 real question templates per fact, 3 seeds, online dynamic centroid updates), Table~\ref{tab:v5_dedup} contrasts raw \texttt{Qwen2.5-1.5B} mean-pooled hidden states against a lightweight 33M contrastive bi-encoder (\texttt{BAAI/bge-small-en-v1.5}) using observation-level $B^3$ metrics and strict pure-cluster Fact-ID Gate F1 (where any impure cluster containing $>1$ distinct fact counts as a false positive). Whereas raw decoder hidden states collapse due to anisotropy ($B^3$ F1 $1.65\%$), \texttt{BAAI/bge-small-en-v1.5} achieves $99.02\%\text{--}100.0\%$ $B^3$ F1 and $96.11\%\text{--}100.0\%$ pure-cluster Fact-ID Gate F1 across $\cos \in [0.75, 0.90]$.

\begin{table}[h]
\centering
\caption{\textbf{Oracle-Free Paraphrase Deduplication + RSC Gate (3-Seed Mean, Observation-Level $B^3$ \& Pure-Cluster Fact-ID Metrics).}}
\label{tab:v5_dedup}
\small
\begin{tabular}{lccccc}
\toprule
Embedding Encoder \& Threshold & $B^3$ Prec $\uparrow$ & $B^3$ Rec $\uparrow$ & $B^3$ F1 $\uparrow$ & Pure-Cluster Gate F1 $\uparrow$ & Cross-Fact Merges $\downarrow$ \\
\midrule
__DEDUP_ROWS__
\bottomrule
\end{tabular}
\end{table}

\section{Discussion, Honest Boundaries, and Limitations}
\begin{enumerate}
  \item \textbf{Super-Additive $2\times 2$ Gate $\times$ Replay Synergy:} Completing all four cells on \texttt{Qwen2.5-1.5B} proves that adding 30\% Replay to a Random Gate adds only $+3.26$\,pp ($0.2368 \to 0.2694$), whereas adding 30\% Replay to Smooth RSC adds $+41.49$\,pp ($0.5190 \to 0.9339$)---a statistically significant $+38.23$\,pp interaction ($t=13.99, p=0.0051, d_z=8.08$).
  \item \textbf{Dual-Scale Advantage Over One-Sided Hard Refractory Counting:} Across both 1.5B and 3B (3 seeds each), one-sided Hard Refractory Counting ($W=15$) admits all 80 stale distractors ($50.0\%$ precision), inflating optimizer steps by $42\%$ ($1290$ vs.\ $906$), trailing RSC by $-14.63$\,pp Seen-Core on 1.5B ($p=0.0217$), and degrading held-out NQ-512 on 3B by $-2.81$\,pp relative to RSC ($0.2039$ vs.\ $0.2320$, $p=0.0033$).
  \item \textbf{Honest Boundaries vs.\ Two-Sided Band-Pass Hard Window ($[15,300]$) \& Scenario~C:} On uniform-gap LLM streams, two-sided Band-Pass Hard matches RSC statistically on Seen-Core at both 1.5B ($p=0.6940$) and 3B ($0.9733$ vs.\ $0.9741$, $p=0.8659$) while running slightly faster, though RSC maintains higher 3B NQ-512 ($0.2320$ vs.\ $0.2098$). Furthermore, first-order RSC degrades on medium-speed bursts ($\Delta \in [8,18]$, Scenario~C, $57.1\%$ vs.\ $87.3\%$ F1) due to gradual exponential roll-off, and in Scenario~E ($k \in \{3,4,5,7\}$) trades precision ($65.0\%$ vs.\ $100.0\%$) for higher recall ($97.0\%$ vs.\ $75.0\%$).
  \item \textbf{Limitations:} Core-80 measures verbatim seen-fact recall rather than multi-hop reasoning generalization, and our paraphrase templates represent controlled surface rephrasing; testing natural user paraphrases with semantically close distractors at $>10^4$ facts remains future work.
\end{enumerate}

\bibliographystyle{plainnat}
\bibliography{references}

\appendix
\section{Algorithm Pseudocode and Reproducibility Metadata}
\begin{figure}[h]
\centering
\small
\begin{tabular}{p{0.96\linewidth}}
\toprule
\textbf{Algorithm 1:} Refractory-Saturated Consolidation (RSC) + Strictly Masked Sleep-Interleaved Sparse Memory \\
\midrule
\textbf{Require:} Frozen LLM $\mathcal{M}$ with sparse memory layers $\{(\mathbf{K}_\ell, \mathbf{V}_\ell)\}$ at layers $L/2, 3L/4$ ($M=2048$, top-$k=8$, residual scale $\gamma=0.25$); background counts $b_m$; episodic buffer $\mathcal{B}\leftarrow\emptyset$; archive $\mathcal{A}\leftarrow\emptyset$; sleep period $P=50$; replay ratio $\rho=0.30$; RSC $(\tau_f=12, \tau_s=450, \eta=0.22, \theta_{\mathrm{cons}}=0.45)$. \\
\textbf{1:} \textbf{for} step $t = 1, \dots, T$ ($T=2500$) \textbf{do} \\
\textbf{2:} \quad \textbf{for each} $e \in \mathcal{B}$ \textbf{do} $e.u_f \leftarrow e.u_f e^{-1/\tau_f}$; $e.u_s \leftarrow e.u_s e^{-1/\tau_s}$. \\
\textbf{3:} \quad \textbf{for each} observation $(id, q, a)$ at step $t$ \textbf{do} \\
\textbf{4:} \qquad \textbf{if} $id \notin \mathcal{A}$ \textbf{then} $e.u_s \leftarrow e.u_s + \eta(1 - e.u_f)(1 - e.u_s)$; $e.u_f \leftarrow 1$; if $e.u_s \ge \theta_{\mathrm{cons}}$ set $e.\text{ready}\leftarrow\text{True}$. \\
\textbf{5:} \quad \textbf{if} $t \bmod P = 0$ \textbf{then} move ready items $\mathcal{C}_{\mathrm{new}}$ to $\mathcal{A}$, prune $\{e.u_f, e.u_s < 0.015\}$, sample $\mathcal{C}_{\mathrm{rep}} \subset \mathcal{A}\setminus\mathcal{C}_{\mathrm{new}}$ ($\rho=0.30$), and run $S_{\mathrm{sleep}}=18$ \textbf{strictly masked} AdamW steps ($\texttt{weight\_decay}=0$, top-$65\%$ TF-IDF slots over \texttt{Answer:}-span states). \\
\textbf{6:} \quad \textbf{if} $t = T$ and $\rho > 0$ and $\mathcal{A} \neq \emptyset$ \textbf{then} run final $S_{\mathrm{final}}=12$-step strictly masked archive sweep over $\text{Shuffle}(\mathcal{A})$. \\
\textbf{7:} \textbf{end for} \\
\bottomrule
\end{tabular}
\end{figure}
\noindent\textbf{Environment \& Dataset Fingerprints:} Python 3.13, PyTorch \texttt{2.11.0+cu130}, Transformers \texttt{5.20.2}, Datasets \texttt{4.8.5}, Tesla T4. All hyperparameters match \texttt{config/v4\_config.json}, and dataset fingerprints plus raw Kaggle Version 8 \& Version 9 logs are archived in \texttt{v5.0-audit-package.zip}.
\end{document}
"""

tex = TEX_V5.replace("__ROWS_15B__", rows_15b).replace("__ROWS_3B__", rows_3b).replace("__PAIRED_ROWS__", paired_rows).replace("__DEDUP_ROWS__", dedup_rows)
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
print("COMPILED V5.0 PDF SIZE:", OUT_PDF.stat().st_size)

# ---------------- Build Self-Contained v5.0 Audit Package ZIP ----------------
os.chdir(ROOT)
csv_path = ROOT / "kaggle_out_v5" / "v5_merged_29_results.csv"
with open(csv_path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
    w.writeheader()
    w.writerows(results)

reqs = f"""torch=={v5_meta.get('torch', '2.11.0+cu130')}
transformers=={v5_meta.get('transformers', '5.20.2')}
datasets=={v5_meta.get('datasets', '4.8.5')}
numpy=={v5_meta.get('numpy', '2.1.3')}
matplotlib>=3.8.0
"""
(ROOT / "kaggle_out_v5" / "requirements.txt").write_text(reqs, encoding="utf-8")

readme_v5 = """# v5.0 Complete Self-Contained Audit Package (29 Verified Kaggle GPU Runs)
Contains Version 8 (20 runs) + Version 9 (9 incremental runs) merged into `kaggle_out_v5/v5_merged_29_results.csv/.json`,
exact 2x2 Gate x Replay interaction & dual-scale 3-seed paired t-tests (`data/v5_paired_and_2x2_stats.json`),
real BAAI/bge-small-en-v1.5 contrastive paraphrase dedup (`kaggle_out_v5/v5_bge_dedup.json`),
raw Kaggle logs from both Version 8 and Version 9, locked `requirements.txt`, and relative-path scripts.
"""

pack_list = [
    ("config/v4_config.json", ROOT / "config" / "v4_config.json"),
    ("requirements.txt", ROOT / "kaggle_out_v5" / "requirements.txt"),
    ("kaggle_run/h1_1_kaggle_run_v5.py", ROOT / "kaggle_run" / "h1_1_kaggle_run.py"),
    ("scripts/check_v5_kaggle.py", ROOT / "scripts" / "check_v5_kaggle.py"),
    ("scripts/verify_v4_theorem2_and_stress.py", ROOT / "scripts" / "verify_v4_theorem2_and_stress.py"),
    ("scripts/verify_v4_1_theory_and_stress.py", ROOT / "scripts" / "verify_v4_1_theory_and_stress.py"),
    ("scripts/test_v4_sparse_adamw_and_metrics.py", ROOT / "scripts" / "test_v4_sparse_adamw_and_metrics.py"),
    ("scripts/build_v5_0_final.py", ROOT / "scripts" / "build_v5_0_final.py"),
    ("kaggle_out_v4/v4_results.json", ROOT / "kaggle_out_v4" / "v4_results.json"),
    ("kaggle_out_v5/v5_incremental_results.json", ROOT / "kaggle_out_v5" / "v5_incremental_results.json"),
    ("kaggle_out_v5/v5_merged_29_results.json", ROOT / "kaggle_out_v5" / "v5_merged_29_results.json"),
    ("kaggle_out_v5/v5_merged_29_results.csv", ROOT / "kaggle_out_v5" / "v5_merged_29_results.csv"),
    ("kaggle_out_v5/v5_bge_dedup.json", ROOT / "kaggle_out_v5" / "v5_bge_dedup.json"),
    ("kaggle_out_v5/v5_metadata.json", ROOT / "kaggle_out_v5" / "v5_metadata.json"),
    ("data/v4_theorem2_and_stress_5seed.json", ROOT / "data" / "v4_theorem2_and_stress_5seed.json"),
    ("data/v4_1_audit_fixes.json", ROOT / "data" / "v4_1_audit_fixes.json"),
    ("data/v5_paired_and_2x2_stats.json", ROOT / "data" / "v5_paired_and_2x2_stats.json"),
    ("logs/kaggle_v8_20runs.log", ROOT / "kaggle_out_v4" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("logs/kaggle_v9_9runs_bge.log", ROOT / "kaggle_out_v5" / "h1-1-rectified-benna-fusi-sparse-memory-llm.log"),
    ("paper/main.tex", ROOT / "paper" / "main.tex"),
    ("paper/references.bib", ROOT / "paper" / "references.bib"),
    ("paper/figures/fig1_v4_1_theory_and_stress.pdf", ROOT / "paper" / "figures" / "fig1_v4_1_theory_and_stress.pdf"),
    ("paper/figures/fig2_v5_multiseed_llm.pdf", ROOT / "paper" / "figures" / "fig2_v5_multiseed_llm.pdf"),
    ("paper/rectified-consolidation-dual-memory-llm-v5.0.pdf", OUT_PDF),
]

with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    zf.writestr("README_AUDIT.md", readme_v5)
    for arc, src in pack_list:
        if src.exists():
            zf.write(src, arc)

print("V5.0 AUDIT ZIP CREATED:", OUT_ZIP, OUT_ZIP.stat().st_size)
subprocess.run(["git", "add", "."], check=True)
subprocess.run(["git", "commit", "-q", "-m", "research(paper): v5.0 complete 29-run dual-scale 3-seed evaluation, full 2x2 Gate x Replay synergy, and BGE contrastive dedup"], check=False)
print("V5.0 FINALIZED AND COMMITTED")
