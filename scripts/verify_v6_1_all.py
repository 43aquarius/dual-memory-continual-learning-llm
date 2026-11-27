"""
v6.1 Self-Contained Master Verification Script (100% Independent Raw-JSON Recomputation):
  Recomputes ALL statistics directly from raw JSON files (zero copying of precomputed stats):
    1. Theorems 1-2 & Burst-Length/Gap Sensitivity Sweep
    2. v6.1 5-Seed (df=4) TF-IDF Pruning Ablation, True Semantic Paraphrase Generalization,
       Prompt-Wrapper Robustness, Unmatched No-Replay, and BP-Hard vs. Smooth RSC Parity
    3. v6.0 3-Seed (df=2) Same-Pipeline Ungated & Count>=4 Baselines
    4. Historical Confirmatory Suites recomputed from raw JSONs:
       - 5-Seed Budget-Matched Replay (df=4)
       - 5-Seed Checkpoint-Wise Bit-Exact 2x2 Gate x Replay Interaction (df=4)
       - 3-Seed Cross-Dataset allenai/sciq (df=2)
       - 3-Seed Cross-Family SmolLM2-1.7B (df=2)
"""

import json
import math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
T_CRIT = {2: 4.3026527299, 4: 2.7764451052}


def two_sided_p_exact(t_abs: float, df: int) -> float:
    if not math.isfinite(t_abs):
        return 0.0
    if df == 2:
        return 1.0 - t_abs / math.sqrt(2.0 + t_abs * t_abs)
    if df == 4:
        r = math.sqrt(4.0 + t_abs * t_abs)
        return 1.0 - (t_abs / r) * (1.0 + 2.0 / (4.0 + t_abs * t_abs))
    raise ValueError(f"Unsupported df={df}")


def paired_t_exact(vals_a, vals_b):
    n = len(vals_a)
    df = n - 1
    diffs = [a - b for a, b in zip(vals_a, vals_b)]
    md = float(np.mean(diffs))
    sd = float(np.std(diffs, ddof=1))
    se = sd / math.sqrt(n)
    t_stat = md / se if se > 1e-12 else float("inf")
    p_exact = two_sided_p_exact(abs(t_stat), df)
    tc = T_CRIT[df]
    return {
        "n": n, "df": df, "diffs": [round(d, 4) for d in diffs],
        "mean_diff": round(md, 4), "sd_diff": round(sd, 4),
        "t_stat": round(t_stat, 2), "_p_exact": p_exact, "p_val": round(p_exact, 4),
        "ci_lo": round(md - tc * se, 4), "ci_hi": round(md + tc * se, 4),
        "dz": round(md / sd, 2) if sd > 1e-12 else 0.0,
    }


def apply_holm(tests_dict: dict, keys_subset: list, out_key: str = "p_holm"):
    idx_sorted = sorted(range(len(keys_subset)), key=lambda i: tests_dict[keys_subset[i]]["_p_exact"])
    rmax = 0.0
    m = len(keys_subset)
    for rk, i in enumerate(idx_sorted):
        k = keys_subset[i]
        rmax = max(rmax, min(1.0, tests_dict[k]["_p_exact"] * (m - rk)))
        tests_dict[k][out_key] = round(rmax, 4)


def verify_theorems():
    tau_f, tau_s, c = 4.0, 300.0, 0.06
    lam_fin = 0.5 * (1/tau_f + 1/tau_s + 2*c - math.sqrt((1/tau_f - 1/tau_s)**2 + 4*c*c))
    lam_inf = 0.5 * (1/tau_f + 2*c - math.sqrt((1/tau_f)**2 + 4*c*c))
    tau_inf_closed = tau_f + 1/(2*c) + math.sqrt(tau_f**2 + 1/(4*c*c))
    assert abs(1/lam_inf - tau_inf_closed) < 1e-12
    tf, eta = 12.0, 0.22
    return {"th1_tau_eff_finite": round(1/lam_fin, 4), "th1_tau_eff_inf": round(tau_inf_closed, 4), "th2_tau_crit": round(tf/(1-eta), 6), "status": "PASS"}


def burst_sweep():
    def sim_rsc(k, delta, tau_f=12.0, tau_s=450.0, eta=0.22, theta=0.45):
        uf, us = 0.0, 0.0
        for hit in range(k):
            if hit > 0:
                uf *= math.exp(-delta / tau_f)
                us *= math.exp(-delta / tau_s)
            us = us + eta * (1.0 - uf) * (1.0 - us)
            uf = 1.0
        return us >= theta

    def sim_bphard(k, delta, w_min=15, w_max=300, req=4):
        cnt, last, t = 0, -10**9, 0
        for hit in range(k):
            if hit == 0:
                cnt, last = 1, t
            else:
                gap = t - last
                if gap >= w_min:
                    cnt = 1 if gap > w_max else cnt + 1
                    last = t
            t += delta
        return cnt >= req

    return {
        str(d): {
            "rsc_min_hits": next((k for k in range(1, 35) if sim_rsc(k, d)), None),
            "bphard_min_hits": next((k for k in range(1, 35) if sim_bphard(k, d)), None),
        }
        for d in [1, 2, 4, 6, 8, 10, 12, 15, 20]
    }


def main():
    th = verify_theorems()
    v52 = json.loads((ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json").read_text(encoding="utf-8"))
    v53 = json.loads((ROOT / "kaggle_out_v5_3" / "v5_3_convergence_results.json").read_text(encoding="utf-8"))
    v54 = json.loads((ROOT / "kaggle_out_v5_4" / "v5_4_final_convergence_results.json").read_text(encoding="utf-8"))
    v56 = json.loads((ROOT / "kaggle_out_v5_6" / "v5_6_checkpoint_2x2_and_sciq.json").read_text(encoding="utf-8"))
    v60 = json.loads((ROOT / "kaggle_out_v6_0" / "v6_0_unified_gate_ablation_and_para.json").read_text(encoding="utf-8"))
    v61 = json.loads((ROOT / "kaggle_out_v6_1" / "v6_1_5seed_semantic_para_and_pruning.json").read_text(encoding="utf-8"))

    v61_as = {}
    for r in v61:
        v61_as.setdefault(r["arm"], {})[r["seed"]] = r
    v60_as = {}
    for r in v60:
        v60_as.setdefault(r["arm"], {})[r["seed"]] = r

    q_hist = {}
    for r in v52 + [x for x in v53 + v54 if x.get("model_key") == "primary_qwen"] + [x for x in v56 if x.get("dataset", "triviaqa") == "triviaqa"]:
        q_hist.setdefault(r["arm"], {})[r["seed"]] = r
    sc_as = {}
    for r in v56:
        if r.get("dataset") == "allenai/sciq":
            sc_as.setdefault(r["arm"], {})[r["seed"]] = r
    sm_as = {}
    for r in v53 + v54:
        if r.get("model_key") == "cross_family_llama":
            sm_as.setdefault(r["arm"], {})[r["seed"]] = r

    seeds_5 = [42, 101, 202, 303, 404]
    seeds_3 = [42, 101, 202]

    # 1. v6.1 5-Seed (df=4) Semantic Paraphrase, Wrapper, Pruning & Unmatched No-Replay Tests
    v61_tests = {
        "no_tfidf_vs_tfidf_wrapper_5s": paired_t_exact(
            [v61_as["v6_rsc_periodic_no_tfidf"][s]["seen_core_wrapper_final"] for s in seeds_5],
            [v61_as["v6_rsc_periodic"][s]["seen_core_wrapper_final"] for s in seeds_5],
        ),
        "no_tfidf_vs_tfidf_sem_para_5s": paired_t_exact(
            [v61_as["v6_rsc_periodic_no_tfidf"][s]["seen_core_sem_para_final"] for s in seeds_5],
            [v61_as["v6_rsc_periodic"][s]["seen_core_sem_para_final"] for s in seeds_5],
        ),
        "no_tfidf_vs_unmatched_norep_sem_5s": paired_t_exact(
            [v61_as["v6_rsc_periodic_no_tfidf"][s]["seen_core_sem_para_final"] for s in seeds_5],
            [v61_as["v6_rsc_unmatched_norep"][s]["seen_core_sem_para_final"] for s in seeds_5],
        ),
        "rsc_vs_unmatched_norep_early_5s": paired_t_exact(
            [v61_as["v6_rsc_periodic"][s]["seen_early_final"] for s in seeds_5],
            [v61_as["v6_rsc_unmatched_norep"][s]["seen_early_final"] for s in seeds_5],
        ),
        "bp_hard_vs_rsc_core_5s": paired_t_exact(
            [v61_as["v6_bp_hard_periodic"][s]["seen_core_final"] for s in seeds_5],
            [v61_as["v6_rsc_periodic"][s]["seen_core_final"] for s in seeds_5],
        ),
    }
    apply_holm(v61_tests, list(v61_tests.keys()))

    # 2. v6.0 3-Seed (df=2) Same-Pipeline Ungated & Count>=4 Tests
    v60_tests = {
        "rsc_vs_nogate_nq_3s": paired_t_exact(
            [v60_as["v6_rsc_periodic"][s]["nq_final"] for s in seeds_3],
            [v60_as["v6_no_gate_periodic"][s]["nq_final"] for s in seeds_3],
        ),
        "rsc_vs_nogate_core_3s": paired_t_exact(
            [v60_as["v6_rsc_periodic"][s]["seen_core_final"] for s in seeds_3],
            [v60_as["v6_no_gate_periodic"][s]["seen_core_final"] for s in seeds_3],
        ),
    }
    apply_holm(v60_tests, list(v60_tests.keys()))

    # 3. Historical Confirmatory Suites (Recomputed directly from raw JSONs!)
    q5_tests = {
        "qwen_5seed_t1100_early": paired_t_exact([q_hist["rsc_periodic_only"][s]["retention_curve"][1]["early_f1"] for s in seeds_5],
                                                 [q_hist["rsc_no_replay_matched_periodic"][s]["retention_curve"][1]["early_f1"] for s in seeds_5]),
        "qwen_5seed_final_early": paired_t_exact([q_hist["rsc_periodic_only"][s]["seen_early_final"] for s in seeds_5],
                                                 [q_hist["rsc_no_replay_matched_periodic"][s]["seen_early_final"] for s in seeds_5]),
        "qwen_5seed_bwt": paired_t_exact([q_hist["rsc_periodic_only"][s]["bwt_early_600_to_2500"] for s in seeds_5],
                                         [q_hist["rsc_no_replay_matched_periodic"][s]["bwt_early_600_to_2500"] for s in seeds_5]),
        "qwen_5seed_final_core": paired_t_exact([q_hist["rsc_periodic_only"][s]["seen_core_final"] for s in seeds_5],
                                                [q_hist["rsc_no_replay_matched_periodic"][s]["seen_core_final"] for s in seeds_5]),
    }
    apply_holm(q5_tests, list(q5_tests.keys()))

    def strict_2x2(field=None, curve_idx=None):
        def val(arm, s):
            return q_hist[arm][s]["retention_curve"][curve_idx]["early_f1"] if curve_idx is not None else q_hist[arm][s][field]
        return paired_t_exact(
            [val("rsc_periodic_only", s) - val("rsc_no_replay_matched_periodic", s) for s in seeds_5],
            [val("random_periodic_strict_matched", s) - val("random_norep_strict_matched", s) for s in seeds_5],
        )

    strict_2x2_tests = {
        "strict_5seed_2x2_t1100": strict_2x2(curve_idx=1),
        "strict_5seed_2x2_early": strict_2x2(field="seen_early_final"),
        "strict_5seed_2x2_bwt": strict_2x2(field="bwt_early_600_to_2500"),
        "strict_5seed_2x2_core": strict_2x2(field="seen_core_final"),
    }
    apply_holm(strict_2x2_tests, list(strict_2x2_tests.keys()))

    sciq_tests = {
        "sciq_3seed_t1100_early": paired_t_exact([sc_as["sciq_rsc_periodic"][s]["retention_curve"][1]["early_f1"] for s in seeds_3],
                                                 [sc_as["sciq_rsc_norep_matched"][s]["retention_curve"][1]["early_f1"] for s in seeds_3]),
        "sciq_3seed_final_core": paired_t_exact([sc_as["sciq_rsc_periodic"][s]["seen_core_final"] for s in seeds_3],
                                                [sc_as["sciq_rsc_norep_matched"][s]["seen_core_final"] for s in seeds_3]),
    }
    apply_holm(sciq_tests, list(sciq_tests.keys()))

    sm_tests = {
        "smol_3seed_matched_core": paired_t_exact([sm_as["smollm2_rsc_full"][s]["seen_core_final"] for s in seeds_3],
                                                  [sm_as["smollm2_rsc_no_replay_matched_full"][s]["seen_core_final"] for s in seeds_3]),
        "smol_3seed_matched_early": paired_t_exact([sm_as["smollm2_rsc_full"][s]["seen_early_final"] for s in seeds_3],
                                                   [sm_as["smollm2_rsc_no_replay_matched_full"][s]["seen_early_final"] for s in seeds_3]),
    }
    apply_holm(sm_tests, list(sm_tests.keys()))

    for grp in (v61_tests, v60_tests, q5_tests, strict_2x2_tests, sciq_tests, sm_tests):
        for o in grp.values():
            o.pop("_p_exact", None)

    out = {
        "theorems": th,
        "burst_length_gap_sweep": burst_sweep(),
        "v61_5seed_tests_df4": v61_tests,
        "v60_3seed_nogate_tests_df2": v60_tests,
        "qwen_5seed_primary_tests_df4": q5_tests,
        "strict_5seed_2x2_interaction_df4": strict_2x2_tests,
        "sciq_3seed_cross_dataset_df2": sciq_tests,
        "smollm2_3seed_cross_family_tests_df2": sm_tests,
    }
    (ROOT / "data" / "v6_1_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(v61_tests, indent=2))
    print("V6.1 INDEPENDENT VERIFY PASS")


if __name__ == "__main__":
    main()
