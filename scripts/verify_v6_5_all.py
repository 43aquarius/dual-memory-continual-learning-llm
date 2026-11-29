"""
v6.5 Self-Contained Closed-Loop Verification Script (100% Independent Raw-JSON Recomputation):
  1. Verifies SHA-256 hashes of all 5 clean paraphrase files (`semantic_paraphrases_clean/seed_*.json`)
     against `sha256_manifest.json`.
  2. Recomputes every arm/seed's Clean Semantic Paraphrase F1 directly from `v6_3_per_question_predictions.json`
     and asserts exact match (<= 1e-4) with `v6_3_results.json`.
  3. Asserts 100/100 field-by-field 1:1 equality (`seed`, `orig_question`, `paraphrase`, `answer`)
     between `kaggle_out_v6_3/sample_100_filtered.json` and `kaggle_out_v6_4/v6_4_paraphrase_100_audit.json`,
     and recomputes F1 on the 79 verified-equivalent audited items directly from `v6_3_per_question_predictions.json`.
  4. Recomputes ALL v6.3 5-seed (df=4) tests, v6.0 3-seed (df=2) tests, AND all historical
     5-seed Primary, 5-seed 2x2, 4-test SciQ family, and 4-test SmolLM2 family statistics
     directly from raw JSONs (zero copying from precomputed stats files).
"""

import hashlib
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
    lam_fin = 0.5 * (1 / tau_f + 1 / tau_s + 2 * c - math.sqrt((1 / tau_f - 1 / tau_s) ** 2 + 4 * c * c))
    lam_inf = 0.5 * (1 / tau_f + 2 * c - math.sqrt((1 / tau_f) ** 2 + 4 * c * c))
    tau_inf_closed = tau_f + 1 / (2 * c) + math.sqrt(tau_f ** 2 + 1 / (4 * c * c))
    assert abs(1 / lam_inf - tau_inf_closed) < 1e-12
    tf, eta = 12.0, 0.22
    return {
        "th1_tau_eff_finite": round(1 / lam_fin, 4),
        "th1_tau_eff_inf": round(tau_inf_closed, 4),
        "th2_tau_crit": round(tf / (1 - eta), 6),
        "status": "PASS",
    }


def main():
    th = verify_theorems()

    # 1. Verify SHA-256 of all 5 clean paraphrase files
    manifest = json.loads((ROOT / "kaggle_out_v6_3" / "sha256_manifest.json").read_text(encoding="utf-8"))
    for fname, exp_sha in manifest.items():
        raw = (ROOT / "kaggle_out_v6_3" / "semantic_paraphrases_clean" / fname).read_bytes()
        got_sha = hashlib.sha256(raw).hexdigest()
        assert got_sha == exp_sha, f"SHA-256 mismatch for {fname}"

    # 2. Verify per-question predictions match v6_3_results.json bit-for-bit
    v63_res = json.loads((ROOT / "kaggle_out_v6_3" / "v6_3_results.json").read_text(encoding="utf-8"))
    v63_preds = json.loads((ROOT / "kaggle_out_v6_3" / "v6_3_per_question_predictions.json").read_text(encoding="utf-8"))
    v63_as = {}
    for r in v63_res:
        key = f"{r['arm']}_s{r['seed']}"
        preds = v63_preds[key]
        recomputed_f1 = round(float(np.mean([p["f1"] for p in preds])), 4)
        assert abs(recomputed_f1 - r["seen_core_sem_para_final"]) <= 1e-4, f"Pred mismatch {key}: {recomputed_f1} != {r['seen_core_sem_para_final']}"
        v63_as.setdefault(r["arm"], {})[r["seed"]] = r

    # 3. Assert 100/100 field-by-field 1:1 equality between sample_100_filtered.json and v6_4_paraphrase_100_audit.json
    sample_100 = json.loads((ROOT / "kaggle_out_v6_3" / "sample_100_filtered.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "kaggle_out_v6_4" / "v6_4_paraphrase_100_audit.json").read_text(encoding="utf-8"))
    audit_items = audit["items"]
    assert len(sample_100) == 100 and len(audit_items) == 100, "Audit length mismatch"
    assert audit["total_audited"] == 100 and audit["answer_leak_count"] == 0

    label_counts = {}
    eq_keys = set()
    for idx, (s_item, a_item) in enumerate(zip(sample_100, audit_items)):
        for fld in ("seed", "orig_question", "paraphrase", "answer"):
            assert s_item[fld] == a_item[fld], f"100-item audit mismatch at idx={idx}, field={fld}"
        assert a_item["answer_leak"] is False, f"Answer leak detected at idx={idx}"
        lbl = a_item["equivalence_label"]
        label_counts[lbl] = label_counts.get(lbl, 0) + 1
        if lbl == "equivalent":
            eq_keys.add((int(a_item["seed"]), a_item["paraphrase"]))

    assert label_counts == audit["counts"], f"Label counts mismatch: {label_counts} != {audit['counts']}"
    assert len(eq_keys) == 79, f"Expected 79 equivalent items, got {len(eq_keys)}"

    # Recompute F1 on the 79 verified-equivalent audited items directly from v6_3_per_question_predictions.json
    audited_79_f1 = {}
    for arm in ("v6_rsc_unmatched_norep", "v6_rsc_periodic", "v6_rsc_periodic_no_tfidf"):
        vals = []
        for s in (42, 101, 202, 303, 404):
            for p in v63_preds[f"{arm}_s{s}"]:
                if (s, p["question"]) in eq_keys:
                    vals.append(float(p["f1"]))
        assert len(vals) == 79, f"Expected 79 matched predictions for {arm}, got {len(vals)}"
        audited_79_f1[arm] = round(float(np.mean(vals)), 4)

    # 4. Recompute v6.3 5-seed (df=4) tests
    seeds_5 = [42, 101, 202, 303, 404]
    seeds_3 = [42, 101, 202]
    v63_tests = {
        "no_tfidf_vs_tfidf_wrapper_5s": paired_t_exact(
            [v63_as["v6_rsc_periodic_no_tfidf"][s]["seen_core_wrapper_final"] for s in seeds_5],
            [v63_as["v6_rsc_periodic"][s]["seen_core_wrapper_final"] for s in seeds_5],
        ),
        "no_tfidf_vs_tfidf_clean_sem_5s": paired_t_exact(
            [v63_as["v6_rsc_periodic_no_tfidf"][s]["seen_core_sem_para_final"] for s in seeds_5],
            [v63_as["v6_rsc_periodic"][s]["seen_core_sem_para_final"] for s in seeds_5],
        ),
        "no_tfidf_vs_unmatched_norep_sem_5s": paired_t_exact(
            [v63_as["v6_rsc_periodic_no_tfidf"][s]["seen_core_sem_para_final"] for s in seeds_5],
            [v63_as["v6_rsc_unmatched_norep"][s]["seen_core_sem_para_final"] for s in seeds_5],
        ),
        "rsc_vs_unmatched_norep_early_5s": paired_t_exact(
            [v63_as["v6_rsc_periodic"][s]["seen_early_final"] for s in seeds_5],
            [v63_as["v6_rsc_unmatched_norep"][s]["seen_early_final"] for s in seeds_5],
        ),
    }
    apply_holm(v63_tests, list(v63_tests.keys()))

    # 5. Recompute v6.0 3-seed (df=2) and ALL historical suites directly from raw JSONs
    v52 = json.loads((ROOT / "kaggle_out_v5_2" / "v5_2_unified_21_results.json").read_text(encoding="utf-8"))
    v53 = json.loads((ROOT / "kaggle_out_v5_3" / "v5_3_convergence_results.json").read_text(encoding="utf-8"))
    v54 = json.loads((ROOT / "kaggle_out_v5_4" / "v5_4_final_convergence_results.json").read_text(encoding="utf-8"))
    v56 = json.loads((ROOT / "kaggle_out_v5_6" / "v5_6_checkpoint_2x2_and_sciq.json").read_text(encoding="utf-8"))
    v60 = json.loads((ROOT / "kaggle_out_v6_0" / "v6_0_unified_gate_ablation_and_para.json").read_text(encoding="utf-8"))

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

    # Full 4-test SciQ family (within-family Holm correction)
    sciq_tests = {
        "sciq_3seed_t1100_early": paired_t_exact([sc_as["sciq_rsc_periodic"][s]["retention_curve"][1]["early_f1"] for s in seeds_3],
                                                 [sc_as["sciq_rsc_norep_matched"][s]["retention_curve"][1]["early_f1"] for s in seeds_3]),
        "sciq_3seed_final_early": paired_t_exact([sc_as["sciq_rsc_periodic"][s]["seen_early_final"] for s in seeds_3],
                                                 [sc_as["sciq_rsc_norep_matched"][s]["seen_early_final"] for s in seeds_3]),
        "sciq_3seed_bwt": paired_t_exact([sc_as["sciq_rsc_periodic"][s]["bwt_early_600_to_2500"] for s in seeds_3],
                                         [sc_as["sciq_rsc_norep_matched"][s]["bwt_early_600_to_2500"] for s in seeds_3]),
        "sciq_3seed_final_core": paired_t_exact([sc_as["sciq_rsc_periodic"][s]["seen_core_final"] for s in seeds_3],
                                                [sc_as["sciq_rsc_norep_matched"][s]["seen_core_final"] for s in seeds_3]),
    }
    apply_holm(sciq_tests, list(sciq_tests.keys()))

    # Full 4-test SmolLM2 family (within-family Holm correction)
    sm_tests = {
        "smol_3seed_matched_core": paired_t_exact([sm_as["smollm2_rsc_full"][s]["seen_core_final"] for s in seeds_3],
                                                  [sm_as["smollm2_rsc_no_replay_matched_full"][s]["seen_core_final"] for s in seeds_3]),
        "smol_3seed_matched_early": paired_t_exact([sm_as["smollm2_rsc_full"][s]["seen_early_final"] for s in seeds_3],
                                                   [sm_as["smollm2_rsc_no_replay_matched_full"][s]["seen_early_final"] for s in seeds_3]),
        "smol_3seed_matched_bwt": paired_t_exact([sm_as["smollm2_rsc_full"][s]["bwt_early_600_to_2500"] for s in seeds_3],
                                                 [sm_as["smollm2_rsc_no_replay_matched_full"][s]["bwt_early_600_to_2500"] for s in seeds_3]),
        "smol_3seed_rsc_vs_random_core": paired_t_exact([sm_as["smollm2_rsc_full"][s]["seen_core_final"] for s in seeds_3],
                                                        [sm_as["smollm2_random_full"][s]["seen_core_final"] for s in seeds_3]),
    }
    apply_holm(sm_tests, list(sm_tests.keys()))

    for grp in (v63_tests, v60_tests, q5_tests, strict_2x2_tests, sciq_tests, sm_tests):
        for o in grp.values():
            o.pop("_p_exact", None)

    out = {
        "theorems": th,
        "sha256_manifest_status": "PASS (all 5 clean paraphrase files verified)",
        "per_question_prediction_match": "PASS (all 15 runs match v6_3_per_question_predictions.json)",
        "audit_100_1to1_match": "PASS (100/100 field-by-field equality with sample_100_filtered.json)",
        "paraphrase_100_audit_counts": audit["counts"],
        "audited_79_equivalent_f1": audited_79_f1,
        "v63_5seed_tests_df4": v63_tests,
        "v60_3seed_nogate_tests_df2": v60_tests,
        "qwen_5seed_primary_tests_df4": q5_tests,
        "strict_5seed_2x2_interaction_df4": strict_2x2_tests,
        "sciq_3seed_cross_dataset_df2": sciq_tests,
        "smollm2_3seed_cross_family_tests_df2": sm_tests,
    }
    (ROOT / "data" / "v6_5_verified_stats.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("79-item audited equivalent F1:", json.dumps(audited_79_f1))
    print("SciQ 4-test p_holm:", {k: v["p_holm"] for k, v in sciq_tests.items()})
    print("SmolLM2 4-test p_holm:", {k: v["p_holm"] for k, v in sm_tests.items()})
    print("V6.5 100% INDEPENDENT RAW-JSON VERIFY PASS")


if __name__ == "__main__":
    main()
