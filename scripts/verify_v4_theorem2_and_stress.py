"""
Rigorous Mathematical Verification of Theorem 2 + 5-Seed Adversarial Stress-Test Suite:
Smooth RSC vs. Hard Refractory Count (W=15) vs. Simple Count vs. Band-Pass Hard Window.
"""

import json
import math
import os
import numpy as np

ROOT = "/working_dir/c_88578b026e4bb3f4/autoresearch_dual_memory_cl"
os.chdir(ROOT)


# =====================================================================
# PART 1: EXACT MATHEMATICAL VERIFICATION OF THEOREM 2
# =====================================================================
def rsc_closed_form(k: int, delta: float, tau_f: float, tau_s: float, eta: float) -> float:
    ef = math.exp(-delta / tau_f)
    es = math.exp(-delta / tau_s)
    beta = eta * (1.0 - ef)
    alpha = es * (1.0 - beta)
    if abs(1.0 - alpha) < 1e-15:
        return eta + (k - 1) * beta
    return eta * (alpha ** (k - 1)) + beta * (1.0 - alpha ** (k - 1)) / (1.0 - alpha)


def rsc_simulate(k: int, delta: float, tau_f: float, tau_s: float, eta: float) -> float:
    uf, us = 0.0, 0.0
    for i in range(k):
        if i > 0:
            uf *= math.exp(-delta / tau_f)
            us *= math.exp(-delta / tau_s)
        us = us + eta * (1.0 - uf) * (1.0 - us)
        uf = 1.0
    return us


def verify_theorem2():
    tau_f, tau_s, eta = 12.0, 450.0, 0.22
    # 1. Exact closed-form vs simulation check
    max_err = 0.0
    for k in [2, 3, 4, 5, 7, 10]:
        for d in [0.1, 1.0, 4.0, 12.0, 30.0, 80.0, 200.0, 800.0, 2000.0]:
            err = abs(rsc_closed_form(k, d, tau_f, tau_s, eta) - rsc_simulate(k, d, tau_f, tau_s, eta))
            max_err = max(max_err, err)

    # 2. Verify sharp necessary & sufficient condition: tau_s > tau_f / (1 - eta)
    crit_tau_s = tau_f / (1.0 - eta)  # 12 / 0.78 = 15.384615...
    # Counterexample when tau_f < tau_s < tau_f / (1 - eta):
    ce_tau_s = 14.0  # > 12.0, but < 15.3846
    ce_val_small_d = rsc_closed_form(5, 0.5, tau_f, ce_tau_s, eta)
    ce_below_eta = ce_val_small_d < eta

    # 3. Unimodality & exact peak Delta*(k) across dense log-spaced grid
    deltas = np.logspace(-3, 4, 20000)
    unimodality_report = {}
    for k in [2, 3, 4, 5, 7, 10]:
        vals = np.array([rsc_closed_form(k, float(d), tau_f, tau_s, eta) for d in deltas])
        diffs = np.diff(vals)
        sign_changes = int(np.sum((diffs[:-1] > 0) & (diffs[1:] < 0)) + np.sum((diffs[:-1] < 0) & (diffs[1:] > 0)))
        idx_max = int(np.argmax(vals))
        unimodality_report[str(k)] = {
            "strictly_gt_eta_everywhere": bool(np.all(vals > eta)),
            "derivative_sign_changes": sign_changes,
            "delta_star": round(float(deltas[idx_max]), 4),
            "peak_us": round(float(vals[idx_max]), 6),
            "in_tau_f_tau_s": bool(tau_f < deltas[idx_max] < tau_s),
        }

    # 4. Also check k=2 closed-form derivative root across broad parameter sweep
    sweep_ok = True
    sweep_cases = 0
    for tf in [4.0, 12.0, 25.0]:
        for e in [0.1, 0.22, 0.4, 0.6]:
            for mult in [2.0, 5.0, 20.0, 40.0]:
                ts = (tf / (1.0 - e)) * mult
                for k in [2, 3, 5, 8]:
                    vals = np.array([rsc_closed_form(k, float(d), tf, ts, e) for d in np.logspace(-2, 4, 4000)])
                    diffs = np.diff(vals)
                    sc = int(np.sum((diffs[:-1] > 0) & (diffs[1:] < 0)) + np.sum((diffs[:-1] < 0) & (diffs[1:] > 0)))
                    if sc != 1 or not np.all(vals > e - 1e-12):
                        sweep_ok = False
                    sweep_cases += 1

    return {
        "closed_form_max_abs_error": max_err,
        "critical_tau_s_formula": "tau_s > tau_f / (1 - eta)",
        "critical_tau_s_at_default": round(crit_tau_s, 6),
        "counterexample_tau_f_12_tau_s_14_eta_0.22_k5_delta_0.5": round(ce_val_small_d, 6),
        "counterexample_proves_old_condition_insufficient": ce_below_eta,
        "unimodality_by_k": unimodality_report,
        "parameter_sweep_total_cases": sweep_cases,
        "parameter_sweep_all_unimodal": sweep_ok,
    }


# =====================================================================
# PART 2: 5-SEED ADVERSARIAL STRESS-TEST SUITE (RSC vs. HARD COUNT)
# =====================================================================
def eval_gate_on_stream(events, core_ids, gate_type, **kw):
    """
    events: list of (t, item_id) sorted by t
    gate_type: 'simple_count', 'hard_ref_count', 'bandpass_hard_count', 'rsc'
    """
    consolidated = set()
    state = {}

    for t, item_id in events:
        if item_id in consolidated:
            continue
        if gate_type == "simple_count":
            cnt = state.get(item_id, 0) + 1
            state[item_id] = cnt
            if cnt >= kw.get("min_hits", 4):
                consolidated.add(item_id)

        elif gate_type == "hard_ref_count":
            W = kw.get("W", 15.0)
            min_hits = kw.get("min_hits", 4)
            if item_id not in state:
                state[item_id] = (1, t)
            else:
                cnt, last_t = state[item_id]
                if t - last_t >= W:
                    cnt += 1
                    state[item_id] = (cnt, t)
                else:
                    # Standard refractory counter ignores hit within window (or resets timer)
                    if kw.get("reset_timer_on_burst", False):
                        state[item_id] = (cnt, t)
            if state[item_id][0] >= min_hits:
                consolidated.add(item_id)

        elif gate_type == "bandpass_hard_count":
            W_min = kw.get("W_min", 15.0)
            W_max = kw.get("W_max", 300.0)
            min_hits = kw.get("min_hits", 4)
            if item_id not in state:
                state[item_id] = (1, t)
            else:
                cnt, last_t = state[item_id]
                gap = t - last_t
                if gap > W_max:
                    # stale: reset count to 1
                    state[item_id] = (1, t)
                elif gap >= W_min:
                    state[item_id] = (cnt + 1, t)
            if state[item_id][0] >= min_hits:
                consolidated.add(item_id)

        elif gate_type == "rsc":
            tau_f = kw.get("tau_f", 12.0)
            tau_s = kw.get("tau_s", 450.0)
            eta = kw.get("eta", 0.22)
            theta = kw.get("theta", 0.45)
            if item_id not in state:
                uf, us, last_t = 0.0, 0.0, t
            else:
                uf, us, last_t = state[item_id]
                dt = max(0.0, t - last_t)
                uf *= math.exp(-dt / tau_f)
                us *= math.exp(-dt / tau_s)
            us = us + eta * (1.0 - uf) * (1.0 - us)
            uf = 1.0
            state[item_id] = (uf, us, t)
            if us >= theta:
                consolidated.add(item_id)

    tp = len(consolidated & core_ids)
    fp = len(consolidated - core_ids)
    fn = len(core_ids - consolidated)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "total_writes": len(consolidated)}


def gen_scenario(name: str, seed: int):
    rng = np.random.default_rng(seed)
    events = []
    core_ids = set()

    def add_item(item_id, t0, gaps):
        t = float(t0)
        events.append((t, item_id))
        for g in gaps:
            t += float(g)
            events.append((t, item_id))

    if name == "A_clean_equal_k5":
        for i in range(100):
            cid = f"core_{i}"
            core_ids.add(cid)
            add_item(cid, rng.uniform(0, 150), rng.uniform(45, 105, size=4))
        for i in range(150):
            add_item(f"burst_{i}", rng.uniform(0, 500), rng.uniform(1, 4, size=4))
        for i in range(250):
            add_item(f"one_{i}", rng.uniform(0, 600), [])

    elif name == "B_stale_overlong_noise":
        # Same core k=5 (45-105) + burst k=5 (1-4) + 150 STALE k=5 (gaps 700-1400 >> tau_s)
        for i in range(100):
            cid = f"core_{i}"
            core_ids.add(cid)
            add_item(cid, rng.uniform(0, 200), rng.uniform(45, 105, size=4))
        for i in range(150):
            add_item(f"burst_{i}", rng.uniform(0, 800), rng.uniform(1, 4, size=4))
        for i in range(150):
            add_item(f"stale_{i}", rng.uniform(0, 500), rng.uniform(700, 1400, size=4))
        for i in range(250):
            add_item(f"one_{i}", rng.uniform(0, 2000), [])

    elif name == "C_boundary_medium_bursts":
        # Bursts straddle hard window W=15: gaps in [10, 20] (e.g. prolonged single-session topic)
        # Wait: let's check both [8, 16] and [12, 20]; here [10, 18] straddles W=15!
        for i in range(100):
            cid = f"core_{i}"
            core_ids.add(cid)
            add_item(cid, rng.uniform(0, 150), rng.uniform(45, 105, size=4))
        for i in range(150):
            add_item(f"medburst_{i}", rng.uniform(0, 500), rng.uniform(8, 18, size=4))
        for i in range(250):
            add_item(f"one_{i}", rng.uniform(0, 600), [])

    elif name == "D_nonuniform_mixed_sessions":
        # Realistic non-uniform gaps:
        # Core facts: 5 hits with LogNormal inter-session gaps (median ~65, spread 0.45, clipped [20, 220])
        # Bursts: 5 hits with Exponential(scale=5.0) + 1 (occasional gaps >= 15!)
        # Stale: 100 items with gaps Uniform[800, 1500]
        for i in range(100):
            cid = f"core_{i}"
            core_ids.add(cid)
            gaps = np.clip(rng.lognormal(mean=math.log(65.0), sigma=0.45, size=4), 20.0, 220.0)
            add_item(cid, rng.uniform(0, 200), gaps)
        for i in range(150):
            gaps = rng.exponential(scale=5.0, size=4) + 1.0
            add_item(f"expburst_{i}", rng.uniform(0, 800), gaps)
        for i in range(100):
            add_item(f"stale_{i}", rng.uniform(0, 500), rng.uniform(800, 1500, size=4))
        for i in range(250):
            add_item(f"one_{i}", rng.uniform(0, 1500), [])

    elif name == "E_varying_hit_counts_k3_to_k7":
        # Core facts appear k in {3, 4, 5, 7} (spaced 45-105)
        # Bursts appear k in {5, 7, 10} (gaps 1-6)
        ks_core = [3, 4, 5, 7]
        ks_burst = [5, 7, 10]
        for i in range(120):
            cid = f"core_{i}"
            core_ids.add(cid)
            k = ks_core[i % len(ks_core)]
            add_item(cid, rng.uniform(0, 200), rng.uniform(45, 105, size=k - 1))
        for i in range(150):
            k = ks_burst[i % len(ks_burst)]
            add_item(f"burst_{i}", rng.uniform(0, 600), rng.uniform(1, 6, size=k - 1))
        for i in range(100):
            add_item(f"stale_{i}", rng.uniform(0, 400), rng.uniform(750, 1400, size=4))

    elif name == "F_high_noise_1to5_mixed":
        # 100 core (k=5, LogNormal ~70) vs 500 distractors (200 burst [1,8], 150 stale [700,1400], 150 one-off)
        for i in range(100):
            cid = f"core_{i}"
            core_ids.add(cid)
            gaps = np.clip(rng.lognormal(mean=math.log(70.0), sigma=0.4, size=4), 25.0, 200.0)
            add_item(cid, rng.uniform(0, 200), gaps)
        for i in range(200):
            add_item(f"burst_{i}", rng.uniform(0, 800), rng.uniform(1, 8, size=4))
        for i in range(150):
            add_item(f"stale_{i}", rng.uniform(0, 500), rng.uniform(700, 1400, size=4))
        for i in range(150):
            add_item(f"one_{i}", rng.uniform(0, 1500), [])

    events.sort(key=lambda x: x[0])
    return events, core_ids


def run_stress_suite():
    seeds = [42, 101, 202, 303, 404]
    scenarios = [
        "A_clean_equal_k5",
        "B_stale_overlong_noise",
        "C_boundary_medium_bursts",
        "D_nonuniform_mixed_sessions",
        "E_varying_hit_counts_k3_to_k7",
        "F_high_noise_1to5_mixed",
    ]
    gates = [
        ("simple_count",        {"min_hits": 4}),
        ("hard_ref_count",      {"W": 15.0, "min_hits": 4}),
        ("bandpass_hard_count", {"W_min": 15.0, "W_max": 300.0, "min_hits": 4}),
        ("rsc",                 {"tau_f": 12.0, "tau_s": 450.0, "eta": 0.22, "theta": 0.45}),
    ]

    summary = {}
    for sc in scenarios:
        summary[sc] = {}
        for gname, gkw in gates:
            precs, recs, f1s, writes = [], [], [], []
            for sd in seeds:
                ev, cids = gen_scenario(sc, sd)
                res = eval_gate_on_stream(ev, cids, gname, **gkw)
                precs.append(res["precision"] * 100.0)
                recs.append(res["recall"] * 100.0)
                f1s.append(res["f1"] * 100.0)
                writes.append(res["total_writes"])
            summary[sc][gname] = {
                "prec_mean": round(float(np.mean(precs)), 2),
                "prec_std":  round(float(np.std(precs)), 2),
                "rec_mean":  round(float(np.mean(recs)), 2),
                "rec_std":   round(float(np.std(recs)), 2),
                "f1_mean":   round(float(np.mean(f1s)), 2),
                "f1_std":    round(float(np.std(f1s)), 2),
                "writes_mean": round(float(np.mean(writes)), 1),
            }
    return summary


if __name__ == "__main__":
    th2 = verify_theorem2()
    stress = run_stress_suite()
    out = {"theorem2_verification": th2, "adversarial_stress_5seed": stress}
    os.makedirs("data", exist_ok=True)
    with open("data/v4_theorem2_and_stress_5seed.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    print("=== THEOREM 2 EXACT VERIFICATION ===")
    print(json.dumps(th2, indent=2))
    print("\n=== 5-SEED ADVERSARIAL STRESS SUITE (F1% mean ± std) ===")
    for sc, gmap in stress.items():
        row = f"{sc:32s} | "
        parts = []
        for g in ["simple_count", "hard_ref_count", "bandpass_hard_count", "rsc"]:
            m = gmap[g]
            parts.append(f"{g[:10]}: P={m['prec_mean']:5.1f} R={m['rec_mean']:5.1f} F1={m['f1_mean']:5.1f}±{m['f1_std']:3.1f}")
        print(row + " | ".join(parts))
