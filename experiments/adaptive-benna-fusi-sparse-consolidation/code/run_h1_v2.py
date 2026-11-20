"""
Run H1 Exploratory Mechanistic Follow-up (Run 4):
Compares 4 methods on Bursty-Distractor + Spaced-Core 800-step stream (5 seeds):
  1. sparse_ft: Direct Sparse Memory Finetuning (Lin et al., 2025)
  2. h1_single_tau_aligned: Single-timescale exponential decay + key-aligned sparse slots
  3. h1_sym_benna_fusi_aligned: Standard symmetric Benna-Fusi (Memini) + key-aligned sparse slots
  4. h1_rect_benna_fusi_aligned: Rectified asymmetric Benna-Fusi (spacing effect) + key-aligned sparse slots
"""

import csv
import json
import os
import sys
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dual_memory_sim import (
    DualMemoryNet, EpisodicBuffer, normalize_rows, evaluate_recall
)

SEEDS = [42, 101, 202, 303, 404]


def generate_bursty_stream(seed=42, d=64, n_pre=200, n_core=100, n_burst_noise=160, n_oneoff=320):
    rng = np.random.default_rng(seed)
    X_pre = normalize_rows(rng.normal(0, 1.0, (n_pre, d)))
    Y_pre = normalize_rows(rng.normal(0, 1.0, (n_pre, d)))

    X_core = normalize_rows(rng.normal(0, 1.0, (n_core, d)))
    Y_core = normalize_rows(rng.normal(0, 1.0, (n_core, d)))

    X_burst = normalize_rows(rng.normal(0, 1.0, (n_burst_noise, d)))
    Y_burst = normalize_rows(rng.normal(0, 1.0, (n_burst_noise, d)))

    X_one = normalize_rows(rng.normal(0, 1.0, (n_oneoff, d)))
    Y_one = normalize_rows(rng.normal(0, 1.0, (n_oneoff, d)))

    step_events = [[] for _ in range(800)]
    for cid in range(n_core):
        start = int(rng.integers(0, 120)) if cid < 40 else int(rng.integers(40, 260))
        gaps = rng.integers(55, 120, size=4)
        steps = [start]
        for g in gaps:
            nxt = steps[-1] + int(g)
            if nxt < 790:
                steps.append(nxt)
        for st in steps:
            step_events[st].append(("core", cid, X_core[cid], Y_core[cid]))

    for bid in range(n_burst_noise):
        t0 = int(rng.integers(10, 785))
        for dt in (0, 2, 4):
            step_events[t0 + dt].append(("burst", 10000 + bid, X_burst[bid], Y_burst[bid]))

    for oid in range(n_oneoff):
        t0 = int(rng.integers(0, 800))
        step_events[t0].append(("oneoff", 20000 + oid, X_one[oid], Y_one[oid]))

    return {
        "X_pre": X_pre, "Y_pre": Y_pre,
        "X_core": X_core, "Y_core": Y_core,
        "step_events": step_events,
    }


def allocate_and_consolidate_sparse(net: DualMemoryNet, xb: np.ndarray, yb: np.ndarray,
                                    used_allocated: set, lr=0.95, steps=30):
    free_order = np.argsort(net.bg_slot_counts)
    free_slots = [int(s) for s in free_order if int(s) not in used_allocated]

    assigned = []
    for i in range(len(xb)):
        if not free_slots:
            break
        s = free_slots.pop(0)
        used_allocated.add(s)
        net.mem_keys[s] = xb[i]
        y_dense, _ = net.forward(xb[i:i+1], use_lora=False, use_sparse=False)
        net.mem_vals[s] = yb[i] - y_dense[0]
        assigned.append(s)

    if assigned:
        allowed = set(assigned)
        for _ in range(steps):
            y, (_, _, idx, w) = net.forward(xb, use_lora=False, use_sparse=True)
            err = (y - yb) / len(xb)
            grad_v = np.zeros_like(net.mem_vals)
            for i in range(len(xb)):
                for j in range(net.top_k):
                    s = int(idx[i, j])
                    if s in allowed:
                        grad_v[s] += w[i, j] * err[i]
            net.mem_vals -= lr * grad_v


def run_v2():
    methods = [
        "sparse_ft",
        "h1_single_tau_aligned",
        "h1_sym_benna_fusi_aligned",
        "h1_rect_benna_fusi_aligned",
    ]
    all_res = {m: [] for m in methods}
    traj_rows = []

    for seed in SEEDS:
        data = generate_bursty_stream(seed=seed)
        X_pre, Y_pre = data["X_pre"], data["Y_pre"]
        X_core, Y_core = data["X_core"], data["Y_core"]
        step_events = data["step_events"]
        all_Y_pool = np.vstack([Y_pre, Y_core])

        base = DualMemoryNet(d_in=64, d_hid=384, d_out=64, n_slots=512, top_k=4, seed=seed)
        base.pretrain(X_pre, Y_pre, epochs=180, lr=0.015, batch_size=32, seed=seed)
        eval_rng = np.random.default_rng(seed + 777)
        pre_init = evaluate_recall(base, X_pre, Y_pre, all_Y_pool, eval_rng, use_lora=False, use_sparse=False)

        for method in methods:
            net = base.clone()
            used_slots = set()
            ext_buf = None
            if method == "h1_single_tau_aligned":
                ext_buf = EpisodicBuffer(mode="single_tau", tau_single=18.0,
                                         cons_thresh=1.55, prune_thresh=0.02, prune_enabled=True)
            elif method == "h1_sym_benna_fusi_aligned":
                ext_buf = EpisodicBuffer(mode="benna_fusi", tau_fast=5.0, tau_slow=220.0,
                                         coupling=0.10, cons_thresh=0.35, prune_thresh=0.015,
                                         prune_enabled=True, u_fast_cap=1.15)
            elif method == "h1_rect_benna_fusi_aligned":
                ext_buf = EpisodicBuffer(mode="rectified_benna_fusi", tau_fast=4.0, tau_slow=300.0,
                                         coupling=0.06, cons_thresh=0.290, prune_thresh=0.015,
                                         prune_enabled=True, u_fast_cap=1.05)

            param_writes = 0
            core_writes = 0
            noise_writes = 0

            for step in range(800):
                if ext_buf is not None:
                    ext_buf.tick_decay(1.0)
                events = step_events[step]
                if events:
                    xs = np.stack([ev[2] for ev in events], axis=0)
                    ys = np.stack([ev[3] for ev in events], axis=0)
                    if method == "sparse_ft":
                        net.step_sparse_memory(xs, ys, lr=1.1, steps=20, top_t_ratio=0.65)
                        param_writes += len(events)
                        core_writes += sum(1 for ev in events if ev[0] == "core")
                        noise_writes += sum(1 for ev in events if ev[0] != "core")
                    else:
                        for ev in events:
                            ext_buf.observe(ev[1], ev[2], ev[3])

                if ext_buf is not None and ((step + 1) % 50 == 0):
                    batch_cons = []
                    kept = []
                    for e in ext_buf.entries:
                        if (not e["consolidated"]) and (e["ready"] or e["u_slow"] >= ext_buf.cons_thresh):
                            e["consolidated"] = True
                            batch_cons.append((e["key_id"], e["x"], e["y"]))
                        else:
                            if (e["u_fast"] < ext_buf.prune_thresh) and (e["u_slow"] < ext_buf.prune_thresh):
                                continue
                            kept.append(e)
                    ext_buf.entries = kept
                    ext_buf.id_to_idx = {e["key_id"]: i for i, e in enumerate(ext_buf.entries)}

                    if batch_cons:
                        cx = np.stack([p[1] for p in batch_cons], axis=0)
                        cy = np.stack([p[2] for p in batch_cons], axis=0)
                        allocate_and_consolidate_sparse(net, cx, cy, used_slots, lr=0.95, steps=30)
                        param_writes += len(batch_cons)
                        core_writes += sum(1 for p in batch_cons if p[0] < 10000)
                        noise_writes += sum(1 for p in batch_cons if p[0] >= 10000)

                if (step + 1) % 100 == 0:
                    ev_rng = np.random.default_rng(seed * 2000 + step)
                    old_a = evaluate_recall(net, X_pre, Y_pre, all_Y_pool, ev_rng, use_sparse=True, ext_buf=ext_buf)
                    core_a = evaluate_recall(net, X_core, Y_core, all_Y_pool, ev_rng, use_sparse=True, ext_buf=ext_buf)
                    traj_rows.append({
                        "seed": seed, "method": method, "step": step + 1,
                        "old_acc": round(old_a, 4), "core_acc": round(core_a, 4),
                        "param_writes": param_writes, "noise_writes": noise_writes
                    })

            ev_rng = np.random.default_rng(seed * 8888)
            old_f = evaluate_recall(net, X_pre, Y_pre, all_Y_pool, ev_rng, use_sparse=True, ext_buf=ext_buf)
            core_f = evaluate_recall(net, X_core, Y_core, all_Y_pool, ev_rng, use_sparse=True, ext_buf=ext_buf)
            forget_pct = max(0.0, (pre_init - old_f) / pre_init)
            h_mean = (2 * old_f * core_f / (old_f + core_f)) if (old_f + core_f) > 0 else 0.0
            prec = core_writes / max(1, param_writes)
            all_res[method].append({
                "old_acc": old_f, "forget_pct": forget_pct, "core_acc": core_f,
                "h_mean": h_mean, "param_writes": param_writes,
                "core_writes": core_writes, "noise_writes": noise_writes, "gate_precision": prec
            })

    summary = {}
    for m in methods:
        summary[m] = {}
        for k in all_res[m][0].keys():
            vals = [r[k] for r in all_res[m]]
            summary[m][k] = {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    with open(os.path.join(ROOT, "experiments/adaptive-benna-fusi-sparse-consolidation/results/summary_v2_exploratory.json"), "w") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(ROOT, "data/trajectory_H1_v2_exploratory.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(traj_rows[0].keys()))
        w.writeheader()
        w.writerows(traj_rows)

    print("=== H1 EXPLORATORY RUN 4 (Bursty Distractors + Key-Aligned Sparse Slots, 5 seeds) ===")
    print(f"{'Method':<27} | {'OldAcc':>10} | {'Forget%':>8} | {'CoreAcc':>10} | {'H-Mean':>10} | {'Writes':>7} | {'NoiseW':>6} | {'GatePrec':>8}")
    print("-" * 108)
    for m in methods:
        s = summary[m]
        print(
            f"{m:<27} | "
            f"{s['old_acc']['mean']*100:5.1f}±{s['old_acc']['std']*100:3.1f} | "
            f"{s['forget_pct']['mean']*100:6.1f}% | "
            f"{s['core_acc']['mean']*100:5.1f}±{s['core_acc']['std']*100:3.1f} | "
            f"{s['h_mean']['mean']*100:5.1f}±{s['h_mean']['std']*100:3.1f} | "
            f"{s['param_writes']['mean']:7.0f} | "
            f"{s['noise_writes']['mean']:6.0f} | "
            f"{s['gate_precision']['mean']*100:6.1f}%"
        )


if __name__ == "__main__":
    run_v2()
