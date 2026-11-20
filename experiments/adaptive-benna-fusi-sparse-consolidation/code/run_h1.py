"""
Run H1 Experiment Suite across 5 seeds (42, 101, 202, 303, 404).
Logs step-by-step trajectories to data/trajectory_H1_runs.csv and
aggregated metrics to experiments/adaptive-benna-fusi-sparse-consolidation/results/summary.json.
"""

import csv
import json
import os
import time
import numpy as np
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../.."))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dual_memory_sim import DualMemoryNet, EpisodicBuffer, generate_benchmark_data, evaluate_recall


SEEDS = [42, 101, 202, 303, 404]
METHODS = [
    "full_ft",
    "seq_lora",
    "rag_only",
    "sparse_ft",
    "h1_benna_fusi_sparse",
    "h1_ablation_single_tau",
    "h1_ablation_no_prune",
]


def run_single_seed(seed: int):
    data = generate_benchmark_data(seed=seed)
    X_pre, Y_pre = data["X_pre"], data["Y_pre"]
    X_core, Y_core = data["X_core"], data["Y_core"]
    step_events = data["step_events"]
    all_Y_pool = np.vstack([Y_pre, Y_core])

    # Pretrain shared base model
    base = DualMemoryNet(d_in=64, d_hid=384, d_out=64, n_slots=512, top_k=4, seed=seed)
    base.pretrain(X_pre, Y_pre, epochs=180, lr=0.015, batch_size=32, seed=seed)

    eval_rng = np.random.default_rng(seed + 999)
    pre_acc_init = evaluate_recall(base, X_pre, Y_pre, all_Y_pool, eval_rng, use_lora=False, use_sparse=False)
    assert pre_acc_init >= 0.95, f"Sanity check failed: pretrain acc={pre_acc_init:.3f} < 0.95"

    seed_results = {}
    traj_rows = []

    for method in METHODS:
        net = base.clone()
        ext_buf = None
        use_lora = (method == "seq_lora")
        use_sparse = method in ("sparse_ft", "h1_benna_fusi_sparse", "h1_ablation_single_tau", "h1_ablation_no_prune")

        if method == "rag_only":
            ext_buf = EpisodicBuffer(mode="rag_only", prune_enabled=False)
        elif method == "h1_benna_fusi_sparse":
            ext_buf = EpisodicBuffer(mode="benna_fusi", tau_fast=8.0, tau_slow=120.0,
                                     coupling=0.14, cons_thresh=0.42, prune_thresh=0.03, prune_enabled=True)
        elif method == "h1_ablation_single_tau":
            # Single-timescale ablation: threshold tuned to comparable write count
            ext_buf = EpisodicBuffer(mode="single_tau", tau_single=10.0,
                                     cons_thresh=1.12, prune_thresh=0.03, prune_enabled=True)
        elif method == "h1_ablation_no_prune":
            ext_buf = EpisodicBuffer(mode="benna_fusi", tau_fast=8.0, tau_slow=120.0,
                                     coupling=0.14, cons_thresh=0.42, prune_thresh=0.03, prune_enabled=False)

        param_writes = 0
        early_core_acc_at_250 = None
        t0 = time.time()

        for step in range(800):
            if ext_buf is not None and method != "rag_only":
                ext_buf.tick_decay(dt=1.0)

            events = step_events[step]
            if events:
                xs = np.stack([ev[2] for ev in events], axis=0)
                ys = np.stack([ev[3] for ev in events], axis=0)

                if method == "full_ft":
                    net.step_full_ft(xs, ys, lr=0.35, steps=10)
                    param_writes += len(events)
                elif method == "seq_lora":
                    net.step_lora(xs, ys, lr=0.45, steps=10)
                    param_writes += len(events)
                elif method == "sparse_ft":
                    net.step_sparse_memory(xs, ys, lr=1.1, steps=20, top_t_ratio=0.65)
                    param_writes += len(events)
                elif ext_buf is not None:
                    for ev in events:
                        ext_buf.observe(ev[1], ev[2], ev[3])

            # Periodic sleep consolidation every 50 steps
            if ext_buf is not None and method != "rag_only" and ((step + 1) % 50 == 0):
                batch_cons = ext_buf.sleep_cycle()
                if batch_cons:
                    cx = np.stack([p[0] for p in batch_cons], axis=0)
                    cy = np.stack([p[1] for p in batch_cons], axis=0)
                    net.step_sparse_memory(cx, cy, lr=1.2, steps=45, top_t_ratio=0.65)
                    param_writes += len(batch_cons)

            # Checkpoints for trajectory & early-core functional forgetting
            if (step + 1) in (100, 200, 250, 300, 400, 500, 600, 700, 800):
                ev_rng = np.random.default_rng(seed * 1000 + step)
                old_acc = evaluate_recall(net, X_pre, Y_pre, all_Y_pool, ev_rng,
                                          use_lora=use_lora, use_sparse=use_sparse, ext_buf=ext_buf)
                core_acc = evaluate_recall(net, X_core, Y_core, all_Y_pool, ev_rng,
                                           use_lora=use_lora, use_sparse=use_sparse, ext_buf=ext_buf)
                early_acc = evaluate_recall(net, X_core[:40], Y_core[:40], all_Y_pool, ev_rng,
                                            use_lora=use_lora, use_sparse=use_sparse, ext_buf=ext_buf)
                if (step + 1) == 250:
                    early_core_acc_at_250 = early_acc
                if (step + 1) % 100 == 0:
                    traj_rows.append({
                        "seed": seed,
                        "method": method,
                        "step": step + 1,
                        "old_acc": round(old_acc, 4),
                        "core_acc": round(core_acc, 4),
                        "early_core_acc": round(early_acc, 4),
                        "ext_size": len(ext_buf.entries) if ext_buf is not None else 0,
                        "param_writes": param_writes,
                    })

        wall_s = time.time() - t0
        # Final evaluation at step 800
        ev_rng = np.random.default_rng(seed * 9999)
        old_final = evaluate_recall(net, X_pre, Y_pre, all_Y_pool, ev_rng,
                                    use_lora=use_lora, use_sparse=use_sparse, ext_buf=ext_buf)
        core_final = evaluate_recall(net, X_core, Y_core, all_Y_pool, ev_rng,
                                     use_lora=use_lora, use_sparse=use_sparse, ext_buf=ext_buf)
        early_final = evaluate_recall(net, X_core[:40], Y_core[:40], all_Y_pool, ev_rng,
                                      use_lora=use_lora, use_sparse=use_sparse, ext_buf=ext_buf)

        # Sanity check: no NaN
        assert not np.isnan(old_final) and not np.isnan(core_final)

        rel_forget_drop = max(0.0, (pre_acc_init - old_final) / pre_acc_init)
        func_forget_drop = max(0.0, (early_core_acc_at_250 - early_final) / max(early_core_acc_at_250, 1e-6))
        h_mean = (2 * old_final * core_final / (old_final + core_final)) if (old_final + core_final) > 0 else 0.0

        seed_results[method] = {
            "pre_acc_init": pre_acc_init,
            "old_final": old_final,
            "rel_forget_drop": rel_forget_drop,
            "core_final": core_final,
            "early_at_250": early_core_acc_at_250,
            "early_final": early_final,
            "func_forget_drop": func_forget_drop,
            "h_mean": h_mean,
            "param_writes": param_writes,
            "final_ext_size": len(ext_buf.entries) if ext_buf is not None else 0,
            "wall_s": wall_s,
        }

    return seed_results, traj_rows


def main():
    all_seed_res = []
    all_traj = []
    for s in SEEDS:
        res, traj = run_single_seed(s)
        all_seed_res.append(res)
        all_traj.extend(traj)

    # Save trajectory CSV
    csv_path = os.path.join(ROOT, "data/trajectory_H1_runs.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_traj[0].keys()))
        writer.writeheader()
        writer.writerows(all_traj)

    # Aggregate mean & std across seeds
    summary = {}
    metrics = [
        "pre_acc_init", "old_final", "rel_forget_drop", "core_final",
        "early_at_250", "early_final", "func_forget_drop", "h_mean",
        "param_writes", "final_ext_size", "wall_s"
    ]
    for m in METHODS:
        summary[m] = {}
        for k in metrics:
            vals = [r[m][k] for r in all_seed_res]
            summary[m][k] = {
                "mean": round(float(np.mean(vals)), 4),
                "std": round(float(np.std(vals)), 4),
            }

    out_json = os.path.join(ROOT, "experiments/adaptive-benna-fusi-sparse-consolidation/results/summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== H1 EXPERIMENT SUMMARY (5 seeds mean ± std) ===")
    header = f"{'Method':<24} | {'OldAcc':>10} | {'Forget%':>9} | {'CoreAcc':>10} | {'Early800':>10} | {'FuncFgt%':>9} | {'H-Mean':>10} | {'Writes':>7} | {'ExtBuf':>6}"
    print(header)
    print("-" * len(header))
    for m in METHODS:
        s = summary[m]
        print(
            f"{m:<24} | "
            f"{s['old_final']['mean']*100:5.1f}±{s['old_final']['std']*100:3.1f} | "
            f"{s['rel_forget_drop']['mean']*100:7.1f}% | "
            f"{s['core_final']['mean']*100:5.1f}±{s['core_final']['std']*100:3.1f} | "
            f"{s['early_final']['mean']*100:5.1f}±{s['early_final']['std']*100:3.1f} | "
            f"{s['func_forget_drop']['mean']*100:7.1f}% | "
            f"{s['h_mean']['mean']*100:5.1f}±{s['h_mean']['std']*100:3.1f} | "
            f"{s['param_writes']['mean']:7.0f} | "
            f"{s['final_ext_size']['mean']:6.0f}"
        )


if __name__ == "__main__":
    main()
