import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from scheduling_data_loader import load_instance, compute_lower_bound
from scheduling_baseline import build_schedule, neh
from scheduling_rl_env import JSSEnv

# ── NEH insertion refinement (fast single pass) ──────────────────
def neh_refine(job_order, inst):
    """
    Fast NEH refinement — single pass insertion.
    Try reinserting each job once at best position.
    """
    sequence = job_order[:]
    n        = len(sequence)

    for i in range(n):
        job   = sequence[i]
        trial = [x for x in sequence if x != job]

        best_ms  = float("inf")
        best_pos = i

        for pos in range(len(trial) + 1):
            candidate = trial[:pos] + [job] + trial[pos:]
            _, ms     = build_schedule(candidate, inst)
            if ms < best_ms:
                best_ms  = ms
                best_pos = pos

        sequence = trial[:best_pos] + [job] + trial[best_pos:]

    _, makespan = build_schedule(sequence, inst)
    return sequence, makespan

# ── Extract job order from PPO rollout ───────────────────────────
def ppo_get_job_order(model, inst, n_trials=3):
    env        = JSSEnv(inst)
    best_ms    = float("inf")
    best_order = list(range(inst["n_jobs"]))

    for _ in range(n_trials):
        obs, _  = env.reset()
        done    = False
        job_seq = []

        while not done:
            action, _ = model.predict(obs, deterministic=False)
            eligible  = env.graph.get_eligible_ops(env.scheduled)

            if eligible:
                action = int(action) % len(eligible)
                j, op  = eligible[action]
                if op == 0 and j not in job_seq:
                    job_seq.append(j)

            obs, _, terminated, truncated, info = env.step(
                int(action) if eligible else 0)
            done = terminated or truncated

        for j in range(inst["n_jobs"]):
            if j not in job_seq:
                job_seq.append(j)

        _, ms = build_schedule(job_seq, inst)
        if ms < best_ms:
            best_ms    = ms
            best_order = job_seq[:]

    return best_order, best_ms

# ── Hybrid PPO + NEH ─────────────────────────────────────────────
def hybrid_ppo_neh(model, inst, n_trials=3):
    t0                    = time.time()
    ppo_order, ppo_ms     = ppo_get_job_order(model, inst, n_trials)
    t_ppo                 = round(time.time() - t0, 3)

    t1                          = time.time()
    refined_order, hybrid_ms    = neh_refine(ppo_order, inst)
    t_neh                       = round(time.time() - t1, 3)

    improvement = round(100*(ppo_ms - hybrid_ms)/max(ppo_ms, 1), 2)

    return {
        "ppo_order"    : ppo_order,
        "refined_order": refined_order,
        "ppo_ms"       : ppo_ms,
        "hybrid_ms"    : hybrid_ms,
        "improvement"  : improvement,
        "t_ppo"        : t_ppo,
        "t_neh"        : t_neh,
        "t_total"      : round(t_ppo + t_neh, 3)
    }

# ── Plot Gantt comparison ────────────────────────────────────────
def plot_gantt_comparison(inst, order_before, order_after,
                           ms_before, ms_after, fname, save_path):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8))
    colors    = plt.cm.tab20.colors

    for ax, order, ms, title in zip(
        axes,
        [order_before, order_after],
        [ms_before, ms_after],
        [f"PPO only — makespan={ms_before}",
         f"Hybrid PPO+NEH — makespan={ms_after}"]
    ):
        sched, _ = build_schedule(order, inst)
        n_mach   = inst["n_machines"]

        for j in range(inst["n_jobs"]):
            for op in range(n_mach):
                m     = inst["machines"][j][op]
                start = sched[j][op]
                dur   = inst["proc_times"][j][op]
                ax.barh(m, dur, left=start,
                        color=colors[j % len(colors)],
                        edgecolor="white",
                        linewidth=0.5, alpha=0.85)
                if dur > 5:
                    ax.text(start + dur/2, m, f"J{j}",
                            ha="center", va="center",
                            fontsize=6, color="white")

        ax.set_yticks(range(n_mach))
        ax.set_yticklabels([f"M{m}" for m in range(n_mach)])
        ax.set_xlabel("Time")
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis="x")

    plt.suptitle(f"Hybrid PPO+NEH — {fname}", fontsize=13)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")

# ── Main ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    INSTANCES  = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"
    OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\model_scores"
    OUT_FIGS   = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\figs"
    OUT_MODELS = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\models"
    os.makedirs(OUT_SCORES, exist_ok=True)
    os.makedirs(OUT_FIGS,   exist_ok=True)

    TEST = ["ft06", "ft10", "ft20",
            "la01", "la02", "la03", "la04", "la05"]

    results = []

    print("=" * 65)
    print("Phase 3 — Hybrid PPO + NEH")
    print("=" * 65)

    for fname in TEST:
        fpath = os.path.join(INSTANCES, fname)
        if not os.path.exists(fpath):
            continue

        inst = load_instance(fpath)
        lb   = compute_lower_bound(inst)

        # Load trained PPO model
        model_path = os.path.join(OUT_MODELS, f"{fname}_ppo")
        try:
            model = PPO.load(model_path, env=JSSEnv(inst))
            print(f"\n{fname} ({inst['n_jobs']}x"
                  f"{inst['n_machines']}) — loaded PPO")
        except:
            print(f"\n{fname} — training PPO first...")
            from scheduling_rl_agent import train_ppo
            model, _, _ = train_ppo(
                inst, total_timesteps=20000,
                save_path=model_path)

        # NEH baseline
        _, neh_ms = neh(inst)

        # Hybrid
        result = hybrid_ppo_neh(model, inst, n_trials=3)
        gap    = round(100*(result["hybrid_ms"]-lb)/lb, 2)
        vs_neh = round(100*(neh_ms-result["hybrid_ms"])/neh_ms, 2)

        print(f"  NEH only       : {neh_ms}")
        print(f"  PPO only       : {result['ppo_ms']}")
        print(f"  Hybrid PPO+NEH : {result['hybrid_ms']} "
              f"| improvement={result['improvement']}% "
              f"| vs NEH={vs_neh}% | gap={gap}% "
              f"| time={result['t_total']}s")

        # Plot Gantt
        plot_gantt_comparison(
            inst,
            result["ppo_order"],
            result["refined_order"],
            result["ppo_ms"],
            result["hybrid_ms"],
            fname,
            os.path.join(OUT_FIGS, f"{fname}_hybrid_gantt.png")
        )

        results.append({
            "instance"   : fname,
            "n_jobs"     : inst["n_jobs"],
            "n_machines" : inst["n_machines"],
            "method"     : "Hybrid PPO+NEH",
            "neh_ms"     : neh_ms,
            "ppo_ms"     : result["ppo_ms"],
            "hybrid_ms"  : result["hybrid_ms"],
            "lower_bound": lb,
            "gap_pct"    : gap,
            "vs_neh_pct" : vs_neh,
            "improvement": result["improvement"],
            "time_sec"   : result["t_total"]
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_SCORES,
              "hybrid_results.csv"), index=False)

    print("\n" + "=" * 65)
    print("HYBRID RESULTS SUMMARY")
    print("=" * 65)
    print(df[["instance", "neh_ms", "ppo_ms", "hybrid_ms",
              "improvement", "vs_neh_pct", "gap_pct"]
             ].to_string(index=False))
    print("\nSaved to results/model_scores/hybrid_results.csv")
    print("Day 11 complete!")