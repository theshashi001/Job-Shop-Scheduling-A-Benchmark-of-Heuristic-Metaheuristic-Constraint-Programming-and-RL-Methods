import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scheduling_data_loader import load_instance, compute_lower_bound
from scheduling_baseline import build_schedule, neh

# ── Energy model ─────────────────────────────────────────────────
def compute_energy(schedule, inst, idle_power=0.3, active_power=1.0):
    """
    Compute energy consumption.
    Active: machine processing = active_power per time unit
    Idle  : machine waiting    = idle_power per time unit
    """
    n_jobs   = inst["n_jobs"]
    n_mach   = inst["n_machines"]
    machines = inst["machines"]
    proc     = inst["proc_times"]

    makespan = 0
    for j in range(n_jobs):
        for op in range(n_mach):
            end      = schedule[j][op] + proc[j][op]
            makespan = max(makespan, end)

    energy = 0.0
    for m in range(n_mach):
        # Find all operations on this machine
        ops_on_m = []
        for j in range(n_jobs):
            for op in range(n_mach):
                if machines[j][op] == m:
                    start = schedule[j][op]
                    end   = start + proc[j][op]
                    ops_on_m.append((start, end))

        ops_on_m.sort()

        # Active energy
        active_time = sum(end - start for start, end in ops_on_m)
        energy     += active_time * active_power

        # Idle energy (gaps between operations)
        prev_end = 0
        for start, end in ops_on_m:
            if start > prev_end:
                energy += (start - prev_end) * idle_power
            prev_end = end

        # Idle after last operation
        if ops_on_m:
            energy += (makespan - ops_on_m[-1][1]) * idle_power

    return round(energy, 2)

# ── NSGA-II style multi-objective GA ────────────────────────────
def dominates(a, b):
    """Return True if solution a dominates b"""
    return (a[0] <= b[0] and a[1] <= b[1] and
            (a[0] < b[0] or a[1] < b[1]))

def fast_non_dominated_sort(population, objectives):
    """NSGA-II non-dominated sorting"""
    n          = len(population)
    dominated  = [[] for _ in range(n)]
    dom_count  = [0] * n
    fronts     = [[]]

    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if dominates(objectives[i], objectives[j]):
                dominated[i].append(j)
            elif dominates(objectives[j], objectives[i]):
                dom_count[i] += 1

        if dom_count[i] == 0:
            fronts[0].append(i)

    k = 0
    while fronts[k]:
        next_front = []
        for i in fronts[k]:
            for j in dominated[i]:
                dom_count[j] -= 1
                if dom_count[j] == 0:
                    next_front.append(j)
        k += 1
        fronts.append(next_front)

    return fronts[:-1]

def crowding_distance(objectives, front):
    """Crowding distance for diversity preservation"""
    n    = len(front)
    dist = [0.0] * n

    for obj_idx in range(2):
        sorted_front = sorted(range(n),
                               key=lambda i: objectives[front[i]][obj_idx])
        dist[sorted_front[0]]  = float("inf")
        dist[sorted_front[-1]] = float("inf")

        obj_range = (objectives[front[sorted_front[-1]]][obj_idx] -
                     objectives[front[sorted_front[0]]][obj_idx])

        if obj_range == 0:
            continue

        for k in range(1, n-1):
            dist[sorted_front[k]] += (
                objectives[front[sorted_front[k+1]]][obj_idx] -
                objectives[front[sorted_front[k-1]]][obj_idx]
            ) / obj_range

    return dist

def multiobjective_ga(inst, pop_size=30, generations=50):
    """
    NSGA-II for bi-objective JSS:
    Objective 1: minimize makespan
    Objective 2: minimize energy
    """
    import random
    n_jobs = inst["n_jobs"]
    nodes  = list(range(n_jobs))

    def evaluate(chrom):
        sched, ms = build_schedule(chrom, inst)
        energy    = compute_energy(sched, inst)
        return ms, energy

    # Initialize population with NEH + random
    neh_order = np.argsort(
        inst["proc_times"].sum(axis=1))[::-1].tolist()
    population  = [neh_order[:]]
    population += [random.sample(nodes, n_jobs)
                   for _ in range(pop_size - 1)]
    objectives  = [evaluate(c) for c in population]

    pareto_front    = []
    pareto_obj      = []
    history_ms      = []
    history_energy  = []

    for gen in range(generations):
        # Non-dominated sort
        fronts = fast_non_dominated_sort(population, objectives)

        # Select next generation
        new_pop  = []
        new_obj  = []
        for front in fronts:
            if len(new_pop) + len(front) <= pop_size:
                for i in front:
                    new_pop.append(population[i][:])
                    new_obj.append(objectives[i])
            else:
                # Fill remaining with crowding distance
                dist     = crowding_distance(objectives, front)
                sorted_f = sorted(range(len(front)),
                                   key=lambda i: dist[i],
                                   reverse=True)
                needed   = pop_size - len(new_pop)
                for i in sorted_f[:needed]:
                    new_pop.append(population[front[i]][:])
                    new_obj.append(objectives[front[i]])
                break

        # Crossover + mutation
        offspring     = []
        offspring_obj = []
        while len(offspring) < pop_size:
            p1 = random.choice(new_pop)[:]
            p2 = random.choice(new_pop)[:]
            # Order crossover
            n  = len(p1)
            a, b = sorted(np.random.choice(n, 2, replace=False))
            child = [None] * n
            child[a:b+1] = p1[a:b+1]
            fill  = [x for x in p2 if x not in child]
            idx   = 0
            for i in range(n):
                if child[i] is None:
                    child[i] = fill[idx]
                    idx += 1
            # Mutation
            if np.random.random() < 0.1:
                i, j = np.random.choice(n, 2, replace=False)
                child[i], child[j] = child[j], child[i]

            offspring.append(child)
            offspring_obj.append(evaluate(child))

        # Combine and select
        combined     = new_pop + offspring
        combined_obj = new_obj + offspring_obj
        fronts       = fast_non_dominated_sort(
            combined, combined_obj)

        population  = []
        objectives  = []
        for front in fronts:
            if len(population) + len(front) <= pop_size:
                for i in front:
                    population.append(combined[i][:])
                    objectives.append(combined_obj[i])
            else:
                dist     = crowding_distance(combined_obj, front)
                sorted_f = sorted(range(len(front)),
                                   key=lambda i: dist[i],
                                   reverse=True)
                needed   = pop_size - len(population)
                for i in sorted_f[:needed]:
                    population.append(combined[front[i]][:])
                    objectives.append(combined_obj[front[i]])
                break

        # Track best
        best_ms  = min(o[0] for o in objectives)
        best_e   = min(o[1] for o in objectives)
        history_ms.append(best_ms)
        history_energy.append(best_e)

    # Extract Pareto front
    fronts      = fast_non_dominated_sort(population, objectives)
    pareto_idx  = fronts[0]
    pareto_front = [population[i] for i in pareto_idx]
    pareto_obj   = [objectives[i]  for i in pareto_idx]

    return pareto_front, pareto_obj, history_ms, history_energy


def plot_pareto(pareto_obj, single_obj_results,
                title, save_path):
    """Plot Pareto front with single-objective baselines"""
    fig, ax = plt.subplots(figsize=(8, 6))

    # Pareto front
    ms_vals = [o[0] for o in pareto_obj]
    en_vals = [o[1] for o in pareto_obj]
    sorted_pairs = sorted(zip(ms_vals, en_vals))
    ms_sorted    = [p[0] for p in sorted_pairs]
    en_sorted    = [p[1] for p in sorted_pairs]

    ax.plot(ms_sorted, en_sorted, "o-",
            color="steelblue", linewidth=2,
            markersize=8, label="Pareto front (NSGA-II)")

    # Single objective baselines
    colors = {"NEH": "green", "OR-Tools": "red"}
    for method, (ms, energy) in single_obj_results.items():
        ax.scatter(ms, energy, s=150,
                   color=colors.get(method, "gray"),
                   marker="*", zorder=5,
                   label=f"{method} (ms={ms}, e={energy:.0f})")

    ax.set_xlabel("Makespan")
    ax.set_ylabel("Energy Consumption")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"  Saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    INSTANCES  = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"
    OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\model_scores"
    OUT_FIGS   = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\figs"
    os.makedirs(OUT_SCORES, exist_ok=True)
    os.makedirs(OUT_FIGS,   exist_ok=True)

    TEST = ["ft06", "ft10", "la01", "la02", "la03"]
    results = []

    print("=" * 65)
    print("Phase 3 — Multi-Objective Scheduling (NSGA-II)")
    print("=" * 65)

    for fname in TEST:
        fpath = os.path.join(INSTANCES, fname)
        if not os.path.exists(fpath):
            continue

        inst = load_instance(fpath)
        lb   = compute_lower_bound(inst)
        print(f"\n{fname} ({inst['n_jobs']}x{inst['n_machines']})")

        # NEH baseline
        sched_neh, ms_neh = neh(inst)
        energy_neh        = compute_energy(sched_neh, inst)

        # Multi-objective GA
        t0 = time.time()
        pareto, pareto_obj, hist_ms, hist_e = multiobjective_ga(
            inst, pop_size=30, generations=50)
        elapsed = round(time.time() - t0, 2)

        # Best makespan from Pareto front
        best_ms  = min(o[0] for o in pareto_obj)
        best_e   = min(o[1] for o in pareto_obj)
        gap      = round(100*(best_ms - lb)/lb, 2)

        print(f"  NEH      : makespan={ms_neh} | "
              f"energy={energy_neh:.1f}")
        print(f"  NSGA-II  : best_ms={best_ms} | "
              f"best_energy={best_e:.1f} | "
              f"pareto_size={len(pareto)} | "
              f"gap={gap}% | time={elapsed}s")

        # Plot Pareto front
        plot_pareto(
            pareto_obj,
            {"NEH": (ms_neh, energy_neh)},
            title     = f"Pareto Front — {fname}",
            save_path = os.path.join(
                OUT_FIGS, f"{fname}_pareto.png")
        )

        results.append({
            "instance"    : fname,
            "n_jobs"      : inst["n_jobs"],
            "n_machines"  : inst["n_machines"],
            "method"      : "NSGA-II",
            "best_makespan": best_ms,
            "best_energy" : best_e,
            "pareto_size" : len(pareto),
            "neh_makespan": ms_neh,
            "neh_energy"  : energy_neh,
            "gap_pct"     : gap,
            "time_sec"    : elapsed
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_SCORES,
              "multiobjective_results.csv"), index=False)

    print("\n" + "=" * 65)
    print(df[["instance","best_makespan","best_energy",
              "pareto_size","gap_pct"]].to_string(index=False))
    print("\nSaved to results/model_scores/multiobjective_results.csv")
    print("Day 10 complete!")