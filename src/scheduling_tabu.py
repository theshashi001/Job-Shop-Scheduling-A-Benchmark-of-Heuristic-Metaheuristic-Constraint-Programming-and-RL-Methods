import os
import time
import random
import numpy as np
import pandas as pd
from scheduling_data_loader import load_instance, compute_lower_bound
from scheduling_baseline import build_schedule, neh

def get_neighbors(sequence, n_neighbors=20):
    neighbors = []
    n = len(sequence)
    for _ in range(n_neighbors):
        seq  = sequence[:]
        i, j = random.sample(range(n), 2)
        seq[i], seq[j] = seq[j], seq[i]
        neighbors.append((seq, (i, j)))
    return neighbors

def tabu_search(inst, max_iter=200, tabu_tenure=15, n_neighbors=30):
    n_jobs = inst["n_jobs"]

    # Start from NEH solution
    neh_order  = np.argsort(
        inst["proc_times"].sum(axis=1))[::-1].tolist()
    current    = neh_order[:]
    _, current_score = build_schedule(current, inst)

    best       = current[:]
    best_score = current_score
    tabu_list  = []
    history    = [best_score]

    for iteration in range(1, max_iter + 1):
        neighbors     = get_neighbors(current, n_neighbors)
        best_nb       = None
        best_nb_score = float("inf")
        best_move     = None

        for seq, move in neighbors:
            _, score = build_schedule(seq, inst)
            if move not in tabu_list or score < best_score:
                if score < best_nb_score:
                    best_nb_score = score
                    best_nb       = seq[:]
                    best_move     = move

        if best_nb is None:
            break

        current       = best_nb
        current_score = best_nb_score

        tabu_list.append(best_move)
        if len(tabu_list) > tabu_tenure:
            tabu_list.pop(0)

        if current_score < best_score:
            best_score = current_score
            best       = current[:]

        history.append(best_score)

    _, makespan = build_schedule(best, inst)
    return makespan, history

if __name__ == "__main__":
    INSTANCES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"
    OUT       = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\model_scores"
    os.makedirs(OUT, exist_ok=True)

    TEST = ["ft06","ft10","ft20",
            "la01","la02","la03","la04","la05",
            "ta01","ta02","ta03","ta04","ta05"]

    results = []
    print("=" * 65)
    print("Phase 3 — Tabu Search")
    print("=" * 65)

    for fname in TEST:
        fpath = os.path.join(INSTANCES, fname)
        if not os.path.exists(fpath):
            continue
        inst = load_instance(fpath)
        lb   = compute_lower_bound(inst)

        t0          = time.time()
        makespan, _ = tabu_search(
            inst, max_iter=200, tabu_tenure=15, n_neighbors=30)
        elapsed     = round(time.time() - t0, 3)
        gap         = round(100*(makespan-lb)/lb, 2)

        print(f"{fname:8s} ({inst['n_jobs']}x{inst['n_machines']}) | "
              f"makespan={makespan:6d} | gap={gap:7.2f}% | "
              f"time={elapsed}s")

        results.append({
            "instance"   : fname,
            "n_jobs"     : inst["n_jobs"],
            "n_machines" : inst["n_machines"],
            "method"     : "Tabu Search",
            "makespan"   : makespan,
            "lower_bound": lb,
            "gap_pct"    : gap,
            "time_sec"   : elapsed
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT, "tabu_results.csv"), index=False)
    print("\n" + "=" * 65)
    print(df[["instance","makespan","gap_pct","time_sec"]].to_string(index=False))
    print("\nSaved to results/model_scores/tabu_results.csv")