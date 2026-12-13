import os
import time
import numpy as np
import pandas as pd
from scheduling_data_loader import load_instance, load_all_instances, compute_lower_bound

# ── Schedule builder ─────────────────────────────────────────────
def build_schedule(job_order, inst):
    n_jobs   = inst["n_jobs"]
    n_mach   = inst["n_machines"]
    machines = inst["machines"]
    proc     = inst["proc_times"]

    machine_time = np.zeros(n_mach, dtype=int)
    job_time     = np.zeros(n_jobs, dtype=int)
    schedule     = {j: [] for j in range(n_jobs)}

    for j in job_order:
        for op in range(n_mach):
            m     = machines[j][op]
            start = max(machine_time[m], job_time[j])
            schedule[j].append(start)
            end             = start + proc[j][op]
            machine_time[m] = end
            job_time[j]     = end

    makespan = 0
    for j in job_order:
        for op in range(n_mach):
            end      = schedule[j][op] + proc[j][op]
            makespan = max(makespan, end)

    return schedule, makespan

# ── SPT — Shortest Processing Time ──────────────────────────────
def spt(inst):
    """Sort jobs by total processing time — shortest first"""
    total_times = inst["proc_times"].sum(axis=1)
    job_order   = np.argsort(total_times).tolist()
    return build_schedule(job_order, inst)

# ── LPT — Longest Processing Time ───────────────────────────────
def lpt(inst):
    """Sort jobs by total processing time — longest first"""
    total_times = inst["proc_times"].sum(axis=1)
    job_order   = np.argsort(total_times)[::-1].tolist()
    return build_schedule(job_order, inst)

# ── FIFO — First In First Out ────────────────────────────────────
def fifo(inst):
    """Natural job order"""
    job_order = list(range(inst["n_jobs"]))
    return build_schedule(job_order, inst)

# ── NEH — Nawaz Enscore Ham ──────────────────────────────────────
def neh(inst):
    """
    NEH heuristic — best constructive heuristic for JSS.
    1. Sort jobs by decreasing total processing time
    2. Iteratively insert each job at best position
    """
    n_jobs      = inst["n_jobs"]
    total_times = inst["proc_times"].sum(axis=1)
    sorted_jobs = np.argsort(total_times)[::-1].tolist()

    # Start with first job
    sequence = [sorted_jobs[0]]

    for k in range(1, n_jobs):
        job      = sorted_jobs[k]
        best_ms  = float("inf")
        best_pos = 0

        # Try inserting job at every position
        for pos in range(len(sequence) + 1):
            trial_seq = sequence[:pos] + [job] + sequence[pos:]
            _, ms     = build_schedule(trial_seq, inst)
            if ms < best_ms:
                best_ms  = ms
                best_pos = pos

        sequence.insert(best_pos, job)

    return build_schedule(sequence, inst)

# ── Evaluate ─────────────────────────────────────────────────────
def evaluate(inst, makespan):
    lb  = compute_lower_bound(inst)
    gap = round(100 * (makespan - lb) / lb, 2) if lb > 0 else 0
    return {"makespan": makespan, "lower_bound": lb, "gap_pct": gap}

# ── Main ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    INSTANCES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"
    OUT       = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\model_scores"
    os.makedirs(OUT, exist_ok=True)

    # Test instances — ft, la, ta series
    TEST_INSTANCES = ["ft06", "ft10", "ft20",
                      "la01", "la02", "la03", "la04", "la05",
                      "ta01", "ta02", "ta03", "ta04", "ta05"]

    results = []
    methods = {"SPT": spt, "LPT": lpt, "FIFO": fifo, "NEH": neh}

    print("=" * 70)
    print("Phase 3 — Baseline Heuristics")
    print("=" * 70)

    for fname in TEST_INSTANCES:
        fpath = os.path.join(INSTANCES, fname)
        if not os.path.exists(fpath):
            continue

        inst = load_instance(fpath)
        lb   = compute_lower_bound(inst)
        print(f"\n{fname:8s} ({inst['n_jobs']}x{inst['n_machines']}) "
              f"| LB={lb}")
        print(f"  {'Method':6s} | {'Makespan':>10} | {'Gap%':>8} | {'Time(s)':>8}")
        print(f"  {'-'*40}")

        for method_name, method_fn in methods.items():
            t0         = time.time()
            _, makespan = method_fn(inst)
            elapsed    = round(time.time() - t0, 4)
            eval_res   = evaluate(inst, makespan)

            print(f"  {method_name:6s} | {makespan:>10} | "
                  f"{eval_res['gap_pct']:>7.2f}% | {elapsed:>8}s")

            results.append({
                "instance"   : fname,
                "n_jobs"     : inst["n_jobs"],
                "n_machines" : inst["n_machines"],
                "method"     : method_name,
                "makespan"   : makespan,
                "lower_bound": lb,
                "gap_pct"    : eval_res["gap_pct"],
                "time_sec"   : elapsed
            })

    # Save
    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT, "baseline_results.csv"), index=False)

    # Summary
    print("\n" + "=" * 70)
    print("SUMMARY — Average makespan per method")
    print("=" * 70)
    summary = df.groupby("method").agg(
        avg_makespan=("makespan", "mean"),
        avg_gap_pct =("gap_pct",  "mean"),
        avg_time    =("time_sec", "mean")
    ).round(2).sort_values("avg_makespan")
    print(summary.to_string())

    print("\nSaved to results/model_scores/baseline_results.csv")
    print("Day 3 complete!")