import os
import time
import pandas as pd
from ortools.sat.python import cp_model
from scheduling_data_loader import load_instance, compute_lower_bound

def solve_ortools(inst, time_limit=30):
    """
    OR-Tools CP-SAT solver for Job Shop Scheduling.
    Minimizes makespan.
    """
    n_jobs   = inst["n_jobs"]
    n_mach   = inst["n_machines"]
    machines = inst["machines"]
    proc     = inst["proc_times"]

    model  = cp_model.CpModel()
    horizon = int(proc.sum())

    # Create interval variables for each operation
    all_tasks = {}
    machine_to_intervals = {m: [] for m in range(n_mach)}

    for j in range(n_jobs):
        for op in range(n_mach):
            m        = machines[j][op]
            duration = int(proc[j][op])
            suffix   = f"_{j}_{op}"

            start_var = model.NewIntVar(0, horizon, f"start{suffix}")
            end_var   = model.NewIntVar(0, horizon, f"end{suffix}")
            interval  = model.NewIntervalVar(
                start_var, duration, end_var, f"interval{suffix}"
            )
            all_tasks[(j, op)] = (start_var, end_var, interval)
            machine_to_intervals[m].append(interval)

    # No overlap on same machine
    for m in range(n_mach):
        model.AddNoOverlap(machine_to_intervals[m])

    # Precedence constraints within each job
    for j in range(n_jobs):
        for op in range(n_mach - 1):
            model.Add(
                all_tasks[(j, op+1)][0] >= all_tasks[(j, op)][1]
            )

    # Minimize makespan
    makespan = model.NewIntVar(0, horizon, "makespan")
    model.AddMaxEquality(makespan, [
        all_tasks[(j, n_mach-1)][1] for j in range(n_jobs)
    ])
    model.Minimize(makespan)

    # Solve
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_search_workers  = 4

    t0     = time.time()
    status = solver.Solve(model)
    elapsed = round(time.time() - t0, 3)

    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        ms = solver.ObjectiveValue()
        return {
            "makespan"   : int(ms),
            "status"     : "Optimal" if status == cp_model.OPTIMAL else "Feasible",
            "time_sec"   : elapsed
        }
    return {"makespan": -1, "status": "Failed", "time_sec": elapsed}

if __name__ == "__main__":
    INSTANCES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"
    OUT       = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\model_scores"
    os.makedirs(OUT, exist_ok=True)

    TEST = ["ft06", "ft10", "ft20",
            "la01", "la02", "la03", "la04", "la05",
            "ta01", "ta02", "ta03", "ta04", "ta05"]

    results = []

    print("=" * 65)
    print("Phase 3 — OR-Tools CP-SAT Solver")
    print("=" * 65)

    for fname in TEST:
        fpath = os.path.join(INSTANCES, fname)
        if not os.path.exists(fpath):
            continue

        inst = load_instance(fpath)
        lb   = compute_lower_bound(inst)

        sol  = solve_ortools(inst, time_limit=30)
        gap  = round(100*(sol["makespan"]-lb)/lb, 2) if lb > 0 else 0

        print(f"{fname:8s} ({inst['n_jobs']}x{inst['n_machines']}) | "
              f"makespan={sol['makespan']:6d} | "
              f"gap={gap:7.2f}% | "
              f"status={sol['status']:8s} | "
              f"time={sol['time_sec']}s")

        results.append({
            "instance"   : fname,
            "n_jobs"     : inst["n_jobs"],
            "n_machines" : inst["n_machines"],
            "method"     : "OR-Tools",
            "makespan"   : sol["makespan"],
            "lower_bound": lb,
            "gap_pct"    : gap,
            "time_sec"   : sol["time_sec"]
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT, "ortools_results.csv"), index=False)

    print("\n" + "=" * 65)
    print("SUMMARY")
    print("=" * 65)
    print(df[["instance","makespan","gap_pct","time_sec"]].to_string(index=False))
    print("\nSaved to results/model_scores/ortools_results.csv")
    print("Day 4 complete!")