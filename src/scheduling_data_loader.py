import os
import numpy as np
import pandas as pd

def load_instance(filepath):
    with open(filepath, "r") as f:
        lines = f.readlines()

    data_lines = []
    name = os.path.basename(filepath)

    for line in lines:
        line = line.strip()
        if line.startswith("#"):
            if "instance" in line.lower():
                name = line.replace("#", "").strip()
            continue
        if line:
            data_lines.append(line)

    first  = data_lines[0].split()
    n_jobs = int(first[0])
    n_mach = int(first[1])

    machines   = np.zeros((n_jobs, n_mach), dtype=int)
    proc_times = np.zeros((n_jobs, n_mach), dtype=int)

    for j, line in enumerate(data_lines[1:n_jobs+1]):
        nums = list(map(int, line.split()))
        for op in range(n_mach):
            machines[j][op]   = nums[op * 2]
            proc_times[j][op] = nums[op * 2 + 1]

    return {
        "name"      : name,
        "n_jobs"    : n_jobs,
        "n_machines": n_mach,
        "machines"  : machines,
        "proc_times": proc_times,
        "filepath"  : filepath
    }

def load_all_instances(folder, series=None):
    instances = {}
    files     = sorted(os.listdir(folder))
    for fname in files:
        if series:
            if not any(fname.startswith(s) for s in series):
                continue
        fpath = os.path.join(folder, fname)
        try:
            inst = load_instance(fpath)
            instances[fname] = inst
        except:
            pass
    return instances

def get_instance_groups(instances):
    groups = {}
    for name, inst in instances.items():
        prefix = "".join(c for c in name if c.isalpha())
        if prefix not in groups:
            groups[prefix] = []
        groups[prefix].append(inst)
    return groups

def compute_lower_bound(inst):
    machines   = inst["machines"]
    proc_times = inst["proc_times"]
    n_jobs     = inst["n_jobs"]
    n_mach     = inst["n_machines"]

    machine_loads = np.zeros(n_mach)
    for j in range(n_jobs):
        for op in range(n_mach):
            machine_loads[machines[j][op]] += proc_times[j][op]
    lb1 = machine_loads.max()
    lb2 = proc_times.sum(axis=1).max()
    return int(max(lb1, lb2))

if __name__ == "__main__":
    INSTANCES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"

    print("=" * 60)
    print("Phase 3 — Scheduling Data Loader")
    print("=" * 60)

    # Test single instance
    print("\n[1] Single instance — ft06")
    print("-" * 60)
    inst = load_instance(os.path.join(INSTANCES, "ft06"))
    print(f"Name        : {inst['name']}")
    print(f"Jobs        : {inst['n_jobs']}")
    print(f"Machines    : {inst['n_machines']}")
    print(f"Lower bound : {compute_lower_bound(inst)}")
    print(f"\nMachine sequence (first 3 jobs):")
    for j in range(min(3, inst["n_jobs"])):
        print(f"  Job {j}: {inst['machines'][j].tolist()}")
    print(f"\nProcessing times (first 3 jobs):")
    for j in range(min(3, inst["n_jobs"])):
        print(f"  Job {j}: {inst['proc_times'][j].tolist()}")

    # Load all
    print("\n[2] Loading all instances")
    print("-" * 60)
    all_inst = load_all_instances(INSTANCES)
    groups   = get_instance_groups(all_inst)

    for series, insts in sorted(groups.items()):
        sizes = [f"{i['n_jobs']}x{i['n_machines']}" for i in insts]
        print(f"  {series:6s} | {len(insts):3d} instances | "
              f"sizes: {sizes[0]} — {sizes[-1]}")

    print(f"\nTotal loaded: {len(all_inst)}")

    # Save summary
    os.makedirs("../results/model_scores", exist_ok=True)
    rows = []
    for fname, inst in all_inst.items():
        rows.append({
            "instance"   : fname,
            "n_jobs"     : inst["n_jobs"],
            "n_machines" : inst["n_machines"],
            "lower_bound": compute_lower_bound(inst)
        })
    df = pd.DataFrame(rows).sort_values(["n_jobs","n_machines"])
    df.to_csv("../results/model_scores/instance_summary.csv", index=False)
    print("Saved summary to results/model_scores/instance_summary.csv")
    print("=" * 60)