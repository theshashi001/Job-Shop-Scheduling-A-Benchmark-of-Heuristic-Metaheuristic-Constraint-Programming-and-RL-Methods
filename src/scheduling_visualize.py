import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scheduling_data_loader import load_instance, load_all_instances, get_instance_groups, compute_lower_bound

def compute_makespan(schedule, inst):
    """
    schedule: dict {job: [start_time_op0, start_time_op1, ...]}
    Returns makespan
    """
    makespan = 0
    for job, starts in schedule.items():
        for op, start in enumerate(starts):
            end = start + inst["proc_times"][job][op]
            makespan = max(makespan, end)
    return makespan

def plot_gantt(inst, schedule, title, save_path=None):
    """Plot Gantt chart for a schedule"""
    n_jobs = inst["n_jobs"]
    n_mach = inst["n_machines"]
    colors = plt.cm.tab20.colors

    fig, ax = plt.subplots(figsize=(12, 6))

    for job in range(n_jobs):
        for op in range(n_mach):
            machine = inst["machines"][job][op]
            start   = schedule[job][op]
            dur     = inst["proc_times"][job][op]
            ax.barh(machine, dur, left=start,
                    color=colors[job % len(colors)],
                    edgecolor="white", linewidth=0.5,
                    alpha=0.85)
            if dur > 2:
                ax.text(start + dur/2, machine,
                        f"J{job}", ha="center", va="center",
                        fontsize=7, color="white", fontweight="bold")

    makespan = max(
        schedule[j][op] + inst["proc_times"][j][op]
        for j in range(n_jobs)
        for op in range(n_mach)
    )

    ax.set_xlabel("Time")
    ax.set_ylabel("Machine")
    ax.set_yticks(range(n_mach))
    ax.set_yticklabels([f"M{m}" for m in range(n_mach)])
    ax.set_title(f"{title}\nMakespan: {makespan} | "
                 f"LB: {compute_lower_bound(inst)}")
    ax.set_xlim(0, makespan * 1.05)
    ax.grid(True, alpha=0.3, axis="x")

    legend = [mpatches.Patch(color=colors[j % len(colors)],
                              label=f"Job {j}")
              for j in range(min(n_jobs, 10))]
    ax.legend(handles=legend, loc="upper right",
              fontsize=7, ncol=2)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    plt.close()

def plot_instance_heatmap(inst, save_path=None):
    """Plot processing time heatmap"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Processing time heatmap
    im = axes[0].imshow(inst["proc_times"],
                         aspect="auto", cmap="YlOrRd")
    axes[0].set_xlabel("Operation")
    axes[0].set_ylabel("Job")
    axes[0].set_title(f"Processing Times — {inst['name'][:30]}")
    plt.colorbar(im, ax=axes[0], label="Time")

    # Machine assignment heatmap
    im2 = axes[1].imshow(inst["machines"],
                          aspect="auto", cmap="tab20")
    axes[1].set_xlabel("Operation")
    axes[1].set_ylabel("Job")
    axes[1].set_title(f"Machine Assignment — {inst['name'][:30]}")
    plt.colorbar(im2, ax=axes[1], label="Machine ID")

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    plt.close()

def plot_dataset_overview(instances, save_path=None):
    """Plot overview of all instances by size"""
    groups = get_instance_groups(instances)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Instance count per series
    series  = list(groups.keys())
    counts  = [len(v) for v in groups.values()]
    colors  = plt.cm.tab10.colors

    axes[0].bar(series, counts,
                color=colors[:len(series)],
                edgecolor="white")
    axes[0].set_xlabel("Instance Series")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Instances per Series")
    for i, (s, c) in enumerate(zip(series, counts)):
        axes[0].text(i, c + 0.3, str(c),
                     ha="center", fontsize=10)
    axes[0].grid(True, alpha=0.3, axis="y")

    # Scatter: jobs vs machines
    for i, (s, insts) in enumerate(groups.items()):
        xs = [inst["n_jobs"]     for inst in insts]
        ys = [inst["n_machines"] for inst in insts]
        axes[1].scatter(xs, ys, label=s,
                        color=colors[i],
                        s=60, alpha=0.8)

    axes[1].set_xlabel("Number of Jobs")
    axes[1].set_ylabel("Number of Machines")
    axes[1].set_title("Instance Sizes — Jobs vs Machines")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Saved: {save_path}")
    plt.close()

def make_random_schedule(inst):
    """Generate a simple random schedule for visualization"""
    n_jobs = inst["n_jobs"]
    n_mach = inst["n_machines"]
    machine_time = np.zeros(n_mach, dtype=int)
    job_time     = np.zeros(n_jobs, dtype=int)
    schedule     = {j: [] for j in range(n_jobs)}

    for j in range(n_jobs):
        for op in range(n_mach):
            m     = inst["machines"][j][op]
            start = max(machine_time[m], job_time[j])
            schedule[j].append(start)
            end              = start + inst["proc_times"][j][op]
            machine_time[m]  = end
            job_time[j]      = end

    return schedule

if __name__ == "__main__":
    INSTANCES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"
    OUT_FIGS  = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\figs"
    os.makedirs(OUT_FIGS, exist_ok=True)

    print("=" * 60)
    print("Phase 3 — Scheduling Visualizer")
    print("=" * 60)

    # Gantt chart — ft06
    inst     = load_instance(os.path.join(INSTANCES, "ft06"))
    schedule = make_random_schedule(inst)
    plot_gantt(inst, schedule,
               title=f"Gantt Chart — ft06 (Random Schedule)",
               save_path=os.path.join(OUT_FIGS, "gantt_ft06.png"))

    # Gantt chart — la01
    inst     = load_instance(os.path.join(INSTANCES, "la01"))
    schedule = make_random_schedule(inst)
    plot_gantt(inst, schedule,
               title=f"Gantt Chart — la01 (Random Schedule)",
               save_path=os.path.join(OUT_FIGS, "gantt_la01.png"))

    # Heatmaps
    inst = load_instance(os.path.join(INSTANCES, "ft06"))
    plot_instance_heatmap(inst,
               save_path=os.path.join(OUT_FIGS, "heatmap_ft06.png"))

    inst = load_instance(os.path.join(INSTANCES, "ta01"))
    plot_instance_heatmap(inst,
               save_path=os.path.join(OUT_FIGS, "heatmap_ta01.png"))

    # Dataset overview
    all_inst = load_all_instances(INSTANCES)
    plot_dataset_overview(all_inst,
               save_path=os.path.join(OUT_FIGS, "dataset_overview.png"))

    print("\n5 plots saved to results/figs/")
    print("Day 2 complete!")
    print("=" * 60)