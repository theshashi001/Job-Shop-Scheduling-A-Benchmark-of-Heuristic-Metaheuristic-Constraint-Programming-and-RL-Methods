import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\model_scores"
OUT_FIGS   = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\figs"
os.makedirs(OUT_FIGS, exist_ok=True)

# ── Load all results ─────────────────────────────────────────────
baseline  = pd.read_csv(os.path.join(OUT_SCORES, "baseline_results.csv"))
ortools   = pd.read_csv(os.path.join(OUT_SCORES, "ortools_results.csv"))
genetic   = pd.read_csv(os.path.join(OUT_SCORES, "genetic_results.csv"))
tabu      = pd.read_csv(os.path.join(OUT_SCORES, "tabu_results.csv"))
ppo       = pd.read_csv(os.path.join(OUT_SCORES, "ppo_results.csv"))
hybrid    = pd.read_csv(os.path.join(OUT_SCORES, "hybrid_results.csv"))

# ── Build unified table ──────────────────────────────────────────
rows = []

for _, r in baseline.iterrows():
    rows.append({
        "instance"  : r["instance"],
        "n_jobs"    : r["n_jobs"],
        "n_machines": r["n_machines"],
        "method"    : r["method"],
        "makespan"  : r["makespan"],
        "lb"        : r["lower_bound"],
        "gap_pct"   : r["gap_pct"],
        "time_sec"  : r["time_sec"]
    })

for _, r in ortools.iterrows():
    rows.append({
        "instance"  : r["instance"],
        "n_jobs"    : r["n_jobs"],
        "n_machines": r["n_machines"],
        "method"    : "OR-Tools",
        "makespan"  : r["makespan"],
        "lb"        : r["lower_bound"],
        "gap_pct"   : r["gap_pct"],
        "time_sec"  : r["time_sec"]
    })

for _, r in genetic.iterrows():
    rows.append({
        "instance"  : r["instance"],
        "n_jobs"    : r["n_jobs"],
        "n_machines": r["n_machines"],
        "method"    : "Genetic Algorithm",
        "makespan"  : r["makespan"],
        "lb"        : r["lower_bound"],
        "gap_pct"   : r["gap_pct"],
        "time_sec"  : r["time_sec"]
    })

for _, r in tabu.iterrows():
    rows.append({
        "instance"  : r["instance"],
        "n_jobs"    : r["n_jobs"],
        "n_machines": r["n_machines"],
        "method"    : "Tabu Search",
        "makespan"  : r["makespan"],
        "lb"        : r["lower_bound"],
        "gap_pct"   : r["gap_pct"],
        "time_sec"  : r["time_sec"]
    })

for _, r in ppo.iterrows():
    rows.append({
        "instance"  : r["instance"],
        "n_jobs"    : r["n_jobs"],
        "n_machines": r["n_machines"],
        "method"    : "PPO",
        "makespan"  : r["makespan"],
        "lb"        : r["lower_bound"],
        "gap_pct"   : r["gap_pct"],
        "time_sec"  : r["time_sec"]
    })

for _, r in hybrid.iterrows():
    lb  = r["lower_bound"]
    ms  = r["hybrid_ms"]
    gap = round(100*(ms - lb)/lb, 2) if lb > 0 else 0
    rows.append({
        "instance"  : r["instance"],
        "n_jobs"    : r["n_jobs"],
        "n_machines": r["n_machines"],
        "method"    : "Hybrid PPO+NEH",
        "makespan"  : ms,
        "lb"        : lb,
        "gap_pct"   : gap,
        "time_sec"  : r["time_sec"]
    })

df_all = pd.DataFrame(rows)

# ── Overall summary ──────────────────────────────────────────────
print("=" * 70)
print("PHASE 3 — COMPLETE BENCHMARK RESULTS")
print("=" * 70)

summary = df_all.groupby("method").agg(
    avg_makespan = ("makespan", "mean"),
    avg_gap_pct  = ("gap_pct",  "mean"),
    avg_time     = ("time_sec", "mean")
).round(2).sort_values("avg_makespan")
summary["rank"] = range(1, len(summary)+1)

print("\n[1] Overall ranking — all instances:")
print(summary.to_string())

# ── Per instance comparison ──────────────────────────────────────
print("\n[2] Per instance — best method wins:")
instances = df_all["instance"].unique()
best_rows = []
for inst in instances:
    sub  = df_all[df_all["instance"] == inst]
    best = sub.loc[sub["makespan"].idxmin()]
    best_rows.append({
        "instance"  : inst,
        "best_method": best["method"],
        "makespan"  : best["makespan"],
        "gap_pct"   : best["gap_pct"]
    })
best_df = pd.DataFrame(best_rows)
print(best_df.to_string(index=False))

# ── Win counts ───────────────────────────────────────────────────
print("\n[3] Win count per method:")
wins = best_df["best_method"].value_counts()
print(wins.to_string())

# ── Gap vs lower bound ───────────────────────────────────────────
print("\n[4] Average gap vs lower bound:")
gap_summary = df_all.groupby("method")["gap_pct"].mean()\
                .round(2).sort_values()
for method, gap in gap_summary.items():
    print(f"  {method:25s} : {gap:7.2f}%")

# ── Plot 1: Method comparison bar chart ─────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

methods  = summary.index.tolist()
avg_ms   = summary["avg_makespan"].tolist()
colors   = ["#1D9E75" if m == "Hybrid PPO+NEH" else
            "#3B8BD4" if m == "OR-Tools" else
            "#888780" for m in methods]

axes[0].barh(methods, avg_ms, color=colors, edgecolor="white")
axes[0].set_xlabel("Avg Makespan (lower is better)")
axes[0].set_title("Method Comparison — Average Makespan")
axes[0].grid(True, alpha=0.3, axis="x")
for i, (m, v) in enumerate(zip(methods, avg_ms)):
    axes[0].text(v + 10, i, f"{v:.0f}",
                 va="center", fontsize=8)

# Plot 2: Gap % comparison
methods2 = gap_summary.index.tolist()
gaps     = gap_summary.values.tolist()
colors2  = ["#1D9E75" if m == "Hybrid PPO+NEH" else
            "#3B8BD4" if m == "OR-Tools" else
            "#888780" for m in methods2]

axes[1].barh(methods2, gaps, color=colors2, edgecolor="white")
axes[1].set_xlabel("Avg Gap vs Lower Bound (%)")
axes[1].set_title("Gap vs Lower Bound — All Methods")
axes[1].grid(True, alpha=0.3, axis="x")
for i, (m, v) in enumerate(zip(methods2, gaps)):
    axes[1].text(v + 1, i, f"{v:.1f}%",
                 va="center", fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT_FIGS, "phase3_comparison.png"),
            dpi=150)
plt.close()
print(f"\nSaved: results/figs/phase3_comparison.png")

# ── Plot 2: Hybrid improvement over PPO ─────────────────────────
fig, ax = plt.subplots(figsize=(10, 5))
insts   = hybrid["instance"].tolist()
improv  = hybrid["improvement"].tolist()
colors3 = ["#1D9E75" if v > 0 else "#E24B4A" for v in improv]

bars = ax.bar(range(len(insts)), improv,
              color=colors3, edgecolor="white")
ax.set_xticks(range(len(insts)))
ax.set_xticklabels(insts, rotation=20)
ax.set_ylabel("Improvement over PPO (%)")
ax.set_title("Hybrid PPO+NEH — Improvement over standalone PPO")
ax.axhline(y=np.mean(improv), color="red", linestyle="--",
           label=f"Avg: {np.mean(improv):.1f}%")
ax.legend()
ax.grid(True, alpha=0.3, axis="y")
for bar, val in zip(bars, improv):
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.3,
            f"{val:.1f}%", ha="center", fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIGS, "hybrid_improvement.png"),
            dpi=150)
plt.close()
print(f"Saved: results/figs/hybrid_improvement.png")

# ── Plot 3: Scalability — makespan vs instance size ──────────────
fig, ax = plt.subplots(figsize=(10, 5))
key_methods = ["OR-Tools", "NEH", "Hybrid PPO+NEH"]
colors4     = {"OR-Tools": "#3B8BD4",
               "NEH"     : "#888780",
               "Hybrid PPO+NEH": "#1D9E75"}

for method in key_methods:
    sub = df_all[df_all["method"] == method].copy()
    sub["size"] = sub["n_jobs"] * sub["n_machines"]
    sub = sub.sort_values("size")
    ax.plot(sub["size"], sub["makespan"], "o-",
            color=colors4[method], label=method,
            linewidth=2, markersize=6)

ax.set_xlabel("Instance Size (jobs × machines)")
ax.set_ylabel("Makespan")
ax.set_title("Scalability Analysis — Makespan vs Instance Size")
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_FIGS, "scalability_analysis.png"),
            dpi=150)
plt.close()
print(f"Saved: results/figs/scalability_analysis.png")

# ── Save final tables ────────────────────────────────────────────
df_all.to_csv(os.path.join(OUT_SCORES,
              "phase3_final_results.csv"), index=False)
summary.to_csv(os.path.join(OUT_SCORES,
               "phase3_summary.csv"))
best_df.to_csv(os.path.join(OUT_SCORES,
               "phase3_best_per_instance.csv"), index=False)

print("\n" + "=" * 70)
print("Phase 3 complete!")
print(f"Methods compared  : {df_all['method'].nunique()}")
print(f"Instances tested  : {df_all['instance'].nunique()}")
print(f"Best method (avg) : {summary.index[0]}")
print(f"Best avg makespan : {summary.iloc[0]['avg_makespan']:.2f}")
print("=" * 70)