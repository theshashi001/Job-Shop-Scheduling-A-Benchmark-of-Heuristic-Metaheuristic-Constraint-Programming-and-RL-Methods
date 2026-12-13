# scheduling_genetic.py
import os
import time
import random
import numpy as np
import pandas as pd
from scheduling_data_loader import load_instance, compute_lower_bound
from scheduling_baseline import build_schedule, neh

def fitness(job_order, inst):
    _, makespan = build_schedule(job_order, inst)
    return makespan

def order_crossover(p1, p2):
    n     = len(p1)
    a, b  = sorted(random.sample(range(n), 2))
    child = [None] * n
    child[a:b+1] = p1[a:b+1]
    fill  = [x for x in p2 if x not in child]
    idx   = 0
    for i in range(n):
        if child[i] is None:
            child[i] = fill[idx]
            idx += 1
    return child

def mutate(chrom, rate=0.05):
    chrom = chrom[:]
    for i in range(len(chrom)):
        if random.random() < rate:
            j = random.randint(0, len(chrom)-1)
            chrom[i], chrom[j] = chrom[j], chrom[i]
    return chrom

def tournament(pop, scores, k=3):
    idxs = random.sample(range(len(pop)), k)
    best = min(idxs, key=lambda i: scores[i])
    return pop[best][:]

def genetic_algorithm(inst, pop_size=50, generations=100,
                      mutation_rate=0.05, elite_size=5):
    n_jobs   = inst["n_jobs"]
    nodes    = list(range(n_jobs))

    # Seed with NEH solution
    _, neh_ms    = neh(inst)
    neh_order    = np.argsort(
        inst["proc_times"].sum(axis=1))[::-1].tolist()
    population   = [neh_order[:]]
    population  += [random.sample(nodes, n_jobs)
                    for _ in range(pop_size - 1)]
    scores       = [fitness(c, inst) for c in population]

    best_score   = min(scores)
    best_chrom   = population[scores.index(best_score)][:]
    history      = [best_score]

    for gen in range(1, generations + 1):
        elite_idx = sorted(range(len(scores)),
                           key=lambda i: scores[i])[:elite_size]
        new_pop   = [population[i][:] for i in elite_idx]

        while len(new_pop) < pop_size:
            p1    = tournament(population, scores)
            p2    = tournament(population, scores)
            child = order_crossover(p1, p2)
            child = mutate(child, mutation_rate)
            new_pop.append(child)

        population = new_pop
        scores     = [fitness(c, inst) for c in population]
        gen_best   = min(scores)

        if gen_best < best_score:
            best_score = gen_best
            best_chrom = population[scores.index(gen_best)][:]

        history.append(best_score)

    _, makespan = build_schedule(best_chrom, inst)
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
    print("Phase 3 — Genetic Algorithm")
    print("=" * 65)

    for fname in TEST:
        fpath = os.path.join(INSTANCES, fname)
        if not os.path.exists(fpath):
            continue
        inst = load_instance(fpath)
        lb   = compute_lower_bound(inst)

        t0            = time.time()
        makespan, _   = genetic_algorithm(
            inst, pop_size=50, generations=100)
        elapsed       = round(time.time() - t0, 3)
        gap           = round(100*(makespan-lb)/lb, 2)

        print(f"{fname:8s} ({inst['n_jobs']}x{inst['n_machines']}) | "
              f"makespan={makespan:6d} | gap={gap:7.2f}% | "
              f"time={elapsed}s")

        results.append({
            "instance"   : fname,
            "n_jobs"     : inst["n_jobs"],
            "n_machines" : inst["n_machines"],
            "method"     : "Genetic Algorithm",
            "makespan"   : makespan,
            "lower_bound": lb,
            "gap_pct"    : gap,
            "time_sec"   : elapsed
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT, "genetic_results.csv"), index=False)
    print("\n" + "=" * 65)
    print(df[["instance","makespan","gap_pct","time_sec"]].to_string(index=False))
    print("\nSaved to results/model_scores/genetic_results.csv")