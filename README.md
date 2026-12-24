# Job-Shop Scheduling Optimization
### A Benchmark of Heuristic, Metaheuristic, Constraint-Programming, and Learning-Based Methods

<p align="center">
  **Phase 03 of 05, the Supply Chain Optimization Research Initiative**
</p>

<p align="center">
  <a href="https://github.com/theshashi001/Supply-Chain-Optimization">Portfolio Overview</a> •
  <a href="#problem-formulation">Problem Formulation</a> •
  <a href="#methodological-framework">Methodology</a> •
  <a href="#experimental-results">Experimental Results</a> •
  <a href="#reproducibility">Reproducibility</a>
</p>


## Part of the Supply Chain Optimization Research Portfolio

This project is one of five interconnected research modules within the **Supply Chain Optimization: Benchmarks and Testbeds for Classical and Learning-Based Methods** initiative.

Explore all five research modules in the central repository:

**[← Back to the Central Supply Chain Optimization Repository](https://github.com/theshashi001/Supply-Chain-Optimization-Benchmarks-and-Testbeds-for-Classical-and-Learning-Based-Methods)**

---


---

## Abstract

The Job-Shop Scheduling Problem (JSSP) is a fundamental combinatorial optimization problem in manufacturing and production planning. It involves assigning a set of operations to machines while satisfying technological precedence constraints and machine-capacity restrictions, with the objective of minimizing the overall production completion time, or **makespan**.

This project develops a comparative experimental framework for studying classical scheduling heuristics, constructive search, metaheuristic optimization, constraint programming, and reinforcement learning. It implements a collection of scheduling methods, including SPT, LPT, FIFO, NEH-style insertion, Genetic Algorithm, Tabu Search, Google OR-Tools CP-SAT, and Proximal Policy Optimization (PPO).

Beyond static scheduling, the framework explores hybrid PPO–NEH refinement, graph-based scheduling representations, a GNN policy prototype, stochastic job arrivals, and a bi-objective makespan–energy experiment.

The experiments use selected instances from established Fisher–Thompson, Lawrence, and Taillard benchmark families. On the eight instances evaluated by all principal methods, CP-SAT reproduces the published optimal makespan values. The project also provides a basis for examining the computational behavior of heuristic, metaheuristic, and learning-based scheduling approaches under a shared experimental environment.

## Project at a glance

| Component | Implementation |
|---|---|
| Optimization problem | Job-Shop Scheduling Problem |
| Primary objective | Makespan minimization |
| Benchmark families | FT, LA, TA |
| Main benchmark set | 13 selected instances |
| Classical baselines | SPT, LPT, FIFO, NEH-style insertion |
| Metaheuristics | Genetic Algorithm, Tabu Search |
| Mathematical optimization | OR-Tools CP-SAT |
| Reinforcement learning | PPO |
| Hybrid approach | PPO + NEH-style insertion |
| Graph representation | Disjunctive graph |
| Neural architecture | Graph Convolutional Network |
| Extended experiments | Dynamic arrivals and NSGA-II |
| Evaluation metric | Makespan, optimality gap, runtime |

## Research objectives

The project investigates several complementary approaches to production scheduling:

1. Establish a benchmark-based environment for evaluating job-shop scheduling methods.
2. Implement classical job-ordering and constructive scheduling strategies.
3. Compare population-based and neighborhood-based metaheuristic search.
4. Formulate JSSP as a constraint-programming optimization model.
5. Develop a reinforcement-learning environment for sequential operation scheduling.
6. Explore hybrid scheduling through learned job-order proposals and insertion-based refinement.
7. Represent scheduling states through disjunctive graphs and investigate graph-based policy architectures.
8. Extend the scheduling environment to stochastic job arrivals and an exploratory energy objective.

---

## Problem formulation

Consider a production system consisting of \(n\) jobs and \(m\) machines.

Each job \(J_j\) consists of an ordered sequence of \(m\) operations. Every operation must be processed on its designated machine for a specified duration.

A valid schedule must satisfy:

- **Operation precedence:** An operation cannot begin until the preceding operation of the same job has completed.
- **Machine exclusivity:** A machine can process at most one operation at a time.
- **Non-preemption:** Once an operation starts, it runs to completion.
- **Completion objective:** The schedule should minimize the completion time of the final operation.

### Mathematical objective

Let \(C_{j,k}\) denote the completion time of operation \(k\) of job \(j\).

The primary objective is:

\[
\min C_{\max}
\]

where:

\[
C_{\max}=\max_{j,k} C_{j,k}
\]

Subject to job precedence:

\[
S_{j,k+1}\geq C_{j,k}
\]

and machine non-overlap constraints for operations assigned to the same machine.

The CP-SAT implementation models individual operations through interval variables, enforces machine exclusivity using `AddNoOverlap`, and imposes precedence constraints between consecutive operations.

---

## Benchmark datasets

The project uses established job-shop benchmark instances represented in the standard job-shop text format.

The experimental scripts select 13 instances across three benchmark families.

| Benchmark family | Selected instances | Problem dimensions |
|---|---|---|
| Fisher–Thompson (FT) | ft06, ft10, ft20 | 6×6, 10×10, 20×5 |
| Lawrence (LA) | la01–la05 | 10×5 |
| Taillard (TA) | ta01–ta05 | 15×15 |

### Common evaluation subset

The eight instances evaluated by all principal static methods are:

`ft06`, `ft10`, `ft20`, `la01`, `la02`, `la03`, `la04`, `la05`.

Their published optimal makespan values are:

| Instance | Jobs | Machines | Known optimum |
|---|---:|---:|---:|
| ft06 | 6 | 6 | 55 |
| ft10 | 10 | 10 | 930 |
| ft20 | 20 | 5 | 1,165 |
| la01 | 10 | 5 | 666 |
| la02 | 10 | 5 | 655 |
| la03 | 10 | 5 | 597 |
| la04 | 10 | 5 | 590 |
| la05 | 10 | 5 | 593 |

Reference benchmark metadata: [JSPLIB](https://github.com/tamy0612/JSPLIB).

---

## Methodological framework

The implementation is organized around several scheduling paradigms.

### 1. Classical scheduling baselines

Four job-ordering strategies provide initial reference points.

| Method | Description |
|---|---|
| SPT | Orders jobs by increasing total processing time |
| LPT | Orders jobs by decreasing total processing time |
| FIFO | Uses the original job order |
| NEH-style insertion | Builds a job permutation through iterative insertion |

The insertion heuristic starts with jobs ordered by decreasing total processing time. It evaluates candidate insertion positions and retains the position producing the smallest makespan under the project's schedule builder.

### 2. Genetic Algorithm

The genetic algorithm explores job permutations using evolutionary search.

Implemented components include:

- Permutation-based chromosome representation.
- Initial population containing an LPT-derived sequence and randomized sequences.
- Order crossover.
- Swap-based mutation.
- Tournament selection.
- Elitism.
- Fitness evaluation using makespan.

The saved experiment uses a population of 50 individuals and 100 generations.

### 3. Tabu Search

Tabu Search explores alternative job sequences through neighborhood search.

The implementation includes:

- An initial job permutation.
- Swap-based neighborhood generation.
- Tabu memory.
- Aspiration criteria for improving solutions.
- Best-so-far solution tracking.

The saved configuration uses a tabu tenure of 15, up to 30 candidate neighbors, and 200 search iterations.

### 4. Constraint Programming — Google OR-Tools CP-SAT

The CP-SAT solver provides an operation-level mathematical optimization approach.

The model contains:

- Integer start-time variables.
- Integer completion-time variables.
- Interval variables for individual operations.
- Machine-level `AddNoOverlap` constraints.
- Job-level precedence constraints.
- A makespan variable.
- Makespan minimization.

The implementation uses four search workers and a nominal 30-second solver time limit.

Unlike the permutation-based methods, CP-SAT directly represents the individual operations and their scheduling constraints.

### 5. Reinforcement Learning — PPO

The project develops a Gymnasium-compatible job-shop scheduling environment and trains a Proximal Policy Optimization agent using Stable-Baselines3.

**State representation**

The environment constructs a disjunctive-graph representation and uses normalized operation features, including:

- Processing time.
- Machine identity.
- Job identity.
- Operation position.
- Scheduling status.
- Start time.
- Remaining processing time.

**Action representation**

The agent selects an eligible operation to schedule next. Eligibility is determined by job precedence.

**Reward design**

The reward combines processing-time cost, idle-time penalty, and a completion bonus.

**Training configuration**

| Parameter | Value |
|---|---:|
| Algorithm | PPO |
| Policy | MLP |
| Hidden layers | 128, 128 |
| Learning rate | 0.0003 |
| Rollout steps | 256 |
| Batch size | 64 |
| Training timesteps | 30,000 per instance |
| Evaluation episodes | 10 |

The implementation records training rewards and evaluates the resulting policies using makespan.

### 6. Hybrid PPO–NEH scheduling

The hybrid method combines reinforcement-learning-based job-order generation with insertion-based schedule refinement.

The workflow is:

1. Load the trained PPO policy.
2. Generate job-order candidates through multiple rollouts.
3. Extract the proposed job sequence.
4. Apply NEH-style insertion refinement.
5. Evaluate the resulting makespan.
6. Generate before-and-after Gantt charts.

The hybrid experiment uses three PPO rollout trials before refinement.

Its improvement metric is defined relative to the PPO-generated schedule, not relative to the NEH baseline. The experimental results therefore report both comparisons separately.

### 7. Disjunctive graph and GNN architecture

The project includes a graph-based representation of job-shop scheduling.

The disjunctive graph contains:

- Operation nodes.
- A source node.
- A sink node.
- Conjunctive edges representing job precedence.
- Disjunctive edges representing machine-conflict relationships.

Each operation is represented through seven normalized node features.

The GNN implementation contains:

- Input projection.
- Three graph-convolution layers.
- Neighbor-feature aggregation.
- Layer normalization.
- Output projection.
- Graph-level and operation-level embeddings.

A separate GNN policy prototype includes operation-scoring and value-estimation heads. This is an architectural experiment distinct from the MLP-based PPO policy used in the saved PPO benchmark runs.

### 8. Dynamic job-shop scheduling

A separate Gymnasium environment introduces stochastic job arrivals during scheduling.

The experiment includes:

- Randomly generated incoming jobs.
- Configurable arrival probability.
- Dynamic extension of the job set.
- Updated operation eligibility.
- Sequential scheduling under changing job availability.
- PPO-based decision-making.

The saved configuration trains for 30,000 timesteps per selected instance, uses an arrival probability of 0.3, and evaluates over 10 episodes.

The reported outputs include best makespan and average number of dynamically arriving jobs.

### 9. Multi-objective scheduling — NSGA-II

The project also contains an exploratory NSGA-II-style experiment with two objectives:

\[
\min (C_{\max}, E)
\]

where \(C_{\max}\) is makespan and \(E\) is an estimated energy-consumption proxy.

The implementation includes:

- Non-dominated sorting.
- Crowding-distance calculation.
- Population selection.
- Order crossover.
- Mutation.
- Pareto-candidate extraction.

The saved experiment uses a population of 30 and 50 generations. Its energy measure is a simplified active/idle power proxy, intended as an exploratory extension rather than a calibrated industrial energy model.

---

## System architecture

```mermaid
flowchart TD
    A["Benchmark Dataset"] --> B["Instance Loader"]
    B --> C["Scheduling Representation"]
    C --> D["Classical Baselines"]
    C --> E["Metaheuristic Search"]
    C --> F["CP-SAT Optimization"]
    C --> G["PPO Environment"]
    C --> H["Disjunctive Graph"]

    D --> I["Makespan Evaluation"]
    E --> I
    F --> I
    G --> J["PPO + NEH Hybrid"]
    J --> I

    H --> K["GNN Policy Prototype"]
    K --> L["Graph-Based Experiment"]

    G --> M["Dynamic Scheduling"]
    D --> N["NSGA-II Energy Experiment"]

    I --> O["Benchmark Results"]
    L --> O
    M --> O
    N --> O

    O --> P["CSV Results, Gantt Charts and Analysis"]
```

### Experimental workflow

```mermaid
flowchart LR
    A["Load Instance"] --> B["Extract Jobs, Machines and Processing Times"]
    B --> C["Generate Candidate Schedule"]
    C --> D["Check Precedence and Machine Constraints"]
    D --> E["Calculate Makespan"]
    E --> F["Compare with Benchmark Reference"]
    F --> G["Save Metrics"]
    G --> H["Visualize and Analyze"]
```

---

## Experimental results

### Static benchmark comparison

The following comparison uses the **same eight benchmark instances** for every method. The average optimality gap is calculated against the published optimal makespan for each instance, rather than against the project's simpler machine-load/job-length lower bound.

| Method | Mean makespan | Mean gap to optimum |
|---|---:|---:|
| OR-Tools CP-SAT | **656.4** | **0.0%** |
| Tabu Search | 1,377.0 | 112.4% |
| Genetic Algorithm | 1,391.6 | 115.4% |
| NEH-style insertion | 1,415.2 | 116.9% |
| Hybrid PPO + NEH | 1,515.4 | 130.3% |
| PPO | 1,861.0 | 168.6% |
| SPT | 1,816.0 | 178.7% |
| LPT | 1,916.8 | 193.0% |
| FIFO | 2,068.9 | 211.8% |

*Mean makespan is averaged over the eight common instances. Mean percentage gaps are calculated per instance before averaging.*

### CP-SAT benchmark performance

The CP-SAT implementation reproduces the published optimal makespan on all eight common benchmark instances.

| Instance | CP-SAT makespan | Published optimum |
|---|---:|---:|
| ft06 | **55** | 55 |
| ft10 | **930** | 930 |
| ft20 | **1,165** | 1,165 |
| la01 | **666** | 666 |
| la02 | **655** | 655 |
| la03 | **597** | 597 |
| la04 | **590** | 590 |
| la05 | **593** | 593 |

For the five Taillard 15×15 instances, the saved CP-SAT outputs are:

| Instance | Makespan | Recorded runtime |
|---|---:|---:|
| ta01 | 1,231 | 10.22 s |
| ta02 | 1,244 | 30.01 s |
| ta03 | 1,218 | 26.78 s |
| ta04 | 1,175 | 25.16 s |
| ta05 | 1,230 | 30.02 s |

These larger-instance values are reported as solver outputs; the saved CSV does not retain the individual CP-SAT termination status, so they are not presented as independently verified optimal solutions.

### PPO and hybrid results

The hybrid approach uses PPO-generated job sequences followed by insertion-based refinement.

Across the eight saved hybrid experiments, the refinement stage reduces makespan relative to the standalone PPO-generated sequence by approximately 16–22%.

The comparison against the NEH-style baseline is more mixed. The hybrid is not uniformly better than NEH, so its value is best understood as an experiment in combining learned sequence proposals with deterministic local refinement.

### Visual results

#### Hybrid scheduling — ft10

The following Gantt visualization compares the PPO-generated schedule with the schedule after NEH-style refinement.

![PPO and hybrid scheduling Gantt chart for ft10](results/figs/ft10_hybrid_gantt.png)

#### Hybrid scheduling — ft06

![PPO and hybrid scheduling Gantt chart for ft06](results/figs/ft06_hybrid_gantt.png)

#### PPO training behavior

The following figures show the recorded mean-reward trajectories at training checkpoints.

| ft06 | ft10 |
|---|---|
| ![PPO training curve for ft06](results/figs/ft06_ppo_curve.png) | ![PPO training curve for ft10](results/figs/ft10_ppo_curve.png) |

### Dynamic scheduling results

The saved dynamic PPO experiment covers five benchmark starting instances and evaluates each trained policy over 10 stochastic episodes.

| Instance | Best recorded makespan | Average dynamic jobs |
|---|---:|---:|
| ft06 | 134 | 0.7 |
| ft10 | 3,284 | 0.7 |
| la01 | 2,035 | 1.2 |
| la02 | 1,668 | 0.9 |
| la03 | 1,688 | 0.6 |

These results describe the dynamic simulation setting and should be interpreted separately from the static benchmark comparison.

### Multi-objective experiment

The NSGA-II implementation records makespan and estimated energy values for five selected instances.

| Instance | Best recorded makespan | Estimated energy |
|---|---:|---:|
| ft06 | 123 | 359.3 |
| ft10 | 2,433 | 10,875.3 |
| la01 | 1,497 | 4,239.8 |
| la02 | 1,376 | 3,914.1 |
| la03 | 1,222 | 3,501.1 |

This experiment demonstrates the implementation of non-dominated sorting and a two-objective evaluation pipeline. The energy objective remains a simplified proxy, and the results are not interpreted as evidence of a validated physical energy–makespan trade-off.

---

## Evaluation scope and interpretation

The benchmark results should be understood in the context of the implemented schedule representations.

The classical baselines, genetic algorithm, tabu search, and hybrid refinement search job permutations evaluated through a shared serial job-order schedule builder. They are therefore best interpreted as comparisons within that job-permutation framework.

The CP-SAT model, in contrast, schedules individual operations through interval variables and explicit precedence and machine-exclusivity constraints.

The PPO implementation uses an MLP policy over flattened graph-derived features. The separate GNN policy prototype is included as an architectural exploration rather than being presented as the trained PPO model.

These distinctions are important when interpreting the results and comparing them with external JSSP solvers.

---

## Repository structure

```text
Job-Shop-Scheduling/
│
├── Dataset/
│   └── Benchmark scheduling instances
│
├── results/
│   ├── figs/
│   │   ├── ft06_hybrid_gantt.png
│   │   ├── ft10_hybrid_gantt.png
│   │   ├── ft06_ppo_curve.png
│   │   ├── ft10_ppo_curve.png
│   │   ├── ft06_pareto.png
│   │   ├── ft10_pareto.png
│   │   ├── phase3_comparison.png
│   │   ├── hybrid_improvement.png
│   │   └── scalability_analysis.png
│   │
│   └── model_scores/
│       ├── baseline_results.csv
│       ├── ortools_results.csv
│       ├── genetic_results.csv
│       ├── tabu_results.csv
│       ├── ppo_results.csv
│       ├── hybrid_results.csv
│       ├── dynamic_ppo_results.csv
│       ├── multiobjective_results.csv
│       ├── phase3_final_results.csv
│       └── phase3_summary.csv
│
├── src/
│   ├── scheduling_data_loader.py
│   ├── scheduling_baseline.py
│   ├── scheduling_ortools.py
│   ├── scheduling_genetic.py
│   ├── scheduling_tabu.py
│   ├── scheduling_rl_env.py
│   ├── scheduling_rl_agent.py
│   ├── scheduling_hybrid.py
│   ├── scheduling_graph.py
│   ├── scheduling_gnn.py
│   ├── scheduling_rl_dynamic.py
│   ├── scheduling_multiobjective.py
│   └── scheduling_compare.py
│
├── .gitignore
├── LICENSE
└── README.md
```

---

## Technology stack

| Category | Technologies |
|---|---|
| Programming language | Python |
| Numerical computing | NumPy |
| Data analysis | Pandas |
| Optimization | Google OR-Tools CP-SAT |
| Metaheuristics | Custom Genetic Algorithm and Tabu Search |
| Reinforcement learning | Stable-Baselines3, PPO |
| Simulation environment | Gymnasium |
| Deep learning | PyTorch |
| Graph learning | Custom Graph Convolutional Network |
| Visualization | Matplotlib |
| Benchmarking | Classical JSSP instances |

---

## Reproducibility

### 1. Clone the repository

```bash
git clone https://github.com/theshashi001/Job-Shop-Scheduling-A-Benchmark-of-Heuristic-Metaheuristic-Constraint-Programming-and-RL-Methods.git

cd Job-Shop-Scheduling-A-Benchmark-of-Heuristic-Metaheuristic-Constraint-Programming-and-RL-Methods
```

### 2. Create a Python environment

```bash
python -m venv .venv
```

Activate it:

**macOS / Linux**

```bash
source .venv/bin/activate
```

**Windows**

```bash
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install numpy pandas matplotlib ortools gymnasium stable-baselines3 torch
```

### 4. Configure local paths

The original experiment scripts contain machine-specific Windows directory constants. Before running them on another machine, update the dataset and output directory variables in their `__main__` sections to point to the local repository checkout.

### 5. Run the experiments

Examples:

```bash
python src/scheduling_data_loader.py
python src/scheduling_baseline.py
python src/scheduling_ortools.py
python src/scheduling_genetic.py
python src/scheduling_tabu.py
python src/scheduling_rl_agent.py
python src/scheduling_hybrid.py
python src/scheduling_rl_dynamic.py
python src/scheduling_multiobjective.py
python src/scheduling_compare.py
```

The scripts save benchmark metrics as CSV files and generate visual outputs under `results/`.

---

## Research extensions

The current framework provides several directions for deeper investigation:

1. **Operation-level metaheuristic scheduling:** Explore richer scheduling representations that allow flexible operation interleaving and machine-gap insertion.
2. **Cross-instance reinforcement learning:** Train scheduling policies across multiple benchmark instances and evaluate generalization to unseen problem sizes.
3. **Graph-based policy learning:** Integrate the graph encoder with an action-masked policy for operation-level decisions.
4. **Dynamic production scheduling:** Compare learned rescheduling policies with dispatching rules and optimization-based rescheduling under identical arrival streams.
5. **Energy-aware scheduling:** Develop a more realistic machine energy model incorporating operating modes, idle states, and speed-dependent consumption.
6. **Robust benchmarking:** Expand the evaluation across benchmark families, multiple random seeds, and consistent computational budgets.

---

## References

1. Muth, J. F., & Thompson, G. L. (Eds.). (1963). *Industrial Scheduling*. Prentice-Hall.
2. Lawrence, S. (1984). *Resource constrained project scheduling: An experimental investigation of heuristic scheduling techniques*. Carnegie Mellon University.
3. Adams, J., Balas, E., & Zawack, D. (1988). The shifting bottleneck procedure for job shop scheduling. *Management Science*, 34(3), 391–401.
4. Applegate, D., & Cook, W. (1991). A computational study of the job-shop scheduling problem. *ORSA Journal on Computing*, 3(2), 149–156.
5. Storer, R. H., Wu, S. D., & Vaccari, R. (1992). New search spaces for sequencing problems with application to job shop scheduling. *Management Science*, 38(10), 1495–1509.
6. Taillard, E. (1993). Benchmarks for basic scheduling problems. *European Journal of Operational Research*, 64(2), 278–285.
7. Deb, K., Pratap, A., Agarwal, S., & Meyarivan, T. (2002). A fast and elitist multiobjective genetic algorithm: NSGA-II. *IEEE Transactions on Evolutionary Computation*, 6(2).
8. Schulman, J., et al. (2017). Proximal Policy Optimization Algorithms. [arXiv:1707.06347](https://arxiv.org/abs/1707.06347).
9. [Google OR-Tools Documentation](https://developers.google.com/optimization).
10. [JSPLIB — Job-Shop Scheduling Benchmark Instances](https://github.com/tamy0612/JSPLIB).

---

## Part of a larger research initiative

This project is **Phase 03 of 05** in the Supply Chain Optimization research portfolio.

| Phase | Research area |
|---|---|
| 01 | Demand Forecasting and Inventory Planning |
| 02 | Vehicle Routing and Transportation Optimization |
| **03** | **Job-Shop Scheduling and Production Optimization** |
| 04 | Multi-Echelon Inventory Control |
| 05 | Supplier Selection and Supply-Risk Analytics |

**Portfolio:** [Supply Chain Optimization — GitHub](https://github.com/theshashi001/Supply-Chain-Optimization)

---

## Author

**Shashi Tiwari**

Research interests: Combinatorial Optimization, Operations Research, Reinforcement Learning, Graph Neural Networks, and AI-driven Decision Systems.

[GitHub Profile](https://github.com/theshashi001)
