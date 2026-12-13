import numpy as np
import gymnasium as gym
from gymnasium import spaces
import torch
from scheduling_data_loader import load_instance
from scheduling_graph import DisjunctiveGraph

class JSSEnv(gym.Env):
    """
    Job Shop Scheduling Gymnasium Environment.
    State  : disjunctive graph (GNN encoded)
    Action : which eligible operation to schedule next
    Reward : shaped reward — idle time penalty + completion bonus
    """

    def __init__(self, inst, normalize=True):
        super().__init__()
        self.inst      = inst
        self.n_jobs    = inst["n_jobs"]
        self.n_mach    = inst["n_machines"]
        self.machines  = inst["machines"]
        self.proc      = inst["proc_times"]
        self.normalize = normalize
        self.max_time  = int(self.proc.sum())

        # Graph
        self.graph = DisjunctiveGraph(inst)

        # Action space — max eligible ops = n_jobs
        self.action_space = spaces.Discrete(self.n_jobs)

        # Observation: node features flattened
        obs_size = self.graph.n_nodes * 7
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(obs_size,),
            dtype=np.float32
        )

        self.reset()

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.scheduled      = {}
        self.machine_time   = np.zeros(self.n_mach, dtype=int)
        self.job_time       = np.zeros(self.n_jobs, dtype=int)
        self.schedule       = {j: [] for j in range(self.n_jobs)}
        self.total_idle     = 0
        self.step_count     = 0
        return self._get_obs(), {}

    def _get_obs(self):
        node_feats, _ = self.graph.build_graph(self.scheduled)
        return node_feats.numpy().flatten()

    def _get_eligible(self):
        return self.graph.get_eligible_ops(self.scheduled)

    def _compute_makespan(self):
        makespan = 0
        for j in range(self.n_jobs):
            for op in range(self.n_mach):
                if (j, op) in self.scheduled:
                    start    = self.scheduled[(j, op)]
                    end      = start + self.proc[j][op]
                    makespan = max(makespan, end)
        return makespan

    def step(self, action):
        eligible = self._get_eligible()

        if not eligible:
            makespan = self._compute_makespan()
            reward   = -makespan / self.max_time
            return self._get_obs(), reward, True, False, {
                "makespan": makespan
            }

        # Map action index to eligible operation
        action     = action % len(eligible)
        j, op      = eligible[action]
        m          = self.machines[j][op]
        pt         = self.proc[j][op]

        # Compute start time
        start      = max(self.machine_time[m], self.job_time[j])

        # Idle time penalty
        idle       = max(0, start - self.machine_time[m])
        self.total_idle += idle

        # Schedule this operation
        self.scheduled[(j, op)] = start
        self.schedule[j].append(start)
        end                    = start + pt
        self.machine_time[m]   = end
        self.job_time[j]       = end
        self.step_count       += 1

        # Shaped reward
        reward  = -pt / self.max_time         # time consumed
        reward -= idle * 0.1 / self.max_time  # idle penalty

        # Check if all operations scheduled
        done = len(self.scheduled) == self.n_jobs * self.n_mach

        if done:
            makespan  = self._compute_makespan()
            reward   += 1.0 - makespan / self.max_time  # completion bonus
            return self._get_obs(), reward, True, False, {
                "makespan"  : makespan,
                "total_idle": self.total_idle
            }

        return self._get_obs(), reward, False, False, {}

    def get_makespan(self):
        return self._compute_makespan()


if __name__ == "__main__":
    import os
    INSTANCES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"

    print("=" * 55)
    print("Phase 3 — JSS Gym Environment")
    print("=" * 55)

    inst = load_instance(os.path.join(INSTANCES, "ft06"))
    env  = JSSEnv(inst)

    print(f"\nInstance       : ft06 ({inst['n_jobs']}x{inst['n_machines']})")
    print(f"Obs shape      : {env.observation_space.shape}")
    print(f"Action space   : {env.action_space}")
    print(f"Max time       : {env.max_time}")

    # Random policy test
    obs, _       = env.reset()
    total_reward = 0
    done         = False
    steps        = 0

    while not done:
        action               = env.action_space.sample()
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward        += reward
        done                 = terminated or truncated
        steps               += 1

    print(f"\nRandom policy test:")
    print(f"  Steps        : {steps}")
    print(f"  Total reward : {total_reward:.4f}")
    print(f"  Makespan     : {info.get('makespan', 'N/A')}")
    print(f"  Total idle   : {info.get('total_idle', 'N/A')}")
    print(f"\nEnvironment ready!")
    print("=" * 55)