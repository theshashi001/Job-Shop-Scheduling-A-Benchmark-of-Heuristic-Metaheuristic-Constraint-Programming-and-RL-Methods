import os
import time
import numpy as np
import pandas as pd
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from scheduling_data_loader import load_instance, compute_lower_bound
from scheduling_graph import DisjunctiveGraph
from scheduling_rl_env import JSSEnv

class DynamicJSSEnv(gym.Env):
    """
    Dynamic Job Shop Scheduling Environment.
    New jobs arrive during execution with Poisson process.
    Agent must reschedule on-the-fly.
    """
    def __init__(self, inst, arrival_rate=0.3, max_new_jobs=3):
        super().__init__()
        self.base_inst    = inst
        self.arrival_rate = arrival_rate
        self.max_new_jobs = max_new_jobs
        self.n_jobs_base  = inst["n_jobs"]
        self.n_mach       = inst["n_machines"]
        self.max_time     = int(inst["proc_times"].sum() * 1.5)

        obs_size = (self.n_jobs_base + max_new_jobs) * self.n_mach * 7 + 10
        self.observation_space = spaces.Box(
            low=0.0, high=1.0,
            shape=(obs_size,),
            dtype=np.float32
        )
        self.action_space = spaces.Discrete(
            self.n_jobs_base + max_new_jobs
        )
        self.reset()

    def _generate_new_job(self):
        """Generate a random new job similar to base instance"""
        n_mach     = self.n_mach
        proc_times = np.random.randint(1, 20, size=n_mach)
        machines   = np.random.permutation(n_mach)
        return machines, proc_times

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_inst  = {
            "n_jobs"    : self.n_jobs_base,
            "n_machines": self.n_mach,
            "machines"  : self.base_inst["machines"].copy(),
            "proc_times": self.base_inst["proc_times"].copy(),
            "name"      : self.base_inst["name"]
        }
        self.scheduled     = {}
        self.machine_time  = np.zeros(self.n_mach, dtype=int)
        self.job_time      = np.zeros(
            self.n_jobs_base + self.max_new_jobs, dtype=int)
        self.new_jobs      = []
        self.arrival_times = []
        self.current_time  = 0
        self.step_count    = 0
        self.total_idle    = 0

        # Pre-generate arrival times for new jobs
        for k in range(self.max_new_jobs):
            if np.random.random() < self.arrival_rate:
                arr_time = np.random.randint(
                    1, self.max_time // 2)
                mach, pt = self._generate_new_job()
                self.new_jobs.append({
                    "arrival": arr_time,
                    "machines": mach,
                    "proc_times": pt,
                    "added": False
                })

        return self._get_obs(), {}

    def _add_arrived_jobs(self):
        """Add newly arrived jobs to current instance"""
        added = False
        for job_info in self.new_jobs:
            if (not job_info["added"] and
                    self.current_time >= job_info["arrival"]):
                j = self.current_inst["n_jobs"]
                self.current_inst["n_jobs"] += 1

                # Extend arrays
                new_m  = job_info["machines"].reshape(1, -1)
                new_pt = job_info["proc_times"].reshape(1, -1)
                self.current_inst["machines"] = np.vstack([
                    self.current_inst["machines"], new_m])
                self.current_inst["proc_times"] = np.vstack([
                    self.current_inst["proc_times"], new_pt])

                job_info["added"] = True
                added             = True
        return added

    def _get_eligible(self):
        eligible = []
        n_jobs   = self.current_inst["n_jobs"]
        n_mach   = self.n_mach
        for j in range(n_jobs):
            for op in range(n_mach):
                if (j, op) not in self.scheduled:
                    if op == 0 or (j, op-1) in self.scheduled:
                        eligible.append((j, op))
                    break
        return eligible

    def _get_obs(self):
        n_jobs  = self.n_jobs_base + self.max_new_jobs
        n_mach  = self.n_mach
        obs     = np.zeros(
            n_jobs * n_mach * 7 + 10, dtype=np.float32)

        max_pt  = self.current_inst["proc_times"].max() + 1e-8
        cur_j   = self.current_inst["n_jobs"]

        for j in range(cur_j):
            for op in range(n_mach):
                idx  = (j * n_mach + op) * 7
                m    = self.current_inst["machines"][j][op]
                pt   = self.current_inst["proc_times"][j][op]
                obs[idx]   = pt / max_pt
                obs[idx+1] = m  / n_mach
                obs[idx+2] = j  / n_jobs
                obs[idx+3] = op / n_mach
                obs[idx+4] = 1.0 if (j,op) in self.scheduled else 0.0

        # Global features
        base = n_jobs * n_mach * 7
        obs[base]   = self.current_time / self.max_time
        obs[base+1] = cur_j / n_jobs
        obs[base+2] = len(self.scheduled) / (n_jobs * n_mach)
        obs[base+3] = self.machine_time.max() / self.max_time
        return obs

    def step(self, action):
        # Check for new arrivals
        self._add_arrived_jobs()
        eligible = self._get_eligible()

        if not eligible:
            ms     = self.machine_time.max()
            reward = -(ms / self.max_time)
            return self._get_obs(), reward, True, False, {
                "makespan": int(ms),
                "dynamic_jobs": len([j for j in self.new_jobs
                                      if j["added"]])
            }

        action = action % len(eligible)
        j, op  = eligible[action]
        m      = self.current_inst["machines"][j][op]
        pt     = self.current_inst["proc_times"][j][op]
        start  = max(self.machine_time[m], self.job_time[j])

        idle             = max(0, start - self.machine_time[m])
        self.total_idle += idle

        self.scheduled[(j, op)] = start
        end                     = start + pt
        self.machine_time[m]    = end
        self.job_time[j]        = end
        self.current_time       = int(self.machine_time.mean())
        self.step_count        += 1

        reward  = -pt / self.max_time
        reward -= idle * 0.1 / self.max_time

        total_ops = (self.current_inst["n_jobs"] * self.n_mach)
        done      = len(self.scheduled) >= total_ops

        if done:
            ms      = int(self.machine_time.max())
            reward += 1.0 - ms / self.max_time
            return self._get_obs(), reward, True, False, {
                "makespan"    : ms,
                "dynamic_jobs": len([j for j in self.new_jobs
                                      if j["added"]])
            }

        return self._get_obs(), reward, False, False, {}


def train_dynamic_ppo(inst, total_timesteps=30000,
                       arrival_rate=0.3, save_path=None):
    env   = DynamicJSSEnv(inst, arrival_rate=arrival_rate)
    model = PPO(
        "MlpPolicy", env,
        learning_rate = 3e-4,
        n_steps       = 256,
        batch_size    = 64,
        n_epochs      = 10,
        gamma         = 0.99,
        ent_coef      = 0.02,
        verbose       = 0,
        policy_kwargs = dict(net_arch=[128, 128])
    )
    t0 = time.time()
    model.learn(total_timesteps=total_timesteps)
    elapsed = round(time.time() - t0, 2)
    if save_path:
        model.save(save_path)
    return model, elapsed


def evaluate_dynamic(model, inst, n_episodes=10,
                      arrival_rate=0.3):
    env       = DynamicJSSEnv(inst, arrival_rate=arrival_rate)
    makespans = []
    dyn_jobs  = []

    for _ in range(n_episodes):
        obs, _  = env.reset()
        done    = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(
                int(action))
            done = terminated or truncated
        makespans.append(info.get("makespan", 9999))
        dyn_jobs.append(info.get("dynamic_jobs", 0))

    return {
        "mean_makespan"  : round(np.mean(makespans), 2),
        "best_makespan"  : round(np.min(makespans), 2),
        "avg_dynamic_jobs": round(np.mean(dyn_jobs), 2)
    }


if __name__ == "__main__":
    INSTANCES  = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"
    OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\model_scores"
    OUT_MODELS = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\models"
    os.makedirs(OUT_SCORES, exist_ok=True)
    os.makedirs(OUT_MODELS, exist_ok=True)

    TEST = ["ft06", "ft10", "la01", "la02", "la03"]

    results = []
    print("=" * 65)
    print("Phase 3 — Dynamic JSS with PPO")
    print("=" * 65)

    for fname in TEST:
        fpath = os.path.join(INSTANCES, fname)
        if not os.path.exists(fpath):
            continue

        inst = load_instance(fpath)
        lb   = compute_lower_bound(inst)
        print(f"\nTraining dynamic PPO: {fname} "
              f"({inst['n_jobs']}x{inst['n_machines']})")

        model, elapsed = train_dynamic_ppo(
            inst,
            total_timesteps = 30000,
            arrival_rate    = 0.3,
            save_path       = os.path.join(
                OUT_MODELS, f"{fname}_dynamic_ppo")
        )

        eval_res = evaluate_dynamic(model, inst,
                                     n_episodes=10,
                                     arrival_rate=0.3)
        gap = round(100*(eval_res["best_makespan"]-lb)/lb, 2)

        print(f"  Best makespan     : {eval_res['best_makespan']}")
        print(f"  Avg dynamic jobs  : {eval_res['avg_dynamic_jobs']}")
        print(f"  Gap vs LB         : {gap}%")
        print(f"  Train time        : {elapsed}s")

        results.append({
            "instance"        : fname,
            "n_jobs"          : inst["n_jobs"],
            "n_machines"      : inst["n_machines"],
            "method"          : "Dynamic PPO",
            "makespan"        : eval_res["best_makespan"],
            "lower_bound"     : lb,
            "gap_pct"         : gap,
            "avg_dynamic_jobs": eval_res["avg_dynamic_jobs"],
            "time_sec"        : elapsed
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_SCORES,
              "dynamic_ppo_results.csv"), index=False)

    print("\n" + "=" * 65)
    print(df[["instance","makespan","gap_pct",
              "avg_dynamic_jobs"]].to_string(index=False))
    print("\nSaved to results/model_scores/dynamic_ppo_results.csv")
    print("Day 9 complete!")