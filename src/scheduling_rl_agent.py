import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from scheduling_data_loader import load_instance, compute_lower_bound
from scheduling_rl_env import JSSEnv

# ── Training callback ────────────────────────────────────────────
class SchedulingCallback(BaseCallback):
    def __init__(self, check_freq=1000, verbose=1):
        super().__init__(verbose)
        self.check_freq = check_freq
        self.rewards    = []
        self.makespans  = []

    def _on_step(self):
        if self.n_calls % self.check_freq == 0:
            mean_reward = np.mean([
                ep["r"] for ep in self.model.ep_info_buffer
                if "r" in ep
            ] or [0])
            self.rewards.append(mean_reward)
            if self.verbose:
                print(f"  Step {self.n_calls:6d} | "
                      f"Mean reward: {mean_reward:.4f}")
        return True

# ── Train PPO ────────────────────────────────────────────────────
def train_ppo(inst, total_timesteps=30000, save_path=None):
    env      = JSSEnv(inst)
    callback = SchedulingCallback(check_freq=5000, verbose=1)

    model = PPO(
        "MlpPolicy", env,
        learning_rate  = 3e-4,
        n_steps        = 256,
        batch_size     = 64,
        n_epochs       = 10,
        gamma          = 0.99,
        gae_lambda     = 0.95,
        clip_range     = 0.2,
        ent_coef       = 0.02,
        verbose        = 0,
        policy_kwargs  = dict(net_arch=[128, 128])
    )

    t0 = time.time()
    model.learn(total_timesteps=total_timesteps,
                callback=callback)
    elapsed = round(time.time() - t0, 2)

    if save_path:
        model.save(save_path)
        print(f"  Saved: {save_path}")

    return model, callback.rewards, elapsed

# ── Evaluate PPO ─────────────────────────────────────────────────
def evaluate_ppo(model, inst, n_episodes=10):
    env       = JSSEnv(inst)
    makespans = []

    for _ in range(n_episodes):
        obs, _  = env.reset()
        done    = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, terminated, truncated, info = env.step(int(action))
            done = terminated or truncated
        makespans.append(info.get("makespan", env.get_makespan()))

    return {
        "mean_makespan": round(np.mean(makespans), 2),
        "best_makespan": round(np.min(makespans), 2),
        "std_makespan" : round(np.std(makespans), 2)
    }

# ── Plot training curve ──────────────────────────────────────────
def plot_curve(rewards, title, save_path):
    plt.figure(figsize=(8, 4))
    plt.plot(rewards, color="purple", linewidth=2)
    plt.xlabel("Checkpoint (x5000 steps)")
    plt.ylabel("Mean Reward")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"  Saved: {save_path}")

# ── Main ─────────────────────────────────────────────────────────
if __name__ == "__main__":
    INSTANCES  = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\Dataset"
    OUT_SCORES = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\model_scores"
    OUT_FIGS   = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\figs"
    OUT_MODELS = r"G:\RESEARCH\supply_chain_project\#3 Production scheduling optimization\results\models"
    os.makedirs(OUT_SCORES, exist_ok=True)
    os.makedirs(OUT_FIGS,   exist_ok=True)
    os.makedirs(OUT_MODELS, exist_ok=True)

    TEST = ["ft06", "ft10", "ft20",
            "la01", "la02", "la03", "la04", "la05"]

    results = []

    print("=" * 65)
    print("Phase 3 — PPO Agent Training")
    print("=" * 65)

    for fname in TEST:
        fpath = os.path.join(INSTANCES, fname)
        if not os.path.exists(fpath):
            continue

        inst = load_instance(fpath)
        lb   = compute_lower_bound(inst)
        print(f"\nTraining on: {fname} "
              f"({inst['n_jobs']}x{inst['n_machines']})")

        model_path = os.path.join(
            OUT_MODELS, f"{fname}_ppo")
        model, rewards, elapsed = train_ppo(
            inst,
            total_timesteps = 30000,
            save_path       = model_path
        )

        # Plot training curve
        plot_curve(
            rewards,
            title     = f"PPO Training — {fname}",
            save_path = os.path.join(
                OUT_FIGS, f"{fname}_ppo_curve.png")
        )

        # Evaluate
        eval_res = evaluate_ppo(model, inst, n_episodes=10)
        gap      = round(100*(eval_res["best_makespan"]-lb)/lb, 2)

        print(f"  Best makespan : {eval_res['best_makespan']}")
        print(f"  Mean makespan : {eval_res['mean_makespan']}")
        print(f"  Gap vs LB     : {gap}%")
        print(f"  Train time    : {elapsed}s")

        results.append({
            "instance"   : fname,
            "n_jobs"     : inst["n_jobs"],
            "n_machines" : inst["n_machines"],
            "method"     : "PPO",
            "makespan"   : eval_res["best_makespan"],
            "lower_bound": lb,
            "gap_pct"    : gap,
            "time_sec"   : elapsed
        })

    df = pd.DataFrame(results)
    df.to_csv(os.path.join(OUT_SCORES, "ppo_results.csv"),
              index=False)

    print("\n" + "=" * 65)
    print(df[["instance","makespan","gap_pct",
              "time_sec"]].to_string(index=False))
    print("\nSaved to results/model_scores/ppo_results.csv")
    print("Day 8 complete!")