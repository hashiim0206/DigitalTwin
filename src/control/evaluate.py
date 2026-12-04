"""
evaluate.py
Compares three control strategies on the same set of SUMO seeds:
1. Observed Signal the real signal timing estimated from the video
                   (configs/observed_signal.yaml), run as a fixed-time plan
2. Delay-Only RL   PPO trained with w_fidelity = 0
3. Digital-Twin RL PPO trained with delay + fidelity reward

Every strategy is evaluated on the SAME seeds. Results are reported as
mean and standard deviation across episodes.

Usage: python src/control/evaluate.py [--fast]
"""

import os
import sys

import numpy as np
import pandas as pd
import yaml
from stable_baselines3 import PPO

from env import SumoDTEnv, base_dir

METRICS = {
    "Total Delay (veh-s)": "delay",
    "Position Error (m)": "fidelity",
    "Path Deviation (m)": "path_dev",
    "Throughput (veh)": "arrived",
    "CO2 Emissions (g)": "co2_g",
    "Hard Braking (veh-s)": "hard_brakes",
    "TTC < 1.5 s (veh-s)": "ttc_conflicts",
}


def run_episode(env, model, seed):
    obs, _ = env.reset(seed=seed)
    totals = {k: 0.0 for k in METRICS.values()}
    ticks, done = 0, False
    while not done:
        action = 0 if model is None else int(model.predict(obs, deterministic=True)[0])
        obs, _, done, _, info = env.step(action)
        for k in totals:
            totals[k] += info[k]
        ticks += info['ticks']
    totals['fidelity'] /= max(ticks, 1)  # mean per tick
    totals['path_dev'] /= max(ticks, 1)
    return totals


def evaluate_agent(env, model, seeds):
    if model is not None and model.observation_space.shape != env.observation_space.shape:
        raise ValueError(
            f"Model expects observation shape {model.observation_space.shape} but the "
            f"environment gives {env.observation_space.shape}. Retrain the model with "
            "the current environment."
        )
    eps = [run_episode(env, model, s) for s in seeds]
    out = {}
    for name, key in METRICS.items():
        vals = np.array([e[key] for e in eps], dtype=float)
        out[name] = vals.mean()
        out[name + " std"] = vals.std(ddof=1) if len(vals) > 1 else 0.0
    return out


def load_model(*paths):
    for p in paths:
        if os.path.exists(p):
            print(f"  loading {os.path.relpath(p, base_dir)}")
            return PPO.load(p)
    return None


def main():
    quick, fast = '--quick' in sys.argv, '--fast' in sys.argv
    cfg_name = 'rl_config_quick.yaml' if quick else 'rl_config_fast.yaml' if fast else 'rl_config.yaml'
    config_path = os.path.join(base_dir, 'experiments', cfg_name)
    with open(config_path) as f:
        ev = yaml.safe_load(f).get('evaluation', {})
    rng = np.random.default_rng(ev.get('seed', 1234))
    seeds = [int(s) for s in rng.integers(0, 2**31 - 1, size=ev.get('episodes', 10))]

    sfx = '_quick' if quick else '_fast' if fast else ''
    logs = os.path.join(base_dir, 'outputs')
    strategies = [
        ("Observed Signal (fixed-time)", None, False),
        ("Delay-Only RL", load_model(os.path.join(logs, f'rl_logs_baseline{sfx}', 'best_model.zip'),
                                     os.path.join(logs, f'rl_logs_baseline{sfx}', 'final_ppo_model.zip')), True),
        ("Digital-Twin RL", load_model(os.path.join(logs, f'rl_logs{sfx}', 'best_model.zip'),
                                       os.path.join(logs, f'rl_logs{sfx}', 'final_ppo_model.zip')), True),
    ]

    results = []
    for name, model, controlled in strategies:
        if controlled and model is None:
            print(f"{name}: model not found, skipping.")
            continue
        print(f"Evaluating {name} on {len(seeds)} seeds...")
        env = SumoDTEnv(config_path, control_signals=controlled, collect_metrics=True)
        row = evaluate_agent(env, model, seeds)
        env.close()
        row["Strategy"] = name
        results.append(row)

    df = pd.DataFrame(results)
    df = df[["Strategy"] + [c for c in df.columns if c != "Strategy"]]
    os.makedirs(os.path.join(base_dir, 'results'), exist_ok=True)
    out_csv = os.path.join(base_dir, 'results', 'evaluation_metrics.csv')
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")
    with pd.option_context('display.float_format', '{:.3f}'.format, 'display.width', 200):
        print(df.to_string(index=False))


if __name__ == "__main__":
    main()
