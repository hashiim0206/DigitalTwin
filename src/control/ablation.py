"""
ablation.py
Sweeps the fidelity weight. Each weight trains a fresh agent with the same
budget, then every agent is evaluated on the same seeds. Reports mean and
standard deviation so noise is visible.

Usage: python src/control/ablation.py [--fast]
"""

import os
import sys

import numpy as np
import pandas as pd
import yaml

from env import SumoDTEnv, base_dir
from evaluate import evaluate_agent
from trainer import train_agent


def main():
    quick, fast = '--quick' in sys.argv, '--fast' in sys.argv
    config_path = os.path.join(base_dir, 'experiments', 'rl_config_quick.yaml' if quick
                               else 'rl_config_fast.yaml' if fast else 'rl_config.yaml')
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    ab, ev = cfg.get('ablation', {}), cfg.get('evaluation', {})
    rng = np.random.default_rng(ev.get('seed', 1234))
    seeds = [int(s) for s in rng.integers(0, 2**31 - 1, size=ev.get('episodes', 10))]

    rows = []
    for w in ab.get("weights", [0.0, 0.25, 0.5, 1.0, 2.0]):
        print(f"\n=== w_fidelity = {w} ===")
        model = train_agent(config_path, 'environment', f'ablation/w_{w}',
                            total_timesteps=ab.get('train_timesteps', 50000), w_fidelity=w, verbose=0)
        env = SumoDTEnv(config_path, w_fidelity=w, collect_metrics=False)
        m = evaluate_agent(env, model, seeds)
        env.close()
        rows.append({
            "w_fidelity": w,
            "Total Delay (veh-s)": m["Total Delay (veh-s)"],
            "Total Delay std": m["Total Delay (veh-s) std"],
            "Position Error (m)": m["Position Error (m)"],
            "Position Error std": m["Position Error (m) std"],
            "Path Deviation (m)": m["Path Deviation (m)"],
        })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(base_dir, 'results', 'ablation_metrics.csv')
    df.to_csv(out_csv, index=False)
    print(f"\nSaved {out_csv}")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
