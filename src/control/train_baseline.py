"""
train_baseline.py
Trains the Delay-Only PPO agent (w_fidelity = 0) with the SAME budget and
hyperparameters as the Digital-Twin agent.
Usage: python src/control/train_baseline.py [--fast]
"""

import os
import sys

from env import base_dir
from trainer import train_agent


def main():
    fast = '--fast' in sys.argv
    cfg = 'rl_config_fast.yaml' if fast else 'rl_config.yaml'
    log = 'rl_logs_baseline_fast' if fast else 'rl_logs_baseline'
    train_agent(os.path.join(base_dir, 'experiments', cfg), 'environment_baseline', log)


if __name__ == "__main__":
    main()
