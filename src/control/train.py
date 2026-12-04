"""
train.py
Trains the Digital-Twin PPO agent (delay + fidelity reward).
Usage: python src/control/train.py [--quick | --fast]
"""

import os
import sys

from env import base_dir
from trainer import train_agent


def main():
    quick, fast = '--quick' in sys.argv, '--fast' in sys.argv
    cfg = 'rl_config_quick.yaml' if quick else 'rl_config_fast.yaml' if fast else 'rl_config.yaml'
    log = 'rl_logs_quick' if quick else 'rl_logs_fast' if fast else 'rl_logs'
    train_agent(os.path.join(base_dir, 'experiments', cfg), 'environment', log)


if __name__ == "__main__":
    main()
