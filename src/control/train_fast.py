"""
train_fast.py
Shorter Digital-Twin training run using experiments/rl_config_fast.yaml.
Kept for convenience; same as `python src/control/train.py --fast`.
"""

import os

from env import base_dir
from trainer import train_agent

if __name__ == "__main__":
    train_agent(os.path.join(base_dir, 'experiments', 'rl_config_fast.yaml'), 'environment', 'rl_logs_fast')
