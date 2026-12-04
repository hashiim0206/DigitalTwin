"""
trainer.py
Shared PPO training routine. train.py and train_baseline.py
all call train_agent(), so every agent gets the same budget and settings.
"""

import os
import time

import yaml
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.monitor import Monitor

from env import SumoDTEnv, base_dir

try:
    import tensorboard  # noqa: F401
    _HAS_TB = True
except ImportError:
    _HAS_TB = False


class Progress(BaseCallback):
    """Prints progress, speed and time remaining every 2% of training."""

    def __init__(self, total):
        super().__init__()
        self.total, self.next_pct, self.start = total, 2, None

    def _on_training_start(self):
        self.start = time.time()

    def _on_step(self):
        pct = 100.0 * self.num_timesteps / self.total
        if pct >= self.next_pct:
            el = time.time() - self.start
            rate = self.num_timesteps / max(el, 1e-6)
            left = (self.total - self.num_timesteps) / max(rate, 1e-6)
            print(f"  {pct:5.1f}%  {self.num_timesteps:,}/{self.total:,} steps  "
                  f"{rate:5.0f} steps/s  elapsed {el / 60:5.1f} min  remaining ~{left / 60:5.1f} min", flush=True)
            self.next_pct += 2
        return True


def train_agent(config_path, env_key, log_subdir, total_timesteps=None, w_fidelity=None, verbose=1):
    with open(config_path, 'r') as f:
        agent_cfg = yaml.safe_load(f)['agent']

    steps = int(total_timesteps or agent_cfg.get('total_timesteps', 300000))
    seed = agent_cfg.get('seed', 0)
    log_dir = os.path.join(base_dir, 'outputs', log_subdir)
    os.makedirs(log_dir, exist_ok=True)

    # Training and evaluation use SEPARATE environments (separate SUMO
    # processes), so evaluation never resets the training episode.
    train_env = Monitor(SumoDTEnv(config_path, env_key=env_key, w_fidelity=w_fidelity))
    eval_env = Monitor(SumoDTEnv(config_path, env_key=env_key, w_fidelity=w_fidelity))
    eval_env.reset(seed=seed + 10_000)

    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path=log_dir,
        log_path=log_dir,
        eval_freq=agent_cfg.get('eval_freq', 5000),
        n_eval_episodes=agent_cfg.get('eval_episodes', 5),
        deterministic=True,
        verbose=verbose,
    )

    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=agent_cfg.get('learning_rate', 3e-4),
        n_steps=agent_cfg.get('n_steps', 2048),
        batch_size=agent_cfg.get('batch_size', 64),
        n_epochs=agent_cfg.get('n_epochs', 10),
        gamma=agent_cfg.get('gamma', 0.99),
        gae_lambda=agent_cfg.get('gae_lambda', 0.95),
        clip_range=agent_cfg.get('clip_range', 0.2),
        ent_coef=agent_cfg.get('ent_coef', 0.01),
        policy_kwargs=dict(net_arch=agent_cfg.get('net_arch', [64, 64])),
        seed=seed,
        verbose=0,  # progress is printed by the Progress callback
        tensorboard_log=log_dir if _HAS_TB else None,
    )

    print(f"Training '{env_key}' for {steps:,} timesteps -> {log_dir}")
    start = time.time()
    try:
        model.learn(total_timesteps=steps, callback=CallbackList([eval_cb, Progress(steps)]))
    except KeyboardInterrupt:
        print("Training interrupted. Saving current model.")
    model.save(os.path.join(log_dir, "final_ppo_model"))
    print(f"Done in {(time.time() - start) / 60:.1f} min")

    train_env.close()
    eval_env.close()
    return model
