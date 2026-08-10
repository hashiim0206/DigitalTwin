"""
train_fast.py
Optimized fast training script for PPO RL agent (2-Hour execution target).
Uses fast hyperparameters and optimized rollout steps.
"""

import os
import yaml
import time
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from env import SumoDTEnv

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    config_path = os.path.join(base_dir, 'experiments', 'rl_config_fast.yaml')
    if not os.path.exists(config_path):
        config_path = os.path.join(base_dir, 'experiments', 'rl_config.yaml')
        
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)['agent']
        
    print("=== Fast Digital-Twin RL Training (Target: ~2 Hours) ===")
    print(f"Loading config from: {config_path}")
    start_time = time.time()
    
    # Initialize environment
    raw_env = SumoDTEnv(config_path)
    env = Monitor(raw_env)
    
    # Create logs dir
    log_dir = os.path.join(base_dir, 'outputs', 'rl_logs_fast')
    os.makedirs(log_dir, exist_ok=True)
    
    # Evaluation callback
    eval_callback = EvalCallback(
        env, 
        best_model_save_path=log_dir,
        log_path=log_dir,
        eval_freq=200, # Evaluate every 200 steps
        deterministic=True,
        render=False
    )
    
    print("Creating PPO Agent (Optimized Network: [128, 128])...")
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=config.get('learning_rate', 0.0003),
        n_steps=config.get('n_steps', 512),
        batch_size=config.get('batch_size', 32),
        n_epochs=config.get('n_epochs', 5),
        gamma=config.get('gamma', 0.99),
        gae_lambda=config.get('gae_lambda', 0.95),
        clip_range=config.get('clip_range', 0.2),
        ent_coef=config.get('ent_coef', 0.01),
        policy_kwargs=dict(net_arch=[128, 128]),
        verbose=1,
        tensorboard_log=log_dir
    )
    
    # Target timesteps: 300,000 for fast run (~2 hrs)
    fast_timesteps = 300000
    print(f"Starting Fast Training for {fast_timesteps:,} timesteps...")
    
    try:
        model.learn(total_timesteps=fast_timesteps, callback=eval_callback)
    except KeyboardInterrupt:
        print("\nTraining manually interrupted. Saving current checkpoint...")
        
    elapsed = time.time() - start_time
    print(f"Saving final model (Elapsed time: {elapsed/3600:.2f} hours)...")
    model.save(os.path.join(log_dir, "final_ppo_model"))
    env.close()
    
    print("Fast Training Complete!")

if __name__ == "__main__":
    main()
