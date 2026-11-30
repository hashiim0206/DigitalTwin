"""
train_predictor.py
Trains the LSTM queue predictor used in the RL observation.

1. Runs SUMO episodes (random phase choices and SUMO's fixed-time program)
   and records halting-vehicle counts per approach every tick.
2. Builds (history -> value `horizon` ticks ahead) samples.
3. Splits by episode into train / validation sets and trains the LSTM.
4. Compares validation MAE against a persistence baseline
   ("queues stay the same"). If the LSTM does not beat persistence, the
   forecast adds nothing and that is reported honestly.

Outputs:
    models/queue_predictor.pt
    results/predictor_metrics.json
"""

import json
import os
import sys

import numpy as np
import torch
import yaml

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from env import SumoDTEnv, base_dir  # noqa: E402
from predictor import QueuePredictor  # noqa: E402


def collect(config_path, n_episodes, seed):
    rng = np.random.default_rng(seed)
    series = []
    for ctrl in (True, False):
        env = SumoDTEnv(config_path, control_signals=ctrl, use_predictor=False)
        for ep in range(n_episodes // 2):
            env.reset(seed=int(rng.integers(0, 2**31 - 1)))
            done = False
            while not done:
                _, _, done, _, _ = env.step(env.action_space.sample() if ctrl else 0)
            series.append(np.array(env.queue_log, dtype=np.float32))
        env.close()
    return series


def make_samples(series, history, horizon):
    X, Y, P = [], [], []
    for s in series:
        for t in range(history - 1, len(s) - horizon):
            X.append(s[t - history + 1:t + 1])
            Y.append(s[t + horizon])
            P.append(s[t])  # persistence forecast
    return np.array(X), np.array(Y), np.array(P)


def main():
    config_path = os.path.join(base_dir, 'experiments', 'rl_config.yaml')
    with open(config_path) as f:
        cfg = yaml.safe_load(f).get('predictor', {})
    history = cfg.get('history_ticks', 10)
    horizon = cfg.get('horizon_ticks', 30)
    n_episodes = cfg.get('train_episodes', 200)
    seed = cfg.get('seed', 0)

    torch.manual_seed(seed)
    print(f"Collecting {n_episodes} SUMO episodes...")
    series = collect(config_path, n_episodes, seed)

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(series))
    n_val = max(1, len(series) // 5)
    val = [series[i] for i in idx[:n_val]]
    train = [series[i] for i in idx[n_val:]]

    Xtr, Ytr, _ = make_samples(train, history, horizon)
    Xva, Yva, Pva = make_samples(val, history, horizon)
    print(f"Samples: train {len(Xtr)}, val {len(Xva)}")

    pred = QueuePredictor(history=history, horizon=horizon, hidden=cfg.get('hidden', 32))
    net, s = pred.net, pred.scale
    net.train()
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    xt = torch.tensor(Xtr / s, dtype=torch.float32)
    yt = torch.tensor(Ytr / s, dtype=torch.float32)
    xv = torch.tensor(Xva / s, dtype=torch.float32)

    best, best_state = float('inf'), None
    for epoch in range(cfg.get('epochs', 60)):
        perm = torch.randperm(len(xt))
        for b in range(0, len(xt), 64):
            j = perm[b:b + 64]
            loss = torch.nn.functional.mse_loss(net(xt[j]), yt[j])
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            val_mae = float(np.mean(np.abs(np.maximum(net(xv).numpy() * s, 0) - Yva)))
        net.train()
        if val_mae < best:
            best = val_mae
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        if epoch % 10 == 0:
            print(f"  epoch {epoch:3d}  val MAE {val_mae:.3f}")

    net.load_state_dict(best_state)
    net.eval()
    persistence_mae = float(np.mean(np.abs(Pva - Yva)))
    metrics = {
        'history_ticks': history, 'horizon_ticks': horizon,
        'train_samples': int(len(Xtr)), 'val_samples': int(len(Xva)),
        'lstm_val_mae': round(best, 4),
        'persistence_val_mae': round(persistence_mae, 4),
        'beats_persistence': bool(best < persistence_mae),
    }

    os.makedirs(os.path.join(base_dir, 'models'), exist_ok=True)
    os.makedirs(os.path.join(base_dir, 'results'), exist_ok=True)
    pred.save(os.path.join(base_dir, 'models', 'queue_predictor.pt'), extra=metrics)
    with open(os.path.join(base_dir, 'results', 'predictor_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)

    print(json.dumps(metrics, indent=2))
    if not metrics['beats_persistence']:
        print("WARNING: LSTM does not beat the persistence baseline. "
              "Consider predictor.enabled: false.")


if __name__ == "__main__":
    main()
