"""
calibrate_twin.py
Calibrates SUMO car-following parameters (Krauss) with Optuna so the
digital twin matches the video.

For each trial the video is replayed in SUMO on configs/intersection.net.xml
with the signal observed in the video (configs/observed_signal.yaml), and
every simulated vehicle is compared with the SAME real vehicle at the same
moment. Objective (meters, lower is better):

    mean position error over all real vehicle-ticks
    (a real vehicle with no simulated match counts as `missing_penalty_m`;
    broken tracks that start mid-junction are excluded, see env.fragments)
    + SPEED_WEIGHT * mean absolute speed error (m/s) of matched moving vehicles

The speed term matters: without it the optimizer can lower the error by
making cars slow (slow cars stay in the network longer, so fewer real
vehicles go unmatched), which makes the twin visibly slower than the video.

Writes outputs/best_params.json and results/calibration_metrics.json
(baseline = SUMO defaults, so the improvement is measured on the same data).

Usage: python src/calibration/calibrate_twin.py [--trials 60]
"""

import argparse
import json
import os
import sys

import numpy as np
import optuna

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(base_dir, 'src', 'control'))
from env import SumoDTEnv  # noqa: E402

SPACE = {  # realistic ranges for urban arterial driving (literature values)
    'accel': (1.5, 3.5),
    'decel': (3.0, 5.5),
    'sigma': (0.1, 0.6),
    'minGap': (1.5, 3.0),
    'tau': (0.8, 1.6),
    'speedFactor': (0.9, 1.25),
}
DEFAULTS = {'accel': 2.6, 'decel': 4.5, 'sigma': 0.5, 'minGap': 2.5, 'tau': 1.0, 'speedFactor': 1.0}  # SUMO defaults
MISSING_PENALTY_M = 30.0
SPEED_WEIGHT = 2.0  # meters of objective per m/s of speed error
SEEDS = [11, 22]


def replay_error(env, params, seeds=SEEDS):
    env.car_params = params
    env._write_vtype_file()
    errs, speed_errs, n_missing, n_ticks = [], [], 0, 0
    for seed in seeds:
        env.reset(seed=seed)
        while env.curr_time < env.max_steps:
            env._advance(1.0, {k: 0.0 for k in ('delay', 'fidelity', 'path_dev', 'arrived', 'ticks')})
            active = set(env.conn.vehicle.getIDList())
            t = env.curr_time
            for vid, (depart, real) in env.real_trajectories.items():
                if vid in env.fragments:
                    continue  # broken tracks of already-simulated vehicles
                k = env.real_index(vid, t)
                if k is None:
                    continue
                n_ticks += 1
                if vid in active:
                    errs.append(float(np.linalg.norm(real[k] - np.array(env.conn.vehicle.getPosition(vid)))))
                    v_real = env.real_speed(vid, k)
                    if v_real is not None and v_real > 2.0:  # moving cars only
                        speed_errs.append(abs(env.conn.vehicle.getSpeed(vid) - v_real))
                else:
                    n_missing += 1
    total = sum(errs) + n_missing * MISSING_PENALTY_M
    speed_mae = float(np.mean(speed_errs)) if speed_errs else 0.0
    return {
        'objective_m': total / max(n_ticks, 1) + SPEED_WEIGHT * speed_mae,
        'speed_error_mps': speed_mae,
        'position_error_m': float(np.mean(errs)) if errs else float('nan'),
        'median_error_m': float(np.median(errs)) if errs else float('nan'),
        'missing_share': n_missing / max(n_ticks, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--trials', type=int, default=60)
    args = ap.parse_args()

    env = SumoDTEnv(use_predictor=False, control_signals=False)
    env.max_steps = 56.0  # length of the video

    base = replay_error(env, DEFAULTS)
    print(f"SUMO defaults: {base}")

    def objective(trial):
        p = {k: round(trial.suggest_float(k, lo, hi), 3) for k, (lo, hi) in SPACE.items()}
        r = replay_error(env, p)
        trial.set_user_attr('metrics', r)
        return r['objective_m']

    study = optuna.create_study(direction='minimize', sampler=optuna.samplers.TPESampler(seed=0))
    study.enqueue_trial(DEFAULTS)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

    best = study.best_trial
    best_params = {k: round(v, 3) for k, v in best.params.items()}
    at_bound = [k for k, v in best_params.items() if min(abs(v - SPACE[k][0]), abs(v - SPACE[k][1])) < 0.02 * (SPACE[k][1] - SPACE[k][0])]
    held = replay_error(env, best_params, seeds=[101, 202, 303])  # fresh seeds
    base_held = replay_error(env, DEFAULTS, seeds=[101, 202, 303])
    env.close()

    with open(os.path.join(base_dir, 'outputs', 'best_params.json'), 'w') as f:
        json.dump(best_params, f, indent=4)
    metrics = {
        'method': 'Optuna TPE, replay of the video with the observed signal, '
                  'time-aligned position error vs real vehicles',
        'trials': args.trials,
        'defaults': DEFAULTS, 'best_params': best_params,
        'params_at_search_bound': at_bound,
        'defaults_on_new_seeds': base_held,
        'calibrated_on_new_seeds': held,
    }
    os.makedirs(os.path.join(base_dir, 'results'), exist_ok=True)
    with open(os.path.join(base_dir, 'results', 'calibration_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
