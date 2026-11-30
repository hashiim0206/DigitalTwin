"""
evaluate_twin.py
How accurate is the digital twin?

The twin runs the way operational digital twins do: while a car is seen in
the video its twin is synchronized to the tracked position, and SUMO's
calibrated driver model (with the signal timing observed in the video)
predicts what happens next. Accuracy is reported as:

  forecast   every 5 s the twin is run forward on its own for 3 s and 5 s and
             compared with where the real cars actually are. A simple
             baseline (each car keeps its current speed and direction) is
             reported next to it, to show what SUMO adds.
  synced     position error while synchronized (how well detections map onto
             the road network).
  free run   the whole 56 s clip with no synchronization after a car enters
             (the strictest test; errors add up over time).
  coverage   tracked vehicles that are simulated.

Output: results/twin_accuracy.json

Usage: python src/evaluate_twin.py
"""

import json
import os
import sys

import numpy as np

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src', 'control'))
from env import SumoDTEnv  # noqa: E402

SEEDS = [101, 202, 303]
VIDEO_SECONDS = 56.0
HORIZONS = [3.0, 5.0]
FORECAST_EVERY = 5.0
M0 = {k: 0.0 for k in ('delay', 'fidelity', 'path_dev', 'arrived', 'ticks')}


def pct(x):
    return round(100.0 * float(np.mean(x)), 1) if len(x) else None


def observed_now(env):
    out = {}
    for vid in env.conn.vehicle.getIDList():
        k = env.real_index(vid, env.curr_time)
        if k is not None:
            out[vid] = k
    return out


def forecast_run(env, seed):
    """Sync, then every 5 s forecast 3 s and 5 s ahead and compare."""
    env.reset(seed=seed)
    env.sync_mode = True
    state = os.path.join(env._tmp_dir, 'forecast_state.xml')
    res = {h: {'twin': [], 'baseline': []} for h in HORIZONS}
    synced_err = []
    t0 = FORECAST_EVERY
    while t0 + max(HORIZONS) <= VIDEO_SECONDS:
        while env.curr_time < t0 - 1e-9:
            env._advance(1.0, dict(M0))
            for vid, k in observed_now(env).items():
                synced_err.append(np.linalg.norm(env.real_trajectories[vid][1][k] - env.conn.vehicle.getPosition(vid)))
        start = observed_now(env)  # cars seen at t0
        start_state = {vid: (env.real_trajectories[vid][1][k], env.real_speed(vid, k), k) for vid, k in start.items()}
        env.save_state(state)
        env.sync_mode = False
        for vid in list(env._synced):
            env.conn.vehicle.setSpeed(vid, -1)
        env._synced = set()
        for h in HORIZONS:
            env._advance(t0 + h - env.curr_time, dict(M0))
            active = set(env.conn.vehicle.getIDList())
            for vid, (p0, v0, k0) in start_state.items():
                k = env.real_index(vid, env.curr_time)
                if k is None:
                    continue
                real = env.real_trajectories[vid][1]
                p_true = real[k]
                if vid in active:
                    res[h]['twin'].append(np.linalg.norm(p_true - np.array(env.conn.vehicle.getPosition(vid))))
                else:
                    res[h]['twin'].append(np.inf)
                # baseline: keep current velocity
                j = min(k0 + 10, len(real) - 1)
                i = max(j - 20, 0)
                dt = env.real_times[vid][j] - env.real_times[vid][i]
                vel = (real[j] - real[i]) / dt if dt > 0.1 else np.zeros(2)
                res[h]['baseline'].append(np.linalg.norm(p_true - (p0 + vel * h)))
        env.load_state(state)
        env.sync_mode = True
        t0 += FORECAST_EVERY
    return res, synced_err


def free_run(env, seed):
    env.sync_mode = False
    env.reset(seed=seed)
    errs, n_missing = [], 0
    while env.curr_time < VIDEO_SECONDS:
        env._advance(1.0, dict(M0))
        active = set(env.conn.vehicle.getIDList())
        for vid in env.real_trajectories:
            k = env.real_index(vid, env.curr_time)
            if k is None:
                continue
            if vid in active:
                errs.append(np.linalg.norm(env.real_trajectories[vid][1][k] - env.conn.vehicle.getPosition(vid)))
            else:
                errs.append(np.inf)
    return errs


def summarize(errs):
    e = np.array(errs, dtype=float)
    fin = e[np.isfinite(e)]
    return {
        'within_5m_pct': pct(e <= 5), 'within_10m_pct': pct(e <= 10),
        'median_error_m': round(float(np.median(fin)), 1) if len(fin) else None,
        'samples': int(len(e)),
    }


def main():
    env = SumoDTEnv(use_predictor=False, control_signals=False)
    fc = {h: {'twin': [], 'baseline': []} for h in HORIZONS}
    synced, free = [], []
    for s in SEEDS:
        r, se = forecast_run(env, s)
        for h in HORIZONS:
            fc[h]['twin'] += r[h]['twin']
            fc[h]['baseline'] += r[h]['baseline']
        synced += se
        free += free_run(env, s)
    n_tracked, n_sim = len(env.traffic_data), len(env.insertions)
    env.close()

    report = {
        'forecast': {f'{int(h)}s': {'twin': summarize(fc[h]['twin']),
                                    'constant_velocity_baseline': summarize(fc[h]['baseline'])}
                     for h in HORIZONS},
        'synced': summarize(synced),
        'free_run_56s': summarize(free),
        'coverage': {'tracked_vehicles': n_tracked, 'simulated_vehicles': n_sim,
                     'tracked_vehicles_simulated_pct': round(100.0 * n_sim / max(n_tracked, 1), 1)},
        'seeds': SEEDS,
    }
    out = os.path.join(base_dir, 'results', 'twin_accuracy.json')
    with open(out, 'w') as f:
        json.dump(report, f, indent=2)

    print("\n=== Digital twin accuracy ===")
    print(f"Tracked vehicles simulated: {n_sim}/{n_tracked}")
    print(f"Synchronized (position on the road network): {report['synced']['within_5m_pct']}% within 5 m, "
          f"median {report['synced']['median_error_m']} m")
    for h in HORIZONS:
        r = report['forecast'][f'{int(h)}s']
        print(f"Forecast {int(h)} s ahead: twin {r['twin']['within_5m_pct']}% within 5 m, "
              f"{r['twin']['within_10m_pct']}% within 10 m (median {r['twin']['median_error_m']} m) | "
              f"constant-velocity baseline {r['constant_velocity_baseline']['within_5m_pct']}% / "
              f"{r['constant_velocity_baseline']['within_10m_pct']}%")
    print(f"Free run (56 s, no sync): {report['free_run_56s']['within_10m_pct']}% within 10 m")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
