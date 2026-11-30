"""
estimate_signal.py
Estimates the real signal timing in the video from when tracked vehicles
cross each stop line, and writes configs/observed_signal.yaml.

The video shows two main green windows: North-South and East-West. Left
turns move in the same windows (permitted lefts), and the north curb right
turn can go on red. Right turns are ignored when finding the windows.

The plan is used to replay the real signal in SUMO (the "Observed signal"
baseline) and for driver-model calibration.

Usage: python src/calibration/estimate_signal.py
"""

import os
import sys

import numpy as np
import yaml

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(base_dir, 'src', 'control'))
from env import SumoDTEnv  # noqa: E402

RIGHT = {('north', 'west'), ('south', 'east'), ('east', 'north'), ('west', 'south')}
YELLOW, ALL_RED = 3.0, 1.0


def crossing_times(env):
    stop_px = {'north': ('y', 79, -1), 'south': ('y', 422, +1), 'east': ('x', 605, -1), 'west': ('x', 241, +1)}
    out = {k: [] for k in stop_px}
    for ev in env.traffic_data:
        if (ev['origin'], ev['dest']) in RIGHT:
            continue
        depart, real = env.real_trajectories[f"v_{ev['id']}"]
        axis, px, sgn = stop_px[ev['origin']]
        line = env.video_to_sumo([[px, px]])[0][0 if axis == 'x' else 1]
        c = real[:, 0 if axis == 'x' else 1]
        before = (c - line) * sgn < 0
        idx = np.where(before[:-1] & ~before[1:])[0]
        if len(idx):
            out[ev['origin']].append(float(env.real_times[f"v_{ev['id']}"][idx[0] + 1]))
    return {k: sorted(v) for k, v in out.items()}


def main():
    env = SumoDTEnv(use_predictor=False)
    ct = crossing_times(env)
    ns = sorted(ct['north'] + ct['south'])
    ew = sorted(ct['east'] + ct['west'])
    for k, v in ct.items():
        print(f"{k:6s} {len(v):3d} crossings: {[round(float(t), 1) for t in v]}")

    # East-West window: from the first E/W crossing (after the initial NS
    # flow) to the last one. North-South green ends before EW yellow + red.
    ew_late = [t for t in ew if t > np.median(ns)] or ew
    ew_start, ew_end = min(ew_late), max(ew_late)
    ns_end = max([t for t in ns if t < ew_start], default=0.0)

    ns_green = max(ew_start - YELLOW - ALL_RED, ns_end + 0.5)
    ew_green = ew_end + 1.0 - (ns_green + YELLOW + ALL_RED)
    plan = [
        ['ns_all', round(float(ns_green), 1)],
        ['ns_yellow', YELLOW], ['all_red', ALL_RED],
        ['ew_all', round(float(ew_green), 1)],
        ['ew_yellow', YELLOW], ['all_red', ALL_RED],
        ['ns_all', 60.0],  # after the clip ends: back to North-South
    ]
    out = {
        'source': 'stop-line crossings of tracked vehicles in data/input.mp4',
        'crossings': {k: [round(float(t), 1) for t in v] for k, v in ct.items()},
        'plan': plan,
    }
    path = os.path.join(base_dir, 'configs', 'observed_signal.yaml')
    with open(path, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print("Plan:", plan)
    print(f"Saved {path}")
    env.close()


if __name__ == "__main__":
    main()
