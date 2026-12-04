"""
estimate_signal.py
Estimates the real signal plan in the video from when tracked vehicles cross
each stop line, and writes configs/observed_signal.yaml.

Movement groups: ns_through, ns_left, ew_through, ew_left (right turns are
not used: the north curb right and the slip lanes can go on red).
For each group, its green window is the largest cluster of its crossing
times (crossings less than CLUSTER_GAP_S apart). Groups whose windows
overlap are served in the same phase. Phases are ordered by start time,
with yellow and all-red between them.

Usage: python src/calibration/estimate_signal.py
"""

import os
import sys

import numpy as np
import yaml

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(base_dir, 'src', 'control'))
from env import SumoDTEnv  # noqa: E402

AXIS = {'north': 'ns', 'south': 'ns', 'east': 'ew', 'west': 'ew'}
TURN = {('north', 'south'): 'through', ('south', 'north'): 'through', ('east', 'west'): 'through',
        ('west', 'east'): 'through', ('north', 'east'): 'left', ('south', 'west'): 'left',
        ('east', 'south'): 'left', ('west', 'north'): 'left'}
STOP_PX = {'north': ('y', 79, -1), 'south': ('y', 422, +1), 'east': ('x', 605, -1), 'west': ('x', 241, +1)}
YELLOW, ALL_RED = 3.0, 1.0
CLUSTER_GAP_S = 5.0
MIN_CROSSINGS = 3
CLIP_END = 56.0


def crossing_times(env):
    """Crossing times per movement group, and per approach (for the report)."""
    groups, per_approach = {}, {}
    for ev in env.traffic_data:
        turn = TURN.get((ev['origin'], ev['dest']))
        if turn is None:
            continue
        vid = f"v_{ev['id']}"
        if vid not in env.real_trajectories:  # merged into the car it continues
            continue
        xy = env.real_trajectories[vid][1]
        axis, px, sgn = STOP_PX[ev['origin']]
        a = 0 if axis == 'x' else 1
        line = env.video_to_sumo([[px, px]])[0][a]
        before = (xy[:, a] - line) * sgn < 0
        idx = np.where(before[:-1] & ~before[1:])[0]
        if len(idx):
            t = float(env.real_times[vid][idx[0] + 1])
            groups.setdefault(f"{AXIS[ev['origin']]}_{turn}", []).append(t)
            per_approach.setdefault(f"{ev['origin']}_{turn}", []).append(round(t, 1))
    return {k: sorted(v) for k, v in groups.items()}, {k: sorted(v) for k, v in per_approach.items()}


def main_window(times):
    """Largest cluster of crossing times -> (start, end, count). The start is
    the 10th percentile so one early or mislabeled crossing does not move it."""
    clusters, cur = [], [times[0]]
    for t in times[1:]:
        if t - cur[-1] <= CLUSTER_GAP_S:
            cur.append(t)
        else:
            clusters.append(cur)
            cur = [t]
    clusters.append(cur)
    best = max(clusters, key=len)
    return float(np.percentile(best, 10)), best[-1], len(best)


def build_plan(windows):
    """Merge overlapping group windows into phases and order them in time."""
    phases = []
    for g, (s, e, _) in sorted(windows.items(), key=lambda kv: kv[1][0]):
        if phases and s < phases[-1]['end'] - 0.5 * (e - s):  # overlaps the previous phase
            phases[-1]['groups'].append(g)
            phases[-1]['end'] = max(phases[-1]['end'], e)
        else:
            phases.append({'groups': [g], 'start': s, 'end': e})
    plan, t = [], 0.0
    for i, ph in enumerate(phases):
        name = '+'.join(sorted(ph['groups']))
        if i + 1 < len(phases):
            nxt = phases[i + 1]['start']
            # green until the last crossing (+1 s), keeping yellow + all-red
            # before the next phase's first crossing
            green_end = max(min(ph['end'] + 1.0, nxt - YELLOW - ALL_RED), ph['end'] + 0.3)
            plan.append([name, round(float(green_end - t), 1)])
            all_red = max(nxt - green_end - YELLOW, ALL_RED)
            plan.append([f'yellow:{name}', YELLOW])
            plan.append(['all_red', round(float(all_red), 1)])
            t = green_end + YELLOW + all_red
        else:
            plan.append([name, round(float(CLIP_END + 10 - t), 1)])
    return plan


def main():
    env = SumoDTEnv(use_predictor=False)
    groups, per_approach = crossing_times(env)
    windows = {g: main_window(ts) for g, ts in groups.items() if len(ts) >= MIN_CROSSINGS}
    for g, (s, e, n) in sorted(windows.items(), key=lambda kv: kv[1][0]):
        print(f"{g:11s} green window {s:5.1f} - {e:5.1f} s ({n} crossings)")
    plan = build_plan(windows)
    out = {
        'source': 'stop-line crossings of tracked vehicles in data/input.mp4',
        'windows': {g: [round(float(s), 1), round(float(e), 1), int(n)] for g, (s, e, n) in windows.items()},
        'crossings': per_approach,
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
