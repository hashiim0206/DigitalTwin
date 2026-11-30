"""
evaluate_twin.py
How accurate is the digital twin? Replays the video in SUMO (calibrated
drivers, signal timing observed in the video) and compares every simulated
vehicle with the same real vehicle at the same moment.

Reports (results/twin_accuracy.json):
  position   share of real vehicle-time where the twin car is within 5 m
             (about one car length) and 10 m of the real car. Real vehicles
             with no twin car at that moment count as misses.
  speed      median speed (real vs twin) and share of time within 3 m/s
  coverage   tracked vehicles that are simulated, and the share of real
             vehicle-time that has a twin car at that moment
  counts     vehicle and turn counts from the video pipeline vs the manual
             counts in data/gg.csv

Usage: python src/evaluate_twin.py
"""

import csv
import json
import os
import sys
from collections import Counter

import numpy as np

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src', 'control'))
from env import SumoDTEnv  # noqa: E402

SEEDS = [101, 202, 303]
VIDEO_SECONDS = 56.0
TURN = {('north', 'south'): 'straight', ('south', 'north'): 'straight', ('east', 'west'): 'straight',
        ('west', 'east'): 'straight', ('north', 'west'): 'right', ('south', 'east'): 'right',
        ('east', 'north'): 'right', ('west', 'south'): 'right', ('north', 'east'): 'left',
        ('south', 'west'): 'left', ('east', 'south'): 'left', ('west', 'north'): 'left'}
EDGE_LEG = {'N': 'north', 'S': 'south', 'E': 'east', 'W': 'west',
            'NN': 'north', 'SS': 'south', 'EE': 'east', 'WW': 'west'}


def replay(env, seed):
    env.reset(seed=seed)
    rows = []  # (matched, distance, v_real, v_sim)
    while env.curr_time < VIDEO_SECONDS:
        env._advance(1.0, {k: 0.0 for k in ('delay', 'fidelity', 'path_dev', 'arrived', 'ticks')})
        active = set(env.conn.vehicle.getIDList())
        for vid, (_, real) in env.real_trajectories.items():
            if vid in env.fragments:
                continue
            k = env.real_index(vid, env.curr_time)
            if k is None:
                continue
            if vid not in active:
                rows.append((False, np.nan, np.nan, np.nan))
                continue
            d = float(np.linalg.norm(real[k] - np.array(env.conn.vehicle.getPosition(vid))))
            v_real = env.real_speed(vid, k)
            rows.append((True, d, np.nan if v_real is None else v_real, env.conn.vehicle.getSpeed(vid)))
    return rows


def manual_counts():
    out = Counter()
    with open(os.path.join(base_dir, 'data', 'gg.csv')) as f:
        for r in csv.DictReader(f):
            o = EDGE_LEG.get(r['start_edge'].strip())
            d = EDGE_LEG.get(r['end_edge'].strip())
            out[TURN.get((o, d), 'other')] += 1
    return out


def pct(x):
    return round(100.0 * float(x), 1)


def main():
    env = SumoDTEnv(use_predictor=False, control_signals=False)
    rows = []
    for s in SEEDS:
        rows += replay(env, s)
    n_tracked = len(env.traffic_data)
    n_simulated = len(env.insertions)
    video_counts = Counter(TURN.get((ev['origin'], ev['dest']), 'other') for ev in env.traffic_data
                           if f"v_{ev['id']}" not in env.fragments and ev['depart'] <= VIDEO_SECONDS)
    env.close()

    a = np.array(rows, dtype=float)
    matched = a[:, 0] == 1
    dist, v_real, v_sim = a[:, 1], a[:, 2], a[:, 3]
    has_v = matched & ~np.isnan(v_real)
    moving = has_v & (v_real > 2.0)
    manual = manual_counts()

    def match(x, y):
        return pct(min(x, y) / max(x, y)) if max(x, y) else 100.0

    report = {
        'position': {
            'within_5m_of_all_real_time_pct': pct(np.mean(matched & (np.nan_to_num(dist, nan=1e9) <= 5))),
            'within_10m_of_all_real_time_pct': pct(np.mean(matched & (np.nan_to_num(dist, nan=1e9) <= 10))),
            'within_5m_when_matched_pct': pct(np.mean(dist[matched] <= 5)),
            'within_10m_when_matched_pct': pct(np.mean(dist[matched] <= 10)),
            'median_error_m': round(float(np.median(dist[matched])), 1),
        },
        'speed': {
            'real_median_mps': round(float(np.median(v_real[has_v])), 1),
            'twin_median_mps': round(float(np.median(v_sim[has_v])), 1),
            'within_3mps_pct': pct(np.mean(np.abs(v_sim[has_v] - v_real[has_v]) <= 3)),
            'moving_real_median_mps': round(float(np.median(v_real[moving])), 1),
            'moving_twin_median_mps': round(float(np.median(v_sim[moving])), 1),
            'moving_within_3mps_pct': pct(np.mean(np.abs(v_sim[moving] - v_real[moving]) <= 3)),
            'mean_abs_error_mps': round(float(np.mean(np.abs(v_sim[has_v] - v_real[has_v]))), 1),
        },
        'coverage': {
            'tracked_vehicles': n_tracked, 'simulated_vehicles': n_simulated,
            'tracked_vehicles_simulated_pct': pct(n_simulated / max(n_tracked, 1)),
            'real_time_with_twin_car_pct': pct(np.mean(matched)),
            'samples': int(len(a)), 'seeds': SEEDS,
        },
        'counts_vs_manual': {
            'video_vehicles': int(sum(video_counts.values())),
            'manual_vehicles': int(sum(manual.values())),
            'vehicle_count_match_pct': match(sum(video_counts.values()), sum(manual.values())),
            **{f'{t}_video_vs_manual': [int(video_counts[t]), int(manual[t])] for t in ('straight', 'left', 'right')},
        },
    }
    out = os.path.join(base_dir, 'results', 'twin_accuracy.json')
    with open(out, 'w') as f:
        json.dump(report, f, indent=2)

    p, sp, c, n = report['position'], report['speed'], report['coverage'], report['counts_vs_manual']
    print("\n=== Digital twin accuracy (replay of the video) ===")
    print(f"Twin car within 10 m of the real car : {p['within_10m_of_all_real_time_pct']}% of real vehicle-time")
    print(f"Twin car within 5 m of the real car  : {p['within_5m_of_all_real_time_pct']}% of real vehicle-time")
    print(f"  (when a twin car exists: {p['within_10m_when_matched_pct']}% within 10 m, "
          f"median error {p['median_error_m']} m)")
    print(f"Tracked vehicles simulated in SUMO   : {c['simulated_vehicles']}/{c['tracked_vehicles']} "
          f"({c['tracked_vehicles_simulated_pct']}%)")
    print(f"Real vehicle-time with a twin car    : {c['real_time_with_twin_car_pct']}%")
    print(f"Speed (all): {sp['within_3mps_pct']}% within 3 m/s")
    print(f"Speed (moving cars): real median {sp['moving_real_median_mps']} m/s, twin median "
          f"{sp['moving_twin_median_mps']} m/s, {sp['moving_within_3mps_pct']}% within 3 m/s")
    print(f"Vehicles: video {n['video_vehicles']} vs manual {n['manual_vehicles']} "
          f"({n['vehicle_count_match_pct']}% match)")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
