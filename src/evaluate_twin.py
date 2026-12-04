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
  flow       the free-running twin vs the video on the measures traffic
             engineers use to validate a simulation: vehicles per movement
             through the junction (GEH statistic, scaled to hourly flow),
             standing vehicles per approach over time, and speeds.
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
from env import LEGS, SumoDTEnv  # noqa: E402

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
    """
    Synced error over the whole clip, then, every 5 s, a forecast: the twin is
    synced to the video up to t0, then runs on its own and is compared with the
    real cars 3 s and 5 s later. Each forecast starts from a fresh replay up to
    t0 (no state save/reload, which is not reliable on every platform).
    """
    res = {h: {'twin': [], 'baseline': []} for h in HORIZONS}
    synced_err = []
    env.reset(seed=seed)
    env.sync_mode = True
    while env.curr_time < VIDEO_SECONDS - 1e-9:
        env._advance(1.0, dict(M0))
        for vid, k in observed_now(env).items():
            synced_err.append(np.linalg.norm(env.real_trajectories[vid][1][k] - env.conn.vehicle.getPosition(vid)))

    t0 = FORECAST_EVERY
    while t0 + max(HORIZONS) <= VIDEO_SECONDS:
        env.reset(seed=seed)
        env.sync_mode = True
        while env.curr_time < t0 - 1e-9:
            env._advance(1.0, dict(M0))
        start_state = {vid: (env.real_trajectories[vid][1][k], k) for vid, k in observed_now(env).items()}
        env.sync_mode = False
        for vid in list(env._synced):
            env.conn.vehicle.setSpeed(vid, -1)
        env._synced = set()
        for h in HORIZONS:
            env._advance(t0 + h - env.curr_time, dict(M0))
            active = set(env.conn.vehicle.getIDList())
            for vid, (p0, k0) in start_state.items():
                k = env.real_index(vid, env.curr_time)
                if k is None:
                    continue
                real = env.real_trajectories[vid][1]
                p_true = real[k]
                if vid in active:
                    res[h]['twin'].append(np.linalg.norm(p_true - np.array(env.conn.vehicle.getPosition(vid))))
                else:
                    res[h]['twin'].append(np.inf)
                # baseline: each car keeps its current velocity
                jj = min(k0 + 10, len(real) - 1)
                ii = max(jj - 20, 0)
                dt = env.real_times[vid][jj] - env.real_times[vid][ii]
                vel = (real[jj] - real[ii]) / dt if dt > 0.1 else np.zeros(2)
                res[h]['baseline'].append(np.linalg.norm(p_true - (p0 + vel * h)))
        t0 += FORECAST_EVERY
    env.sync_mode = False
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


SLIP_EDGES = {'S_slip', 'E_slip', 'W_slip'}
STOP_PX = {'north': ('y', 79, -1), 'south': ('y', 422, +1), 'east': ('x', 605, -1), 'west': ('x', 241, +1)}
FRAME_PX = {'north': 0, 'south': 480, 'east': 848, 'west': 0}  # video edge on each approach


def _queue_reach(env, leg, xy):
    """Distance (m) from the stop line back to a point on an approach,
    or None if the point is beyond the video frame."""
    axis, px, sgn = STOP_PX[leg]
    a = 0 if axis == 'x' else 1
    stop = env.video_to_sumo([[px, px]])[0][a]
    edge = env.video_to_sumo([[FRAME_PX[leg], FRAME_PX[leg]]])[0][a]
    d = (stop - xy[a]) * sgn
    limit = abs(stop - edge)
    return d if 0 <= d <= limit else None


def video_flow(env):
    """
    From the tracks: vehicles per movement that left their approach road
    within the clip, and queue reach per approach per second (distance from
    the stop line to the farthest standing car).
    """
    moves = {}
    reach = {a: np.zeros(int(VIDEO_SECONDS)) for a in STOP_PX}
    for ev in env.traffic_data:
        vid = f"v_{ev['id']}"
        if vid not in env.real_trajectories:  # merged into the car it continues
            continue
        xy = env.real_trajectories[vid][1]
        first, last = env._leg_of_point(xy[0]), env._leg_of_point(xy[-1])
        on_approach_end = last is not None and last[0] == 'in' and last[2] not in SLIP_EDGES
        started_on_approach = first is not None and first[0] == 'in'
        if started_on_approach and not on_approach_end:
            moves[(ev['origin'], ev['dest'])] = moves.get((ev['origin'], ev['dest']), 0) + 1
        for sec in range(int(VIDEO_SECONDS)):
            k = env.real_index(vid, sec + 0.5, tol=0.5)
            if k is None:
                continue
            v = env.real_speed(vid, k)
            p = env._leg_of_point(xy[k])
            if v is not None and v < 1.0 and p and p[0] == 'in' and p[2] not in SLIP_EDGES:
                d = _queue_reach(env, p[1], xy[k])
                if d is not None:
                    reach[p[1]][sec] = max(reach[p[1]][sec], d)
    return moves, reach


def twin_flow(env, seed):
    """Same measures from the free-running twin (movement from its route)."""
    env.sync_mode = False
    env.reset(seed=seed)
    moves, speeds, counted, origin = {}, [], set(), {}
    reach = {a: np.zeros(int(VIDEO_SECONDS)) for a in STOP_PX}
    for sec in range(int(VIDEO_SECONDS)):
        env._advance(1.0, dict(M0))
        for vid in env.conn.vehicle.getIDList():
            if not vid.startswith('v_'):
                continue
            road = env.conn.vehicle.getRoadID(vid)
            kind = env._edge_leg.get(road)
            if vid not in origin:
                r0 = env._edge_leg.get(env.conn.vehicle.getRoute(vid)[0])
                origin[vid] = r0[1] if r0 and r0[0] == 'in' else None
            left_approach = kind is None or kind[0] == 'out' or road in SLIP_EDGES
            if left_approach and vid not in counted and origin[vid]:
                counted.add(vid)
                dest = env._edge_leg.get(env.conn.vehicle.getRoute(vid)[-1], (None, None))[1]
                moves[(origin[vid], dest)] = moves.get((origin[vid], dest), 0) + 1
            sp = env.conn.vehicle.getSpeed(vid)
            if sp > 2.0:
                speeds.append(sp)
            if sp < 1.0 and kind and kind[0] == 'in' and road not in SLIP_EDGES:
                d = _queue_reach(env, kind[1], np.array(env.conn.vehicle.getPosition(vid)))
                if d is not None:
                    reach[kind[1]][sec] = max(reach[kind[1]][sec], d)
    return moves, reach, speeds


def geh(m, c):
    return float(np.sqrt(2 * (m - c) ** 2 / (m + c))) if (m + c) > 0 else 0.0


def flow_report(env):
    vm, vq = video_flow(env)
    tm, tq, ts = {}, {a: [] for a in vq}, []
    for s in SEEDS:
        m, q, sp = twin_flow(env, s)
        for k, v in m.items():
            tm[k] = tm.get(k, 0) + v / len(SEEDS)
        for a in q:
            tq[a].append(q[a])
        ts += sp
    scale = 3600.0 / VIDEO_SECONDS  # counts -> vehicles per hour
    rows, gehs = [], []
    for mv in sorted(set(vm) | set(tm)):
        v, t = vm.get(mv, 0), tm.get(mv, 0.0)
        g = geh(v * scale, t * scale)
        gehs.append(g)
        rows.append({'movement': f"{mv[0]}->{mv[1]}", 'video': int(v), 'twin': round(t, 1), 'geh': round(g, 2)})
    q_rows = {}
    for a in vq:
        twin_q = np.mean(tq[a], axis=0)
        corr = float(np.corrcoef(vq[a], twin_q)[0, 1]) if vq[a].std() > 0 and twin_q.std() > 0 else None
        q_rows[a] = {'video_mean_m': round(float(vq[a].mean()), 1), 'twin_mean_m': round(float(twin_q.mean()), 1),
                     'mean_abs_diff_m': round(float(np.mean(np.abs(vq[a] - twin_q))), 1),
                     'correlation_over_time': None if corr is None else round(corr, 2)}
    real_speeds = []
    for vid, times in env.real_times.items():
        for k in range(0, len(times), 15):
            v = env.real_speed(vid, k)
            if v is not None and v > 2.0:
                real_speeds.append(v)
    return {
        'movements': rows,
        'movements_geh_below_5_pct': round(100.0 * float(np.mean(np.array(gehs) < 5)), 1) if gehs else None,
        'total_through_junction': {'video': int(sum(vm.values())), 'twin': round(sum(tm.values()), 1)},
        'queue_reach_per_approach': q_rows,
        'moving_speed_median_mps': {'video': round(float(np.median(real_speeds)), 1),
                                    'twin': round(float(np.median(ts)), 1)},
        'note': 'Movements count vehicles that left their approach road within the clip. '
                'Queue reach = distance from the stop line to the farthest standing car, '
                'within the video frame.',
    }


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
    flow = flow_report(env)
    n_tracked = len(env.traffic_data)
    n_sim = len(env.insertions) + len(env.parent)  # linked re-detections are simulated by their parent car
    env.close()

    report = {
        'forecast': {f'{int(h)}s': {'twin': summarize(fc[h]['twin']),
                                    'constant_velocity_baseline': summarize(fc[h]['baseline'])}
                     for h in HORIZONS},
        'synced': summarize(synced),
        'free_run_56s': summarize(free),
        'flow': flow,
        'coverage': {'tracked_vehicles': n_tracked, 'simulated_vehicles': n_sim,
                     'linked_redetections': len(env.parent),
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
    f = report['flow']
    print(f"Flow: movements with GEH < 5: {f['movements_geh_below_5_pct']}% | through junction: "
          f"video {f['total_through_junction']['video']}, twin {f['total_through_junction']['twin']} | "
          f"moving speed median: video {f['moving_speed_median_mps']['video']} m/s, "
          f"twin {f['moving_speed_median_mps']['twin']} m/s")
    for a, q in f['queue_reach_per_approach'].items():
        print(f"  queue reach {a:5s}: video {q['video_mean_m']} m, twin {q['twin_mean_m']} m, "
              f"mean diff {q['mean_abs_diff_m']} m, correlation over time {q['correlation_over_time']}")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
