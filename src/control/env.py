"""
env.py
Gymnasium environment for SUMO Digital-Twin-in-the-Loop RL signal control.

Network: configs/intersection.net.xml (built from the drone video by
src/network/build_network.py), with medians, left-turn lanes and
channelized right-turn slip lanes. Video and network share one coordinate
frame through configs/video_transform.yaml.

Reward per action step:
    reward = -(w_delay * delay_veh_s) - (w_fidelity * position_error_m)

delay_veh_s       Sum over ticks of halting vehicles on the four approaches,
                  times the tick length (vehicle-seconds).
position_error_m  Sum over ticks of the mean distance (meters) between each
                  simulated vehicle and the SAME vehicle in the video at the
                  same moment.

Observation (float32):
    [q_N, q_S, q_E, q_W]                 halting vehicles per approach
    [phase_0 .. phase_3]                 one-hot of the active green phase
    [p_N, p_S, p_E, p_W] (optional)      predicted queues from the trained
                                         LSTM predictor (see predictor.py)

Actions (protected phases, built from each link's turn direction):
    0 North-South through (+ north curb right turn)
    1 East-West through
    2 North-South left (+ north curb right turn)
    3 East-West left
Slip-lane right turns (NE, SE, SW corners) are not signalized.
"""

import itertools
import json
import os
import sys
import tempfile

import gymnasium as gym
import numpy as np
import sumolib
import traci
import yaml
from gymnasium import spaces

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(base_dir, 'src'))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from predictor import QueuePredictor  # noqa: E402

DEFAULT_NET = 'configs/intersection.net.xml'

# Edge names per approach (see build_network.py)
LEGS = {
    'north': dict(start='N', signal='N', slip=None, out=('NN', 'NN_j')),
    'south': dict(start='S_up', signal='S', slip='S_slip', out=('SS', 'SS_j')),
    'east': dict(start='E_up', signal='E', slip='E_slip', out=('EE', 'EE_j')),
    'west': dict(start='W_up', signal='W', slip='W_slip', out=('WW',)),
}
APPROACH_ORDER = ['north', 'south', 'east', 'west']
SLIP_DEST = {'S_slip': 'east', 'E_slip': 'north', 'W_slip': 'south'}

# Which (approach, turn direction) movements get green in each action
PHASES = {
    0: {('N', 's'), ('S', 's'), ('N', 'r')},
    1: {('E', 's'), ('W', 's')},
    2: {('N', 'l'), ('S', 'l'), ('N', 'r')},
    3: {('E', 'l'), ('W', 'l')},
}
PHASE_NAMES = {
    0: "North-South Through",
    1: "East-West Through",
    2: "North-South Left",
    3: "East-West Left",
}

_label_counter = itertools.count()


def load_env_config(config_path=None, env_key='environment'):
    if config_path is None:
        config_path = os.path.join(base_dir, 'experiments', 'rl_config.yaml')
    with open(config_path, 'r') as f:
        full = yaml.safe_load(f)
    return full[env_key], full.get('predictor', {})


class SumoDTEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config_path=None, env_key='environment', w_fidelity=None,
                 control_signals=True, collect_metrics=False, use_predictor=None,
                 step_length=1.0):
        """
        config_path      YAML with an `environment` section (and optional
                         `environment_baseline` and `predictor` sections).
        env_key          Which section to read, e.g. 'environment_baseline'.
        w_fidelity       Optional override of the fidelity weight (ablation).
        control_signals  False runs the fixed-time plan from the config
                         (`fixed_time`, default: the signal observed in the
                         video) and ignores actions (baseline).
        collect_metrics  True adds CO2 and safety counts to `info` (slower).
        use_predictor    Override predictor.enabled from the config.
        step_length      SUMO tick in seconds (1.0 for training, smaller for rendering).
        """
        super().__init__()

        self.config, predictor_cfg = load_env_config(config_path, env_key)
        self.max_steps = float(self.config.get('max_steps', 60))
        self.action_step = float(self.config.get('action_step', 5.0))
        self.yellow_time = float(self.config.get('yellow_time', 3.0))
        self.w_delay = float(self.config.get('w_delay', 1.0))
        self.w_fidelity = float(self.config.get('w_fidelity', 1.0) if w_fidelity is None else w_fidelity)
        self.insert_at_observed = bool(self.config.get('insert_at_observed', True))
        self.fixed_time = self.config.get('fixed_time', 'observed')
        self.net_file = os.path.join(base_dir, self.config.get('network', DEFAULT_NET))
        self.control_signals = control_signals
        self.collect_metrics = collect_metrics
        self.step_length = float(step_length)

        # Queue predictor: only used if enabled AND trained weights exist.
        self.predictor = None
        enabled = predictor_cfg.get('enabled', False) if use_predictor is None else use_predictor
        if enabled:
            weights = os.path.join(base_dir, predictor_cfg.get('weights', 'models/queue_predictor.pt'))
            if not os.path.exists(weights):
                raise FileNotFoundError(
                    f"Predictor is enabled but {weights} does not exist. "
                    "Run `python src/control/train_predictor.py` first, or set "
                    "predictor.enabled: false in the config."
                )
            self.predictor = QueuePredictor.load(weights)

        n_obs = 8 + (4 if self.predictor is not None else 0)
        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.Box(low=0.0, high=np.inf, shape=(n_obs,), dtype=np.float32)

        # Network (offline) for signal phases and origin/destination checks.
        self.net = sumolib.net.readNet(self.net_file)
        self.tls_id = self.net.getTrafficLights()[0].getID()
        self.green_states = self._build_green_states()
        self._edge_leg = {}
        for leg, e in LEGS.items():
            for eid in (e['start'], e['signal'], e['slip']):
                if eid:
                    self._edge_leg[eid] = ('in', leg)
            for eid in e['out']:
                self._edge_leg[eid] = ('out', leg)

        # Video -> SUMO coordinate transform (meters).
        with open(os.path.join(base_dir, 'configs', 'video_transform.yaml')) as f:
            vt = yaml.safe_load(f)
        t = vt['transform']
        self.video_fps = float(vt['video']['fps'])
        self._vt = np.array([t['sx'], t['ox'], t['sy'], t['oy']], dtype=float)

        # Real (video) trajectories, the digital twin reference.
        with open(os.path.join(base_dir, 'outputs', 'traffic_data.json'), 'r') as f:
            self.traffic_data = sorted(json.load(f), key=lambda x: x['depart'])
        self.total_data = len(self.traffic_data)
        self.real_trajectories, self.real_times = {}, {}
        for veh in self.traffic_data:
            pos = np.array(veh['positions'], dtype=float)
            if len(pos) == 0:
                continue
            times = np.array(veh['times'], dtype=float) if 'times' in veh else \
                float(veh['depart']) + np.arange(len(pos)) / self.video_fps
            self.real_trajectories[f"v_{veh['id']}"] = (float(veh['depart']), self.video_to_sumo(pos[:, -2:]))
            self.real_times[f"v_{veh['id']}"] = times
        self.od_stats = self._correct_origin_destination()

        # Calibrated car-following parameters.
        params_path = os.path.join(base_dir, 'outputs', 'best_params.json')
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                self.car_params = json.load(f)
        else:
            self.car_params = {"accel": 3.0, "decel": 4.5, "sigma": 0.5, "minGap": 2.5, "tau": 1.0}

        self.insertions, self.insert_stats = self._plan_insertions()

        self.label = f"dt_{os.getpid()}_{next(_label_counter)}"
        self.conn = None
        self._tmp_dir = tempfile.mkdtemp(prefix="sumo_dt_")
        self.route_file = os.path.join(self._tmp_dir, 'vtypes.rou.xml')
        self._write_vtype_file()

        self.current_action = 0
        self.curr_time = 0.0
        self.sync_mode = False   # True: observed cars follow their video track
        self.lost_timeout = 2.0  # s; in sync mode, remove cars not seen for this long
        self._synced = set()
        self._reset_counters()

    # ------------------------------------------------------------------ setup
    def video_to_sumo(self, px):
        sx, ox, sy, oy = self._vt
        px = np.asarray(px, dtype=float)
        return np.c_[(px[:, 0] - ox) / sx, (px[:, 1] - oy) / sy]

    def sumo_to_video(self, xy):
        sx, ox, sy, oy = self._vt
        xy = np.asarray(xy, dtype=float)
        return np.c_[sx * xy[:, 0] + ox, sy * xy[:, 1] + oy]

    def _reset_counters(self):
        self.queue_log = []

    def _build_green_states(self):
        """Signal state string for each action, from link turn directions."""
        tls = self.net.getTLS(self.tls_id)
        n_links = max(c[2] for c in tls.getConnections()) + 1
        info = {}
        for in_lane, out_lane, idx in tls.getConnections():
            conn = [c for c in in_lane.getOutgoing() if c.getToLane() == out_lane][0]
            info[idx] = (in_lane.getEdge().getID(), conn.getDirection())
        self._link_info, self._n_links = info, n_links
        states = {}
        for a, moves in PHASES.items():
            states[a] = "".join('G' if info.get(i) in moves else 'r' for i in range(n_links))
        return states

    def _combined_state(self, approaches):
        """Through and right on green, lefts permitted (yield), for the given approaches."""
        out = []
        for i in range(self._n_links):
            edge, d = self._link_info.get(i, (None, None))
            out.append(('g' if d == 'l' else 'G') if edge in approaches else 'r')
        return "".join(out)

    def _leg_of_point(self, xy, radius=6.0):
        """(kind, leg, edge) of the nearest road to a point, kind 'in'/'out'."""
        cands = self.net.getNeighboringEdges(float(xy[0]), float(xy[1]), radius)
        cands = [(e, d) for e, d in cands if e.getID() in self._edge_leg]
        if not cands:
            return None
        e = min(cands, key=lambda c: c[1])[0].getID()
        return (*self._edge_leg[e], e)

    def _correct_origin_destination(self):
        """
        The vision step labels origin/destination from start-point clusters,
        which mislabels some vehicles (e.g. a car leaving to the east labeled
        as coming from the east). Here the labels are checked against the
        network: origin from the road the vehicle is first seen on, and
        destination from the road it is last seen on. Labels are only
        replaced when the geometry is unambiguous.
        """
        stats = dict(kept=0, origin_fixed=0, dest_fixed=0)
        for ev in self.traffic_data:
            ev.setdefault('origin_label', ev['origin'])
            ev.setdefault('dest_label', ev['dest'])
            ref = self.real_trajectories.get(f"v_{ev['id']}")
            if ref is None:
                stats['kept'] += 1
                continue
            real = ref[1]
            first, last = self._leg_of_point(real[0]), self._leg_of_point(real[-1])
            origin, dest = ev['origin'], ev['dest']
            if first and first[0] == 'in':
                origin = first[1]
                if first[2] in SLIP_DEST:
                    dest = SLIP_DEST[first[2]]
            if last and last[0] == 'out':
                dest = last[1]
            elif last and last[2] in SLIP_DEST:
                dest = SLIP_DEST[last[2]]
            if origin == dest:  # U-turns are impossible (raised medians)
                stats['kept'] += 1
                continue
            stats['origin_fixed'] += origin != ev['origin']
            stats['dest_fixed'] += dest != ev['dest']
            ev['origin'], ev['dest'] = origin, dest
        return stats

    # ----------------------------------------------------- insertion plan
    def real_speed(self, vid, k, window=0.5):
        """Real speed (m/s) around point k, from about `window` seconds of track."""
        times, xy = self.real_times[vid], self.real_trajectories[vid][1]
        j = int(np.searchsorted(times, times[k] + window))
        i = int(np.searchsorted(times, times[k] - window))
        i, j = max(i, 0), min(j, len(times) - 1)
        if j <= i or times[j] - times[i] < 0.2:
            return None
        return float(np.linalg.norm(xy[j] - xy[i]) / (times[j] - times[i]))

    def _observed_speed(self, vid):
        """Speed when first seen (m/s), capped at 25 m/s."""
        if vid not in self.real_times:
            return 0.0
        v = self.real_speed(vid, 0)
        return min(v, 25.0) if v is not None else 0.0

    def twin_of(self, vid):
        """Simulated vehicle id for a tracked vehicle id (one to one)."""
        return vid

    def _lanes_near(self, x, y, max_dist=2.5):
        out = []
        for l, _ in self.net.getNeighboringLanes(float(x), float(y), 6.0):
            pos, dist = l.getClosestLanePosAndDist((float(x), float(y)))
            if dist <= max_dist:
                out.append((l, dist, pos))
        return out

    def _first_point_on_road(self, vid, step=0.2):
        """Index of the first tracked point on a road lane, and the lanes there."""
        times, xy = self.real_times[vid], self.real_trajectories[vid][1]
        last_t = -1e9
        for k in range(len(times)):
            if times[k] - last_t < step:
                continue
            last_t = times[k]
            cands = [c for c in self._lanes_near(*xy[k]) if c[0].getEdge().getID() in self._edge_leg]
            if cands:
                return k, cands
        return None, []

    def _route(self, from_edge, to_edge):
        path, _ = self.net.getShortestPath(self.net.getEdge(from_edge), self.net.getEdge(to_edge))
        return [e.getID() for e in path] if path else None

    def _lane_reaches(self, lane, route_rest):
        """True if the lane leads along the whole route without a lane change
        (route_rest = the edges after the lane's own edge, up to the junction exit)."""
        if isinstance(route_rest, str):
            route_rest = [route_rest]
        if not route_rest:
            return True
        for c in lane.getOutgoing():
            if c.getTo().getID() == route_rest[0]:
                # once past the signal (exit roads), any lane is fine
                if self._edge_leg.get(route_rest[0], ('', ''))[0] == 'out':
                    return True
                if self._lane_reaches(c.getToLane(), route_rest[1:]):
                    return True
        return False

    def _plan_insertions(self):
        """
        Decides, once, where each real vehicle enters the simulation, so it
        starts where the video first shows it:

        on an approach road  -> that road, lane and position. Lane choice
            decides the turn (lane markings allow only some turns), so if the
            labeled turn is impossible from that lane, the turn is taken from
            the lane instead.
        on an exit road      -> that road and position
        inside the junction  -> start of its exit road
        Every tracked vehicle is simulated.
        otherwise            -> start of its approach road

        Every vehicle starts at the speed it had when first seen (standing
        queued cars start at 0).
        """
        plan, stats = [], dict(on_road=0, dest_from_lane=0, on_exit=0, in_junction=0, fallback=0, skipped=0)
        self.fragments = set()  # kept for compatibility; nothing is skipped
        for ev in self.traffic_data:
            vid = f"v_{ev['id']}"
            origin, dest = ev['origin'], ev['dest']
            if origin not in LEGS or dest not in LEGS or origin == dest:
                stats['skipped'] += 1
                continue
            leg = LEGS[origin]
            speed = "0" if ev.get('is_static') else f"{self._observed_speed(vid):.1f}"
            entry = None
            ref = self.real_trajectories.get(vid)
            depart = float(ev['depart'])
            if self.insert_at_observed and ref is not None:
                # first tracked point that lies on a road (not inside the
                # junction, where SUMO cannot insert); enter at that moment
                k0, cands = self._first_point_on_road(vid)
                if k0 is not None:
                    depart = float(self.real_times[vid][k0])
                    v0 = self.real_speed(vid, k0)
                    if not ev.get('is_static'):
                        speed = f"{min(v0, 25.0):.1f}" if v0 is not None else "avg"
                approach = [c for c in cands if c[0].getEdge().getID() in (leg['start'], leg['signal'], leg['slip'])]
                exits = [c for c in cands if self._edge_leg.get(c[0].getEdge().getID(), ('', ''))[0] == 'out']
                if approach:
                    lane, _, pos = min(approach, key=lambda c: c[1])
                    road = lane.getEdge().getID()
                    order = [dest] + [d for d in APPROACH_ORDER if d not in (dest, origin)]
                    for k, d in enumerate(order):
                        route = self._route(road, LEGS[d]['out'][0])
                        if route and (len(route) == 1 or self._lane_reaches(lane, route[1:])):
                            entry = (route, str(lane.getIndex()), min(pos, lane.getLength() - 1.0), speed)
                            stats['dest_from_lane' if k else 'on_road'] += 1
                            break
                elif exits:
                    lane, _, pos = min(exits, key=lambda c: c[1])
                    road = lane.getEdge().getID()
                    route = self._route(road, LEGS[self._edge_leg[road][1]]['out'][0])
                    if route:
                        entry = (route, str(lane.getIndex()), min(pos, lane.getLength() - 1.0), speed)
                        stats['on_exit'] += 1
                else:
                    # only ever seen inside the junction: start at the
                    # beginning of its exit road when its track ends
                    depart = float(self.real_times[vid][-1])
                    first_exit = LEGS[dest]['out'][-1]
                    route = self._route(first_exit, LEGS[dest]['out'][0])
                    if route:
                        entry = (route, "best", 0.0, speed)
                        stats['in_junction'] += 1
            if entry is None:
                route = self._route(leg['start'], LEGS[dest]['out'][0])
                if not route:
                    stats['skipped'] += 1
                    continue
                entry = (route, "best", 0.0, "avg")  # far upstream: SUMO picks a speed
                stats['fallback'] += 1
            plan.append((depart, vid) + entry)
        plan.sort(key=lambda p: p[0])
        return plan, stats

    def _write_vtype_file(self):
        """Route file: calibrated vehicle type plus every real vehicle."""
        p = self.car_params
        with open(self.route_file, "w") as f:
            f.write('<routes>\n')
            f.write(f'    <vType id="car" accel="{p.get("accel", 3.0)}" decel="{p.get("decel", 4.5)}" '
                    f'sigma="{p.get("sigma", 0.5)}" minGap="{p.get("minGap", 2.5)}" '
                    f'tau="{p.get("tau", 1.0)}" speedFactor="{p.get("speedFactor", 1.0)}" '
                    f'length="4.8" maxSpeed="70" lcStrategic="5" lcAssertive="3" lcCooperative="1"/>\n')
            step = self.step_length
            for depart, vid, route, lane, pos, speed in self.insertions:
                # SUMO inserts on whole simulation steps: enter at the next
                # step, moved forward by the distance driven until then
                t_in = np.ceil(depart / step - 1e-9) * step
                try:
                    v = float(speed)
                except ValueError:
                    v = 0.0
                lane_len = self.net.getEdge(route[0]).getLanes()[0].getLength()
                pos_in = min(pos + v * (t_in - depart), lane_len - 0.5)
                f.write(f'    <vehicle id="{vid}" type="car" depart="{t_in:.2f}" departLane="{lane}" '
                        f'departPos="{pos_in:.1f}" departSpeed="{speed}" insertionChecks="none">\n'
                        f'        <route edges="{" ".join(route)}"/>\n    </vehicle>\n')
            f.write('</routes>\n')

    def _start_sumo(self, sumo_seed):
        args = [
            "-n", self.net_file, "-r", self.route_file,
            "--no-warnings", "--no-step-log", "--seed", str(sumo_seed),
            "--step-length", str(self.step_length),
            "--error-log", os.path.join(self._tmp_dir, "sumo_errors.log"),
            "--collision.action", "warn", "--collision.check-junctions", "false",
            "--time-to-teleport", "-1",
            # cars waiting for a gap inside the large junction can block each
            # other forever (left-turners vs opposing through traffic); after
            # 2 s a blocker is ignored, as drivers squeeze past in reality
            "--ignore-junction-blocker", "2",
        ]
        if self.conn is None:
            traci.start(["sumo"] + args, label=self.label)
            self.conn = traci.getConnection(self.label)
        else:
            # Reload the simulation in the running SUMO process (much faster
            # than starting a new process every episode).
            self.conn.load(args)
        self.tick = self.conn.simulation.getDeltaT()
        if not self.control_signals:
            self._install_fixed_time()

    # --------------------------------------------------------------- signals
    @staticmethod
    def _yellow_state(cur, nxt):
        """Links green now and red next turn yellow; everything else holds."""
        return "".join('y' if c in 'Gg' and n not in 'Gg' else c for c, n in zip(cur, nxt))

    def _install_fixed_time(self):
        """
        Fixed-time baseline. `fixed_time: observed` replays the signal plan
        estimated from the video (configs/observed_signal.yaml); a dict with
        `through` and `left` seconds runs a 4-phase protected plan instead.
        """
        T = traci.trafficlight
        phases = []
        if self.fixed_time == 'observed':
            with open(os.path.join(base_dir, 'configs', 'observed_signal.yaml')) as f:
                plan = yaml.safe_load(f)['plan']
            ns, ew = self._combined_state({'N', 'S'}), self._combined_state({'E', 'W'})
            red = 'r' * self._n_links
            states = {'ns_all': ns, 'ew_all': ew, 'all_red': red,
                      'ns_yellow': self._yellow_state(ns, red), 'ew_yellow': self._yellow_state(ew, red)}
            phases = [T.Phase(float(d), states[name]) for name, d in plan]
        else:
            order = [0, 2, 1, 3]
            dur = {0: self.fixed_time['through'], 1: self.fixed_time['through'],
                   2: self.fixed_time['left'], 3: self.fixed_time['left']}
            for i, a in enumerate(order):
                nxt = order[(i + 1) % len(order)]
                phases.append(T.Phase(float(dur[a]), self.green_states[a]))
                phases.append(T.Phase(float(self.yellow_time),
                                      self._yellow_state(self.green_states[a], self.green_states[nxt])))
        self.conn.trafficlight.setProgramLogic(self.tls_id, T.Logic("fixed", 0, 0, phases))
        self.conn.trafficlight.setProgram(self.tls_id, "fixed")

    # --------------------------------------------------------------- traffic
    def _queues(self):
        """Halting vehicles per approach (signal edge + upstream edge, no slips)."""
        q = []
        for leg in APPROACH_ORDER:
            e = LEGS[leg]
            edges = {e['start'], e['signal']}
            q.append(sum(self.conn.edge.getLastStepHaltingNumber(x) for x in edges))
        return np.array(q, dtype=np.float32)

    def real_index(self, vid, t, tol=0.2):
        """Index of the real point closest to time t, or None if not tracked then."""
        times = self.real_times.get(vid)
        if times is None or t < times[0] - tol or t > times[-1] + tol:
            return None
        k = int(np.clip(np.searchsorted(times, t), 1, len(times) - 1))
        k = k - 1 if abs(times[k - 1] - t) <= abs(times[k] - t) else k
        return k if abs(times[k] - t) <= tol else None

    def _compute_fidelity_penalty(self):
        """
        Returns (position_error_m, path_deviation_m) averaged over active
        vehicles that have a real counterpart.

        position_error_m  distance to the real vehicle at the same time
                          (nearest tracked point within 0.2 s). Only counted
                          while the real vehicle is being tracked.
        path_deviation_m  distance to the nearest point of the real path
                          (shape only, ignores timing).
        """
        pos_err, path_dev, n_pos, n_path = 0.0, 0.0, 0, 0
        for vid in self.conn.vehicle.getIDList():
            ref = self.real_trajectories.get(vid)
            if ref is None:
                continue
            depart, real = ref
            s = np.array(self.conn.vehicle.getPosition(vid))
            path_dev += float(np.min(np.linalg.norm(real - s, axis=1)))
            n_path += 1
            k = self.real_index(vid, self.curr_time)
            if k is not None:
                pos_err += float(np.linalg.norm(real[k] - s))
                n_pos += 1
        return (pos_err / n_pos if n_pos else 0.0,
                path_dev / n_path if n_path else 0.0)

    def _tick_metrics(self, m):
        """CO2 in grams and safety events, accumulated per tick."""
        for v in self.conn.vehicle.getIDList():
            m['co2_g'] += self.conn.vehicle.getCO2Emission(v) * self.tick / 1000.0  # mg/s -> g
            if self.conn.vehicle.getAcceleration(v) < -4.5:
                m['hard_brakes'] += 1
            leader = self.conn.vehicle.getLeader(v, 100.0)
            if leader is not None:
                lid, gap = leader
                dv = self.conn.vehicle.getSpeed(v) - self.conn.vehicle.getSpeed(lid)
                if dv > 0.1 and gap / dv < 1.5:
                    m['ttc_conflicts'] += 1

    # ------------------------------------------------------------ sync mode
    def sync(self, t=None):
        """
        Synchronize the twin with the video: every simulated car that is
        observed right now is placed at its tracked position and speed.
        Cars that are no longer observed are released to SUMO's driver model,
        and removed once their real car has been gone for `lost_timeout`
        seconds (it left the camera view or the tracker lost it), so ghost
        cars do not block the others.
        t: the time to sync to (the end of the next simulation step, because
        SUMO applies moveToXY during the next step).
        """
        t = self.curr_time if t is None else t
        active = set(self.conn.vehicle.getIDList())
        for vid in active:
            times = self.real_times.get(vid)
            if times is not None and t > times[-1] + self.lost_timeout:
                try:
                    self.conn.vehicle.remove(vid)
                except traci.TraCIException:
                    pass
        active = set(self.conn.vehicle.getIDList())
        now = set()
        for vid in active:
            k = self.real_index(vid, t)
            if k is None:
                continue
            xy = self.real_trajectories[vid][1]
            v = self.real_speed(vid, k)
            angle = -1073741824.0  # INVALID_DOUBLE_VALUE: keep SUMO's angle
            j = min(k + 5, len(xy) - 1)
            d = xy[j] - xy[max(j - 10, 0)]
            if np.linalg.norm(d) > 0.5:
                angle = float(np.degrees(np.arctan2(d[0], d[1])) % 360)
            try:
                # keepRoute=2: place the car exactly, on any lane (the route is
                # adapted if the tracked car is not where its route expects)
                self.conn.vehicle.moveToXY(vid, "", -1, float(xy[k][0]), float(xy[k][1]), angle=angle, keepRoute=2)
                if v is not None:
                    v = min(v, 30.0)
                    self.conn.vehicle.setPreviousSpeed(vid, v)  # current speed, applied now
                    self.conn.vehicle.setSpeed(vid, v)          # hold it while observed
                now.add(vid)
            except traci.TraCIException:
                pass
        for vid in (self._synced - now) & active:
            self.conn.vehicle.setSpeed(vid, -1)  # back to the driver model
        self._synced = now

    def save_state(self, path):
        self.conn.simulation.saveState(path)

    def load_state(self, path):
        self.conn.simulation.loadState(path)
        self.curr_time = self.conn.simulation.getTime()

    def _advance(self, seconds, m):
        end = self.curr_time + seconds
        while self.curr_time < end - 1e-9 and self.curr_time < self.max_steps:
            if self.sync_mode:
                self.sync(self.curr_time + self.tick)
            self.conn.simulationStep()
            self.curr_time = self.conn.simulation.getTime()

            q = self._queues()
            self.queue_log.append(q)
            if self.predictor is not None:
                self.predictor.push(q)
            m['delay'] += float(q.sum()) * self.tick
            pe, pd = self._compute_fidelity_penalty()
            m['fidelity'] += pe * self.tick
            m['path_dev'] += pd * self.tick
            m['arrived'] += self.conn.simulation.getArrivedNumber()
            m['ticks'] += 1
            if self.collect_metrics:
                self._tick_metrics(m)

    # ----------------------------------------------------------- gym methods
    def _get_obs(self):
        q = self._queues()
        phase = np.zeros(4, dtype=np.float32)
        phase[self.current_action] = 1.0
        parts = [q, phase]
        if self.predictor is not None:
            parts.append(self.predictor.predict())
        return np.concatenate(parts).astype(np.float32)

    def set_phase(self, action, m=None):
        """Switch to `action`, inserting a yellow interval if the phase changes."""
        m = m if m is not None else dict(delay=0.0, fidelity=0.0, path_dev=0.0, arrived=0, ticks=0,
                                         co2_g=0.0, hard_brakes=0, ttc_conflicts=0)
        used = 0.0
        if action != self.current_action and self.yellow_time > 0:
            yellow = self._yellow_state(self.green_states[self.current_action], self.green_states[action])
            self.conn.trafficlight.setRedYellowGreenState(self.tls_id, yellow)
            self._advance(self.yellow_time, m)
            used = self.yellow_time
        self.conn.trafficlight.setRedYellowGreenState(self.tls_id, self.green_states[action])
        self.current_action = action
        return used

    def step(self, action):
        m = dict(delay=0.0, fidelity=0.0, path_dev=0.0, arrived=0, ticks=0, co2_g=0.0, hard_brakes=0, ttc_conflicts=0)
        if self.control_signals:
            used = self.set_phase(int(action), m)
            self._advance(max(self.action_step - used, 0.0), m)
        else:
            self._advance(self.action_step, m)

        reward = -(self.w_delay * m['delay']) - (self.w_fidelity * m['fidelity'])
        terminated = bool(self.curr_time >= self.max_steps)
        info = dict(m, **self.insert_stats)
        return self._get_obs(), float(reward), terminated, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        sumo_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._start_sumo(sumo_seed)
        self.curr_time = 0.0
        self._reset_counters()
        self.current_action = 0
        self._synced = set()
        if self.predictor is not None:
            self.predictor.reset()
        if self.control_signals:
            self.conn.trafficlight.setRedYellowGreenState(self.tls_id, self.green_states[0])
        return self._get_obs(), {"sumo_seed": sumo_seed}

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except (traci.TraCIException, traci.FatalTraCIError, OSError):
                pass
            self.conn = None
