"""
env.py
Gymnasium environment for SUMO Digital-Twin-in-the-Loop RL signal control.

Reward per action step:
    reward = -(w_delay * delay_veh_s) - (w_fidelity * path_deviation)

delay_veh_s     Sum over simulation ticks of halting vehicles on the four
                approaches, times the tick length (vehicle-seconds).
path_deviation  Mean distance between each simulated vehicle and the nearest
                point of its real video path, in a shared normalized frame.
                See _compute_fidelity_penalty for the known limits.

Observation (float32):
    [q_N, q_S, q_E, q_W]                 halting vehicles per approach
    [phase_0 .. phase_3]                 one-hot of the active green phase
    [p_N, p_S, p_E, p_W] (optional)      predicted queues from the trained
                                         LSTM predictor (see predictor.py)
"""

import itertools
import json
import os
import sys
import tempfile

import gymnasium as gym
import numpy as np
import traci
import yaml
from gymnasium import spaces

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(base_dir, 'src'))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from predictor import QueuePredictor  # noqa: E402

APPROACHES = ['N', 'S', 'E', 'W']
TLS_ID = "clusterJ1_J2_J4_J6"

# Green phases taken from the signal program in configs/version.net.xml.
# Action i selects GREEN_PHASE_INDEX[i] of that program.
GREEN_PHASE_INDEX = {
    0: 0,  # North-South through
    1: 6,  # East-West through
    2: 3,  # North-South left
    3: 9,  # East-West left
}
PHASE_NAMES = {
    0: "North-South Green",
    1: "East-West Green",
    2: "North-South Left Turn",
    3: "East-West Left Turn",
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
                 control_signals=True, collect_metrics=False, use_predictor=None):
        """
        config_path      YAML with an `environment` section (and optional
                         `environment_baseline` and `predictor` sections).
        env_key          Which section to read, e.g. 'environment_baseline'.
        w_fidelity       Optional override of the fidelity weight (ablation).
        control_signals  False runs SUMO's own fixed-time program from the
                         network file and ignores actions (baseline).
        collect_metrics  True adds CO2 and safety counts to `info` (slower).
        use_predictor    Override predictor.enabled from the config.
        """
        super().__init__()

        self.config, predictor_cfg = load_env_config(config_path, env_key)
        self.max_steps = float(self.config.get('max_steps', 60))
        self.action_step = float(self.config.get('action_step', 5.0))
        self.yellow_time = float(self.config.get('yellow_time', 3.0))
        self.w_delay = float(self.config.get('w_delay', 1.0))
        self.w_fidelity = float(self.config.get('w_fidelity', 5.0) if w_fidelity is None else w_fidelity)
        self.control_signals = control_signals
        self.collect_metrics = collect_metrics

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

        # Real (video) trajectories, the digital twin reference.
        data_path = os.path.join(base_dir, 'outputs', 'traffic_data.json')
        with open(data_path, 'r') as f:
            self.traffic_data = sorted(json.load(f), key=lambda x: x['depart'])
        self.total_data = len(self.traffic_data)

        self.real_trajectories = {}
        all_pts = []
        for veh in self.traffic_data:
            pos = np.array(veh['positions'], dtype=float)
            if len(pos) == 0:
                continue
            pos = pos[:, -2:]  # drop time column if present
            self.real_trajectories[f"v_{veh['id']}"] = pos
            all_pts.append(pos)
        all_pts = np.concatenate(all_pts)
        # Video frame is normalized with the bounding box of all observed
        # positions (not a hard-coded frame size).
        self.video_min = all_pts.min(axis=0)
        self.video_range = np.maximum(all_pts.max(axis=0) - self.video_min, 1e-6)
        self.real_norm = {vid: self._norm_video(p) for vid, p in self.real_trajectories.items()}

        # Calibrated car-following parameters.
        params_path = os.path.join(base_dir, 'outputs', 'best_params.json')
        if os.path.exists(params_path):
            with open(params_path, 'r') as f:
                self.car_params = json.load(f)
        else:
            self.car_params = {"accel": 3.0, "decel": 4.5, "sigma": 0.5, "minGap": 2.5, "tau": 1.0}

        self.edges = {
            'north': {'in': 'N', 'out': 'NN'},
            'south': {'in': 'S', 'out': 'SS'},
            'east': {'in': 'E', 'out': 'EE'},
            'west': {'in': 'W', 'out': 'WW'},
        }

        self.label = f"dt_{os.getpid()}_{next(_label_counter)}"
        self.conn = None
        self._tmp_dir = tempfile.mkdtemp(prefix="sumo_dt_")
        self.route_file = os.path.join(self._tmp_dir, 'vtypes.rou.xml')
        self._write_vtype_file()

        self.green_states = None
        self.current_action = 0
        self.curr_time = 0.0
        self.data_idx = 0
        self.failed_insertions = 0
        self.queue_log = []

    # ------------------------------------------------------------------ setup
    def _norm_video(self, pts):
        """Pixels -> [0,1]^2. Image y points down, SUMO y points up, so flip y."""
        n = (pts - self.video_min) / self.video_range
        n[:, 1] = 1.0 - n[:, 1]
        return n

    def _write_vtype_file(self):
        p = self.car_params
        with open(self.route_file, "w") as f:
            f.write('<routes>\n')
            f.write(f'    <vType id="car" accel="{p.get("accel", 3.0)}" decel="{p.get("decel", 4.5)}" '
                    f'sigma="{p.get("sigma", 0.5)}" minGap="{p.get("minGap", 2.5)}" '
                    f'tau="{p.get("tau", 1.0)}" length="5" maxSpeed="70"/>\n')
            f.write('    <vType id="static_car" accel="1.0" decel="2.0" length="5" color="1,0,0"/>\n')
            f.write('</routes>\n')

    def _start_sumo(self, sumo_seed):
        net_file = os.path.join(base_dir, 'configs', 'version.net.xml')
        args = [
            "-n", net_file, "-r", self.route_file,
            "--no-warnings", "--no-step-log", "--seed", str(sumo_seed),
        ]
        if self.conn is None:
            traci.start(["sumo"] + args, label=self.label)
            self.conn = traci.getConnection(self.label)
        else:
            # Reload the simulation in the running SUMO process (much faster
            # than starting a new process every episode).
            self.conn.load(args)

        logic = self.conn.trafficlight.getAllProgramLogics(TLS_ID)[0]
        self.green_states = {a: logic.phases[i].state for a, i in GREEN_PHASE_INDEX.items()}
        b = self.conn.simulation.getNetBoundary()
        self.net_min = np.array(b[0], dtype=float)
        self.net_range = np.maximum(np.array(b[1], dtype=float) - self.net_min, 1e-6)
        self.tick = self.conn.simulation.getDeltaT()

    # --------------------------------------------------------------- signals
    @staticmethod
    def _yellow_state(cur, nxt):
        """Links green now and red next turn yellow; everything else holds."""
        return "".join('y' if c in 'Gg' and n not in 'Gg' else c for c, n in zip(cur, nxt))

    # --------------------------------------------------------------- traffic
    def _inject_vehicles(self):
        while self.data_idx < self.total_data and self.traffic_data[self.data_idx]['depart'] <= self.curr_time:
            event = self.traffic_data[self.data_idx]
            self.data_idx += 1
            origin, dest = event['origin'], event['dest']
            if origin not in self.edges or dest not in self.edges:
                continue
            veh_id, route_id = f"v_{event['id']}", f"r_{event['id']}"
            try:
                route = self.conn.simulation.findRoute(self.edges[origin]['in'], self.edges[dest]['out'])
                if not route.edges:
                    self.failed_insertions += 1
                    continue
                self.conn.route.add(route_id, route.edges)
                vtype = "static_car" if event.get('is_static') else "car"
                lane = max(int(event.get('origin_lane', 1)), 1)
                self.conn.vehicle.add(veh_id, route_id, typeID=vtype, departLane=str(lane), departPos="0")
            except traci.TraCIException:
                self.failed_insertions += 1

    def _queues(self):
        return np.array([self.conn.edge.getLastStepHaltingNumber(e) for e in APPROACHES], dtype=np.float32)

    def _compute_fidelity_penalty(self):
        """
        Mean distance between each active simulated vehicle and the nearest
        point on its real video path, both mapped to [0,1]^2.

        Known limits (see README):
          * The mapping is an axis-aligned bounding-box fit, not a calibrated
            homography, so it is only approximately the same frame.
          * Nearest-point matching measures path shape, not timing.
        """
        total, count = 0.0, 0
        for vid in self.conn.vehicle.getIDList():
            real = self.real_norm.get(vid)
            if real is None:
                continue
            s = (np.array(self.conn.vehicle.getPosition(vid)) - self.net_min) / self.net_range
            total += float(np.min(np.linalg.norm(real - s, axis=1)))
            count += 1
        return total / count if count else 0.0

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

    def _advance(self, seconds, m):
        end = self.curr_time + seconds
        while self.curr_time < end - 1e-9 and self.curr_time < self.max_steps:
            self._inject_vehicles()
            self.conn.simulationStep()
            self.curr_time = self.conn.simulation.getTime()

            q = self._queues()
            self.queue_log.append(q)
            if self.predictor is not None:
                self.predictor.push(q)
            m['delay'] += float(q.sum()) * self.tick
            m['fidelity'] += self._compute_fidelity_penalty()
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

    def step(self, action):
        m = dict(delay=0.0, fidelity=0.0, arrived=0, ticks=0, co2_g=0.0, hard_brakes=0, ttc_conflicts=0)

        if self.control_signals:
            action = int(action)
            green_time = self.action_step
            if action != self.current_action and self.yellow_time > 0:
                yellow = self._yellow_state(self.green_states[self.current_action], self.green_states[action])
                self.conn.trafficlight.setRedYellowGreenState(TLS_ID, yellow)
                self._advance(self.yellow_time, m)
                green_time = max(self.action_step - self.yellow_time, 0.0)
            self.conn.trafficlight.setRedYellowGreenState(TLS_ID, self.green_states[action])
            self.current_action = action
            self._advance(green_time, m)
        else:
            self._advance(self.action_step, m)

        reward = -(self.w_delay * m['delay']) - (self.w_fidelity * m['fidelity'])
        terminated = bool(self.curr_time >= self.max_steps)
        info = dict(m, failed_insertions=self.failed_insertions)
        return self._get_obs(), float(reward), terminated, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        sumo_seed = int(self.np_random.integers(0, 2**31 - 1))
        self._start_sumo(sumo_seed)

        self.curr_time = 0.0
        self.data_idx = 0
        self.failed_insertions = 0
        self.current_action = 0
        self.queue_log = []
        if self.predictor is not None:
            self.predictor.reset()
        if self.control_signals:
            self.conn.trafficlight.setRedYellowGreenState(TLS_ID, self.green_states[0])
        return self._get_obs(), {"sumo_seed": sumo_seed}

    def close(self):
        if self.conn is not None:
            try:
                self.conn.close()
            except (traci.TraCIException, traci.FatalTraCIError, OSError):
                pass
            self.conn = None
