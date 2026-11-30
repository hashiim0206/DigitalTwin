"""
render_demo.py
Side-by-side demo video:
  left   real video with YOLOv8 detections and tracking trails
  right  SUMO digital twin replay of the same vehicles, drawn in the same
         frame using configs/video_transform.yaml, with live signal states
  bottom live stats (time, detections, simulated vehicles, queues, error)

Usage:
  python src/render_demo.py                   # full video -> outputs/demo.mp4
  python src/render_demo.py --seconds 10      # quick preview
  python src/render_demo.py --model outputs/rl_logs/best_model.zip   # RL signals

Requires ffmpeg on PATH.
"""

import argparse
import os
import subprocess
import sys
from collections import defaultdict, deque

import cv2
import numpy as np
import sumolib

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src', 'control'))
from env import SumoDTEnv  # noqa: E402
sys.path.append(os.path.join(base_dir, 'src', 'vision'))
from extract_tracks import VEHICLE_CLASSES, road_mask  # noqa: E402

OUT_FPS = 30
HEADER, FOOTER = 44, 44

BG = (28, 30, 34)
ROAD = (70, 72, 78)
TEXT = (235, 235, 235)
MUTED = (160, 165, 175)
SIG = {'G': (60, 200, 90), 'y': (40, 200, 240), 'r': (60, 60, 230)}


def track_color(i):
    rng = np.random.default_rng(int(i) * 7919)
    c = rng.integers(80, 255, 3)
    return int(c[0]), int(c[1]), int(c[2])


def build_road_layer(env, w, h):
    """Static background: lanes and junction drawn in video pixel space."""
    img = np.full((h, w, 3), BG, np.uint8)
    net = sumolib.net.readNet(env.net_file, withInternal=True)
    lane_px = max(int(3.2 * abs(env._vt[0])), 2)
    for node in net.getNodes():
        shape = node.getShape()
        if len(shape) >= 3:
            cv2.fillPoly(img, [env.sumo_to_video(shape).astype(np.int32)], ROAD)
    for edge in net.getEdges(withInternal=True):
        for lane in edge.getLanes():
            pts = env.sumo_to_video(lane.getShape()).astype(np.int32)
            cv2.polylines(img, [pts], False, ROAD, lane_px, cv2.LINE_AA)
    for edge in net.getEdges():  # lane separators on normal edges only
        for lane in edge.getLanes():
            pts = env.sumo_to_video(lane.getShape()).astype(np.int32)
            cv2.polylines(img, [pts], False, (95, 98, 105), 1, cv2.LINE_AA)
    return img


def stop_lines(env):
    """Stop-line segment and controlled link indices for each approach."""
    links = env.conn.trafficlight.getControlledLinks(env.tls_id)
    out = {}
    for a in ['N', 'S', 'E', 'W']:
        idx = [i for i, l in enumerate(links) if l and l[0][0].rsplit('_', 1)[0] == a]
        n = env.conn.edge.getLaneNumber(a)
        ends = [env.conn.lane.getShape(f"{a}_{k}")[-1] for k in (0, n - 1)]
        out[a] = (env.sumo_to_video(ends).astype(np.int32), idx)
    return out


def draw_signals(img, env, lines):
    state = env.conn.trafficlight.getRedYellowGreenState(env.tls_id)
    for a, (seg, idx) in lines.items():
        s = [state[i] for i in idx]
        c = SIG['G'] if any(ch in 'Gg' for ch in s) else SIG['y'] if 'y' in s else SIG['r']
        cv2.line(img, tuple(seg[0]), tuple(seg[1]), c, 5, cv2.LINE_AA)


def draw_vehicles(img, env):
    s = abs(env._vt[0])
    for vid in env.conn.vehicle.getIDList():
        xy = env.sumo_to_video([env.conn.vehicle.getPosition(vid)])[0]
        ang = env.conn.vehicle.getAngle(vid)
        speed = env.conn.vehicle.getSpeed(vid)
        color = (60, 200, 90) if speed > 2 else (60, 90, 235)
        box = cv2.boxPoints(((float(xy[0]), float(xy[1])), (1.9 * s, 4.8 * s), float(ang)))
        cv2.fillPoly(img, [box.astype(np.int32)], color, cv2.LINE_AA)
        cv2.polylines(img, [box.astype(np.int32)], True, (20, 20, 20), 1, cv2.LINE_AA)


def label(img, text, org, scale=0.55, color=TEXT, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=None)
    ap.add_argument('--model', default=None, help='PPO model zip to control signals (default: fixed-time)')
    ap.add_argument('--out', default=os.path.join(base_dir, 'outputs', 'demo.mp4'))
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()

    from ultralytics import YOLO
    yolo = YOLO(os.path.join(base_dir, 'models', 'yolov8n.pt'))

    cap = cv2.VideoCapture(os.path.join(base_dir, 'data', 'input.mp4'))
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_src = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(int(round(src_fps / OUT_FPS)), 1)
    duration = n_src / src_fps if args.seconds is None else min(args.seconds, n_src / src_fps)

    model = None
    if args.model:
        from stable_baselines3 import PPO
        model = PPO.load(args.model)
    env = SumoDTEnv(control_signals=model is not None, use_predictor=model is not None and
                    model.observation_space.shape[0] == 12, step_length=1.0 / OUT_FPS)
    env.max_steps = duration + 1
    obs, _ = env.reset(seed=args.seed)
    roads = build_road_layer(env, W, H)
    lines = stop_lines(env)
    plan = "PPO agent signals" if model is not None else "signal timing observed in video"
    mask = road_mask((H, W))
    tracker = os.path.join(base_dir, 'configs', 'bytetrack_aerial.yaml')
    pending = None  # (time, action) for a green after yellow

    canvas_w, canvas_h = 2 * W, H + HEADER + FOOTER
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    ff = subprocess.Popen([
        'ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
        '-s', f'{canvas_w}x{canvas_h}', '-r', str(OUT_FPS), '-i', '-',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
        '-movflags', '+faststart', args.out], stdin=subprocess.PIPE)

    trails = defaultdict(lambda: deque(maxlen=40))
    seen_ids = set()
    m = defaultdict(float)
    next_decision = env.action_step
    frame_idx, out_idx = 0, 0
    err_hist = deque(maxlen=OUT_FPS)

    while True:
        ok, frame = cap.read()
        if not ok or frame_idx / src_fps > duration:
            break
        if frame_idx % stride:
            frame_idx += 1
            continue
        t = frame_idx / src_fps

        # ---- left: detection and tracking
        res = yolo.track(frame, persist=True, conf=0.2, iou=0.5, classes=VEHICLE_CLASSES,
                         tracker=tracker, verbose=False)[0]
        left = frame.copy()
        n_det = 0
        if res.boxes is not None and res.boxes.id is not None:
            for (x1, y1, x2, y2), tid in zip(res.boxes.xyxy.cpu().numpy().astype(int),
                                             res.boxes.id.cpu().numpy().astype(int)):
                if not mask[min((y1 + y2) // 2, H - 1), min((x1 + x2) // 2, W - 1)]:
                    continue
                n_det += 1
                seen_ids.add(int(tid))
                c = track_color(tid)
                trails[tid].append(((x1 + x2) // 2, (y1 + y2) // 2))
                pts = np.array(trails[tid], np.int32)
                if len(pts) > 1:
                    cv2.polylines(left, [pts], False, c, 2, cv2.LINE_AA)
                cv2.rectangle(left, (x1, y1), (x2, y2), c, 2, cv2.LINE_AA)
                label(left, str(tid), (x1, max(y1 - 3, 10)), 0.38, c, 1)

        # ---- right: digital twin
        while env.curr_time < t - 1e-9:
            if model is not None:
                if pending and env.curr_time >= pending[0] - 1e-9:
                    env.conn.trafficlight.setRedYellowGreenState(env.tls_id, env.green_states[pending[1]])
                    env.current_action, pending = pending[1], None
                if env.curr_time >= next_decision - 1e-9:
                    action = int(model.predict(env._get_obs(), deterministic=True)[0])
                    if action != env.current_action and pending is None:
                        env.conn.trafficlight.setRedYellowGreenState(env.tls_id, env._yellow_state(
                            env.green_states[env.current_action], env.green_states[action]))
                        pending = (env.curr_time + env.yellow_time, action)
                    next_decision += env.action_step
            env._advance(env.step_length, m)
        right = roads.copy()
        draw_signals(right, env, lines)
        draw_vehicles(right, env)
        pe, _ = env._compute_fidelity_penalty()
        if pe > 0:
            err_hist.append(pe)

        # ---- compose
        canvas = np.full((canvas_h, canvas_w, 3), BG, np.uint8)
        canvas[HEADER:HEADER + H, :W] = left
        canvas[HEADER:HEADER + H, W:] = right
        cv2.line(canvas, (W, HEADER), (W, HEADER + H), (90, 90, 90), 2)
        label(canvas, "REAL  |  YOLOv8 detection + tracking", (14, 29), 0.65, TEXT, 2)
        label(canvas, f"DIGITAL TWIN  |  SUMO, {plan}", (W + 14, 29), 0.65, TEXT, 2)

        q = env._queues()
        y = HEADER + H + 29
        label(canvas, f"t = {t:5.1f} s", (14, y))
        label(canvas, f"vehicles detected: {n_det:3d}", (150, y))
        label(canvas, f"unique tracks: {len(seen_ids):4d}", (400, y), color=MUTED)
        label(canvas, f"simulated: {len(env.conn.vehicle.getIDList()):3d}", (W + 14, y))
        label(canvas, f"queues N {int(q[0])}  S {int(q[1])}  E {int(q[2])}  W {int(q[3])}", (W + 190, y))
        if err_hist:
            label(canvas, f"position error vs video: {np.mean(err_hist):4.1f} m", (W + 520, y), color=MUTED)
        # legend
        for i, (txt, c) in enumerate([("moving", (60, 200, 90)), ("stopped", (60, 90, 235))]):
            x = 2 * W - 180 + i * 88
            cv2.rectangle(canvas, (x, 16), (x + 12, 28), c, -1)
            label(canvas, txt, (x + 16, 28), 0.45, MUTED)

        ff.stdin.write(canvas.tobytes())
        out_idx += 1
        if out_idx % 150 == 0:
            print(f"  {t:5.1f} s rendered", flush=True)
        frame_idx += 1

    ff.stdin.close()
    ff.wait()
    env.close()
    print(f"Saved {args.out} ({out_idx} frames, {out_idx / OUT_FPS:.1f} s)")


if __name__ == "__main__":
    main()
