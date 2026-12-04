"""
render_demo.py
Side-by-side demo video, built only from the pipeline's own outputs:
  left   the real video with the tracked vehicles from
         outputs/tracks_boxes.json (written by src/vision/extract_tracks.py)
  right  the SUMO digital twin of the same vehicles, drawn in the same frame
         (configs/video_transform.yaml), with live signal states
Every vehicle has the same ID and color on both sides, so each detected car
can be matched to its simulated twin.
  bottom live stats and the accuracy from results/twin_accuracy.json
         (written by src/evaluate_twin.py)
By default observed cars are synchronized to their tracks (as an operational
digital twin is); use --free-run to show the pure simulation.

Usage:
  python src/render_demo.py                   # full video -> outputs/demo.mp4
  python src/render_demo.py --seconds 10      # quick preview
  python src/render_demo.py --model outputs/rl_logs/best_model.zip   # RL signals

Uses ffmpeg (H.264) if installed, otherwise OpenCV.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from collections import deque

import cv2
import numpy as np
import sumolib

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src', 'control'))
from env import SumoDTEnv  # noqa: E402

OUT_FPS = 30
HEADER, FOOTER = 44, 44
BG = (28, 30, 34)
ROAD = (70, 72, 78)
TEXT = (235, 235, 235)
MUTED = (160, 165, 175)
SIG = {'G': (60, 200, 90), 'y': (40, 200, 240), 'r': (60, 60, 230)}


def vid_color(i):
    rng = np.random.default_rng(int(i) * 7919)
    c = rng.integers(90, 255, 3)
    return int(c[0]), int(c[1]), int(c[2])


class VideoOut:
    """H.264 through ffmpeg when it is installed (plays everywhere), otherwise
    OpenCV's MPEG-4 writer."""

    def __init__(self, path, w, h, fps):
        self.ff = None
        if shutil.which('ffmpeg'):
            self.ff = subprocess.Popen([
                'ffmpeg', '-y', '-loglevel', 'error', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                '-s', f'{w}x{h}', '-r', str(fps), '-i', '-',
                '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p',
                '-movflags', '+faststart', path], stdin=subprocess.PIPE)
        else:
            print("ffmpeg not found: writing the video with OpenCV (mp4v)")
            self.cv = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))

    def write(self, frame):
        if self.ff:
            self.ff.stdin.write(frame.tobytes())
        else:
            self.cv.write(frame)

    def close(self):
        if self.ff:
            self.ff.stdin.close()
            self.ff.wait()
        else:
            self.cv.release()


def label(img, text, org, scale=0.55, color=TEXT, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def build_road_layer(env, w, h):
    img = np.full((h, w, 3), BG, np.uint8)
    net = sumolib.net.readNet(env.net_file, withInternal=True)
    lane_px = max(int(3.2 * abs(env._vt[0])), 2)
    for node in net.getNodes():
        if len(node.getShape()) >= 3:
            cv2.fillPoly(img, [env.sumo_to_video(node.getShape()).astype(np.int32)], ROAD)
    for edge in net.getEdges(withInternal=True):
        for lane in edge.getLanes():
            cv2.polylines(img, [env.sumo_to_video(lane.getShape()).astype(np.int32)], False, ROAD, lane_px, cv2.LINE_AA)
    for edge in net.getEdges():
        for lane in edge.getLanes():
            cv2.polylines(img, [env.sumo_to_video(lane.getShape()).astype(np.int32)], False, (95, 98, 105), 1, cv2.LINE_AA)
    return img


def stop_lines(env):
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
    for seg, idx in lines.values():
        s = [state[i] for i in idx]
        c = SIG['G'] if any(ch in 'Gg' for ch in s) else SIG['y'] if 'y' in s else SIG['r']
        cv2.line(img, tuple(seg[0]), tuple(seg[1]), c, 5, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seconds', type=float, default=None)
    ap.add_argument('--model', default=None, help='PPO model zip to control signals (default: observed timing)')
    ap.add_argument('--out', default=os.path.join(base_dir, 'outputs', 'demo.mp4'))
    ap.add_argument('--seed', type=int, default=101)
    ap.add_argument('--free-run', action='store_true',
                    help='do not synchronize twin cars to their tracks (pure simulation after entry)')
    args = ap.parse_args()

    with open(os.path.join(base_dir, 'outputs', 'tracks_boxes.json')) as f:
        tracks = json.load(f)
    for tr in tracks:
        tr['t'] = np.array(tr['t'])
    acc_path = os.path.join(base_dir, 'results', 'twin_accuracy.json')
    acc = json.load(open(acc_path)) if os.path.exists(acc_path) else None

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
    env = SumoDTEnv(control_signals=model is not None,
                    use_predictor=model is not None and model.observation_space.shape[0] == 12,
                    step_length=1.0 / OUT_FPS)
    env.max_steps = duration + 1
    env.reset(seed=args.seed)
    env.sync_mode = model is None and not args.free_run
    roads = build_road_layer(env, W, H)
    lines = stop_lines(env)
    plan = "PPO signals" if model is not None else "observed signal"
    plan += ", synced to tracks" if env.sync_mode else ", free run"

    canvas_w, canvas_h = 2 * W, H + HEADER + FOOTER
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    writer = VideoOut(args.out, canvas_w, canvas_h, OUT_FPS)

    m = {k: 0.0 for k in ('delay', 'fidelity', 'path_dev', 'arrived', 'ticks')}
    trails = {}
    pending, next_decision = None, env.action_step
    frame_idx, out_idx = 0, 0
    half = 0.6 * stride / src_fps
    px_per_m = abs(env._vt[0])

    while True:
        ok, frame = cap.read()
        if not ok or frame_idx / src_fps > duration:
            break
        if frame_idx % stride:
            frame_idx += 1
            continue
        t = frame_idx / src_fps

        # ---- digital twin up to time t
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
        in_twin = set(env.conn.vehicle.getIDList())

        # ---- left: tracked vehicles from the pipeline output
        left = frame.copy()
        n_det, n_matched, n_close = 0, 0, 0
        for tr in tracks:
            times = tr['t']
            if t < times[0] - half or t > times[-1] + half:
                continue
            k = int(np.argmin(np.abs(times - t)))
            if abs(times[k] - t) > half:
                continue
            tw = env.twin_of(f"v_{tr['id']}")
            num = tw.split('_')[1]
            x1, y1, x2, y2 = map(int, tr['box'][k])
            c = vid_color(num)
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            trails.setdefault(tr['id'], deque(maxlen=40)).append((cx, cy))
            pts = np.array(trails[tr['id']], np.int32)
            if len(pts) > 1:
                cv2.polylines(left, [pts], False, c, 2, cv2.LINE_AA)
            n_det += 1
            simulated = tw in in_twin
            cv2.rectangle(left, (x1, y1), (x2, y2), c, 2 if simulated else 1, cv2.LINE_AA)
            label(left, num, (x1, max(y1 - 3, 10)), 0.38, c)
            if simulated:
                n_matched += 1
                pos = env.sumo_to_video([env.conn.vehicle.getPosition(tw)])[0]
                if np.hypot(pos[0] - cx, pos[1] - cy) <= 10 * px_per_m:
                    n_close += 1

        # ---- right: twin, same ids and colors
        right = roads.copy()
        draw_signals(right, env, lines)
        for vid in in_twin:
            xy = env.sumo_to_video([env.conn.vehicle.getPosition(vid)])[0]
            box = cv2.boxPoints(((float(xy[0]), float(xy[1])), (1.9 * px_per_m, 4.8 * px_per_m),
                                 float(env.conn.vehicle.getAngle(vid)))).astype(np.int32)
            num = vid.split('_')[1]
            c = vid_color(num)
            cv2.fillPoly(right, [box], c, cv2.LINE_AA)
            cv2.polylines(right, [box], True, (20, 20, 20), 1, cv2.LINE_AA)
            label(right, num, (int(xy[0]) + 8, int(xy[1]) - 6), 0.33, c)

        # ---- compose
        canvas = np.full((canvas_h, canvas_w, 3), BG, np.uint8)
        canvas[HEADER:HEADER + H, :W] = left
        canvas[HEADER:HEADER + H, W:] = right
        cv2.line(canvas, (W, HEADER), (W, HEADER + H), (90, 90, 90), 2)
        label(canvas, "REAL  |  YOLOv8 + ByteTrack tracks", (14, 29), 0.65, TEXT, 2)
        label(canvas, f"DIGITAL TWIN  |  SUMO, {plan}", (W + 14, 29), 0.65, TEXT, 2)
        label(canvas, "same ID + color = same vehicle", (2 * W - 250, 29), 0.42, MUTED)

        y = HEADER + H + 29
        label(canvas, f"t = {t:5.1f} s", (14, y))
        label(canvas, f"tracked now: {n_det}", (150, y))
        label(canvas, f"simulated: {n_matched}/{n_det}", (330, y))
        label(canvas, f"twin within 10 m: {n_close}/{n_matched}", (540, y), color=MUTED)
        q = env._queues()
        label(canvas, f"twin cars: {len(in_twin):3d}", (W + 14, y))
        label(canvas, f"queues N {int(q[0])} S {int(q[1])} E {int(q[2])} W {int(q[3])}", (W + 160, y))
        if acc:
            f3 = acc['forecast']['3s']['twin']
            label(canvas, f"3 s forecast: {f3['within_10m_pct']}% within 10 m", (W + 470, y), 0.5, MUTED)

        writer.write(canvas)
        out_idx += 1
        if out_idx % 300 == 0:
            print(f"  {t:5.1f} s rendered", flush=True)
        frame_idx += 1

    writer.close()
    env.close()
    print(f"Saved {args.out} ({out_idx} frames, {out_idx / OUT_FPS:.1f} s)")


if __name__ == "__main__":
    main()
