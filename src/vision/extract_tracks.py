"""
extract_tracks.py
Extracts vehicle trajectories from the drone video for the digital twin.

Pipeline
  1. Detection on every 2nd frame (VehicleDetector): YOLOv8 on the frame and
     on the frame rotated 90 degrees, plus background subtraction for moving
     cars, fused and kept only on the road surface.
  2. ByteTrack with settings for aerial video (configs/bytetrack_aerial.yaml).
  3. Kalman-free smoothing: a short moving average on each track.
  4. Fragment stitching: when a track ends and another starts shortly after
     where the first one was heading, they are joined into one vehicle.
  5. Origin and destination from the network geometry: the road a vehicle
     is first and last seen on, or its heading if it is first seen inside
     the junction.

Every point keeps its real timestamp, so the simulation can be compared
with the video at the same moment.

Output: outputs/traffic_data.json, outputs/tracks_boxes.json (detection
boxes for the demo video) and results/vision_metrics.json.

Usage: python src/vision/extract_tracks.py
"""

import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np
import sumolib
import torch
import torchvision
import yaml

base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.append(os.path.join(base_dir, 'src', 'control'))

# COCO classes kept: car, motorcycle, bus, truck, and "traffic light".
# From directly above, cars pointing north/south are often labeled
# "traffic light" by the COCO model, so that class is kept too. Detections
# are only kept on the road surface (road_mask), which removes false hits.
VEHICLE_CLASSES = [2, 3, 5, 7, 9]
STRIDE = 2                 # process every 2nd frame (60 fps video -> 30 fps)
YOLO_CONF = 0.1            # low threshold; the road mask removes false hits
MOTION_SCORE = 0.35        # confidence given to background-subtraction boxes
MIN_SECONDS = 0.5          # drop tracks shorter than this
STITCH_GAP_S = 2.5         # max time gap to join fragments
STITCH_DIST_M = 6.0        # max distance between prediction and next start
STATIC_M = 2.0             # total movement below this = standing (queued)
# Second pass for tracks that start inside the junction (the detector often
# loses cars while they cross): wider gap and distance, same direction.
JUNCTION_GAP_S = 3.0
JUNCTION_DIST_M = 12.0
# Third pass for queued cars that get a new ID after the tracker loses them
STANDING_GAP_S = 6.0
STANDING_DIST_M = 3.0
# Fourth pass for cars lost while crossing the junction (about 45 m wide)
CROSS_GAP_S = 4.0
CROSS_DIST_M = 15.0


def load_transform():
    with open(os.path.join(base_dir, 'configs', 'video_transform.yaml')) as f:
        vt = yaml.safe_load(f)
    t = vt['transform']
    return vt, lambda px: np.c_[(px[:, 0] - t['ox']) / t['sx'], (px[:, 1] - t['oy']) / t['sy']]


def road_mask(shape_hw):
    """Binary mask of the road surface in video pixels, drawn from the network."""
    from env import DEFAULT_NET
    with open(os.path.join(base_dir, 'configs', 'video_transform.yaml')) as f:
        t = yaml.safe_load(f)['transform']
    P = lambda pts: np.c_[t['sx'] * np.array(pts)[:, 0] + t['ox'],
                          t['sy'] * np.array(pts)[:, 1] + t['oy']].astype(np.int32)
    mask = np.zeros(shape_hw, np.uint8)
    net = sumolib.net.readNet(os.path.join(base_dir, DEFAULT_NET), withInternal=True)
    for node in net.getNodes():
        if len(node.getShape()) >= 3:
            cv2.fillPoly(mask, [P(node.getShape())], 255)
    for e in net.getEdges(withInternal=True):
        for lane in e.getLanes():
            cv2.polylines(mask, [P(lane.getShape())], False, 255, int(4.0 * abs(t['sx'])))
    return mask


class Detections:
    """Minimal detection container accepted by ultralytics' BYTETracker."""

    def __init__(self, xyxy, conf):
        self.xyxy = np.asarray(xyxy, dtype=np.float32).reshape(-1, 4)
        self.conf = np.asarray(conf, dtype=np.float32)
        self.cls = np.zeros(len(self.conf), dtype=np.float32)
        x1, y1, x2, y2 = self.xyxy.T
        self.xywh = np.c_[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1].astype(np.float32)

    def __len__(self):
        return len(self.conf)

    def __getitem__(self, idx):
        return Detections(self.xyxy[idx], self.conf[idx])


class VehicleDetector:
    """
    Three detectors fused per frame, all limited to the road surface:
      1. YOLOv8 on the frame (finds most horizontal / east-west cars)
      2. YOLOv8 on the frame rotated 90 degrees (north-south cars become
         horizontal, which the COCO model detects much better)
      3. Background subtraction (the drone is stationary, so moving cars
         show up as foreground blobs, including the white and turning cars
         the model misses)
    Overlapping boxes are merged (class-agnostic NMS, then removal of boxes
    lying mostly inside another box).
    """

    def __init__(self, model, mask, conf=YOLO_CONF):
        self.model, self.mask, self.conf = model, mask, conf
        self.H, self.W = mask.shape
        self.bg = cv2.createBackgroundSubtractorMOG2(history=240, varThreshold=40, detectShadows=True)
        self.k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self.k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
        self.counts = defaultdict(int)

    def _yolo(self, frame, rotate):
        img = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE) if rotate else frame
        r = self.model.predict(img, conf=self.conf, classes=VEHICLE_CLASSES, agnostic_nms=True, verbose=False)[0]
        b = r.boxes.xyxy.cpu().numpy()
        if rotate:  # rotated (x', y') -> original (x = y', y = H - 1 - x')
            b = np.c_[b[:, 1], self.H - 1 - b[:, 2], b[:, 3], self.H - 1 - b[:, 0]]
        return b, r.boxes.conf.cpu().numpy()

    def _motion(self, frame):
        fg = self.bg.apply(frame)
        fg = ((fg == 255).astype(np.uint8) * 255) & self.mask  # 127 = shadow
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, self.k_open)
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, self.k_close)
        n, _, st, _ = cv2.connectedComponentsWithStats(fg)
        boxes = [[x, y, x + w, y + h] for x, y, w, h, a in st[1:] if 150 < a < 2500 and max(w, h) < 80]
        return np.array(boxes, dtype=np.float32).reshape(-1, 4), np.full(len(boxes), MOTION_SCORE, np.float32)

    def __call__(self, frame, warmup=False):
        motion = self._motion(frame)
        if warmup:
            return Detections(np.zeros((0, 4)), np.zeros(0))
        parts = {'yolo': self._yolo(frame, False), 'yolo_rot90': self._yolo(frame, True), 'motion': motion}
        b = np.concatenate([p[0] for p in parts.values()])
        sc = np.concatenate([p[1] for p in parts.values()])
        src = np.concatenate([[k] * len(p[1]) for k, p in parts.items()]) if len(b) else np.array([])
        if not len(b):
            return Detections(b, sc)
        cx = ((b[:, 0] + b[:, 2]) / 2).astype(int).clip(0, self.W - 1)
        cy = ((b[:, 1] + b[:, 3]) / 2).astype(int).clip(0, self.H - 1)
        on = self.mask[cy, cx] > 0
        b, sc, src = b[on], sc[on], src[on]
        keep = torchvision.ops.nms(torch.tensor(b), torch.tensor(sc), 0.3).numpy()
        b, sc, src = b[keep], sc[keep], src[keep]
        # drop boxes that lie mostly inside a larger kept box
        area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        drop = np.zeros(len(b), bool)
        for i in range(len(b)):
            for j in range(len(b)):
                if i != j and not drop[j] and area[j] > area[i]:
                    iw = max(0, min(b[i, 2], b[j, 2]) - max(b[i, 0], b[j, 0]))
                    ih = max(0, min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1]))
                    if iw * ih > 0.6 * area[i]:
                        drop[i] = True
                        break
        b, sc, src = b[~drop], sc[~drop], src[~drop]
        for k in src:
            self.counts[k] += 1
        return Detections(b, sc)


def detect_and_track(video_path):
    from ultralytics import YOLO
    from ultralytics.trackers.byte_tracker import BYTETracker
    from ultralytics.utils import IterableSimpleNamespace, YAML
    model = YOLO(os.path.join(base_dir, 'models', 'yolov8n.pt'))
    cfg = IterableSimpleNamespace(**YAML.load(os.path.join(base_dir, 'configs', 'bytetrack_aerial.yaml')))
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    mask = road_mask((int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
    detector = VehicleDetector(model, mask)
    tracker = BYTETracker(cfg)

    # warm up the background model on the first second of video
    for _ in range(int(fps)):
        ok, frame = cap.read()
        if ok:
            detector(frame, warmup=True)
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    tracks = defaultdict(lambda: {'t': [], 'px': [], 'conf': [], 'box': []})
    frame_idx, dets_per_frame, tracked_per_frame = 0, [], []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_idx % STRIDE == 0:
            dets = detector(frame)
            out = tracker.update(dets, frame)
            dets_per_frame.append(len(dets))
            tracked_per_frame.append(len(out))
            for x1, y1, x2, y2, tid, c, *_ in out:
                tid = int(tid)
                tracks[tid]['t'].append(frame_idx / fps)
                tracks[tid]['px'].append((float((x1 + x2) / 2), float((y1 + y2) / 2)))
                tracks[tid]['conf'].append(float(c))
                tracks[tid]['box'].append([round(float(v), 1) for v in (x1, y1, x2, y2)])
            if frame_idx % 600 == 0:
                print(f"  frame {frame_idx}: {len(dets)} detections, {len(out)} tracked", flush=True)
        frame_idx += 1
    print("  detections by source:", dict(detector.counts))
    return dict(tracks), fps, tracked_per_frame, dets_per_frame, dict(detector.counts)


def smooth(xy, k=5):
    if len(xy) < k:
        return xy
    pad = np.pad(xy, ((k // 2, k // 2), (0, 0)), mode='edge')
    ker = np.ones(k) / k
    return np.c_[np.convolve(pad[:, 0], ker, 'valid'), np.convolve(pad[:, 1], ker, 'valid')]


def stitch(tracks, max_gap=STITCH_GAP_S, max_dist=STITCH_DIST_M, only_starts_in=None, standing=False,
           min_cos=0.5, only_ends_in=None):
    """
    Greedy join of fragments: end of A -> start of B, by predicted position.
    only_starts_in: optional function(point) -> bool; if given, only tracks B
    whose start satisfies it are joined, and A and B must move in a similar
    direction.
    standing: only join when A ends standing still (queued car re-detected).
    min_cos: minimum cosine between A's and B's directions (lower for turns).
    only_ends_in: optional function(point) -> bool for where A must end.
    """
    items = sorted(tracks.items(), key=lambda kv: kv[1]['t'][0])
    merged = {tid: {'t': list(d['t']), 'm': list(map(tuple, d['m'])), 'box': list(d['box']),
                    'parts': list(d.get('parts', [tid]))} for tid, d in items}
    joins = 0
    changed = True
    while changed:
        changed = False
        ends = sorted(merged.items(), key=lambda kv: kv[1]['t'][-1])
        for a_id, a in ends:
            if a_id not in merged:
                continue
            ta, pa = a['t'][-1], np.array(a['m'][-1])
            k = min(len(a['t']) - 1, 10)
            va = (pa - np.array(a['m'][-1 - k])) / max(a['t'][-1] - a['t'][-1 - k], 1e-6) if k else np.zeros(2)
            if standing:
                if np.linalg.norm(va) > 1.0:
                    continue
                va = np.zeros(2)
            if only_ends_in is not None and not only_ends_in(pa):
                continue
            best, best_d = None, max_dist
            for b_id, b in merged.items():
                if b_id == a_id:
                    continue
                gap = b['t'][0] - ta
                if not (0 < gap <= max_gap):
                    continue
                if only_starts_in is not None and not only_starts_in(b['m'][0]):
                    continue
                if not standing:
                    kb = min(len(b['m']) - 1, 10)
                    vb = (np.array(b['m'][kb]) - np.array(b['m'][0])) / max(b['t'][kb] - b['t'][0], 1e-6)
                    if np.linalg.norm(va) > 1 and np.linalg.norm(vb) > 1 and \
                            np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb)) < min_cos:
                        continue  # moving in a different direction
                    if (np.linalg.norm(va) > 3) != (np.linalg.norm(vb) > 3) and gap > 1.0:
                        continue  # one moving, one standing: likely different cars
                d = np.linalg.norm(pa + va * gap - np.array(b['m'][0]))
                if d < best_d:
                    best, best_d = b_id, d
            if best is not None:
                b = merged.pop(best)
                a['t'] += b['t']
                a['m'] += b['m']
                a['box'] += b['box']
                a['parts'] += b['parts']
                joins += 1
                changed = True
    return merged, joins


def merge_duplicates(tracks, dist_m=2.5, share=0.6):
    """
    Merge tracks that are the same car detected twice at the same time
    (e.g. a small "traffic light" box inside a "car" box): two tracks that
    coexist and stay within `dist_m` for at least `share` of their common
    time. The longer track is kept and gains the other's extra points.
    """
    ids = sorted(tracks, key=lambda i: -len(tracks[i]['t']))
    removed, merges = set(), 0
    for i, a_id in enumerate(ids):
        if a_id in removed:
            continue
        a = tracks[a_id]
        ta = np.round(np.array(a['t']), 3)
        for b_id in ids[i + 1:]:
            if b_id in removed:
                continue
            b = tracks[b_id]
            tb = np.round(np.array(b['t']), 3)
            if tb[0] > ta[-1] or tb[-1] < ta[0]:
                continue
            common, ia, ib = np.intersect1d(ta, tb, return_indices=True)
            if len(common) < 3:
                continue
            d = np.linalg.norm(np.array(a['m'])[ia] - np.array(b['m'])[ib], axis=1)
            if np.mean(d <= dist_m) >= share:
                extra = [k for k in range(len(tb)) if tb[k] not in set(common)]
                for k in extra:
                    a['t'].append(b['t'][k]); a['m'].append(b['m'][k]); a['box'].append(b['box'][k])
                order = np.argsort(a['t'])
                a['t'] = [a['t'][k] for k in order]
                a['m'] = [a['m'][k] for k in order]
                a['box'] = [a['box'][k] for k in order]
                ta = np.round(np.array(a['t']), 3)
                removed.add(b_id)
                merges += 1
    return {k: v for k, v in tracks.items() if k not in removed}, merges


def classify_od(net, xy, legs, slip_dest):
    """Origin / destination legs from first and last positions (meters)."""
    edge_leg = {}
    for leg, e in legs.items():
        for eid in (e['start'], e['signal'], e['slip']):
            if eid:
                edge_leg[eid] = ('in', leg)
        for eid in e['out']:
            edge_leg[eid] = ('out', leg)

    def road(p):
        c = [(e, d) for e, d in net.getNeighboringEdges(float(p[0]), float(p[1]), 6.0) if e.getID() in edge_leg]
        return min(c, key=lambda x: x[1])[0].getID() if c else None

    def heading_leg(v, toward):
        # direction of travel -> leg it comes from (toward=False) or goes to
        if np.linalg.norm(v) < 1e-6:
            return None
        ang = np.degrees(np.arctan2(v[1], v[0]))  # 0 = east, 90 = north
        goes = 'east' if -45 <= ang < 45 else 'north' if 45 <= ang < 135 else 'south' if -135 <= ang < -45 else 'west'
        opposite = {'east': 'west', 'west': 'east', 'north': 'south', 'south': 'north'}
        return goes if toward else opposite[goes]

    r0, r1 = road(xy[0]), road(xy[-1])
    k = min(len(xy) - 1, 15)
    v0, v1 = xy[k] - xy[0], xy[-1] - xy[-1 - k]
    origin = edge_leg[r0][1] if r0 and edge_leg[r0][0] == 'in' else heading_leg(v0, toward=False)
    if r1 in slip_dest:
        dest = slip_dest[r1]
    elif r1 and edge_leg[r1][0] == 'out':
        dest = edge_leg[r1][1]
    else:
        dest = heading_leg(v1, toward=True)
    if r0 in slip_dest:
        dest = slip_dest[r0]
    return origin, dest


def main():
    from env import LEGS, SLIP_DEST, DEFAULT_NET
    vt, to_m = load_transform()
    video = os.path.join(base_dir, vt['video']['path'])
    print("Detecting and tracking...")
    raw, fps, dets, n_dets, det_sources = detect_and_track(video)
    print(f"Raw tracks: {len(raw)}")

    tracks = {}
    for tid, d in raw.items():
        if len(d['t']) < 2:
            continue
        m = smooth(to_m(np.array(d['px'])))
        tracks[tid] = {'t': d['t'], 'm': m, 'box': d['box']}
    merged, dups = merge_duplicates({k: {'t': list(v['t']), 'm': [tuple(p) for p in v['m']], 'box': list(v['box'])}
                                     for k, v in tracks.items()})
    print(f"Merged {dups} duplicate detections of the same car -> {len(merged)} tracks")
    merged, joins = stitch(merged)
    print(f"Stitched {joins} fragments -> {len(merged)} tracks")

    net = sumolib.net.readNet(os.path.join(base_dir, DEFAULT_NET))
    junction = np.array(net.getNode('C').getShape(), dtype=np.float32)
    in_junction = lambda p: cv2.pointPolygonTest(junction, (float(p[0]), float(p[1])), False) >= 0
    merged, joins_j = stitch(merged, JUNCTION_GAP_S, JUNCTION_DIST_M, only_starts_in=in_junction)
    joins += joins_j
    print(f"Joined {joins_j} more tracks that started inside the junction -> {len(merged)} tracks")
    merged, joins_s = stitch(merged, STANDING_GAP_S, STANDING_DIST_M, standing=True)
    joins += joins_s
    print(f"Joined {joins_s} re-detected queued cars -> {len(merged)} tracks")
    # cars lost while crossing the junction and re-detected on an exit road
    center = junction.mean(axis=0)
    exit_ids = {eid for leg in LEGS.values() for eid in leg['out']}

    def near_junction(p, r=45.0):
        return np.linalg.norm(np.array(p) - center) < r

    def on_exit_near(p):
        if not near_junction(p):
            return False
        c = net.getNeighboringEdges(float(p[0]), float(p[1]), 4.0)
        return any(e.getID() in exit_ids for e, _ in c) or in_junction(p)

    merged, joins_x = stitch(merged, CROSS_GAP_S, CROSS_DIST_M, only_starts_in=on_exit_near,
                             min_cos=-0.2, only_ends_in=lambda p: near_junction(p, 35.0))
    joins += joins_x
    print(f"Joined {joins_x} cars re-detected after crossing the junction -> {len(merged)} tracks")
    out, boxes, dropped_short, no_od = [], [], 0, 0
    sx, ox, sy, oy = (vt['transform'][k] for k in ('sx', 'ox', 'sy', 'oy'))
    for tid, d in merged.items():
        t, xy = np.array(d['t']), np.array(d['m'])
        if t[-1] - t[0] < MIN_SECONDS:
            dropped_short += 1
            continue
        origin, dest = classify_od(net, xy, LEGS, SLIP_DEST)
        if origin is None or dest is None or origin == dest:
            no_od += 1
            continue
        px = np.c_[sx * xy[:, 0] + ox, sy * xy[:, 1] + oy]
        moved = float(np.linalg.norm(xy.max(axis=0) - xy.min(axis=0)))
        out.append({
            'id': int(tid), 'depart': round(float(t[0]), 3),
            'origin': origin, 'dest': dest,
            'is_static': moved < STATIC_M,
            'times': [round(float(x), 3) for x in t],
            'positions': [[round(float(a), 1), round(float(b), 1)] for a, b in px],
        })
        boxes.append({'id': int(tid), 't': [round(float(x), 3) for x in t], 'box': d['box']})
    out.sort(key=lambda v: v['depart'])

    lengths = [v['times'][-1] - v['times'][0] for v in out]
    metrics = {
        'frames_processed': len(dets), 'mean_tracked_per_frame': round(float(np.mean(dets)), 1),
        'mean_detections_per_frame': round(float(np.mean(n_dets)), 1),
        'detections_by_source': det_sources,
        'raw_tracks': len(raw), 'duplicates_merged': dups, 'fragments_joined': joins, 'junction_fragments_joined': joins_j,
        'queued_redetections_joined': joins_s,
        'junction_crossings_joined': joins_x,
        'dropped_short': dropped_short, 'dropped_no_od': no_od,
        'vehicles': len(out), 'standing_vehicles': int(sum(v['is_static'] for v in out)),
        'track_seconds_median': round(float(np.median(lengths)), 2),
        'track_seconds_p90': round(float(np.percentile(lengths, 90)), 2),
    }
    data_path = os.path.join(base_dir, 'outputs', 'traffic_data.json')
    with open(data_path, 'w') as f:
        json.dump(out, f)
    # detection boxes of the kept vehicles, used by render_demo.py so the demo
    # shows exactly the tracks the twin uses
    with open(os.path.join(base_dir, 'outputs', 'tracks_boxes.json'), 'w') as f:
        json.dump(boxes, f)
    os.makedirs(os.path.join(base_dir, 'results'), exist_ok=True)
    with open(os.path.join(base_dir, 'results', 'vision_metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
