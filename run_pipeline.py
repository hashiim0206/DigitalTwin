"""
run_pipeline.py
Runs the whole digital twin pipeline in order, so every number and video in
the README can be reproduced from the repository.

  0. transform   src/calibration/fit_video_transform.py  video <-> SUMO frame
  1. network     src/network/build_network.py      SUMO network (needed by vision)
  2. vision      src/vision/extract_tracks.py      trajectories + boxes
  3. signal      src/calibration/estimate_signal.py
  4. calibrate   src/calibration/calibrate_twin.py driver parameters
  5. accuracy    src/evaluate_twin.py              results/twin_accuracy.json
  6. predictor   src/control/train_predictor.py
  7. demo        src/render_demo.py                outputs/demo.mp4
RL training and evaluation take hours and are run separately (see README).

Usage:
  python run_pipeline.py                 # everything
  python run_pipeline.py --from calibrate
  python run_pipeline.py --only accuracy demo
"""

import argparse
import subprocess
import sys
import time

STEPS = [
    ('transform', ['src/calibration/fit_video_transform.py']),
    ('network', ['src/network/build_network.py']),
    ('vision', ['src/vision/extract_tracks.py']),
    ('signal', ['src/calibration/estimate_signal.py']),
    ('calibrate', ['src/calibration/calibrate_twin.py', '--trials', '50']),
    ('accuracy', ['src/evaluate_twin.py']),
    ('predictor', ['src/control/train_predictor.py']),
    ('demo', ['src/render_demo.py']),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from', dest='start', choices=[s for s, _ in STEPS])
    ap.add_argument('--only', nargs='+', choices=[s for s, _ in STEPS])
    args = ap.parse_args()

    names = [s for s, _ in STEPS]
    run = names[names.index(args.start):] if args.start else names
    if args.only:
        run = [s for s in names if s in args.only]
    for name, cmd in STEPS:
        if name not in run:
            continue
        print(f"\n===== {name}: {' '.join(cmd)} =====", flush=True)
        t = time.time()
        subprocess.run([sys.executable] + cmd, check=True)
        print(f"----- {name} done in {(time.time() - t) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
