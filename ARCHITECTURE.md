# Architecture & Design Notes

Technical reference explaining what the system does, how it
is put together, where each decision lives in the code, what is known to be weak, and what to
work on next. Setup and run steps are in [RUN.md](RUN.md).

## 1. Goal

Build a digital twin of a real signalized intersection from video, close enough to reality
that a reinforcement learning signal controller trained in it is meaningful, and measure how
close it is. The project's distinctive idea is the "digital-twin-in-the-loop" reward: the RL
agent is rewarded for lower delay and penalized when the simulated vehicles drift away from
the same vehicles in the real video.

## 2. Data

* `data/input.mp4`: 56 s, 848x480, 60 fps, top-down drone view of one intersection.
  It is a third-party video (YouTube, with a clideo.com watermark). Credit the source when
  showing it publicly, or replace it with project-owned footage.
* `models/yolov8n.pt`: pretrained COCO weights (Ultralytics).
* Hand measurements (the only manual inputs):
  * stop-line landmarks in `configs/video_transform.yaml` (pixel and meter coordinates);
  * lane, median, island and slip-lane pixel coordinates in `src/network/build_network.py`,
    measured on the car-free background image that script writes.

## 3. How it works

| Stage | Code | Key decisions |
|---|---|---|
| Coordinate frame | `fit_video_transform.py` | Axis-aligned scale + offset (the drone view is top-down and aligned with the roads); a full homography over-fit the landmarks. |
| Detection & tracking | `extract_tracks.py` | YOLOv8 + YOLOv8 on the frame rotated 90° + background subtraction, fused and masked to the road; ByteTrack; four joining passes for broken tracks; origin/destination from network geometry. |
| Network | `build_network.py` | Separate carriageways (medians), explicit lane-to-turn connections, slip lanes split upstream; 45 mph roads, 30 mph slips. |
| Signal | `estimate_signal.py` | Green window per movement group = largest cluster of its stop-line crossings; overlapping groups share a phase. |
| Twin | `control/env.py` | Vehicles enter through TraCI at the first tracked point on a road, at the observed lane, position and speed. Sync mode moves observed vehicles to their tracks every step, removes vehicles lost for 2 s and fills queue gaps with placeholder vehicles (`ph_*`, never scored). |
| Calibration | `calibrate_twin.py` | Optuna (TPE, 50 trials) over Krauss parameters within literature ranges; objective = time-aligned position error + speed error of moving vehicles + a penalty for unmatched vehicles; checked on seeds not used for tuning. |
| Accuracy | `evaluate_twin.py` | Synced error; 3 s and 5 s forecasts against a keep-speed baseline; free run; GEH per movement, queue reach, speeds. |
| Control | `control/*.py` | PPO (Stable-Baselines3); 4 protected phases with 3 s yellow; observation = queues + phase (+ optional LSTM forecast); same budget for both agents; 10-seed evaluation against the observed signal plan. |

## 4. Reading the results

Run `python run_pipeline.py`, then open the dashboard (`python src/launch_dashboard.py`). The
accuracy report separates three questions:

1. **Synced:** does the twin place each observed car correctly on the road network?
2. **Forecast:** after the twin stops following the video, how well does SUMO predict where
   cars are 3 s and 5 s later? Compare with the keep-speed baseline; the twin only adds value
   where it beats that baseline.
3. **Flow:** does the free-running twin reproduce the traffic itself: vehicles per movement
   (GEH < 5 is the usual acceptance threshold for at least 85% of movements), queue lengths
   and speeds?

## 5. Known limitations (what to fix first)

1. **Detection quality is the main limit.** The COCO-trained detector misses a large share of
   top-down vehicles, especially standing white and silver cars, and tracks break often. This
   causes missing and duplicate vehicles in the twin, which lowers forecast and flow accuracy
   and slows the twin's traffic. Fix: fine-tune on aerial imagery
   (`src/vision/finetune_detector.py`, needs a GPU), then rerun the pipeline.
2. **Twin traffic is slower than the video** and queues do not discharge at the same moments;
   per-movement counts (GEH) do not yet meet the usual acceptance threshold.
3. **Single 56 s clip.** One signal cycle is observed; the signal plan and calibration rest on
   that. More footage (several cycles, other times of day) is needed for a robust twin.
4. **Hand-measured geometry** from a 480p frame. Satellite imagery or a site survey would
   improve lane positions and turn assignments.
5. **What the SUMO view shows.** A car appears in SUMO where the detector first finds it,
   which is often mid-road (the car was missed near the frame edge, or its track broke and
   restarted). When a track is lost, SUMO's driver model takes the car over, and some of these
   cars stop in the junction or behind a queue that has already moved in the video. Both come
   from detection gaps, not from the simulator; better detection (item 1) reduces both.
6. **RL episodes are 60 s** (the clip length), 12 decisions each, so RL comparisons need many
   seeds and longer training (`--fast` or full) before drawing conclusions.

## 6. Suggested next steps

1. Fine-tune the detector on VisDrone and rerun the pipeline; compare the accuracy report.
2. Record project-owned footage covering several full signal cycles (the original plan was two
   phones on a rooftop; the pipeline needs a stationary camera and a refit of the transform
   and network for a new site).
3. Train both agents with `--fast` or the full config and run `evaluate.py` and `ablation.py`.
4. Once the twin passes the flow checks, use it for what-if studies (signal timing, demand).

## 7. History

The previous pipeline (used for the ASCE ICTD 2026 paper) is in the git history, before this
version. Its numbers are not current results.
