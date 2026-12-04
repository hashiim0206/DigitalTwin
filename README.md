# Intersection Digital Twin with RL Signal Control

A digital twin of a real signalized intersection, built automatically from drone video and
simulated in [SUMO](https://eclipse.dev/sumo/) through TraCI, used to train and test a
reinforcement learning (RL) traffic signal controller.

```
 drone video ──► detection + tracking ──► vehicle trajectories (with timestamps)
                                                   │
 video geometry ──► SUMO network  ◄────────────────┤  video_transform.yaml (pixels <-> meters)
                         │                         │
                         │       stop-line crossings ──► observed signal plan
                         ▼                         │
            TraCI replay of every tracked vehicle ◄┘
                         │
         ┌───────────────┼──────────────────────┐
         ▼               ▼                      ▼
   calibration     accuracy report        PPO signal controller
   (Optuna)        (sync, forecast,       (reward: delay + fidelity
                    flow validation)        to the video)
```

* **Getting started:** [RUN.md](RUN.md) (on Windows: double-click the files in `windows\` in order)
* **Taking over the project:** [ARCHITECTURE.md](ARCHITECTURE.md) (design, file map, limitations, next steps)

Nothing in `outputs/` or `results/` is committed. Every network, signal plan, parameter set,
metric, model, image and video is produced by the code from `data/input.mp4`.

---

## Quick start

```bash
pip install -r requirements.txt
python run_pipeline.py            # builds the twin and writes all results (about 20 to 30 min)
python src/view_in_sumo.py        # watch the twin in the SUMO GUI over the video background
streamlit run src/app.py          # dashboard with every result
```

## Pipeline

| Step | Script | Produces |
|---|---|---|
| transform | `src/calibration/fit_video_transform.py` | `configs/video_transform.yaml` (SUMO meters <-> video pixels) |
| network | `src/network/build_network.py` | `configs/intersection.net.xml`, `outputs/background_median.png`, `outputs/network_check.png` |
| vision | `src/vision/extract_tracks.py` | `outputs/traffic_data.json`, `outputs/tracks_boxes.json`, `results/vision_metrics.json` |
| signal | `src/calibration/estimate_signal.py` | `configs/observed_signal.yaml` |
| calibrate | `src/calibration/calibrate_twin.py` | `outputs/best_params.json`, `results/calibration_metrics.json` |
| accuracy | `src/evaluate_twin.py` | `results/twin_accuracy.json` |
| predictor | `src/control/train_predictor.py` | `models/queue_predictor.pt`, `results/predictor_metrics.json` |
| demo | `src/render_demo.py` | `outputs/demo.mp4` |

`python run_pipeline.py --from <step>` restarts from a step; `--only <steps>` runs selected steps.

RL training and evaluation are run separately (see RUN.md):

```bash
python src/control/train.py --quick           # Digital-Twin agent
python src/control/train_baseline.py --quick  # Delay-Only agent, same budget
python src/control/evaluate.py --quick        # results/evaluation_metrics.csv
```

## Components

* **Vision.** Three detectors fused per frame and kept on the road surface: YOLOv8, YOLOv8 on
  the frame rotated 90° (the COCO model detects north-south cars poorly from above), and
  background subtraction for moving cars. ByteTrack links detections; broken tracks are joined
  (gaps, junction crossings, re-detected queued cars). Origin and destination come from the
  network geometry.
* **Network.** Raised medians, left-turn lanes, a north curb right-turn lane and channelized
  right-turn slip lanes (NE, SE, SW), built in the video's coordinate frame.
* **Signal.** The green windows of each movement group are found from stop-line crossings in
  the video: North-South through and left, East-West protected left, East-West through.
* **Twin.** Every tracked vehicle is added through TraCI at its observed time, lane, position
  and speed. In sync mode, observed vehicles follow their tracks (position and speed set
  through TraCI) and queue gaps left by missed detections are filled; when a vehicle is no
  longer observed, SUMO's calibrated driver model takes over.
* **Accuracy.** Synchronized error, 3 s and 5 s forecasts compared with a keep-speed baseline,
  a free run of the whole clip, and traffic-flow validation (GEH per movement, queue reach,
  speeds).
* **Control.** A Gymnasium environment; PPO agents choose protected phases with yellow
  intervals. The Digital-Twin agent's reward adds a fidelity term (position error in meters
  against the same vehicles in the video). Both agents get the same training budget and are
  compared with the observed signal plan on the same seeds.

## Repository structure

```
DigitalTwin/
├── run_pipeline.py              # runs every pipeline step in order
├── configs/
│   ├── video_transform.yaml     # stop-line landmarks (measured) + fitted transform
│   └── bytetrack_aerial.yaml    # tracker settings for drone video
├── data/input.mp4               # source drone video (third-party, see ARCHITECTURE.md)
├── experiments/                 # RL configs: quick, fast, full
├── models/yolov8n.pt            # pretrained COCO detector weights
├── src/
│   ├── vision/                  # extract_tracks.py, finetune_detector.py
│   ├── network/                 # build_network.py
│   ├── calibration/             # fit_video_transform.py, estimate_signal.py, calibrate_twin.py
│   ├── control/                 # env.py, predictor.py, trainer.py, train*.py, evaluate.py, ablation.py
│   ├── evaluate_twin.py         # accuracy and flow validation
│   ├── view_in_sumo.py          # SUMO GUI view over the video background
│   ├── render_demo.py           # side-by-side demo video
│   └── app.py                   # Streamlit dashboard
├── tests/test_env.py
├── windows/                     # double-click launchers (setup, run, SUMO view, dashboard, training)
└── outputs/, results/           # created by the pipeline (empty in the repository)
```

## License
MIT License. See [LICENSE](LICENSE).
