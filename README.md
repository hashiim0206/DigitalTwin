# CityFlow Digital-Twin-in-the-Loop AI Traffic Control

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![SUMO 1.18+](https://img.shields.io/badge/simulator-SUMO_1.18+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch 2.0+](https://img.shields.io/badge/deep_learning-PyTorch_2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Optuna](https://img.shields.io/badge/optimization-Optuna_Bayesian-blue.svg)](https://optuna.org/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://digitaltwinai.streamlit.app/)

A **digital twin** of a real signalized intersection, built from drone video, used to train and test a reinforcement learning (RL) signal controller.

1. **Vision:** YOLOv8 + ByteTrack extract vehicle trajectories with real timestamps.
2. **Network:** a SUMO network built from the video geometry (medians, left-turn lanes, channelized right-turn slip lanes), in the same coordinate frame as the video.
3. **Replay and calibration:** every tracked vehicle enters SUMO where and when the video first shows it, under the signal timing observed in the video. Optuna calibrates driver behavior to minimize position error in meters against the same vehicles.
4. **Control:** a PPO agent chooses signal phases. Its reward combines delay with a fidelity term (position error vs the video). A trained LSTM adds a 30-second queue forecast to its observation.

> 🌐 Live dashboard: [digitaltwinai.streamlit.app](https://digitaltwinai.streamlit.app/)

---

## 🛠️ Setup

* Python 3.10+
* SUMO 1.18+ (installed by `eclipse-sumo` in requirements, or from [eclipse.dev/sumo](https://eclipse.dev/sumo/))
* ffmpeg (only for the demo video)

```bash
git clone https://github.com/hashiim0206/DigitalTwin.git
cd DigitalTwin
python -m venv venv
source venv/bin/activate          # Windows: .\venv\Scripts\activate
pip install -r requirements.txt
pytest tests                      # quick check that SUMO and the env work
```

---

## 🔄 Pipeline

**One command reproduces every number and video in this README** (about 7 minutes on a laptop CPU):

```bash
python run_pipeline.py                  # all steps below except RL training
python run_pipeline.py --from calibrate # restart from a step
python run_pipeline.py --only accuracy demo
```

| Step | Script | Output |
|---|---|---|
| vision | `src/vision/extract_tracks.py` | `outputs/traffic_data.json`, `outputs/tracks_boxes.json`, `results/vision_metrics.json` |
| network | `src/network/build_network.py` | `configs/intersection.net.xml` |
| signal | `src/calibration/estimate_signal.py` | `configs/observed_signal.yaml` |
| calibrate | `src/calibration/calibrate_twin.py` | `outputs/best_params.json`, `results/calibration_metrics.json` |
| accuracy | `src/evaluate_twin.py` | `results/twin_accuracy.json` |
| predictor | `src/control/train_predictor.py` | `models/queue_predictor.pt`, `results/predictor_metrics.json` |
| demo | `src/render_demo.py` | `outputs/demo.mp4` |

The demo video draws the exact tracks saved by the vision step (no separate detection run), and every vehicle has the same ID and color in the real and twin panels.

RL training and evaluation take hours, so they are run separately:

```bash
python src/control/train.py --fast          # Digital-Twin agent
python src/control/train_baseline.py --fast # Delay-Only agent (same budget)
python src/control/evaluate.py --fast       # results/evaluation_metrics.csv
python src/control/ablation.py --fast       # results/ablation_metrics.csv
```
`--fast` = 100K timesteps (about 1.5 to 2 hours per agent on a laptop CPU). Without it, 300K (about 5 hours).

`configs/video_transform.yaml` maps SUMO meters to video pixels. `src/calibration/fit_video_transform.py` refits it from stop-line landmarks and saves `outputs/transform_check.png`. `outputs/network_check.png` shows the network over the video.

---

## 🏗️ Architecture

```
 Drone video ──► YOLOv8 + ByteTrack ──► trajectories (pixels, timestamps)
                                              │  video_transform.yaml
                                              ▼
 Video geometry ──► SUMO network ◄──── trajectories (meters)
                         │                    │
                         │      stop-line crossings ──► observed signal plan
                         ▼                    │
                  Replay + Optuna calibration (position error, m)
                         │
                         ▼
          Gymnasium env ──► PPO agent  (obs: queues, phase, LSTM forecast)
          Reward = -[w_delay * Delay] - [w_fidelity * Position_Error]
                         │
                         ▼
               Evaluation, ablation, demo video, Streamlit dashboard
```

---

## 📏 What the Network Models

Built from `outputs/background_median.png` (median of 120 frames, cars removed):

* Raised medians on all legs (no U-turns or crossovers)
* North approach: curb right-turn lane, 3 through, 2 left
* South, East, West: 3 through, 2 left, plus a channelized right-turn slip lane (SE, NE, SW corners) that splits off upstream and is not signalized
* 3 exit lanes per leg; slip lanes merge in as a 4th lane
* Signal phases built from each link's turn direction, with 3 s yellow

---

## 📊 Results

All numbers come from files in `results/`, written by `python run_pipeline.py`
(see [RUN_IN_ANTIGRAVITY.md](RUN_IN_ANTIGRAVITY.md)). Every vehicle in SUMO is
added and, in sync mode, positioned through TraCI.

**Detection** (`results/vision_metrics.json`): about 30 tracked cars per frame, 439 vehicles,
from three fused detectors (YOLOv8, YOLOv8 on the frame rotated 90°, background subtraction).

**Signal plan observed in the video** (`configs/observed_signal.yaml`): North-South through and
left 0 to 22.5 s, East-West protected left 26.5 to 35 s, East-West through 39.6 to 56 s.

**Twin accuracy** (`results/twin_accuracy.json`, 3 seeds):

| Test | Within 5 m | Within 10 m |
|---|---|---|
| Synchronized to tracks | 96.9% | (median error 0.0 m) |
| Forecast 3 s ahead, twin | 49.7% | 69.7% |
| Forecast 3 s ahead, keep-speed baseline | 71.2% | 81.0% |
| Forecast 5 s ahead, twin | 55.6% | 77.0% |
| Forecast 5 s ahead, keep-speed baseline | 77.0% | 84.9% |
| Free run, whole 56 s clip | | 40.7% |

All 439 tracked vehicles are simulated.

**Traffic flow, free-running twin vs video:**

| Measure | Video | Twin |
|---|---|---|
| Vehicles through the junction | 207 | 202.7 |
| Movements with GEH < 5 | | 27% (3 of 11) |
| Moving speed, median | 17.0 m/s | 8.7 m/s |
| Queue reach, east / west (mean) | 23.9 / 23.6 m | 29.8 / 23.4 m |

**What this means.** The twin reproduces the total flow through the junction (within 2%) and the
average queue lengths, and it mirrors the video closely while synchronized. It does not yet
predict individual cars better than the keep-speed baseline. Twin cars move at about half the
real speed, and per-movement counts and the timing of queue discharge do not match well. The
main cause is the input data: about half the cars are missed or tracked in short pieces (see
Limitations).

**Calibration** (`results/calibration_metrics.json`) and **queue predictor**
(`results/predictor_metrics.json`): see the files for before and after values on held-out seeds.

**RL evaluation:** run the RL commands in RUN_IN_ANTIGRAVITY.md. `results/evaluation_metrics.csv`
reports mean and standard deviation over 10 seeds for the observed signal, the Delay-Only agent,
and the Digital-Twin agent.

---

## ⚠️ Limitations

* **Detection (main limit).** Even with three fused detectors, about 30 of roughly 50 to 70 visible cars are tracked, and standing white or silver cars in queues are missed most. Missing queued cars leave gaps in the twin's queues, which is the main reason forecasts are worse than the keep-speed baseline. `src/vision/finetune_detector.py` fine-tunes YOLOv8 on VisDrone (aerial images, needs a GPU); then rerun `python run_pipeline.py`.
* **Twin speed and queue timing.** Moving twin cars are about half as fast as real ones, and queues clear at different times than in the video. Missing and broken tracks create gaps and duplicate cars in the twin.
* **Geometry measured by hand.** Lane edges, medians and islands in `src/network/build_network.py` were measured on a 480p car-free background image. Satellite imagery of the site would improve them.
* **Network geometry.** Lane counts and turn assignments are read from a 480p frame and partly inferred from lane markings. Check against satellite imagery of the site if available.
* **Signal timing.** Estimated from one 56-second clip, so only one cycle is observed.
* **Calibration.** `tau` and `decel` end at the edge of their (realistic) search ranges, a sign the model is compensating for data errors.
* **Episodes.** One 60-second scenario (12 decisions per episode), so evaluation uses 10 seeds and reports standard deviation.
* **Video source.** `data/input.mp4` is a third-party video (YouTube, with a clideo.com watermark). Credit the source or use your own footage when sharing.

---

## 📁 Repository Structure

```
DigitalTwin/
├── configs/
│   ├── intersection.net.xml        # SUMO network built from the video (build_network.py)
│   ├── video_transform.yaml        # SUMO meters <-> video pixels
│   ├── observed_signal.yaml        # signal timing estimated from the video
│   └── bytetrack_aerial.yaml       # tracker settings for drone video
├── data/
│   ├── gg.csv                      # manual vehicle counts
│   └── input.mp4                   # source drone video
├── experiments/                    # RL and calibration configs
├── models/
│   ├── yolov8n.pt                  # detector weights (COCO)
│   └── queue_predictor.pt          # trained LSTM queue predictor
├── outputs/                        # trajectories, params, logs, demo video
├── results/                        # metrics files
├── run_pipeline.py                 # runs every step in order
├── src/
│   ├── evaluate_twin.py            # twin accuracy report
│   ├── vision/
│   │   ├── extract_tracks.py       # detection, tracking, stitching, OD
│   │   └── finetune_detector.py    # VisDrone fine-tuning (GPU)
│   ├── network/build_network.py    # builds intersection.net.xml
│   ├── calibration/
│   │   ├── fit_video_transform.py  # video <-> network alignment
│   │   ├── estimate_signal.py      # observed signal plan
│   │   └── calibrate_twin.py       # Optuna driver calibration
│   ├── control/
│   │   ├── env.py                  # Gymnasium environment (replay + control)
│   │   ├── predictor.py            # LSTM queue predictor
│   │   ├── train_predictor.py
│   │   ├── trainer.py              # shared PPO training
│   │   ├── train.py / train_baseline.py / train_fast.py
│   │   ├── evaluate.py             # multi-seed evaluation
│   │   └── ablation.py             # fidelity-weight sweep
│   ├── render_demo.py              # side-by-side demo video
│   ├── app.py                      # Streamlit dashboard
│   └── ...
├── legacy/                         # previous pipeline and its outputs (not current results)
└── tests/test_env.py
```

---

## 📄 License
MIT License. See [LICENSE](LICENSE).
