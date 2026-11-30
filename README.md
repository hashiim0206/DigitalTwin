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

Every step writes its outputs, so you can start from any step. Steps 1 to 4 are already done for `data/input.mp4`.

| Step | Command | Output |
|---|---|---|
| 1. Trajectories | `python src/vision/extract_tracks.py` | `outputs/traffic_data.json`, `results/vision_metrics.json` |
| 2. Network | `python src/network/build_network.py` | `configs/intersection.net.xml` |
| 3. Signal timing | `python src/calibration/estimate_signal.py` | `configs/observed_signal.yaml` |
| 4. Calibration | `python src/calibration/calibrate_twin.py` | `outputs/best_params.json`, `results/calibration_metrics.json` |
| 5. Queue predictor | `python src/control/train_predictor.py` | `models/queue_predictor.pt`, `results/predictor_metrics.json` |
| 6. Train agents | `python src/control/train.py` and `python src/control/train_baseline.py` | `outputs/rl_logs*/` |
| 7. Evaluate | `python src/control/evaluate.py` | `results/evaluation_metrics.csv` |
| 8. Ablation | `python src/control/ablation.py` | `results/ablation_metrics.csv` |
| 9. Demo video | `python src/render_demo.py` | `outputs/demo.mp4` |
| 10. Dashboard | `streamlit run src/app.py` | `http://localhost:8501` |

Add `--fast` to steps 6 to 8 to use `experiments/rl_config_fast.yaml` (100K timesteps, about 1.5 to 2 hours per agent on a laptop CPU). The full config is 300K timesteps (about 5 hours per agent). Both agents always get the same budget and settings.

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

**Vision** (`results/vision_metrics.json`): 255 tracks, about 17 tracked per frame, median track 2.1 s (90th percentile 8.2 s), 61 broken tracks joined. 73 tracks that start mid-junction after the clip begins are treated as broken pieces of vehicles already in the simulation and are not inserted again.

**Observed signal** (`configs/observed_signal.yaml`): North-South green 0 to 21 s, East-West green 25 to 52 s, with permitted left turns.

**Calibration** (`results/calibration_metrics.json`), replay with the observed signal, measured on seeds not used for tuning:

| | Median position error | Mean position error |
|---|---|---|
| SUMO default drivers | 12.6 m | 21.8 m |
| Calibrated drivers | **11.9 m** | **17.9 m** |

Real vehicle-time with no simulated match: 30% with defaults, 26% calibrated.

**Queue predictor** (`results/predictor_metrics.json`): 30 s ahead, validation error 1.60 vehicles per approach vs 6.69 for "queues stay the same".

**RL evaluation:** run steps 6 and 7. `results/evaluation_metrics.csv` reports mean and standard deviation over 10 seeds for the observed signal, the Delay-Only agent, and the Digital-Twin agent.

---

## ⚠️ Limitations

* **Detection.** The COCO-trained YOLOv8n misses many top-down cars (about 17 tracked of roughly 50 to 70 visible), and it labels north-south cars as "traffic light" (handled by keeping that class on the road surface). Tracks are short and many begin inside the junction. `src/vision/finetune_detector.py` fine-tunes on VisDrone (aerial images, needs a GPU) to fix this.
* **Fidelity ceiling.** About 26% of tracked vehicle-time has no simulated match (vehicles leave earlier or later than in the video). Position error is reported as both median and mean because a few diverging vehicles pull the mean up.
* **Network geometry.** Lane counts and turn assignments are read from a 480p frame and partly inferred from lane markings. Check against satellite imagery of the site if available.
* **Signal timing.** Estimated from one 56-second clip, so only one cycle is observed.
* **Calibration.** `accel` ended at the lower edge of its search range (1.0 m/s²), which can indicate the model is compensating for other errors.
* **Episodes.** One 60-second scenario (12 decisions per episode), so evaluation uses 10 seeds and reports standard deviation.
* **Video source.** `data/input.mp4` is a third-party video (YouTube, with a clideo.com watermark). Credit the source or use your own footage when sharing.

---

## 📁 Repository Structure

```
DigitalTwin/
├── configs/
│   ├── intersection.net.xml        # SUMO network built from the video
│   ├── video_transform.yaml        # SUMO meters <-> video pixels
│   ├── observed_signal.yaml        # signal timing estimated from the video
│   ├── bytetrack_aerial.yaml       # tracker settings for drone video
│   └── version.net.xml             # previous network (kept for reference)
├── data/
│   ├── gg.csv                      # manual vehicle counts
│   └── input.mp4                   # source drone video
├── experiments/                    # RL and calibration configs
├── models/
│   ├── yolov8n.pt                  # detector weights (COCO)
│   └── queue_predictor.pt          # trained LSTM queue predictor
├── outputs/                        # trajectories, params, logs, demo video
├── results/                        # metrics files
├── src/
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
│   └── traffic_master.py, ...      # earlier pipeline (kept for reference)
└── tests/test_env.py
```

---

## 📄 License
MIT License. See [LICENSE](LICENSE).
