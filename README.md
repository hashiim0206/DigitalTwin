# Intersection Digital Twin with RL Signal Control

A digital twin of a real signalized intersection, built automatically from a 56 second drone
video and simulated in [SUMO](https://eclipse.dev/sumo/) through TraCI. The twin is used to
train and test a reinforcement learning (RL) traffic signal controller.

**Live dashboard:** [digitaltwinai.streamlit.app](https://digitaltwinai.streamlit.app/) shows the results of one
full pipeline run (served from the `live-dashboard` branch).

Nothing in `outputs/` or `results/` is committed to `main`. Every network, signal plan, parameter set,
metric, model, image and video is produced by the code from `data/input.mp4` on your machine.

```
 drone video ──► detection + tracking ──► vehicle trajectories (with timestamps)
                                                   │
 video geometry ──► SUMO network  ◄────────────────┤  pixels <-> meters transform
                         │                         │
                         │       stop-line crossings ──► observed signal plan
                         ▼                         │
            TraCI: every tracked vehicle in SUMO ◄─┘
                         │
         ┌───────────────┼──────────────────────┐
         ▼               ▼                      ▼
   calibration     accuracy report        PPO signal controller
   (Optuna)        (sync, forecast,       (reward: delay + fidelity
                    flow validation)        to the video)
```

## About the project

### Aim

Traffic signals at most intersections run fixed timing plans. RL controllers can adapt the
timing to traffic, but they are usually trained in simulations that do not match any real
intersection, so it is unclear whether what they learn would work on a real road.

This project builds the simulation from the real intersection instead: a **digital twin**
created from video, and checked against that same video. The RL controller is then trained in
the twin, with a reward that penalizes both delay and drifting away from what the real traffic
did (the "digital-twin-in-the-loop" reward).

Research question: *can a signal controller trained in a video-calibrated digital twin reduce
delay while keeping the simulated traffic realistic?*

### What has been done

* **Vision**: three detectors (YOLOv8, YOLOv8 on the frame rotated 90°, background
  subtraction) fused and limited to the road, ByteTrack tracking, and four passes that join
  broken tracks. 439 vehicles with time-stamped trajectories, origins and destinations.
* **Road network**: SUMO network built in the video's own coordinates: separate carriageways
  with raised medians, left-turn lanes, slip lanes, and only the turns the real road allows.
* **Signal plan**: measured from the video (stop-line crossings per movement), including the
  protected east-west left turn.
* **Digital twin**: every tracked vehicle enters SUMO through TraCI at its observed time,
  lane, position and speed. In sync mode TraCI keeps each car on its track; when a car is no
  longer observed, SUMO's driver model takes over.
* **Calibration**: Optuna tunes SUMO's driver model (Krauss) within realistic ranges, checked
  on random seeds not used for tuning.
* **Accuracy report**: synced error, short-term forecasts against a keep-speed baseline, a
  free run of the whole clip, and traffic-flow checks (GEH per movement, queues, speeds).
* **RL controller**: Gymnasium environment, PPO agents with protected phases and yellow
  intervals, a Delay-Only agent with the same training budget for comparison, and evaluation
  against the observed signal plan on 10 seeds.
* **Tooling**: one-command pipeline, dashboard, side-by-side demo video, SUMO GUI view,
  Windows launchers and tests.

### Project status

| Part | Status |
|---|---|
| Vision, network, signal plan, twin, calibration, accuracy report, demo, dashboard | Done and runnable |
| Twin accuracy: synced placement, total flow through the junction | Good (section 5) |
| Twin accuracy: forecasts, free run, per-movement counts, speeds | Needs better detection |
| RL training and comparison | Code ready and tested; full training runs not done yet |
| Detector fine-tuned on aerial video | Script ready (`finetune_detector.py`); needs a GPU |

### Publication

An earlier version of this project was presented at ASCE ICTD 2026 with
Dr. Rodrigo Mesa-Arango. That version's code is kept in the git history under the tag
`v1-ictd2026`. This version rebuilds the pipeline so every result is produced and measured by
the code; its numbers replace the earlier ones.

---

## 1. Run it (Windows)

Requirements: Windows with **Python 3.10 or 3.11** (python.org or Anaconda) and git.
SUMO and every Python package are installed by the setup script.

```
git clone <this repository>
```

Then open the `windows` folder and double-click, in order:

| File | What it does | Time |
|---|---|---|
| `1_setup.bat` | Creates `venv\` and installs everything, including SUMO. Once only. | about 10 min |
| `2_run_pipeline.bat` | Builds the twin, writes every result and the demo video, then runs the tests. | about 20 to 30 min |
| `3_view_in_sumo.bat` | Opens the SUMO GUI: the twin driving over the real intersection. Plays the clip and closes when done. | about 1 min |
| `4_dashboard.bat` | Opens the dashboard in the browser at http://localhost:8501. Close the window to stop it. | |
| `5_train_quick.bat` | Short RL training (both agents) and evaluation. Fills the dashboard's RL Control tab. | about 40 min |
| `2b_resume_pipeline.bat` | Only if step 2 stopped: continues from the failed step. | |

Mac or Linux, or a terminal: see [RUN.md](RUN.md) for the same steps as commands.

## 2. What the pipeline does

`run_pipeline.py` runs these steps in order. Each prints its progress and time.

| Step | Script | What it does | Writes |
|---|---|---|---|
| transform | `src/calibration/fit_video_transform.py` | Fits pixels <-> SUMO meters from measured stop-line landmarks. | `outputs/transform_check.png` |
| network | `src/network/build_network.py` | Builds the SUMO road network: medians, turn lanes, slip lanes, allowed turns. | `configs/intersection.net.xml`, `outputs/background_median.png`, `outputs/network_check.png` |
| vision | `src/vision/extract_tracks.py` | Detects and tracks every vehicle, joins broken tracks, finds each car's origin and destination. | `outputs/traffic_data.json`, `outputs/tracks_boxes.json`, `results/vision_metrics.json` |
| signal | `src/calibration/estimate_signal.py` | Reads the signal timing from when cars cross each stop line. | `configs/observed_signal.yaml` |
| calibrate | `src/calibration/calibrate_twin.py` | Tunes SUMO's driver model (Optuna, 50 trials) to match the video. | `outputs/best_params.json`, `results/calibration_metrics.json` |
| accuracy | `src/evaluate_twin.py` | Measures how close the twin is to the video. | `results/twin_accuracy.json` |
| predictor | `src/control/train_predictor.py` | Trains a small LSTM that forecasts queue lengths (optional RL input). | `models/queue_predictor.pt`, `results/predictor_metrics.json` |
| demo | `src/render_demo.py` | Renders the video and the twin side by side. | `outputs/demo.mp4` |

Options: `--from <step>` restarts from a step, `--only <steps>` runs selected steps,
`--resume` skips steps whose output already exists.

## 3. What is in the repository

```
├── README.md                    # this file: start here
├── RUN.md                       # run steps as terminal commands, RL training settings
├── ARCHITECTURE.md                  # design decisions, limitations, what to work on next
├── run_pipeline.py              # runs every pipeline step in order
├── requirements.txt             # Python packages, including SUMO (eclipse-sumo)
├── windows/                     # double-click launchers (section 1)
├── data/input.mp4               # the source drone video (third-party, see ARCHITECTURE.md)
├── models/yolov8n.pt            # pretrained YOLOv8 weights (COCO)
├── configs/
│   ├── video_transform.yaml     # measured stop-line landmarks for the pixel <-> meter transform
│   └── bytetrack_aerial.yaml    # tracker settings tuned for drone video
├── experiments/                 # RL settings: rl_config_quick / _fast / full
├── src/
│   ├── vision/
│   │   ├── extract_tracks.py    # detection, tracking, track joining, origin/destination
│   │   └── finetune_detector.py # fine-tune YOLOv8 on aerial images (needs a GPU)
│   ├── network/build_network.py # SUMO network from measured video geometry
│   ├── calibration/             # transform fit, signal estimation, driver calibration
│   ├── control/
│   │   ├── env.py               # the digital twin: SUMO + TraCI as a Gymnasium environment
│   │   ├── trainer.py           # shared PPO training loop with progress output
│   │   ├── train.py             # Digital-Twin agent (reward: delay + fidelity to the video)
│   │   ├── train_baseline.py    # Delay-Only agent (same budget, for comparison)
│   │   ├── evaluate.py          # both agents vs the observed signal plan, 10 seeds
│   │   ├── ablation.py          # effect of the fidelity weight
│   │   ├── predictor.py         # LSTM queue predictor model
│   │   └── train_predictor.py   # trains and validates the predictor
│   ├── evaluate_twin.py         # accuracy and traffic-flow report
│   ├── view_in_sumo.py          # SUMO GUI over the video background
│   ├── render_demo.py           # side-by-side demo video
│   ├── launch_dashboard.py      # starts the dashboard on a free port and opens the browser
│   └── app.py                   # Streamlit dashboard (reads result files only)
├── tests/test_env.py            # 7 checks of the environment (run after the pipeline)
└── outputs/, results/           # created by the pipeline, empty in the repository
```

## 4. The dashboard

Every number comes from files written by the pipeline. A tab that says "Not generated yet"
shows the command that fills it.

| Tab | Shows |
|---|---|
| Vision | Cars tracked per frame, vehicles found, track length, broken tracks joined, detections per detector. |
| Network & Signal | The SUMO network drawn over the video, and the signal plan measured from the video. |
| Twin Accuracy | Position error when synced, 3 s and 5 s forecasts vs a keep-speed baseline, free run of the whole clip, vehicles simulated. |
| Traffic Flow | Vehicles per movement (video vs twin), GEH check, queue lengths, speeds. |
| Calibration | SUMO default driver settings vs calibrated, and the error before and after. |
| RL Control | Agent comparison after RL training (`5_train_quick.bat`). |
| Demo | `outputs/demo.mp4`: left, the tracked video; right, the SUMO twin. Same ID and color = same car. |

How to read the accuracy numbers:

* **Synced**: the twin follows the video tracks through TraCI. Measures whether each car is
  placed correctly on the network.
* **Forecast**: the twin stops following the video and SUMO predicts 3 s or 5 s ahead.
  The twin adds value only where it beats the keep-speed baseline.
* **Free run / Flow**: SUMO runs the whole clip on its own. Checks vehicle counts per movement
  (GEH < 5 is the usual acceptance test), queues and speeds.

## 5. Reference results

From a full run on a laptop CPU (December 2026). Your run should be close.

| Metric | Result | Status |
|---|---|---|
| Vehicles tracked / simulated in SUMO | 439 / 439 | good |
| Synced, within 5 m | 96.3% | good |
| Vehicles through the junction, video vs twin | 207 vs 215 | good |
| 3 s forecast, within 10 m (keep-speed baseline) | 70.4% (81.0%) | below baseline |
| 5 s forecast, within 10 m (keep-speed baseline) | 77.5% (84.9%) | below baseline |
| Free run, whole clip, within 10 m | 40.9% | weak |
| Movements with GEH < 5 | 36.4% | weak (target 85%) |
| Moving speed, video vs twin | 17.0 vs 9.3 m/s | twin too slow |

The main cause of the weak rows is detection: the COCO model was not trained on top-down
video, so it misses or splits some cars. That leaves gaps that SUMO fills with its own driver
model. In the SUMO view this shows up as cars appearing mid-road (where the detector first
found them) and some cars stopping in the junction. See ARCHITECTURE.md, section 5.

## 6. What to do next

1. **Better detection.** Fine-tune YOLOv8 on aerial images (VisDrone) with
   `src/vision/finetune_detector.py` on a GPU (Google Colab works), point
   `extract_tracks.py` at the new weights, rerun the pipeline and compare section 5.
2. **RL training.** `5_train_quick.bat` checks that training works (12k steps, too short for
   conclusions). For results use `--fast` (100k steps, about 3 h per agent) or the full
   config (300k), then `evaluate.py` and `ablation.py`. See RUN.md.
3. **More footage.** One 56 s clip is one signal cycle. Longer, project-owned video makes the
   signal plan and calibration more reliable.

Design details, every known limitation and the reasoning behind each choice are in
[ARCHITECTURE.md](ARCHITECTURE.md).

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `python` not found in `1_setup.bat` | Install Python 3.10 or 3.11 and tick "Add to PATH", or install Anaconda. |
| `Connection closed by SUMO` or SUMO errors | Another SUMO install is being picked up. Use the `.bat` launchers: they use the project's own SUMO and clear `PYTHONPATH`. |
| Pipeline stopped part way | Fix the error shown, then run `2b_resume_pipeline.bat`. |
| Demo video does not play in the browser | Optional: `winget install ffmpeg`, then rerun `run_pipeline.py --only demo` for an H.264 video. |
| Dashboard tab says "Not generated yet" | Run the command shown in that tab. |
| `Port 8501 is not available` | A dashboard is already running; open http://localhost:8501. `4_dashboard.bat` now picks the next free port by itself. |
| `rtree not available` warning | Harmless. |

## Publication & Authors

This project is based on work published at ASCE ICTD 2026 ([DOI: 10.1061/9780784487013.001](https://ascelibrary.org/doi/10.1061/9780784487013.001); the `v1-ictd2026` tag marks the version from that paper):

- Hashiim Mohammed Sheriff Sathick Batcha
- Gnanika Siddula
- Kim-Doang Nguyen, Ph.D.
- Rodrigo Mesa-Arango, Ph.D.

## Data credit

`data/input.mp4` is a third-party drone video from YouTube (it carries a clideo.com watermark).
Credit the source when showing results publicly, or replace it with project-owned footage.

## License

MIT License. See [LICENSE](LICENSE).
