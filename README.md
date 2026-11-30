# CityFlow Digital-Twin-in-the-Loop AI Traffic Control

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![SUMO 1.18+](https://img.shields.io/badge/simulator-SUMO_1.18+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch 2.0+](https://img.shields.io/badge/deep_learning-PyTorch_2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Optuna](https://img.shields.io/badge/optimization-Optuna_Bayesian-blue.svg)](https://optuna.org/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://digitaltwinai.streamlit.app/)

A **Digital-Twin-in-the-Loop** reinforcement learning (RL) traffic signal controller. The system extracts vehicle trajectories from overhead video with YOLOv8, calibrates SUMO car-following parameters with Optuna, and trains a PPO agent whose reward combines traffic delay with a penalty for deviating from the real video paths. An LSTM queue predictor, trained on simulated queue data, adds a 30-second queue forecast to the agent's observation.

> 🌐 **Live Demo Reference**: An online instance of the dashboard is available for reference at [https://digitaltwinai.streamlit.app/](https://digitaltwinai.streamlit.app/). For local execution and training, follow the step-by-step instructions below.

---

## 🛠️ Step-by-Step Local Setup & Execution Guide

Follow these sequential steps to set up, calibrate, train, evaluate, and launch the dashboard locally on any computer.

### 1. System Prerequisites
* **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS
* **Python**: Python 3.10 or higher
* **Eclipse SUMO**: Version 1.18.0 or higher ([SUMO Download & Setup](https://eclipse.dev/sumo/))
  * Ensure SUMO binaries are added to your environment `PATH`.

### 2. Environment Installation
```bash
# Clone the repository
git clone https://github.com/hashiim0206/DigitalTwin.git
cd DigitalTwin

# Create virtual environment
python -m venv venv

# Activate on Windows
.\venv\Scripts\activate

# Activate on Linux/macOS
source venv/bin/activate

# Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔄 Sequential Pipeline Execution Sequence

Run the system components locally in the exact sequential order below:

### Step 0: Vision Pipeline (only if you change the input video)
Runs YOLOv8 detection with Ultralytics' built-in tracker (ByteTrack) and a 4-state Kalman filter, then writes `outputs/traffic_data.json`:
```bash
python src/traffic_master.py
```

### Step 1: System Trajectory Validation
Compares the total vehicle count and turning movements from the video pipeline against the manual counts in `data/gg.csv`. Note: "Volume Accuracy" is a ratio of total vehicle counts. It does not measure position, speed, or lane accuracy.
```bash
python src/comprehensive_comparison.py
```

### Step 2: Physics Calibration (Optuna Bayesian Optimization)
Calibrates Krauss driver model parameters (`tau`, `accel`, `decel`, `minGap`, `sigma`) over 50 simulated trials:
```bash
python src/calibration/optimizer.py
```

### Step 3a: Train the LSTM Queue Predictor
Collects queue data from SUMO, trains the LSTM, and compares it against a persistence baseline. Writes `models/queue_predictor.pt` and `results/predictor_metrics.json`:
```bash
python src/control/train_predictor.py
```
Set `predictor.enabled: false` in the config to run without it.

### Step 3b: Train Both RL Agents (same budget and settings)
```bash
python src/control/train.py            # Digital-Twin agent (delay + fidelity)
python src/control/train_baseline.py   # Delay-Only agent (w_fidelity = 0)
```
Add `--fast` to either command to use `experiments/rl_config_fast.yaml` (100K timesteps, about 1 to 1.5 hours each on a laptop CPU). The full config is 300K timesteps (about 3 to 4 hours each).

### Step 4: Control Strategy Evaluation & Benchmarking
Evaluates three strategies on the same 10 SUMO seeds and reports mean and standard deviation in `results/evaluation_metrics.csv`:
* **Fixed-Time**: the signal program stored in `configs/version.net.xml`
* **Delay-Only RL** and **Digital-Twin RL**: the trained PPO agents
```bash
python src/control/evaluate.py          # add --fast if you trained with --fast
```

### Step 5: Parameter Sensitivity Analysis (Pareto Ablation Sweep)
Trains one agent per fidelity weight ($w_{\text{fidelity}} \in [0, 1, 5, 10, 20]$) with the same budget and evaluates each on the same seeds:
```bash
python src/control/ablation.py          # add --fast for a shorter sweep
```

### Step 6: Launch Local Command Center Dashboard
Launches the interactive dashboard locally on your machine:
```bash
streamlit run src/app.py
```
Open **`http://localhost:8501`** in your browser to view your local results.

---

## 🏗️ System Architecture

```
                                  +-----------------------+
                                  | Overhead Drone Video  |
                                  +-----------------------+
                                              |
                                              v
                               +-----------------------------+
                               | Vision (YOLOv8 + ByteTrack)|
                               +-----------------------------+
                                              |
                                              v
+------------------------+        +-----------------------+
| Optuna Bayesian Opt.   | -----> | SUMO Microsimulator   |
| (Krauss Driver Physics)|        | (Digital Twin Engine) |
+------------------------+        +-----------------------+
                                              |
                                              v
                               +-----------------------------+
                               | LSTM Queue Predictor        |
                               | (30 s queue forecast)       |
                               +-----------------------------+
                                              |
                                              v
                               +-----------------------------+
                               | PPO Reinforcement Learning  |
                               | (Fidelity-Constrained Agent)|
                               +-----------------------------+
                                              |
                                              v
                 Reward = -[w_delay * Delay] - [w_fidelity * Path_Deviation]
                                              |
                                              v
                               +-----------------------------+
                               | Streamlit Command Center    |
                               | (http://localhost:8501)     |
                               +-----------------------------+
```

---

## 📊 Benchmarking Results

**Status: results need to be regenerated.** The numbers previously shown here came from an earlier version of the code that had several problems, fixed in this version:

* The LSTM predictor was never trained, so half of the agent's observation was random output.
* The delay metric added those random predictions to the real queue counts.
* The Delay-Only agent was trained for only 1,500 timesteps, far less than the Digital-Twin agent.
* The fixed-time baseline switched phase every 5 seconds with no yellow interval.
* Training and evaluation shared one SUMO connection, and episodes were not seeded.

Run Steps 3a to 5 and the new tables will be written to `results/`.

### Current Limitations
* **Fidelity term.** Video pixels and SUMO meters are mapped to a shared frame with a bounding-box fit, not a calibrated homography. The term measures path shape (nearest point on the real path), not timing. In early tests it changes very little between control strategies.
* **Short episodes.** Each episode is the 60-second video window (12 decisions), so results are sensitive to noise. That is why evaluation uses 10 seeds and reports standard deviation.
* **Calibration.** Optuna improved median normalized RMSE from 0.704 to 0.675 (about 4%). The optimized run evaluated 100 vehicles versus 118 for the baseline, so the two numbers are not on the same set of vehicles. Trajectories are normalized per vehicle, which hides scale errors, and lane agreement is not measured (it is reported as 100% by construction).
* **Single intersection and single video.** Results may not generalize to other sites or conditions.

---

## 📁 Complete Repository Structure

```
DigitalTwin/
├── .devcontainer/
│   └── devcontainer.json               # Development container configuration
├── .streamlit/
│   └── config.toml                     # Streamlit dashboard styling configuration
├── configs/
│   ├── empty.rou.xml                   # Dynamic SUMO vehicle route template
│   └── version.net.xml                 # Calibrated 4-way intersection SUMO network
├── data/
│   ├── gg.csv                          # Manual ground-truth departure counts
│   └── input.mp4                       # Source overhead video (from YouTube)
├── experiments/
│   ├── calibration_bayesopt.yaml       # Optuna parameter bounds & settings
│   ├── rl_config.yaml                  # Full RL training hyperparameters
│   └── rl_config_fast.yaml             # Fast RL training hyperparameters
├── models/
│   ├── yolov8n.pt                      # YOLOv8 vehicle detection model weights
│   └── queue_predictor.pt              # Trained LSTM queue predictor
├── outputs/
│   ├── best_params.json                # Calibrated Krauss car-following parameters
│   ├── calibrated.rou.xml              # Route file generated with calibrated physics
│   ├── fcd.xml                         # Full Floating Car Data simulation log
│   ├── fidelity_histograms.png         # Calibration error distribution histograms
│   ├── matched_trajectories.json       # Trajectory matching validation data
│   ├── micro_metrics.json              # Microscopic trajectory evaluation data
│   ├── optuna_study.db                 # SQLite database of Optuna calibration trials
│   ├── sumo_state.json                 # Simulated SUMO trajectory state
│   ├── traffic_data.json               # Vision-extracted video trajectories
│   ├── tripinfo.xml                    # SUMO completed trip metrics
│   ├── xy_overlays.png                 # Microscopic trajectory spatial overlays
│   ├── dashboard/                      # Static figure assets
│   ├── experiments/                    # Multi-scenario experiment figures & logs
│   └── rl_logs/                        # Full RL training logs & model checkpoints
├── results/
│   ├── ablation_metrics.csv            # Pareto sensitivity weights dataset
│   ├── baseline_metrics_summary.csv    # Uncalibrated baseline metrics
│   ├── evaluation_metrics.csv          # Final benchmark comparison metrics
│   └── optimized_metrics_summary.csv   # Calibrated optimization summary
├── src/
│   ├── app.py                          # Streamlit command center dashboard
│   ├── traffic_master.py               # Vision pipeline (YOLOv8 + ByteTrack + Kalman)
│   ├── traci_runner.py                 # Runs SUMO replays through TraCI
│   ├── trajectory_analyzer.py          # Video vs SUMO trajectory comparison
│   ├── extract_sumo_state.py           # Exports SUMO state to JSON
│   ├── dashboard_generator.py          # Static figure generation
│   ├── comprehensive_comparison.py     # Vision vs GT volume/turn validator
│   ├── calibration/                    # Module 2: Physics Calibration
│   │   ├── evaluate_baseline.py
│   │   ├── evaluate_optimized.py
│   │   ├── match_real_sim.py
│   │   ├── metrics.py
│   │   ├── objective.py
│   │   ├── optimizer.py                # Main Optuna optimization runner
│   │   └── report.py
│   ├── control/                        # Module 3 & 4: RL Control & Evaluation
│   │   ├── ablation.py                 # Fidelity-weight sweep (mean and std)
│   │   ├── env.py                      # SumoDTEnv Gymnasium environment
│   │   ├── evaluate.py                 # Multi-seed strategy evaluation
│   │   ├── predictor.py                # LSTM queue predictor
│   │   ├── train_predictor.py          # Trains and validates the predictor
│   │   ├── trainer.py                  # Shared PPO training routine
│   │   ├── train.py                    # Digital-Twin agent training
│   │   ├── train_baseline.py           # Delay-Only agent training
│   │   └── train_fast.py               # Same as train.py --fast
│   └── experiments/                    # Multi-Scenario Experiments
│       ├── generate_scenario_sumo_files.py
│       ├── run_split_study.py
│       └── scenario_runner.py
```

---

## 📄 License & Usage
This project is open-source research licensed under the [MIT License](LICENSE).
