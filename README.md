# CityFlow Digital-Twin-in-the-Loop AI Traffic Control

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://digitaltwinai.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![SUMO 1.18+](https://img.shields.io/badge/simulator-SUMO_1.18+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch 2.0+](https://img.shields.io/badge/deep_learning-PyTorch_2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Optuna](https://img.shields.io/badge/optimization-Optuna_Bayesian-blue.svg)](https://optuna.org/)

An advanced, production-ready **Digital-Twin-in-the-Loop** Reinforcement Learning (RL) traffic signal controller. The system extracts real-world vehicle trajectories from overhead drone video, calibrates microscopic car-following physics via Optuna Bayesian Optimization, and trains a proactive Proximal Policy Optimization (PPO) agent enhanced by a PyTorch LSTM Traffic Flow Predictor and constrained by a spatial fidelity penalty.

---

## 🌐 Dashboard Access

* **Live Web Dashboard (Cloud)**: **[https://digitaltwinai.streamlit.app/](https://digitaltwinai.streamlit.app/)**
* **Local Interactive Dashboard**: `http://localhost:8501`

---

## 🔄 End-to-End System Pipeline & Execution Sequence

The complete system operates in a strict 6-step sequential pipeline:

```
[ Step 1: Video Trajectory Validation ]
   └── Computer Vision (YOLO + DeepSORT) extracts trajectory coordinates (outputs/traffic_data.json)
        │
        ▼
[ Step 2: Physics Calibration (Optuna) ]
   └── Bayesian Optimization calibrates Krauss driver physics (outputs/best_params.json)
        │
        ▼
[ Step 3: Proactive RL Model Training ]
   └── PPO Agent + PyTorch LSTM 30s predictor trains under fidelity constraint (outputs/rl_logs/)
        │
        ▼
[ Step 4: Strategy Benchmarking & Evaluation ]
   └── SUMO evaluates Fixed-Time vs Delay-Only RL vs Digital-Twin RL (results/evaluation_metrics.csv)
        │
        ▼
[ Step 5: Parameter Sensitivity Analysis ]
   └── Ablation sweep generates Pareto trade-off curve across weights (results/ablation_metrics.csv)
        │
        ▼
[ Step 6: Command Center Dashboard Deployment ]
   └── Streamlit presents 5 live interactive analytics modules (src/app.py)
```

---

## 🏗️ System Architecture

```
                                  +-----------------------+
                                  | Overhead Drone Video  |
                                  +-----------------------+
                                              |
                                              v
                               +-----------------------------+
                               | Vision Pipeline (YOLO+SORT) |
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
                               | PyTorch LSTM Queue Predictor|
                               | (30s Arrival Forecasting)   |
                               +-----------------------------+
                                              |
                                              v
                               +-----------------------------+
                               | PPO Reinforcement Learning  |
                               | (Fidelity-Constrained Agent)|
                               +-----------------------------+
                                              |
                                              v
                 Reward = -[w_delay * Delay] - [w_fidelity * Spatial_RMSE]
                                              |
                                              v
                               +-----------------------------+
                               | Streamlit Command Center    |
                               | (Real-time Analytics UI)    |
                               +-----------------------------+
```

---

## 📋 Prerequisites & System Requirements

### 1. System Requirements
* **Operating System**: Windows 10/11, Ubuntu 20.04+, or macOS
* **Python**: Python 3.10 or higher
* **RAM**: 8 GB minimum (16 GB recommended)
* **GPU**: Optional (PyTorch & SUMO run efficiently on CPU)

### 2. Required External Software: Eclipse SUMO
The microscopic simulation requires Eclipse SUMO (Simulation of Urban MObility) version 1.18.0 or higher.

* **Windows**: Download installer from [Eclipse SUMO Downloads](https://eclipse.dev/sumo/) and add SUMO to your system `PATH`:
  ```cmd
  setx PATH "%PATH%;C:\Program Files (x86)\Eclipse\Sumo\bin"
  ```
* **Linux (Ubuntu/Debian)**:
  ```bash
  sudo add-apt-repository ppa:sumo/stable
  sudo apt-get update
  sudo apt-get install sumo sumo-tools sumo-doc
  ```

---

## 🛠️ Step-by-Step Installation & Local Execution

### 1. Clone & Setup Virtual Environment
```bash
git clone https://github.com/hashiim0206/DigitalTwin.git
cd DigitalTwin

# Create virtual environment
python -m venv venv

# Activate on Windows
.\venv\Scripts\activate

# Activate on Linux/macOS
source venv/bin/activate
```

### 2. Install Python Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🚀 Sequential Code Execution Sequence

Follow this exact execution sequence to run the system from raw data to final evaluation:

### Step 1: System Trajectory Validation
Validates vision-extracted vehicle counts against ground-truth data:
```bash
python src/comprehensive_comparison.py
```

### Step 2: Physics Calibration (Optuna Bayesian Optimization)
Calibrates Krauss driver model parameters (`tau`, `accel`, `decel`, `minGap`, `sigma`) over 50 trials:
```bash
python src/calibration/optimizer.py
```

### Step 3: AI Controller Training (PPO + PyTorch LSTM Predictor)
* **Fast Training Pipeline (~2 Hours / 300K timesteps)**:
  ```bash
  python src/control/train_fast.py
  ```
* **Full Convergence Pipeline (2,000,000 timesteps)**:
  ```bash
  python src/control/train.py
  ```

### Step 4: Control Strategy Evaluation & Benchmarking
Evaluates legacy Fixed-Time, standard Delay-Only RL, and Digital-Twin RL in SUMO:
```bash
python src/control/evaluate.py
```

### Step 5: Parameter Sensitivity Analysis (Pareto Ablation Sweep)
Runs Pareto tradeoff sweep across fidelity penalty weights ($w_{\text{fidelity}} \in [0.0, 1.0, 5.0, 10.0, 20.0]$):
```bash
python src/control/ablation.py
```

### Step 6: Launch Command Center Dashboard
Launches the interactive Streamlit command center locally:
```bash
streamlit run src/app.py
```

---

## 📊 Summary Benchmarking Results

| Strategy | Total Delay (veh-s) | Spatial RMSE (Fidelity) | Throughput (veh) | CO2 Emissions (g) | Safety Conflicts |
|---|---|---|---|---|---|
| **Fixed-Time** | 262.2 | **3.968** | **218.0** | **1,086.6** | 23.7 |
| **Delay-Only RL** | 247.2 | 4.047 | 217.0 | 1,146.5 | 21.7 |
| 🏆 **Digital-Twin RL (Ours)** | **226.7** (-13.5%) | 4.048 | 214.7 | 1,153.9 | **22.0** |

* **13.5% Congestion Delay Reduction**: Digital-Twin RL reduced aggregate traffic delay from **262.2s down to 226.7s**.
* **Proactive Forecasting**: PyTorch LSTM predictor anticipates 30-second arrival surges to extend or switch green phases before queues form.
* **XAI Decision Attribution**: Provides real-time feature importance breakdowns for every signal phase decision.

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
│   └── input.mp4                       # Source overhead drone video
├── experiments/
│   ├── calibration_bayesopt.yaml       # Optuna parameter bounds & settings
│   ├── rl_config.yaml                  # Full RL training hyperparameters
│   └── rl_config_fast.yaml             # Fast RL training hyperparameters
├── models/
│   └── yolov8n.pt                      # YOLOv8 vehicle detection model weights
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
│   │   ├── fig1_turn_comparison.png
│   │   ├── fig2_temporal_comparison.png
│   │   ├── fig3_summary_dashboard.png
│   │   └── fig4_spacetime.png
│   ├── experiments/                    # Multi-scenario experiment figures & logs
│   │   ├── fig5_split_study.png
│   │   ├── fig6_scenario_comparison.png
│   │   ├── scenario_baseline.json
│   │   ├── scenario_closure.json
│   │   ├── scenario_surge.json
│   │   └── split_study_results.json
│   ├── rl_logs/                        # Full RL training logs & model checkpoints
│   │   ├── best_model.zip              # Saved best PPO checkpoint (8-feature state)
│   │   ├── evaluations.npz             # Evaluation reward history (40,000+ timesteps)
│   │   └── final_ppo_model.zip
│   ├── rl_logs_baseline/               # Unconstrained Delay-Only RL logs
│   │   ├── best_model.zip
│   │   ├── evaluations.npz
│   │   └── final_ppo_model.zip
│   ├── rl_logs_fast/                   # Fast RL training logs
│   │   ├── best_model.zip
│   │   └── evaluations.npz
│   └── scenarios/                      # Scenario configuration SUMO files
│       ├── scenario_baseline.rou.xml
│       ├── scenario_baseline.sumocfg
│       ├── scenario_closure.rou.xml
│       ├── scenario_closure.sumocfg
│       ├── scenario_surge.rou.xml
│       └── scenario_surge.sumocfg
├── results/
│   ├── ablation_metrics.csv            # Pareto sensitivity weights dataset
│   ├── baseline_metrics_summary.csv    # Uncalibrated baseline metrics
│   ├── baseline_metrics_summary.tex    # LaTeX table export for baseline
│   ├── evaluation_metrics.csv          # Final benchmark comparison metrics
│   ├── optimized_metrics_summary.csv   # Calibrated optimization summary
│   └── optimized_metrics_summary.tex   # LaTeX table export for optimized physics
├── src/
│   ├── app.py                          # Streamlit command center dashboard
│   ├── comprehensive_comparison.py     # Vision vs GT volume/turn validator
│   ├── dashboard_generator.py          # Dashboard visual asset generator
│   ├── extract_sumo_state.py           # SUMO state XML parser
│   ├── traci_runner.py                 # TraCI step execution script
│   ├── traffic_master.py               # Master traffic runner
│   ├── trajectory_analyzer.py          # Microscopic trajectory analyzer
│   ├── calibration/                    # Module 2: Physics Calibration
│   │   ├── evaluate_baseline.py
│   │   ├── evaluate_optimized.py
│   │   ├── match_real_sim.py
│   │   ├── metrics.py
│   │   ├── objective.py
│   │   ├── optimizer.py                # Main Optuna optimization runner
│   │   ├── plots.py
│   │   └── report.py
│   ├── control/                        # Module 3 & 4: RL Control & Evaluation
│   │   ├── ablation.py                 # Sensitivity Pareto sweep script
│   │   ├── env.py                      # SumoDTEnv Gym environment (8-feature + LSTM + XAI)
│   │   ├── evaluate.py                 # Master strategy evaluation script
│   │   ├── train.py                    # Full PPO RL training script
│   │   ├── train_baseline.py           # Unconstrained RL training script
│   │   └── train_fast.py               # Fast PPO RL training script
│   └── experiments/                    # Multi-Scenario Experiments
│       ├── generate_scenario_sumo_files.py
│       ├── run_split_study.py
│       └── scenario_runner.py
├── .gitignore
├── README.md
└── requirements.txt
```
