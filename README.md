# CityFlow Digital-Twin-in-the-Loop AI Traffic Control

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![SUMO 1.18+](https://img.shields.io/badge/simulator-SUMO_1.18+-green.svg)](https://eclipse.dev/sumo/)
[![PyTorch 2.0+](https://img.shields.io/badge/deep_learning-PyTorch_2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Optuna](https://img.shields.io/badge/optimization-Optuna_Bayesian-blue.svg)](https://optuna.org/)
[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://digitaltwinai.streamlit.app/)

An advanced **Digital-Twin-in-the-Loop** Reinforcement Learning (RL) traffic signal controller. The system extracts real-world vehicle trajectories from overhead drone video, calibrates microscopic car-following physics via Optuna Bayesian Optimization, and trains a proactive Proximal Policy Optimization (PPO) agent enhanced by a PyTorch LSTM Traffic Flow Predictor and constrained by a spatial fidelity penalty.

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

### Step 1: System Trajectory Validation
Validates vision-extracted vehicle counts against ground-truth departure data:
```bash
python src/comprehensive_comparison.py
```

### Step 2: Physics Calibration (Optuna Bayesian Optimization)
Calibrates Krauss driver model parameters (`tau`, `accel`, `decel`, `minGap`, `sigma`) over 50 simulated trials:
```bash
python src/calibration/optimizer.py
```

### Step 3: AI Controller Training (PPO + PyTorch LSTM Predictor)
* **Fast Prototyping Run (~2 Hours / 300K timesteps)**:
  ```bash
  python src/control/train_fast.py
  ```
* **Full Convergence Run (2,000,000 timesteps)**:
  ```bash
  python src/control/train.py
  ```

### Step 4: Control Strategy Evaluation & Benchmarking
Evaluates legacy Fixed-Time, standard Delay-Only RL, and Digital-Twin RL in SUMO, generating `results/evaluation_metrics.csv`:
```bash
python src/control/evaluate.py
```

### Step 5: Parameter Sensitivity Analysis (Pareto Ablation Sweep)
Runs Pareto tradeoff sweep across fidelity penalty weights ($w_{\text{fidelity}} \in [0.0, 1.0, 5.0, 10.0, 20.0]$):
```bash
python src/control/ablation.py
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
                               | (http://localhost:8501)     |
                               +-----------------------------+
```

---

## 📊 Benchmarking Results

| Strategy | Total Delay (veh-s) | Spatial RMSE (Fidelity) | Throughput (veh) | CO2 Emissions (g) | Safety Conflicts |
|---|---|---|---|---|---|
| **Fixed-Time** | 262.2 | **3.968** | **218.0** | **1,086.6** | 23.7 |
| **Delay-Only RL** | 247.2 | 4.047 | 217.0 | 1,146.5 | 21.7 |
| 🏆 **Digital-Twin RL (Ours)** | **226.7** (-13.5%) | 4.048 | 214.7 | 1,153.9 | **22.0** |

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
│   ├── experiments/                    # Multi-scenario experiment figures & logs
│   └── rl_logs/                        # Full RL training logs & model checkpoints
├── results/
│   ├── ablation_metrics.csv            # Pareto sensitivity weights dataset
│   ├── baseline_metrics_summary.csv    # Uncalibrated baseline metrics
│   ├── evaluation_metrics.csv          # Final benchmark comparison metrics
│   └── optimized_metrics_summary.csv   # Calibrated optimization summary
├── src/
│   ├── app.py                          # Streamlit command center dashboard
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
```

---

## 📜 Citation

If you use this Digital Twin framework, PyTorch LSTM predictive model, or codebase in your academic research, please cite:

```bibtex
@article{digitaltwin_traffic_2026,
  title={Digital-Twin-in-the-Loop AI Traffic Signal Control: Constrained Reinforcement Learning for Sim-to-Real Transfer},
  author={Transportation \& Intelligent Infrastructure Research Group},
  journal={Department of Civil \& Environmental Engineering},
  year={2026},
  url={https://digitaltwinai.streamlit.app/}
}
```

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
