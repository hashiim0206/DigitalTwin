# CityFlow Digital-Twin-in-the-Loop AI Traffic Control

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://digitaltwinai.streamlit.app/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![SUMO](https://img.shields.io/badge/simulator-SUMO_1.18+-green.svg)](https://eclipse.dev/sumo/)

An advanced **Digital-Twin-in-the-Loop** Reinforcement Learning (RL) traffic signal controller. The system extracts real-world vehicle trajectories from drone video, calibrates microscopic car-following physics via Optuna Bayesian Optimization, and trains a proactive Proximal Policy Optimization (PPO) agent constrained by a spatial fidelity penalty.

---

## 🌐 Live Interactive Command Center
Access the live web dashboard: **[https://digitaltwinai.streamlit.app/](https://digitaltwinai.streamlit.app/)**

The dashboard features 5 interactive analytics modules:
1. **System Validation**: Real-world drone video detection vs. ground truth turn accuracy.
2. **Microsimulation Tuning**: Optuna Krauss physics calibration parameter deltas.
3. **AI Controller Optimization**: Live PPO convergence metrics (40,000+ timesteps) + XAI Decision Transparency.
4. **Performance Analytics**: Benchmark table & bar charts comparing Fixed-Time, Delay-Only RL, and Digital-Twin RL.
5. **Sensitivity Analysis**: Pareto frontier trade-off curve across fidelity penalty weights.

---

## 🚀 System Architecture

```
[ Overhead Drone Video ] ──> [ Vision Pipeline (YOLO + DeepSORT) ]
                                            │
                                            ▼
[ SUMO Microsimulator ] <── [ Optuna Bayesian Physics Calibration ]
          │
          ▼
[ PyTorch LSTM Predictor ] ──> [ PPO RL Signal Agent ]
                                     │
                                     ▼
                  [ Reward = -Delay - w_fidelity * Spatial_RMSE ]
```

### Key Technical Innovations
* **Digital Twin Calibration**: Optuna Bayesian Optimization tunes Krauss car-following parameters (`tau`, `accel`, `decel`, `minGap`, `sigma`) over 50 trials, minimizing Spatial RMSE against real trajectories.
* **Proactive LSTM Predictor**: Rolling 60-second queue history buffer feeds a PyTorch LSTM model predicting 30-second arrival surges (8-feature observation space).
* **Fidelity Penalty**: Penalizes the RL agent if simulated vehicles deviate from real-world trajectory realism.
* **Explainable AI (XAI)**: Decision transparency engine outputting real-time feature attributions for every signal phase change.
* **Environmental & Safety Assessment**: Tracks TraCI HBEFA CO2 emissions and surrogate safety conflicts (Time-To-Collision < 1.5s, Hard Braking < -4.5 m/s²).

---

## 🛠️ Quick Start & Execution

### 1. Installation
```bash
git clone https://github.com/hashiim0206/DigitalTwin.git
cd DigitalTwin
pip install -r requirements.txt
```

### 2. Run Commands

* **Launch Streamlit Dashboard**:
  ```bash
  streamlit run src/app.py
  ```

* **Run Strategy Evaluation Benchmark**:
  ```bash
  python src/control/evaluate.py
  ```

* **Run RL Agent Training**:
  ```bash
  python src/control/train.py
  ```

* **Run Physics Calibration (Optuna)**:
  ```bash
  python src/calibration/optimizer.py
  ```

* **Run Sensitivity Ablation Sweep**:
  ```bash
  python src/control/ablation.py
  ```

---

## 📁 Repository Structure

```
DigitalTwin/
├── data/
│   └── gg.csv                          # Ground truth vehicle departure counts
├── experiments/
│   ├── calibration_bayesopt.yaml       # Optuna parameter search bounds
│   └── rl_config.yaml                  # PPO & environment hyperparameter config
├── outputs/
│   ├── traffic_data.json               # Extracted drone video trajectories
│   ├── sumo_state.json                 # Simulated SUMO trajectory state
│   ├── best_params.json                # Calibrated Krauss physics parameters
│   └── rl_logs/                        # Model checkpoints & evaluations.npz
├── results/
│   ├── evaluation_metrics.csv          # Benchmarking metrics (Delay, Throughput, CO2, Safety)
│   └── ablation_metrics.csv            # Pareto sensitivity tradeoff data
├── src/
│   ├── app.py                          # Streamlit command center dashboard
│   ├── calibration/                    # Optuna Bayesian calibration modules
│   ├── control/                        # Gym environment, PPO training & evaluation scripts
│   └── comprehensive_comparison.py     # Trajectory accuracy validation helper
└── requirements.txt
```

---

## 📜 Citation & License
Developed for advanced transportation research in AI-driven urban traffic signal control and Digital Twin simulation-to-reality transfer.
