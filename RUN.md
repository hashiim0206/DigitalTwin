# How to run

Everything the project shows (network, signal plan, metrics, models, demo video,
dashboard) is created by the code; nothing is pre-generated.

## Windows: double-click, in order

Open the `windows` folder and double-click:

| File | What it does | Time |
|---|---|---|
| `1_setup.bat` | Creates `venv` and installs everything, including SUMO. Once only. | about 10 min |
| `2_run_pipeline.bat` | Builds the twin and writes every result and the demo video. | about 20 to 30 min |
| `2b_resume_pipeline.bat` | Continues a stopped run, skipping finished steps. | |
| `3_view_in_sumo.bat` | Opens the SUMO GUI with the twin over the video background. | |
| `4_dashboard.bat` | Opens the dashboard at http://localhost:8501. | |
| `5_train_quick.bat` | Short RL training run (both agents) and evaluation. | about 40 min |

Requirements: Windows with Python 3.10 or 3.11 (python.org or Anaconda). Nothing else.

The sections below are the same steps as terminal commands (any OS).

## 1. One-time setup (about 10 minutes)

```bash
python -m venv venv
venv\Scripts\activate             # Windows (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt   # includes SUMO (eclipse-sumo)
winget install ffmpeg             # optional: H.264 demo video (without it, OpenCV is used)
```

Close and reopen the terminal after installing ffmpeg, then activate the environment again.

## 2. Build the digital twin (about 20 to 30 minutes on a laptop CPU)

```bash
python run_pipeline.py
```

Each step prints what it is doing and how long it took. The accuracy table is printed at the
`accuracy` step. To rerun part of it: `python run_pipeline.py --from calibrate`.

Then check that everything works:

```bash
pytest tests                      # expected: 7 passed
```

## 3. See the results

| What | Command or file |
|---|---|
| SUMO GUI, twin driving over the real intersection | `python src/view_in_sumo.py` (add `--free-run` for pure simulation) |
| Dashboard with every result | `streamlit run src/app.py`, then open http://localhost:8501 |
| Side-by-side demo video | `outputs/demo.mp4` |
| Network over the video | `outputs/network_check.png` |
| All numbers | `results/*.json` |

## 4. Train and compare the RL signal controllers

Training prints progress every 2% with the time remaining.

| Setting | Steps | Time per agent (laptop CPU) | Use |
|---|---|---|---|
| `--quick` | 12,000 | about 20 min | check that training works; too short for conclusions |
| `--fast` | 100,000 | about 3 h | results |
| (none) | 300,000 | about 8 h | final results |

```bash
python src/control/train.py --quick            # Digital-Twin agent
python src/control/train_baseline.py --quick   # Delay-Only agent (same budget)
python src/control/evaluate.py --quick         # results/evaluation_metrics.csv
```

The two training commands can run at the same time in two terminals. Use the same flag
(`--quick` or `--fast`) for training and evaluation. Stop a run with Ctrl+C; the model trained
so far is saved.

Watch a trained agent control the signal in SUMO:

```bash
python src/view_in_sumo.py --model outputs/rl_logs_quick/best_model.zip
```

## 5. Optional: better detection with a GPU

`src/vision/finetune_detector.py` fine-tunes YOLOv8 on aerial images (VisDrone). Run it on
Google Colab or a GPU machine, copy the weights to `models/`, set the model path in
`src/vision/extract_tracks.py`, and rerun `python run_pipeline.py`.
