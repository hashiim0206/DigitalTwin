# Running the project in Antigravity

Everything below runs from the Antigravity terminal in the project folder.
Every number, image and video the project shows is produced by these commands.

## 1. One-time setup (about 10 minutes)

```bash
# 1. Python environment
python -m venv venv
venv\Scripts\activate            # Windows
# source venv/bin/activate       # Mac / Linux

# 2. Packages (includes SUMO through the eclipse-sumo package)
pip install -r requirements.txt

# 3. ffmpeg, only needed for the demo video
winget install ffmpeg            # Windows
# brew install ffmpeg            # Mac

# 4. Check that SUMO and the environment work
pytest tests                     # expected: 7 passed
```

If `pytest` cannot find `sumo`, close and reopen the terminal (so the new
PATH is loaded) and run it again.

## 2. Build and check the digital twin (about 10 minutes)

```bash
python run_pipeline.py
```

This runs, in order:

| Step | What it does | Output |
|---|---|---|
| vision | detects and tracks every vehicle in `data/input.mp4` | `outputs/traffic_data.json`, `results/vision_metrics.json` |
| network | builds the SUMO network from the video geometry | `configs/intersection.net.xml`, `outputs/network_check.png` |
| signal | estimates the real signal plan from the video | `configs/observed_signal.yaml` |
| calibrate | tunes driver behavior to match the video | `outputs/best_params.json`, `results/calibration_metrics.json` |
| accuracy | measures how close the twin is to the video | `results/twin_accuracy.json` (also printed) |
| predictor | trains the LSTM queue predictor | `models/queue_predictor.pt` |
| demo | renders the side-by-side video | `outputs/demo.mp4` |

To rerun part of it: `python run_pipeline.py --from calibrate` or
`python run_pipeline.py --only accuracy demo`.

## 3. Check the results

* The accuracy table is printed at the end of the `accuracy` step.
* Open `outputs/network_check.png` to see the SUMO network over the video.
* Open `outputs/demo.mp4`: same ID and color = same vehicle in the video and in SUMO.
* Dashboard with everything: `streamlit run src/app.py`, then open http://localhost:8501

## 4. Train and compare the RL signal controllers (hours, run when you have time)

```bash
python src/control/train.py --fast            # Digital-Twin agent, about 1.5 to 2 h
python src/control/train_baseline.py --fast   # Delay-Only agent, same budget
python src/control/evaluate.py --fast         # results/evaluation_metrics.csv
python src/control/ablation.py --fast         # optional, results/ablation_metrics.csv
```

The two training commands can run at the same time in two terminals.
Then refresh the dashboard (RL Control tab), or render the demo with the
trained agent controlling the signal:

```bash
python src/render_demo.py --model outputs/rl_logs_fast/best_model.zip --out outputs/demo_rl.mp4
```

## 5. Optional: better detection with a GPU

`src/vision/finetune_detector.py` fine-tunes YOLOv8 on aerial images
(VisDrone). Run it on Google Colab or a GPU machine, copy the trained
weights to `models/`, update the model path in
`src/vision/extract_tracks.py`, and rerun `python run_pipeline.py`.
