# Legacy (previous version of the pipeline)

Kept for reference and for reproducing the ASCE ICTD 2026 paper. Not used by
the current pipeline (`run_pipeline.py`), and its numbers are NOT current results.

Known problems in this version (fixed in the current pipeline):
* The LSTM predictor was never trained (random weights).
* The delay metric added those random predictions to real queue counts.
* The Delay-Only agent got 1,500 training steps vs many more for the other agent.
* The fixed-time baseline switched phase every 5 s with no yellow.
* ByteTrack produced very short, fragmented tracks; north-south cars were
  labeled "traffic light" by the COCO model and dropped.
* The SUMO network (`configs/version.net.xml`) had 7 identical lanes per
  approach, no medians and no slip lanes.
* Fidelity compared pixels with meters using hard-coded normalization.
* The trained RL models in `outputs/rl_logs*` use an 8-value observation and
  do not load in the current environment.
