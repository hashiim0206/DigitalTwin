"""
app.py
Streamlit dashboard for the intersection digital twin. It only reads the files
written by the pipeline (run_pipeline.py) and the RL scripts; if a file is
missing, the tab shows the command that creates it.

Run: python src/launch_dashboard.py   (or: streamlit run src/app.py)
"""

import json
import os

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import yaml

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(BASE, 'results')
OUT = os.path.join(BASE, 'outputs')
CFG = os.path.join(BASE, 'configs')

st.set_page_config(page_title="Intersection Digital Twin", layout="wide")

DIRS = {'north': 'North', 'south': 'South', 'east': 'East', 'west': 'West'}
PHASES = {'ns_left+ns_through': 'North-South green (left + through)',
          'ns_through': 'North-South through', 'ns_left': 'North-South left',
          'ew_left': 'East-West protected left', 'ew_through': 'East-West through',
          'all_red': 'All red'}
PARAMS = {'accel': 'Acceleration (m/s²)', 'decel': 'Deceleration (m/s²)',
          'sigma': 'Driver imperfection (sigma)', 'minGap': 'Minimum gap (m)',
          'tau': 'Reaction time (s)', 'speedFactor': 'Speed factor'}
ERRORS = {'objective_m': 'Calibration objective (m)', 'speed_error_mps': 'Speed error (m/s)',
          'position_error_m': 'Mean position error (m)', 'median_error_m': 'Median position error (m)',
          'missing_share': 'Unmatched vehicles (share)'}


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def missing(cmd):
    st.info(f"Not generated yet. Run `{cmd}`")


def phase_name(name):
    if name.startswith('yellow:'):
        return 'Yellow'
    return PHASES.get(name, name)


def movement_name(m):
    a, b = m.split('->')
    return f"{DIRS.get(a, a)} → {DIRS.get(b, b)}"


vis = load_json(os.path.join(RES, 'vision_metrics.json'))
acc = load_json(os.path.join(RES, 'twin_accuracy.json'))
cal = load_json(os.path.join(RES, 'calibration_metrics.json'))
sig_path = os.path.join(CFG, 'observed_signal.yaml')
sig = yaml.safe_load(open(sig_path)) if os.path.exists(sig_path) else None
demo = os.path.join(OUT, 'demo.mp4')

st.title("Intersection Digital Twin")
st.caption("A SUMO digital twin of a real signalized intersection, built from drone video "
           "and controlled through TraCI, for testing RL signal control. "
           "[Code on GitHub](https://github.com/hashiim0206/digitaltwin)")

tabs = st.tabs(["Overview", "Vision", "Network & Signal", "Twin Accuracy", "Traffic Flow",
                "Calibration", "RL Control"])

# ---------------------------------------------------------------- Overview
with tabs[0]:
    c = st.columns(4)
    if acc:
        c[0].metric("Vehicles simulated",
                    f"{acc['coverage']['simulated_vehicles']} / {acc['coverage']['tracked_vehicles']}")
        c[1].metric("Synced cars within 5 m", f"{acc['synced']['within_5m_pct']}%")
        tj = acc['flow']['total_through_junction']
        c[2].metric("Through the junction (video / twin)", f"{tj['video']} / {round(tj['twin'])}")
    if sig:
        c[3].metric("Signal cycle", f"{round(sum(d for _, d in sig['plan']), 1)} s")
    if os.path.exists(demo):
        st.video(demo)
        st.caption("Left: drone video with tracked vehicles. Right: the SUMO twin. "
                   "Same ID and color = same vehicle.")
    else:
        missing("python src/render_demo.py")

# ------------------------------------------------------------------ Vision
with tabs[1]:
    if vis:
        c = st.columns(4)
        c[0].metric("Tracked cars per frame", vis['mean_tracked_per_frame'])
        c[1].metric("Vehicles", vis['vehicles'])
        c[2].metric("Median track length", f"{vis['track_seconds_median']} s")
        c[3].metric("Broken tracks joined", vis['fragments_joined'])
        if vis.get('detections_by_source'):
            names = {'yolo': 'YOLOv8', 'yolo_rot90': 'YOLOv8, rotated 90°', 'motion': 'Motion'}
            src = pd.DataFrame({'Detector': [names.get(k, k) for k in vis['detections_by_source']],
                                'Detections': list(vis['detections_by_source'].values())})
            st.subheader("Detections by detector")
            st.altair_chart(alt.Chart(src).mark_bar().encode(
                x='Detections:Q', y=alt.Y('Detector:N', sort='-x', title='')), width='stretch')
        st.caption("YOLOv8, YOLOv8 on the frame rotated 90° for north-south cars, and background "
                   "subtraction for moving cars, tracked with ByteTrack.")
    else:
        missing("python run_pipeline.py")

# -------------------------------------------------------- Network & Signal
with tabs[2]:
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Road network")
        img = os.path.join(OUT, 'network_check.png')
        if os.path.exists(img):
            st.image(img, caption="SUMO lanes drawn over the intersection")
        else:
            missing("python run_pipeline.py")
    with col2:
        st.subheader("Signal plan")
        if sig:
            t, rows = 0.0, []
            for name, d in sig['plan']:
                rows.append({'Phase': phase_name(name), 'Start (s)': round(t, 1), 'Duration (s)': d})
                t += d
            st.dataframe(pd.DataFrame(rows), width='stretch', hide_index=True)
            st.caption("Measured from when vehicles cross each stop line in the video.")
        else:
            missing("python run_pipeline.py")

# ----------------------------------------------------------- Twin Accuracy
with tabs[3]:
    if acc:
        cols = ('within_5m_pct', 'within_10m_pct', 'median_error_m')
        rows = [{'Test': 'Synced to the video', **{k: acc['synced'][k] for k in cols}}]
        for h, r in acc['forecast'].items():
            rows.append({'Test': f'Forecast {h} ahead: twin', **{k: r['twin'][k] for k in cols}})
            rows.append({'Test': f'Forecast {h} ahead: keep-speed baseline',
                         **{k: r['constant_velocity_baseline'][k] for k in cols}})
        rows.append({'Test': 'Free run, whole clip', **{k: acc['free_run_56s'][k] for k in cols}})
        df = pd.DataFrame(rows).rename(columns={'within_5m_pct': 'Within 5 m (%)', 'within_10m_pct': 'Within 10 m (%)',
                                                'median_error_m': 'Median error (m)'})
        st.dataframe(df, width='stretch', hide_index=True)
        st.markdown(
            "- **Synced:** TraCI keeps each observed car on its track. Measures placement on the network.\n"
            "- **Forecast:** the twin stops following the video and SUMO predicts ahead. "
            "Compared with simply keeping each car's current speed.\n"
            "- **Free run:** SUMO runs the whole clip on its own after each car enters.")
    else:
        missing("python run_pipeline.py")

# ------------------------------------------------------------ Traffic Flow
with tabs[4]:
    if acc and 'flow' in acc:
        f = acc['flow']
        c = st.columns(3)
        c[0].metric("Through the junction (video / twin)",
                    f"{f['total_through_junction']['video']} / {round(f['total_through_junction']['twin'])}")
        c[1].metric("Movements with GEH < 5", f"{f['movements_geh_below_5_pct']}%")
        c[2].metric("Moving speed (video / twin)",
                    f"{f['moving_speed_median_mps']['video']} / {f['moving_speed_median_mps']['twin']} m/s")
        mv = pd.DataFrame(f['movements'])
        mv['Movement'] = mv['movement'].map(movement_name)
        mv = mv.rename(columns={'video': 'Video', 'twin': 'Twin', 'geh': 'GEH'})[['Movement', 'Video', 'Twin', 'GEH']]
        st.subheader("Vehicles per movement")
        long = mv.melt(id_vars='Movement', value_vars=['Video', 'Twin'], var_name='Source', value_name='Vehicles')
        st.altair_chart(alt.Chart(long).mark_bar().encode(
            x=alt.X('Movement:N', title=''), y='Vehicles:Q', color='Source:N', xOffset='Source:N'),
            width='stretch')
        st.dataframe(mv, width='stretch', hide_index=True)
        st.subheader("Queue length (stop line to last standing car)")
        q = pd.DataFrame([{'Approach': DIRS.get(a, a), 'Video (m)': r['video_mean_m'], 'Twin (m)': r['twin_mean_m'],
                           'Mean difference (m)': r['mean_abs_diff_m']}
                          for a, r in f['queue_reach_per_approach'].items()])
        st.dataframe(q, width='stretch', hide_index=True)
        st.caption("GEH < 5 is the usual acceptance test for simulated counts. Twin values are "
                   "averaged over several random seeds.")
    else:
        missing("python run_pipeline.py")

# ------------------------------------------------------------- Calibration
with tabs[5]:
    if cal:
        st.subheader("Driver model parameters")
        p = pd.DataFrame({'SUMO default': cal['defaults'], 'Calibrated': cal['best_params']})
        p.index = [PARAMS.get(k, k) for k in p.index]
        st.dataframe(p, width='stretch')
        st.subheader("Error against the video")
        comp = pd.DataFrame({'SUMO default': cal['defaults_on_new_seeds'],
                             'Calibrated': cal['calibrated_on_new_seeds']}).round(2)
        comp.index = [ERRORS.get(k, k) for k in comp.index]
        st.dataframe(comp, width='stretch')
        st.caption(f"Bayesian optimization ({cal.get('trials', 50)} trials) of SUMO's Krauss "
                   "driver model, checked on random seeds not used for tuning.")
    else:
        missing("python run_pipeline.py")
    pm = load_json(os.path.join(RES, 'predictor_metrics.json'))
    if pm:
        st.subheader("Queue predictor (30 s ahead)")
        c = st.columns(2)
        c[0].metric("LSTM error (vehicles)", pm['lstm_val_mae'])
        c[1].metric("Baseline: queues stay the same (vehicles)", pm['persistence_val_mae'])

# -------------------------------------------------------------- RL Control
with tabs[6]:
    ev = os.path.join(RES, 'evaluation_metrics.csv')
    if os.path.exists(ev):
        df = pd.read_csv(ev)
        st.dataframe(df, width='stretch', hide_index=True)
        main = [c for c in df.columns if not c.endswith('std') and c != 'Strategy']
        for col in main[:3]:
            st.altair_chart(alt.Chart(df).mark_bar().encode(x=alt.X('Strategy:N', title=''), y=f'{col}:Q')
                            .properties(title=col, height=220), width='stretch')
        st.caption("Mean over 10 seeds; std columns show the spread.")
    else:
        st.info("RL training has not been run yet. Double-click `windows\\5_train_quick.bat`, "
                "or see RUN.md for longer training runs.")
    ab = os.path.join(RES, 'ablation_metrics.csv')
    if os.path.exists(ab):
        st.subheader("Fidelity weight sweep")
        st.dataframe(pd.read_csv(ab), width='stretch', hide_index=True)
    for log, label in [('rl_logs', 'full'), ('rl_logs_fast', 'fast'), ('rl_logs_quick', 'quick')]:
        npz = os.path.join(OUT, log, 'evaluations.npz')
        if os.path.exists(npz):
            d = np.load(npz)
            curve = pd.DataFrame({'Timesteps': d['timesteps'], 'Mean reward': d['results'].mean(axis=1)})
            st.subheader(f"Training curve ({label} run)")
            st.line_chart(curve.set_index('Timesteps'))
