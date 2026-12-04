"""
app.py
Streamlit dashboard for the digital twin. Every number shown is read from a
file written by the pipeline (run_pipeline.py and the RL scripts); nothing is
typed in by hand. If a file is missing, the dashboard says which command
creates it.

Run: streamlit run src/app.py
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


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def missing(cmd):
    st.info(f"Not generated yet. Run: `{cmd}`")


st.title("Intersection Digital Twin")
st.caption("Drone video → vehicle tracks → SUMO twin (controlled through TraCI) → RL signal control. "
           "All values below come from files written by the pipeline.")

tabs = st.tabs(["Vision", "Network & Signal", "Twin Accuracy", "Traffic Flow", "Calibration",
                "RL Control", "Demo"])

# ------------------------------------------------------------------ Vision
with tabs[0]:
    v = load_json(os.path.join(RES, 'vision_metrics.json'))
    if v:
        c = st.columns(4)
        c[0].metric("Tracked cars per frame", v['mean_tracked_per_frame'])
        c[1].metric("Vehicles", v['vehicles'])
        c[2].metric("Median track length", f"{v['track_seconds_median']} s")
        c[3].metric("Broken tracks joined", v['fragments_joined'])
        if v.get('detections_by_source'):
            src = pd.DataFrame({'Detector': list(v['detections_by_source']),
                                'Detections': list(v['detections_by_source'].values())})
            st.altair_chart(alt.Chart(src).mark_bar().encode(x='Detections:Q', y=alt.Y('Detector:N', sort='-x')),
                            use_container_width=True)
        st.caption("Detectors: YOLOv8, YOLOv8 on the frame rotated 90° (north-south cars), "
                   "and background subtraction (moving cars). Source: results/vision_metrics.json")
    else:
        missing("python src/vision/extract_tracks.py")

# -------------------------------------------------------- Network & Signal
with tabs[1]:
    col1, col2 = st.columns(2)
    with col1:
        img = os.path.join(OUT, 'network_check.png')
        if os.path.exists(img):
            st.image(img, caption="SUMO network (configs/intersection.net.xml) over the video background")
        else:
            missing("python src/network/build_network.py")
    with col2:
        sig = os.path.join(CFG, 'observed_signal.yaml')
        if os.path.exists(sig):
            s = yaml.safe_load(open(sig))
            st.subheader("Signal plan observed in the video")
            t, rows = 0.0, []
            for name, d in s['plan']:
                rows.append({'Phase': name, 'Start (s)': round(t, 1), 'Duration (s)': d})
                t += d
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
            st.caption("Estimated from when tracked vehicles cross each stop line "
                       "(src/calibration/estimate_signal.py).")
        else:
            missing("python src/calibration/estimate_signal.py")

# ----------------------------------------------------------- Twin Accuracy
acc = load_json(os.path.join(RES, 'twin_accuracy.json'))
with tabs[2]:
    if acc:
        st.markdown("Observed cars are synchronized to their tracks through TraCI; SUMO's calibrated "
                    "driver model and the observed signal predict what happens next.")
        rows = [
            {'Test': 'Synchronized', **{k: acc['synced'][k] for k in ('within_5m_pct', 'within_10m_pct', 'median_error_m')}},
        ]
        for h, r in acc['forecast'].items():
            rows.append({'Test': f'Forecast {h} ahead (twin)', **{k: r['twin'][k] for k in ('within_5m_pct', 'within_10m_pct', 'median_error_m')}})
            rows.append({'Test': f'Forecast {h} ahead (keep-speed baseline)',
                         **{k: r['constant_velocity_baseline'][k] for k in ('within_5m_pct', 'within_10m_pct', 'median_error_m')}})
        rows.append({'Test': 'Free run, whole clip', **{k: acc['free_run_56s'][k] for k in ('within_5m_pct', 'within_10m_pct', 'median_error_m')}})
        df = pd.DataFrame(rows).rename(columns={'within_5m_pct': 'Within 5 m (%)', 'within_10m_pct': 'Within 10 m (%)',
                                                'median_error_m': 'Median error (m)'})
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.metric("Tracked vehicles simulated", f"{acc['coverage']['simulated_vehicles']} / {acc['coverage']['tracked_vehicles']}")
        st.caption("Source: results/twin_accuracy.json (python src/evaluate_twin.py)")
    else:
        missing("python src/evaluate_twin.py")

# ------------------------------------------------------------ Traffic Flow
with tabs[3]:
    if acc and 'flow' in acc:
        f = acc['flow']
        c = st.columns(3)
        c[0].metric("Vehicles through the junction (video / twin)",
                    f"{f['total_through_junction']['video']} / {f['total_through_junction']['twin']}")
        c[1].metric("Movements with GEH < 5", f"{f['movements_geh_below_5_pct']}%")
        c[2].metric("Moving speed median (video / twin)",
                    f"{f['moving_speed_median_mps']['video']} / {f['moving_speed_median_mps']['twin']} m/s")
        mv = pd.DataFrame(f['movements'])
        long = mv.melt(id_vars='movement', value_vars=['video', 'twin'], var_name='Source', value_name='Vehicles')
        st.altair_chart(alt.Chart(long).mark_bar().encode(x=alt.X('movement:N', title=''), y='Vehicles:Q',
                                                          color='Source:N', xOffset='Source:N'),
                        use_container_width=True)
        st.dataframe(mv, use_container_width=True, hide_index=True)
        q = pd.DataFrame(f['queue_reach_per_approach']).T.reset_index().rename(columns={'index': 'Approach'})
        st.subheader("Queue reach (distance from stop line to the last standing car)")
        st.dataframe(q, use_container_width=True, hide_index=True)
        st.caption(f['note'] + " Free-running twin, averaged over seeds " + str(acc['seeds']) + ".")
    else:
        missing("python src/evaluate_twin.py")

# ------------------------------------------------------------- Calibration
with tabs[4]:
    cal = load_json(os.path.join(RES, 'calibration_metrics.json'))
    if cal:
        p = pd.DataFrame({'SUMO default': cal['defaults'], 'Calibrated': cal['best_params']})
        st.dataframe(p, use_container_width=True)
        d, c = cal['defaults_on_new_seeds'], cal['calibrated_on_new_seeds']
        comp = pd.DataFrame({'SUMO default': d, 'Calibrated': c}).round(2)
        st.dataframe(comp, use_container_width=True)
        if cal.get('params_at_search_bound'):
            st.caption("At the edge of the search range: " + ", ".join(cal['params_at_search_bound']))
        st.caption("Source: results/calibration_metrics.json (python src/calibration/calibrate_twin.py)")
    else:
        missing("python src/calibration/calibrate_twin.py")
    pm = load_json(os.path.join(RES, 'predictor_metrics.json'))
    if pm:
        st.subheader("LSTM queue predictor (30 s ahead)")
        c = st.columns(2)
        c[0].metric("LSTM validation error (veh)", pm['lstm_val_mae'])
        c[1].metric("'Queues stay the same' error (veh)", pm['persistence_val_mae'])

# -------------------------------------------------------------- RL Control
with tabs[5]:
    ev = os.path.join(RES, 'evaluation_metrics.csv')
    if os.path.exists(ev):
        df = pd.read_csv(ev)
        st.dataframe(df, use_container_width=True, hide_index=True)
        main = [c for c in df.columns if not c.endswith('std') and c != 'Strategy']
        for col in main[:3]:
            st.altair_chart(alt.Chart(df).mark_bar().encode(x=alt.X('Strategy:N', title=''), y=f'{col}:Q')
                            .properties(title=col, height=220), use_container_width=True)
        st.caption("Mean over 10 seeds; std columns show the spread. Source: results/evaluation_metrics.csv")
    else:
        missing("python src/control/train.py --fast, then train_baseline.py --fast, then evaluate.py --fast")
    ab = os.path.join(RES, 'ablation_metrics.csv')
    if os.path.exists(ab):
        st.subheader("Fidelity weight sweep")
        st.dataframe(pd.read_csv(ab), use_container_width=True, hide_index=True)
    for log in ['rl_logs', 'rl_logs_fast', 'rl_logs_quick']:
        npz = os.path.join(OUT, log, 'evaluations.npz')
        if os.path.exists(npz):
            d = np.load(npz)
            curve = pd.DataFrame({'Timesteps': d['timesteps'], 'Mean reward': d['results'].mean(axis=1)})
            st.subheader(f"Training curve ({log})")
            st.line_chart(curve.set_index('Timesteps'))

# -------------------------------------------------------------------- Demo
with tabs[6]:
    demo = os.path.join(OUT, 'demo.mp4')
    if os.path.exists(demo):
        st.video(demo)
        st.caption("Left: tracked vehicles. Right: SUMO twin. Same ID and color = same vehicle. "
                   "Generated by src/render_demo.py.")
    else:
        missing("python src/render_demo.py")
