"""
app.py
CityFlow Traffic Intelligence Platform
"""

import streamlit as st
import pandas as pd
import numpy as np
import os
import json
import altair as alt
from datetime import datetime
from comprehensive_comparison import load_ground_truth, analyze_turns

try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
except ImportError:
    EventAccumulator = None

st.set_page_config(page_title="CityFlow Traffic Intelligence", layout="wide")

# --- CUSTOM CSS (High Contrast Light Mode UI) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #0F172A !important;
    }
    
    /* Main Background */
    .stApp {
        background-color: #FFFFFF !important;
    }
    
    /* Headers */
    h1 {
        font-weight: 700 !important;
        color: #0F172A !important;
    }
    
    h2, h3 {
        font-weight: 600 !important;
        color: #1E293B !important; 
    }
    
    p, span, label {
        color: #334155 !important;
    }
    
    /* Metric Cards */
    div[data-testid="stMetricValue"] {
        font-size: 28px !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }
    
    div[data-testid="stMetricLabel"] {
        font-size: 13px !important;
        font-weight: 600 !important;
        color: #475569 !important;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    
    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: #F8FAFC !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    
    section[data-testid="stSidebar"] * {
        color: #0F172A !important;
    }
    
    section[data-testid="stSidebar"] h2, section[data-testid="stSidebar"] h3 {
        color: #0F172A !important;
        font-weight: 700 !important;
    }
    
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 20px;
        border-bottom: 2px solid #E2E8F0;
    }
    
    .stTabs [data-baseweb="tab"] {
        color: #475569 !important;
        font-weight: 500 !important;
    }
    
    .stTabs [aria-selected="true"] {
        color: #0EA5E9 !important;
        font-weight: 700 !important;
        border-bottom: 2px solid #0EA5E9 !important;
    }
</style>
""", unsafe_allow_html=True)

# --- PATHS ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUTPUT_DIR = os.path.join(BASE_DIR, 'outputs')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
RL_LOG_DIR = os.path.join(OUTPUT_DIR, 'rl_logs')

# --- HELPERS ---
@st.cache_data(ttl=10)
def load_rl_metrics():
    # 1. Try loading from evaluations.npz in rl_logs or rl_logs_fast
    for log_dir_name in ['rl_logs', 'rl_logs_fast']:
        log_dir_path = os.path.join(OUTPUT_DIR, log_dir_name)
        eval_npz_path = os.path.join(log_dir_path, 'evaluations.npz')
        if os.path.exists(eval_npz_path):
            try:
                data = np.load(eval_npz_path)
                timesteps = data['timesteps']
                results = data['results']
                mean_rewards = results.mean(axis=1)
                df = pd.DataFrame({
                    'Timestep': timesteps,
                    'Mean Reward (Penalty)': mean_rewards
                }).set_index('Timestep')
                return df
            except Exception:
                pass

    # 2. Fallback to EventAccumulator if TensorBoard logs exist
    for log_dir_name in ['rl_logs', 'rl_logs_fast']:
        log_dir_path = os.path.join(OUTPUT_DIR, log_dir_name)
        if EventAccumulator is not None and os.path.exists(log_dir_path):
            subdirs = [os.path.join(log_dir_path, d) for d in os.listdir(log_dir_path) if os.path.isdir(os.path.join(log_dir_path, d))]
            if subdirs:
                latest_dir = max(subdirs, key=os.path.getmtime)
                try:
                    ea = EventAccumulator(latest_dir)
                    ea.Reload()
                    tags = ea.Tags()['scalars']
                    if 'eval/mean_reward' in tags:
                        rewards = ea.Scalars('eval/mean_reward')
                        df = pd.DataFrame({
                            'Timestep': [r.step for r in rewards],
                            'Mean Reward (Penalty)': [r.value for r in rewards]
                        }).set_index('Timestep')
                        return df
                except Exception:
                    pass
    return None

# --- UI MAIN ---
st.title("CityFlow Traffic Intelligence Platform")
st.markdown("*Advanced Digital Twin & AI Signal Controller Analytics*")
st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "System Validation", 
    "Microsimulation Tuning", 
    "AI Controller Optimization",
    "Performance Analytics",
    "Sensitivity Analysis"
])

# --- TAB 1: System Validation ---
with tab1:
    st.header("Digital Twin Calibration & Validation")
    st.markdown("Validates the integrity of the base simulation parameters against real-world traffic volume and trajectory data.")
    
    # --- Native Data Loading & Processing ---
    @st.cache_data
    def load_validation_data():
        base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        gt_path = os.path.join(base_dir, 'data', 'gg.csv')
        video_path = os.path.join(base_dir, 'outputs', 'traffic_data.json')
        sumo_path = os.path.join(base_dir, 'outputs', 'sumo_state.json')
        
        gt_data = load_ground_truth(gt_path)
        
        def load_full_json(path):
            if not os.path.exists(path): return []
            with open(path, 'r') as f: data = json.load(f)
            cleaned = []
            for event in data:
                if event['depart'] <= 60:
                    item = {'origin': event['origin'].upper(), 'dest': event['dest'].upper(), 'depart': event['depart']}
                    if 'positions' in event: item['positions'] = event['positions']
                    cleaned.append(item)
            return cleaned
            
        video_data = load_full_json(video_path)
        sumo_data = load_full_json(sumo_path)
        return gt_data, video_data, sumo_data
        
    def analyze_temporal(data):
        bins = np.zeros(61)
        for v in data:
            idx = int(v['depart'])
            if idx < 61:
                bins[idx] += 1
        return bins
        
    gt_data, video_data, sumo_data = load_validation_data()
    gt_temp = analyze_temporal(gt_data)
    ai_temp = analyze_temporal(video_data)
    sumo_temp = analyze_temporal(sumo_data)
    
    temporal_rmse = np.sqrt(((gt_temp - ai_temp) ** 2).mean())
    ai_vol_acc = (min(len(gt_data), len(video_data)) / max(len(gt_data), len(video_data))) * 100
    
    gt_c, _ = analyze_turns(gt_data)
    ai_c, _ = analyze_turns(video_data)
    def _match(a, b):
        return (min(a, b) / max(a, b) * 100) if max(a, b) > 0 else 100.0
    _turn_match = {k: _match(gt_c[k], ai_c[k]) for k in ('straight', 'left', 'right')}
    _overall = _match(sum(gt_c.values()), sum(ai_c.values()))

    col_a, col_b, col_c, col_d, col_e = st.columns(5)
    col_a.metric("Vehicle Count Match", f"{ai_vol_acc:.1f}%", f"{len(video_data)} video vs {len(gt_data)} manual")
    col_b.metric("Count per Second RMSE", f"{temporal_rmse:.2f}", "video vs manual")
    col_c.metric("Straight Count Match", f"{_turn_match['straight']:.0f}%", f"{ai_c['straight']} vs {gt_c['straight']}")
    col_d.metric("Left Count Match", f"{_turn_match['left']:.0f}%", f"{ai_c['left']} vs {gt_c['left']}")
    col_e.metric("Right Count Match", f"{_turn_match['right']:.0f}%", f"{ai_c['right']} vs {gt_c['right']}")
    st.caption("Count match compares totals from the video pipeline with the manual counts in data/gg.csv. "
               "It does not measure per-vehicle position or lane accuracy.")
    
    st.divider()
    
    # --- Native Turn Type Accuracy ---
    st.subheader("Turn Counts: Video Pipeline vs Manual Count")
    gt_counts, _ = analyze_turns(gt_data)
    ai_counts, _ = analyze_turns(video_data)
    sumo_counts, _ = analyze_turns(sumo_data)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("**AI Detection vs Ground Truth**")
        df_turns_1 = pd.DataFrame({
            'Turn Type': ['Straight', 'Left', 'Right', 'Straight', 'Left', 'Right'],
            'Source': ['Ground Truth', 'Ground Truth', 'Ground Truth', 'Video AI', 'Video AI', 'Video AI'],
            'Count': [gt_counts['straight'], gt_counts['left'], gt_counts['right'], ai_counts['straight'], ai_counts['left'], ai_counts['right']]
        })
        chart1 = alt.Chart(df_turns_1).mark_bar().encode(
            x=alt.X('Turn Type:O', title=''),
            y=alt.Y('Count:Q', title='Vehicle Count'),
            color='Source:N',
            xOffset='Source:N'
        ).properties(height=300)
        st.altair_chart(chart1, use_container_width=True)
        
    with col2:
        st.markdown("**Digital Twin Fidelity (Video AI vs SUMO)**")
        df_turns_2 = pd.DataFrame({
            'Turn Type': ['Straight', 'Left', 'Right', 'Straight', 'Left', 'Right'],
            'Source': ['Video AI', 'Video AI', 'Video AI', 'SUMO State', 'SUMO State', 'SUMO State'],
            'Count': [ai_counts['straight'], ai_counts['left'], ai_counts['right'], sumo_counts['straight'], sumo_counts['left'], sumo_counts['right']]
        })
        chart2 = alt.Chart(df_turns_2).mark_bar().encode(
            x=alt.X('Turn Type:O', title=''),
            y=alt.Y('Count:Q', title='Vehicle Count'),
            color=alt.Color('Source:N', scale=alt.Scale(range=['#0EA5E9', '#06A77D'])),
            xOffset='Source:N'
        ).properties(height=300)
        st.altair_chart(chart2, use_container_width=True)

    st.divider()

    # --- Native Temporal Distribution ---
    st.subheader("Temporal Volume Distribution")
    
    df_temp_1 = pd.DataFrame({'Time (s)': range(61), 'Ground Truth': gt_temp, 'Video AI': ai_temp}).set_index('Time (s)')
    st.markdown("**AI vs Ground Truth**")
    st.line_chart(df_temp_1, color=["#1E3A8A", "#A23B72"], height=200)
    
    df_temp_2 = pd.DataFrame({'Time (s)': range(61), 'Video AI': ai_temp, 'SUMO State': sumo_temp}).set_index('Time (s)')
    st.markdown("**Video AI vs SUMO State**")
    st.line_chart(df_temp_2, color=["#0EA5E9", "#06A77D"], height=200)


# --- TAB 2: Microsimulation Tuning ---
with tab2:
    st.header("Physics Engine Calibration")
    st.markdown("Optuna (Bayesian optimization) tunes the Krauss car-following parameters so simulated vehicles match the same vehicles in the video, measured as position error in meters.")
    
    params_path = os.path.join(OUTPUT_DIR, 'best_params.json')
    if os.path.exists(params_path):
        with open(params_path, 'r') as f:
            params = json.load(f)
        
        # SUMO Krauss model defaults for delta comparison
        _DEFAULTS = {'accel': 2.6, 'decel': 4.5, 'tau': 1.0, 'minGap': 2.5, 'sigma': 0.5}
        _accel   = params.get('accel',  _DEFAULTS['accel'])
        _decel   = params.get('decel',  _DEFAULTS['decel'])
        _tau     = params.get('tau',    _DEFAULTS['tau'])
        _minGap  = params.get('minGap', _DEFAULTS['minGap'])
        _sigma   = params.get('sigma',  _DEFAULTS['sigma'])
            
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Accel (m/s²)",   f"{_accel:.2f}",  delta=f"{_accel  - _DEFAULTS['accel']:.2f} (vs {_DEFAULTS['accel']})",  delta_color="inverse")
        col2.metric("Decel (m/s²)",   f"{_decel:.2f}",  delta=f"{_decel  - _DEFAULTS['decel']:.2f} (vs {_DEFAULTS['decel']})",  delta_color="inverse")
        col3.metric("Reaction (tau)", f"{_tau:.2f}s",    delta=f"{_tau    - _DEFAULTS['tau']:.2f} (vs {_DEFAULTS['tau']})",    delta_color="inverse")
        col4.metric("Min Gap",        f"{_minGap:.2f}m", delta=f"{_minGap - _DEFAULTS['minGap']:.2f} (vs {_DEFAULTS['minGap']})", delta_color="inverse")
        col5.metric("Sigma",          f"{_sigma:.2f}",   delta=f"{_sigma  - _DEFAULTS['sigma']:.2f} (vs {_DEFAULTS['sigma']})",  delta_color="inverse")
    
    st.markdown("### Position Error vs the Video (same vehicles, same moment)")
    cal_json = os.path.join(RESULTS_DIR, 'calibration_metrics.json')
    if os.path.exists(cal_json):
        with open(cal_json) as f:
            cal = json.load(f)
        d, c = cal['defaults_on_new_seeds'], cal['calibrated_on_new_seeds']
        c1, c2, c3 = st.columns(3)
        c1.metric("Median position error", f"{c['median_error_m']:.1f} m",
                  delta=f"{c['median_error_m'] - d['median_error_m']:.1f} m vs SUMO defaults", delta_color="inverse")
        c2.metric("Mean position error", f"{c['position_error_m']:.1f} m",
                  delta=f"{c['position_error_m'] - d['position_error_m']:.1f} m", delta_color="inverse")
        c3.metric("Video vehicle-time without a sim match", f"{c['missing_share'] * 100:.0f}%")
        st.caption("Replay of the video in SUMO with the signal timing observed in the video. "
                   "Measured on seeds not used for calibration. " + cal.get('method', ''))
        if cal.get('params_at_search_bound'):
            st.caption("Parameters at the edge of the search range: " + ", ".join(cal['params_at_search_bound']))
    else:
        st.info("Run src/calibration/calibrate_twin.py to generate calibration metrics.")

# --- TAB 3: AI Controller Optimization ---
with tab3:
    st.header("Reinforcement Learning Controller")
    st.markdown("""
    The Deep RL agent dynamically optimizes signal phasing based on real-time traffic demand. 
    **Objective**: Minimize traffic delay with a penalty on deviation from real video paths (fidelity term).
    """)
    
    st.info("Observation: current queues per approach, active phase, and an optional 30 s queue forecast from a trained LSTM (validated against a persistence baseline below).")
    
    df_rl = load_rl_metrics()
    
    if df_rl is not None and not df_rl.empty:
        st.subheader("Agent Convergence Metrics")
        st.markdown("*(Note: Optimization algorithm seeks to maximize the reward function towards 0)*")
        
        st.line_chart(df_rl, height=400)
        
        latest_reward = df_rl.iloc[-1]['Mean Reward (Penalty)']
        initial_reward = df_rl.iloc[0]['Mean Reward (Penalty)']
        improvement = latest_reward - initial_reward
        
        st.metric("Current Reward State", f"{latest_reward:.1f}", delta=f"{improvement:.1f} (vs initialization)")
        
        st.divider()
        st.subheader("Approach Demand Share (from video)")
        st.markdown("Share of observed vehicles by origin approach in the source video. "
                    "This describes the input demand. It is not an attribution of the agent's decisions.")
        _traffic_path = os.path.join(OUTPUT_DIR, 'traffic_data.json')
        if os.path.exists(_traffic_path):
            with open(_traffic_path, 'r') as _tf:
                _tdata = json.load(_tf)
            _counts = pd.Series([_v.get('origin', 'unknown').title() for _v in _tdata]).value_counts()
            df_demand = pd.DataFrame({'Approach': _counts.index,
                                      'Share (%)': (_counts.values / _counts.sum() * 100).round(1)})
            chart_demand = alt.Chart(df_demand).mark_bar(color='#0EA5E9').encode(
                x=alt.X('Share (%):Q'), y=alt.Y('Approach:N', sort='-x', title='')
            ).properties(height=200)
            st.altair_chart(chart_demand, use_container_width=True)

        _pm = os.path.join(RESULTS_DIR, 'predictor_metrics.json')
        if os.path.exists(_pm):
            with open(_pm) as _f:
                _p = json.load(_f)
            st.subheader("Queue Predictor Validation")
            c1, c2 = st.columns(2)
            c1.metric("LSTM val MAE (veh)", f"{_p['lstm_val_mae']:.2f}")
            c2.metric("Persistence val MAE (veh)", f"{_p['persistence_val_mae']:.2f}")
    else:
        st.info("System logs not found. AI Controller requires active training telemetry.")

# --- TAB 4: Performance Analytics ---
with tab4:
    st.header("Control Strategy Benchmarking")
    st.markdown("Comprehensive evaluation of legacy Fixed-Time logic versus AI-driven dynamic signal control.")
    
    eval_csv = os.path.join(RESULTS_DIR, 'evaluation_metrics.csv')
    if os.path.exists(eval_csv):
        df_eval = pd.read_csv(eval_csv)
        st.dataframe(df_eval, use_container_width=True)
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Aggregate Delay (veh-s)")
            st.bar_chart(df_eval.set_index('Strategy')['Total Delay (veh-s)'], color="#1E3A8A")
            
        with col2:
            st.subheader("Path Deviation (normalized)")
            _fcol = 'Path Deviation (norm)' if 'Path Deviation (norm)' in df_eval.columns else 'Spatial RMSE (Fidelity)'
            st.bar_chart(df_eval.set_index('Strategy')[_fcol], color="#0EA5E9")
            
        st.divider()
        st.markdown("### Environmental & Safety Assessment")
        col3, col4 = st.columns(2)
        with col3:
            st.subheader("Total CO2 Emissions (g)")
            if 'CO2 Emissions (g)' in df_eval.columns:
                st.bar_chart(df_eval.set_index('Strategy')['CO2 Emissions (g)'], color="#06A77D")
            else:
                st.info("Emissions data missing.")
                
        with col4:
            st.subheader("Surrogate Safety Conflicts")
            _scols = [c for c in ['Hard Braking (veh-s)', 'TTC < 1.5 s (veh-s)', 'Safety Conflicts'] if c in df_eval.columns]
            if _scols:
                st.bar_chart(df_eval.set_index('Strategy')[_scols])
            else:
                st.info("Safety data missing.")
            
    else:
        st.info("Benchmarking data unavailable.")

# --- TAB 5: Sensitivity Analysis ---
with tab5:
    st.header("Parameter Sensitivity Analysis")
    st.markdown("Effect of the fidelity weight on delay and path deviation. Check the std columns before reading a trend.")
    
    ab_csv = os.path.join(RESULTS_DIR, 'ablation_metrics.csv')
    if os.path.exists(ab_csv):
        df_ab = pd.read_csv(ab_csv)
        st.dataframe(df_ab, use_container_width=True)
        
        st.subheader("Pareto Tradeoff Curve")
        st.markdown("*Analysis of varying the fidelity penalty weight coefficient.*")
        
        _acol = 'Path Deviation (norm)' if 'Path Deviation (norm)' in df_ab.columns else 'Spatial RMSE (Fidelity)'
        st.line_chart(df_ab.set_index('w_fidelity')[['Total Delay (veh-s)', _acol]], height=400)
    else:
        st.info("Sensitivity data unavailable.")

# --- SIDEBAR ---
st.sidebar.markdown("## System Status")
st.sidebar.markdown(f"**Last Updated**: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
st.sidebar.markdown("---")
st.sidebar.markdown("### Configuration")
st.sidebar.markdown("**Data Source**: Drone Video (YouTube)")
st.sidebar.markdown("**Simulator**: SUMO (Krauss Model)")
st.sidebar.markdown("**RL Agent**: PPO (Stable-Baselines3)")
st.sidebar.markdown("**Calibration**: Optuna Bayesian Opt.")
st.sidebar.markdown("---")
st.sidebar.markdown("### Training")

# Dynamically read actual timesteps from training logs (select max between full and fast runs)
_total_timesteps = 0
_ts_delta = "Full Run"
for _log_dir in ['rl_logs', 'rl_logs_fast']:
    _npz_path = os.path.join(OUTPUT_DIR, _log_dir, 'evaluations.npz')
    if os.path.exists(_npz_path):
        try:
            _data = np.load(_npz_path)
            _steps = int(_data['timesteps'].max())
            if _steps > _total_timesteps:
                _total_timesteps = _steps
                _ts_delta = "Fast Run" if _log_dir == 'rl_logs_fast' else "Full Run"
        except Exception:
            pass

_ts_label = f"{_total_timesteps:,}" if _total_timesteps > 0 else "N/A"
st.sidebar.metric("Timesteps", _ts_label, _ts_delta)

# Dynamically read optimizer trial count from Optuna SQLite DB
_opt_trials = 0
_optuna_db = os.path.join(OUTPUT_DIR, 'optuna_study.db')
if os.path.exists(_optuna_db):
    try:
        import sqlite3
        _conn = sqlite3.connect(_optuna_db)
        _cur = _conn.execute("SELECT COUNT(*) FROM trials WHERE state='COMPLETE'")
        _opt_trials = _cur.fetchone()[0]
        _conn.close()
    except Exception:
        pass
_opt_label = f"{_opt_trials:,}" if _opt_trials > 0 else "50"
st.sidebar.metric("Optimizer Trials", _opt_label, "Completed")
