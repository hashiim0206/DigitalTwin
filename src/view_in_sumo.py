"""
view_in_sumo.py
Opens the digital twin in the SUMO GUI (sumo-gui), controlled through TraCI,
with the car-free video background (outputs/background_median.png) drawn
under the network, so the simulated cars drive over the real intersection.

  python src/view_in_sumo.py                 # synced to the video tracks
  python src/view_in_sumo.py --free-run      # pure simulation after each car enters
  python src/view_in_sumo.py --model outputs/rl_logs_fast/best_model.zip   # RL controls the signal
  python src/view_in_sumo.py --delay 100     # slower playback (ms per step)

Press the green Play button in sumo-gui if it does not start on its own.
"""

import argparse
import os
import sys

import yaml

base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(base_dir, 'src', 'control'))
import env as env_module  # noqa: E402
from env import SumoDTEnv  # noqa: E402

M0 = {k: 0.0 for k in ('delay', 'fidelity', 'path_dev', 'arrived', 'ticks')}


def write_gui_settings(env, path):
    """GUI settings with the video background placed in network coordinates."""
    with open(os.path.join(base_dir, 'configs', 'video_transform.yaml')) as f:
        vt = yaml.safe_load(f)
    t, w, h = vt['transform'], vt['video']['width'], vt['video']['height']
    # video pixel (0,0) and (w,h) in meters
    x0, y0 = (0 - t['ox']) / t['sx'], (0 - t['oy']) / t['sy']
    x1, y1 = (w - t['ox']) / t['sx'], (h - t['oy']) / t['sy']
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    bg = os.path.join(base_dir, 'outputs', 'background_median.png').replace('\\', '/')
    with open(path, 'w') as f:
        f.write(f'''<viewsettings>
    <scheme name="real world"/>
    <delay value="{env.gui_delay}"/>
    <viewport zoom="180" x="{cx:.2f}" y="{cy:.2f}"/>
    <decal file="{bg}" centerX="{cx:.2f}" centerY="{cy:.2f}" width="{abs(x1 - x0):.2f}" height="{abs(y1 - y0):.2f}" layer="-1"/>
</viewsettings>
''')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--free-run', action='store_true')
    ap.add_argument('--model', default=None)
    ap.add_argument('--delay', type=int, default=60, help='ms per simulation step in the GUI')
    ap.add_argument('--seed', type=int, default=101)
    args = ap.parse_args()

    model = None
    if args.model:
        from stable_baselines3 import PPO
        model = PPO.load(args.model)
    env = SumoDTEnv(control_signals=model is not None,
                    use_predictor=model is not None and model.observation_space.shape[0] == 12,
                    step_length=0.1)
    env.gui_delay = args.delay
    settings = os.path.join(env._tmp_dir, 'gui.xml')
    write_gui_settings(env, settings)

    # start sumo-gui instead of sumo (same TraCI control)
    original = env_module.traci.start

    def start_gui(cmd, **kw):
        cmd = ['sumo-gui', '--gui-settings-file', settings, '--start', '--quit-on-end'] + cmd[1:]
        return original(cmd, **kw)

    env_module.traci.start = start_gui
    env.max_steps = 60.0
    obs, _ = env.reset(seed=args.seed)
    env.sync_mode = model is None and not args.free_run
    mode = "RL agent" if model is not None else ("free run" if args.free_run else "synced to the video")
    print(f"sumo-gui running: twin {mode}, observed signal plan, all cars added through TraCI.")
    try:
        while env.curr_time < env.max_steps:
            if model is not None:
                action = int(model.predict(obs, deterministic=True)[0])
                obs, _, done, _, _ = env.step(action)
                if done:
                    break
            else:
                env._advance(1.0, dict(M0))
    except Exception as e:  # window closed by the user
        print("Stopped:", e)
    env.close()


if __name__ == "__main__":
    main()
