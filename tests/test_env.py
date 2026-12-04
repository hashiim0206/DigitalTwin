"""Tests for the digital twin environment. Requires SUMO on PATH."""

import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'control'))

BASE = os.path.join(os.path.dirname(__file__), '..')
NEEDED = ['outputs/traffic_data.json', 'configs/intersection.net.xml', 'configs/observed_signal.yaml']
pytestmark = [
    pytest.mark.skipif(shutil.which("sumo") is None, reason="SUMO not installed"),
    pytest.mark.skipif(not all(os.path.exists(os.path.join(BASE, f)) for f in NEEDED),
                       reason="run `python run_pipeline.py --only transform vision network signal` first"),
]


def run(env, seed, action=1):
    env.reset(seed=seed)
    done, delay = False, 0.0
    while not done:
        obs, reward, done, _, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        delay += info['delay']
    return delay


def test_same_seed_is_reproducible():
    from env import SumoDTEnv
    env = SumoDTEnv(use_predictor=False)
    assert run(env, 7) == run(env, 7)
    env.close()


def test_observation_shape_with_predictor():
    from env import SumoDTEnv, base_dir
    if not os.path.exists(os.path.join(base_dir, 'models', 'queue_predictor.pt')):
        pytest.skip("predictor not trained")
    env = SumoDTEnv(use_predictor=True)
    obs, _ = env.reset(seed=1)
    assert obs.shape == (12,)
    env.close()


def test_delay_is_non_negative():
    from env import SumoDTEnv
    env = SumoDTEnv(use_predictor=False)
    env.reset(seed=3)
    _, _, _, _, info = env.step(0)
    assert info['delay'] >= 0 and info['ticks'] > 0
    env.close()


def test_yellow_state():
    from env import SumoDTEnv
    assert SumoDTEnv._yellow_state("GGrr", "rrGG") == "yyrr"
    assert SumoDTEnv._yellow_state("Gg", "Gr") == "Gy"


def test_phases_are_built_from_turn_directions():
    from env import SumoDTEnv
    env = SumoDTEnv(use_predictor=False)
    states = env.green_states
    assert len(states) == 4 and all('G' in s for s in states.values())
    # through phases for the two axes never share a green link
    assert not any(a == 'G' and b == 'G' for a, b in zip(states[0], states[1]))
    env.close()


def test_every_real_vehicle_gets_an_insertion():
    from env import SumoDTEnv
    env = SumoDTEnv(use_predictor=False)
    assert env.insert_stats['skipped'] == 0
    assert len(env.insertions) + len(env.fragments) == len(env.traffic_data)
    env.close()


def test_observed_signal_baseline_runs():
    from env import SumoDTEnv
    env = SumoDTEnv(use_predictor=False, control_signals=False)
    assert run(env, 5, action=0) >= 0
    env.close()
