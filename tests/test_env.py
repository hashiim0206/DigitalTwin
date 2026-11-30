"""Smoke tests for the RL environment. Requires SUMO on PATH."""

import os
import shutil
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src', 'control'))

pytestmark = pytest.mark.skipif(shutil.which("sumo") is None, reason="SUMO not installed")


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


def test_delay_counts_only_real_queues():
    from env import SumoDTEnv
    env = SumoDTEnv(use_predictor=False)
    env.reset(seed=3)
    _, _, _, _, info = env.step(0)
    # delay is vehicle-seconds of halting vehicles, never negative
    assert info['delay'] >= 0 and info['ticks'] > 0
    env.close()


def test_yellow_state():
    from env import SumoDTEnv
    assert SumoDTEnv._yellow_state("GGrr", "rrGG") == "yyrr"
    assert SumoDTEnv._yellow_state("Gg", "Gr") == "Gy"


def test_fixed_time_runs():
    from env import SumoDTEnv
    env = SumoDTEnv(use_predictor=False, control_signals=False)
    assert run(env, 5, action=0) > 0
    env.close()
