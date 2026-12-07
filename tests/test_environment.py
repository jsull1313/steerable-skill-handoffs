from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from plunger_bc import PlungerEnv, Scene
from plunger_bc.datasets import demo_rng
from plunger_bc.environment import PLUNGER, PURPLE
from plunger_bc.expert import expert_episode


def test_gym_interface():
    check_env(PlungerEnv(), skip_render_check=True)


@pytest.mark.parametrize("purple", [-0.95, -0.32, 0.32, 0.95])
@pytest.mark.parametrize("plunger", [-0.93, 0.93])
@pytest.mark.parametrize("side", [-1, 1])
def test_both_outcomes_at_edges(purple, plunger, side):
    with PlungerEnv() as env:
        expert_episode(env, Scene(purple, plunger), side, np.random.default_rng(72))
        assert env.success() and env.red_clear_side() == ("left" if side < 0 else "right")


def test_archived_episode_matches_all_features_actions_and_terminal_state():
    row, col, rep = 29, 31, 11
    with (
        np.load(Path(__file__).parent / "fixtures/right-wall-episode.npz") as archived,
        PlungerEnv() as env,
    ):
        results = expert_episode(
            env, Scene(PURPLE[row], PLUNGER[col]), 1, demo_rng(row, col, 1, rep)
        )
        for expected, actual in zip(
            ("obs", "actions", "descriptor", "final"), results, strict=True
        ):
            np.testing.assert_array_equal(archived[expected], actual)


def test_cup_coverage_and_flush_landing():
    with PlungerEnv() as env:
        env.reset(options={"scene": Scene(0.32, 0.03)})
        left = env.state.red_x
        width = env.sizes["red"][0]
        assert env.cup_fits(left + env.cup_radius, left, width)
        assert not env.cup_fits(left + env.cup_radius - 1e-5, left, width)
        env.state.red_x = env.target[0] - width
        assert env.success()
        env.state.red_x += 1e-5
        assert not env.success()


def test_invalid_layout_and_horizon():
    with pytest.raises(ValueError):
        Scene(0.1, 0)
    with PlungerEnv() as env:
        env.reset(seed=18)
        for i in range(env.max_steps):
            _, reward, done, truncated, info = env.step(np.zeros(2, np.float32))
            assert not truncated and done == (i + 1 == env.max_steps) and reward == 0.0
        assert info["horizon_reached"] and not info["success"]
        with pytest.raises(RuntimeError):
            env.step(np.zeros(2, np.float32))
