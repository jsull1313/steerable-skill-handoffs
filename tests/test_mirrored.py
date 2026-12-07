import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from plunger_bc import (
    MirroredPlungerEnv,
    MirroredScene,
    PlungerEnv,
    Scene,
    mirrored_expert_episode,
    sample_mirrored_expert_episode,
)


def move_to(env, x):
    """Use horizontal actions until the cup arrives or the carried box is blocked."""
    for _ in range(100):
        dx = x - env.state.plunger_x
        if abs(dx) < 1e-8:
            return True
        _, _, _, _, info = env.step([np.clip(dx / env.max_dx, -1, 1), 0])
        if info["movement_event"] == "transport_blocked":
            return False
    pytest.fail("Horizontal movement failed to reach the target or report a collision")


def cycle(env, command):
    for vertical in (command, 0, 0, 0):
        result = env.step([0, vertical])
    assert env.state.phase == "idle"
    return result


def center(env, name):
    x, _, width, _ = env.box(name)
    return x + width / 2


def test_reset_and_observation():
    with MirroredPlungerEnv() as env, PlungerEnv() as original:
        check_env(env, skip_render_check=True)
        for blue in (-0.95, -0.32, 0.32, 0.95):
            obs, _ = env.reset(options={"scene": MirroredScene(blue, 0.63)})
            old, _ = original.reset(options={"scene": Scene(blue, 0.63)})
            assert center(env, "blue") + center(env, "yellow") == pytest.approx(env.width)
            np.testing.assert_array_equal(obs[:26], old)
            np.testing.assert_array_equal(env.descriptor()[:23], original.descriptor())
            assert env.observation_space.contains(obs) and env.descriptor().shape == (30,)
            np.testing.assert_allclose(obs[26:30], np.array(env.box("yellow")) / env.width)
            np.testing.assert_array_equal(obs[-3:], [0, 0, 0])
        with pytest.raises(RuntimeError):
            env.begin_handoff("B")


@pytest.mark.parametrize("direction", [-1, 1])
def test_carried_red_cannot_cross_either_cube(direction):
    with MirroredPlungerEnv() as env:
        env.reset(options={"scene": MirroredScene(0.32, 0.03)})
        assert move_to(env, center(env, "red"))
        cycle(env, 1)
        assert env.state.holding == "red"
        obstacle = "blue" if direction > 0 else "yellow"
        assert not move_to(env, center(env, obstacle))
        assert not env.overlaps(env.box("red"), env.box(obstacle))


@pytest.mark.parametrize("blue", [-0.32, 0.32])
@pytest.mark.parametrize("task,cube", [("B", "blue"), ("C", "yellow")])
@pytest.mark.parametrize("clear_route", [False, True])
def test_actual_handoff(blue, task, cube, clear_route):
    scene = MirroredScene(blue, 0.63)
    cube_side = np.sign(scene.blue if cube == "blue" else scene.yellow)
    with MirroredPlungerEnv() as env:
        mirrored_expert_episode(
            env, scene, task if clear_route else cube_side, np.random.default_rng(7)
        )
        physical = env.raw_observation()[:-2]
        obs, info = env.begin_handoff(task)
        np.testing.assert_array_equal(env.raw_observation()[:-2], physical)
        np.testing.assert_array_equal(obs[-2:], [task == "B", task == "C"])
        assert info["task"] == task and not info["success"] and env.steps == 0

        assert move_to(env, center(env, cube))
        cycle(env, 1)
        assert env.state.holding == cube
        target = sum(env.target) / 2
        assert move_to(env, target) == clear_route
        _, reward, done, _, info = cycle(env, -1)
        assert bool(done) == clear_route and reward == int(clear_route)
        assert info["success"] == clear_route
        obs, info = env.reset(options={"scene": scene})
        assert info["task"] == "A" and not info["success"]
        np.testing.assert_array_equal(obs[-2:], [0, 0])


@pytest.mark.parametrize("side", ["left", "right"])
@pytest.mark.parametrize("succeed", [True, False])
def test_mirrored_demonstration_replay_and_variation(side, succeed):
    scene = MirroredScene.sample_uniform(np.random.default_rng(42))
    with MirroredPlungerEnv() as env:

        def demonstrate(seed):
            return mirrored_expert_episode(
                env, scene, side, np.random.default_rng(seed), succeed=succeed
            )

        obs, actions, start, final = demonstrate(91)
        expected_side = side if succeed else "overlap_or_margin"
        assert env.red_clear_side() == expected_side
        first_landing = env.state.red_x
        assert obs.shape == (len(actions), 33) and start.shape == (30,)
        np.testing.assert_array_equal(obs[:, -2:], 0)

        current, _ = env.reset(options={"scene": scene})
        np.testing.assert_array_equal(start, env.descriptor())
        events = []
        for step, (before, action) in enumerate(zip(obs, actions, strict=True), start=1):
            np.testing.assert_array_equal(before, current)
            current, reward, done, trunc, info = env.step(action)
            assert (done or trunc) == (step == len(actions))
            assert reward == int(succeed and step == len(actions))
            events.append(info["event"])
        np.testing.assert_array_equal(current, final)
        assert info["success"] == succeed and env.red_clear_side() == expected_side
        assert events.index("picked_up") < events.index("released")
        if not succeed:
            assert len(actions) == env.max_steps and info["horizon_reached"]
            edge = env.target[int(side == "right")]
            red_x, _, red_w, _ = env.box("red")
            assert red_x < edge < red_x + red_w
            assert env.state.holding is None
            with pytest.raises(RuntimeError, match="successful Task A"):
                env.begin_handoff("B")

        np.testing.assert_array_equal(demonstrate(91)[1], actions)
        demonstrate(92)
        assert env.red_clear_side() == expected_side and env.state.red_x != first_landing


@pytest.mark.parametrize("succeed", [False, True])
@pytest.mark.parametrize("right", [False, True])
def test_prescribed_expert_distribution_at_probability_limits(succeed, right):
    scene = MirroredScene(-0.32, 0.93)
    with MirroredPlungerEnv() as env:
        sample_mirrored_expert_episode(
            env,
            scene,
            np.random.default_rng(99),
            p_clear=float(succeed),
            p_right_given_clear=float(right if succeed else not right),
            p_right_given_failure=float(right if not succeed else not right),
        )
        assert env.success() == succeed
        assert (center(env, "red") > sum(env.target) / 2) == right


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan])
def test_invalid_expert_probabilities(value):
    with MirroredPlungerEnv() as env, pytest.raises(ValueError, match="probabilities"):
        sample_mirrored_expert_episode(
            env,
            MirroredScene(0.32, -0.93),
            np.random.default_rng(11),
            p_clear=1.0,
            p_right_given_clear=0.5,
            p_right_given_failure=value,
        )
