import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from plunger_bc import MirroredPlungerEnv, MirroredScene, PlungerEnv, Scene
from plunger_bc.expert import expert_episode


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
    park_side = -cube_side if clear_route else cube_side
    with MirroredPlungerEnv() as env:
        expert_episode(env, scene, park_side, np.random.default_rng(7))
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
