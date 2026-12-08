import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from plunger_bc import FourWayPlungerEnv, FourWayScene, four_way_expert_episode


def walk(env, point, grab=0):
    """Walk to the nearest reachable step on a straight route."""
    for _ in range(100):
        error = np.subtract(point, env.claw)
        if np.linalg.norm(error) < 1e-8:
            return True
        velocity = error / max(env.step_size, np.linalg.norm(error))
        *_, info = env.step((*velocity, grab))
        if info["movement_event"] != "moved":
            assert info["movement_event"] == "transport_blocked"
            return False
    pytest.fail("Walk did not reach its destination")


def test_gym_reset_observation_render_and_deadline():
    with FourWayPlungerEnv() as env:
        check_env(env, skip_render_check=True)
        a, _ = env.reset(seed=61)
        b, info = env.reset(seed=61)
        np.testing.assert_array_equal(a, b)
        assert env.observation_space.contains(a) and info["clear_direction"] is None
        image = env.render()
        assert image.ndim == 3 and image.shape[2] == 3 and image.dtype == np.uint8
        with pytest.raises(ValueError):
            env.step((2.5, 0))
        for step in range(env.max_steps):
            obs, reward, done, trunc, info = env.step((0, 0, 0))
            assert trunc == (step == env.max_steps - 1)
            assert not done and reward == 0 and env.observation_space.contains(obs)
        assert info["horizon_reached"] and not info["success"]
        with pytest.raises(RuntimeError):
            env.begin_handoff("B")
        with pytest.raises(RuntimeError):
            env.step((0, 0, 1))


def test_pickup_requires_a_press_and_release_requires_clearance():
    with FourWayPlungerEnv() as env:
        env.reset(options={"scene": FourWayScene(0.7, (0.10, 0.0))})
        *_, info = env.step((-1, 0, 1))
        assert info["event"] == "pickup_missed"
        env.step((-1, 0, 1))
        assert env.holding is None
        env.step((0, 0, 0))
        *_, info = env.step((0, 1, 1))
        assert info["event"] == "picked_up" and env.holding == "red"
        env.step((0, 1, 1))
        _, reward, done, _, info = env.step((0, 0, 0))
        assert info["event"] == "released" and info["clear_direction"] is None
        assert reward == 0 and not done
        env.step((0, 1, 1))
        for _ in range(3):
            *_, info = env.step((0, 1, 1))
            assert not info["success"] and info["clear_direction"] is None
        _, reward, done, _, info = env.step((0, 0, 0))
        assert reward == 1 and done and info["clear_direction"] == "up"


def test_cross_walls_and_end_cubes_block_the_whole_footprint():
    with FourWayPlungerEnv() as env:
        env.reset(options={"scene": FourWayScene(0.42, (0.0, 0.0))})
        for _ in range(4):
            env.step((1, 0, 1))
        *_, info = env.step((0, 1, 1))
        assert info["movement_event"] == "wall_blocked"
        assert env.boxes["red"][1] == pytest.approx(env.geometry.half_width - env.geometry.radius)
        env.step((1, 0, 1))
        *_, info = env.step((1, 0, 1))
        assert info["movement_event"] == "transport_blocked"
        assert np.linalg.norm(env.boxes["blue"] - env.boxes["red"]) == pytest.approx(
            2 * env.geometry.radius
        )

        env.reset(options={"scene": FourWayScene(0.9, (0.95, 0.0))})
        *_, info = env.step((1, 0, 0))
        assert info["movement_event"] == "wall_blocked"
        env.step((0, 1, 0))
        *_, info = env.step((0, 1, 0))
        assert info["movement_event"] == "wall_blocked"


@pytest.mark.parametrize("direction", ["up", "right", "down", "left"])
@pytest.mark.parametrize(
    "task,box", [("B", "blue"), ("C", "yellow"), ("D", "purple"), ("E", "orange")]
)
def test_physical_handoff_for_each_parking_arm_and_requested_cube(direction, task, box):
    scene = FourWayScene(0.713, (-0.617, 0.0), quarter_turns=1)
    with FourWayPlungerEnv() as env:
        observations, actions, start, final = four_way_expert_episode(env, scene, direction)
        current, _ = env.reset(options={"scene": scene})
        np.testing.assert_array_equal(start, env.descriptor())
        for previous, action in zip(observations, actions, strict=True):
            np.testing.assert_array_equal(previous, current)
            current, reward, done, trunc, info = env.step(action)
        np.testing.assert_array_equal(final, current)
        assert reward == 1 and done and not trunc and info["clear_direction"] == direction
        before = env.descriptor()
        obs, info = env.begin_handoff(task)
        np.testing.assert_array_equal(env.descriptor(), before)
        assert obs[-1] == 1 and info["task"] == task and not info["success"]

        assert walk(env, (0, 0))
        assert walk(env, env.boxes[box])
        env.step((0, 0, 1))
        assert env.holding == box
        # One clockwise rotation places blue below, yellow above, purple right and orange left.
        blocked = direction == {"B": "down", "C": "up", "D": "right", "E": "left"}[task]
        assert walk(env, (0, 0), grab=1) == (not blocked)
        _, reward, done, trunc, info = env.step((0, 0, 0))
        assert info["success"] == done == (not blocked) and not trunc
        assert reward == int(not blocked)
        assert info["clear_direction"] == direction


@pytest.mark.parametrize("n", [3, 5, 6, 9])
def test_regular_hub_and_every_delivery_from_every_clearance(n):
    with FourWayPlungerEnv(hallways=n) as env:
        g = env.geometry
        sides = np.linalg.norm(np.roll(g.hub, -1, axis=0) - g.hub, axis=1)
        np.testing.assert_allclose(sides, 2 * g.half_width)
        scene = FourWayScene(0.73, tuple(0.55 * g.axes[-1]), 0)
        for arm, direction in enumerate(env.directions):
            _, actions, _, _ = four_way_expert_episode(env, scene, direction)
            for j, (task, name) in enumerate(list(env.task_box.items())[1:]):
                env.reset(options={"scene": scene})
                for action in actions:
                    env.step(action)
                env.begin_handoff(task)
                assert walk(env, (0, 0))
                assert walk(env, env.boxes[name])
                env.step((0, 0, 1))
                assert env.holding == name
                assert walk(env, (0, 0), grab=1) == (arm != j)
                _, reward, done, _, info = env.step((0, 0, 0))
                assert bool(reward) == done == info["success"] == (arm != j)


def test_continuous_speed_and_no_diagonal_corner_cutting():
    with FourWayPlungerEnv() as env:
        env.reset(options={"scene": FourWayScene(0.8, (0.0, 0.0))})
        env.step((0.3, 0.4, 0))
        np.testing.assert_allclose(env.claw, [0.015, 0.020])
        before = env.claw.copy()
        env.step((1, 1, 0))
        assert np.linalg.norm(env.claw - before) == pytest.approx(env.step_size)
        # Both endpoints are legal. The chord passes through the missing corner.
        env.reset(options={"scene": FourWayScene(0.8, (0.35, 0.0))})
        env.step_size = 1
        _, _, _, _, info = env.step((-0.35, 0.35, 0))
        assert info["movement_event"] == "wall_blocked"
        assert env.geometry.fits(env.claw, env.geometry.cup)
        assert env.claw[1] == pytest.approx(env.geometry.half_width - env.geometry.cup)


def test_fast_diagonal_carry_stops_at_disk_contact_and_can_retreat():
    with FourWayPlungerEnv() as env:
        env.reset(options={"scene": FourWayScene(0.6, (0.0, 0.0))})
        env.step_size = 1
        *_, info = env.step((0.85, 0.025, 1))
        assert info["movement_event"] == "transport_blocked"
        distance = np.linalg.norm(env.boxes["blue"] - env.boxes["red"])
        assert distance == pytest.approx(2 * env.geometry.radius)
        *_, info = env.step((-0.1, 0, 1))
        assert info["movement_event"] == "moved"
