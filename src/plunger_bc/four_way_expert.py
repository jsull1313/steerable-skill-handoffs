"""Velocity demonstrations from a common radial layout."""

import numpy as np


def four_way_expert_episode(env, scene, direction):
    """Record observations, velocity actions, start and final state for one clearance."""
    arm = env.directions.index(direction)
    obs, _ = env.reset(options={"scene": scene})
    start = env.descriptor()
    g = env.geometry
    park = g.axes[arm] * ((g.apothem + scene.radius - g.radius) / 2)
    observations, actions = [], []
    while True:
        action = parking_action(env, park)
        observations.append(obs)
        actions.append(action)
        obs, _, done, truncated, info = env.step(action)
        if done or truncated:
            if info["clear_direction"] != direction:
                raise RuntimeError(f"Failed to park red in {direction}: {info}")
            return np.stack(observations), np.stack(actions), start, obs


def parking_action(env, park):
    """One action of the scripted red-disk placement controller."""
    picking = env.holding is None
    error = -env.claw if picking else park - env.boxes["red"]
    reached = np.linalg.norm(error) < 1e-8
    velocity = error / max(env.step_size, np.linalg.norm(error))
    return np.array([*velocity, picking == reached], np.float32)
