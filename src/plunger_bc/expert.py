"""Demonstration controller for the red-box task."""

import numpy as np

from .environment import UNIT


def expert_episode(env, scene, side, rng):
    """Execute one direction-selectable demonstration from a specified scene."""
    if side not in (-1, 1):
        raise ValueError("side must be -1 or 1")
    obs, _ = env.reset(options={"scene": scene})
    start = env.descriptor()
    state = env.state
    red_half = env.sizes["red"][0] / 2
    near = env.target_width / 2 + red_half + env.red_target_clearance
    far = 0.34
    for name in env.sizes:
        if name == "red":
            continue
        left, _, width, _ = env.box(name)
        offset = left + width / 2 - UNIT
        if side * offset > 0:
            far = min(far, abs(offset) - red_half - width / 2)
    if near > far + 1e-10:
        raise ValueError("Requested side is unreachable")
    park = UNIT + side * (near + rng.uniform(0.12, 0.92) * max(0.0, far - near))
    grip = UNIT + rng.uniform(-0.9, 0.9) * (red_half - env.cup_radius)
    speed = rng.uniform(0.78, 1.0)
    observations, actions = [], []
    while True:
        s = env.state
        if s.phase == "idle":
            picking = s.holding is None
            error = grip - s.plunger_x if picking else park - (s.red_x + red_half)
            dx = np.float32(np.clip(error / env.max_dx, -speed, speed))
            # Keep the last displacement inside the landing interval after float32 rounding.
            if abs(float(dx) * env.max_dx) > abs(error):
                dx = np.nextafter(dx, np.float32(0))
            reached = abs(error - float(dx) * env.max_dx) <= 1e-8
            vertical = 1.0 if picking == reached else -1.0
        else:
            dx, vertical = 0.0, (1.0 if s.operation == "pick" else -1.0)
        action = np.array([dx, vertical], np.float32)
        observations.append(obs)
        actions.append(action)
        obs, _, done, trunc, info = env.step(action)
        if done or trunc:
            expected = "right" if side > 0 else "left"
            if not info["success"] or env.red_clear_side() != expected:
                raise RuntimeError(f"{state=} {side=} {park=} {s=} {info=}")
            return np.stack(observations), np.stack(actions), start, obs
