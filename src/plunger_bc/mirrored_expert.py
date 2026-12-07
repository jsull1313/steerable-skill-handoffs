"""Task A demonstrations in the mirrored blue/yellow tabletop."""

from typing import Literal

import numpy as np

from .expert import expert_episode
from .mirrored import MirroredPlungerEnv, MirroredScene


def mirrored_expert_episode(
    env: MirroredPlungerEnv,
    scene: MirroredScene,
    command: Literal[-1, 1, "left", "right", "B", "C"],
    rng: np.random.Generator,
    *,
    succeed: bool = True,
    placement_rng: np.random.Generator | None = None,
):
    """Move red toward a named side or the side that opens the requested delivery route.

    B selects the side opposite blue and C selects the side opposite yellow.
    With succeed=False red is dropped across that target edge until timeout.
    Return (observations, actions, descriptor, final_obs) and leave the
    simulator at the actual terminal state. Commands are private to the expert.
    Supply a separate placement_rng to vary the landing while replaying a common pickup.
    """
    if not isinstance(env, MirroredPlungerEnv) or not isinstance(scene, MirroredScene):
        raise TypeError("Expected a MirroredPlungerEnv and a MirroredScene")
    match command:
        case -1 | "left":
            side = -1
        case 1 | "right":
            side = 1
        case "B" | "C":
            cube_x = scene.blue if command == "B" else scene.yellow
            side = -1 if cube_x > 0 else 1
        case _:
            raise ValueError("Choose left (-1), right (+1), B (blue), or C (yellow)")

    # The shared controller bounds red's landing by every box on the chosen side.
    return expert_episode(env, scene, side, rng, succeed=succeed, placement_rng=placement_rng)


def sample_mirrored_expert_episode(
    env: MirroredPlungerEnv,
    scene: MirroredScene,
    rng: np.random.Generator,
    *,
    p_clear: float,
    p_right_given_clear: float,
    p_right_given_failure: float = 0.5,
):
    """Sample one complete rollout using the supplied probabilities for this layout.

    First draw whether A clears. Then draw its attempted side conditional on that
    outcome. Both draws are made once per episode, before the expert moves.
    """
    for p in (p_clear, p_right_given_clear, p_right_given_failure):
        if not 0 <= p <= 1:
            raise ValueError("Expert probabilities must be in [0, 1]")
    succeed = rng.random() < p_clear
    p_right = p_right_given_clear if succeed else p_right_given_failure
    command = "right" if rng.random() < p_right else "left"
    return mirrored_expert_episode(env, scene, command, rng, succeed=succeed)
