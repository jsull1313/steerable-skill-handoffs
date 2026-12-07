import numpy as np
import pytest

from plunger_bc import MirroredPlungerEnv, MirroredScene
from plunger_bc.expert import expert_episode
from plunger_bc.successors import delivery_frame


@pytest.mark.parametrize("task", ["B", "C"])
def test_successor_frame_and_request(task):
    # Mirror the exact physical endpoint; converting back to world actions must flip x.
    with MirroredPlungerEnv() as env:
        expert_episode(env, MirroredScene(0.59, 0.2), -1, np.random.default_rng(12))
        with pytest.raises(ValueError, match="Begin handoff"):
            delivery_frame(env.features(), task, True)
        obs, _ = env.begin_handoff(task)
        features, direction = delivery_frame(obs, task, True)
        state = env.state
        state.plunger_x = env.width - state.plunger_x
        for name in env.sizes:
            x = getattr(state, name + "_x")
            setattr(state, name + "_x", env.width - x - env.sizes[name][0])
        reflected, other_direction = delivery_frame(env.features(), task, True)
        np.testing.assert_allclose(reflected, features, atol=1e-6)
        assert direction == -other_direction
        with pytest.raises(ValueError, match="Begin handoff"):
            delivery_frame(obs, "B" if task == "C" else "C", True)
