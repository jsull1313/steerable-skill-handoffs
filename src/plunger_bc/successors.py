"""Frozen feedback policies for the blue and yellow delivery tasks."""

import numpy as np


def delivery_frame(observation, task, reflect):
    """Encode only current, publicly observed quantities (single or batched)."""
    obs = np.asarray(observation, dtype=np.float32)
    if task not in ("B", "C") or obs.shape[-1] != 33:
        raise ValueError("Expected a mirrored environment observation and task B or C")
    cube_col, other_col, grip_col, flag = (5, 26, 10, 31) if task == "B" else (26, 5, 30, 32)
    if not np.all(obs[..., flag] == 1):
        raise ValueError(f"Begin handoff {task} before calling its policy")
    cube = obs[..., cube_col] + 0.5 * obs[..., cube_col + 2]
    other = obs[..., other_col] + 0.5 * obs[..., other_col + 2]
    red = obs[..., 1] + 0.5 * obs[..., 3]
    goal = 0.5 * (obs[..., 13] + obs[..., 14])
    cup = obs[..., 0]
    features = np.stack(
        (
            6.4 * (cup - cube),
            6.4 * (cube - goal),
            6.4 * (cup - red),
            6.4 * (other - goal),
            obs[..., grip_col],
            obs[..., 17],
            obs[..., 18],
            obs[..., 19],
            obs[..., 20],
            obs[..., 21],
            obs[..., 22],
            obs[..., 23],
            obs[..., 24],
        ),
        axis=-1,
    ).astype(np.float32, copy=False)

    # The unused cube stays fixed, so the coordinate frame is constant through release.
    direction = np.where(other >= goal, 1, -1) if reflect else np.ones_like(other)
    features[..., :4] *= direction[..., None]
    return features, direction


def delivery_action(model, observation):
    features, direction = delivery_frame(
        observation, model.delivery_task, getattr(model, "reflect_delivery", False)
    )
    action = model.predict(features, deterministic=True)[0]
    action[..., 0] *= direction
    return action


class DeliveryPolicy:
    """Load a trained SAC actor and choose actions from begin_handoff / step observations."""

    def __init__(self, checkpoint):
        from stable_baselines3 import SAC

        self.model = SAC.load(checkpoint, device="cpu")
        self.task = self.model.delivery_task

    def act(self, observation):
        return delivery_action(self.model, observation)
