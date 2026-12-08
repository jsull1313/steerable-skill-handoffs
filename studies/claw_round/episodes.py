"""Native prefix recording and complete-trajectory supervision for acquisition experiments."""

import numpy as np

from plunger_bc.batched import MirroredBatch
from plunger_bc.environment import PlungerEnv
from plunger_bc.rollout_evaluation import rollout
from studies.branch_adaptation.branching import STATE
from studies.commute.base import trial
from studies.commute.learning import Episodes

H = PlungerEnv.max_steps


def native(actor, xy, first, noise, with_state=False):
    obs = np.zeros((len(xy), H + 1, actor.obs_dim), np.float32)
    snapshots = []

    def observe(t, env):
        obs[:, t] = env.features()
        if with_state and t % 4 == 0:
            snapshots.append({k: getattr(env, k).copy() for k in STATE})

    o, d, flat, terminal = rollout(actor, xy, first, noise_seed=noise, on_action=observe)
    d = d.astype(int)
    obs[np.arange(len(xy)), d] = terminal
    actions = np.zeros((len(xy), H, 2), np.float32)
    actions[np.arange(H) < d[:, None]] = flat
    starts = MirroredBatch(xy).raw() / 2
    return o, d, obs, actions, starts, snapshots


def ep(xy, obs, actions, start, side, lineage):
    return (
        np.array(xy),
        np.array(obs),
        np.array(actions),
        np.array(start),
        int(side),
        int(lineage),
    )


def arrays(episodes):
    durations = np.array([len(e[2]) for e in episodes], int)
    return dict(
        xy=np.stack([e[0] for e in episodes]),
        obs=np.concatenate([e[1] for e in episodes]),
        actions=np.concatenate([e[2] for e in episodes]),
        episode_start=np.stack([e[3] for e in episodes]),
        duration=durations,
        ends=np.r_[0, durations.cumsum()],
        side=np.array([e[4] for e in episodes], bool),
        lineage=np.array([e[5] for e in episodes], int),
    )


def write_bank(path, episodes, design_weights=None):
    data = arrays(episodes)
    groups = trial.independent_groups(data["episode_start"], data["lineage"])
    anchors, _ = trial.learned_anchors(
        data["obs"], data["actions"], data["ends"], data["side"], groups
    )
    if design_weights is None:
        weights, _ = trial.weights(data, groups, 60931)
    else:
        weights = np.array(design_weights, dtype=float)
        if len(weights) != len(episodes) or np.any(weights <= 0):
            raise ValueError("Invalid inclusion weights")
        weights /= weights.sum()
    trial.write_npz(path, **data, anchors=anchors, weights=weights)


def load_bank(path):
    with np.load(path) as z:
        data = dict(z)
    return Episodes(data, data.pop("anchors"), data.pop("weights"))
