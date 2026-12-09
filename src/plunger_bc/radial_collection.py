"""Collect paired-start three-hallway Skill A trajectory banks."""

from pathlib import Path

import numpy as np

from .files import atomic
from .four_way import FourWayPlungerEnv, FourWayScene
from .four_way_expert import four_way_expert_episode
from .three_outcome_experts import TITLES, disk_probabilities

DEFAULT_EXPERTS = ("uniform", "nearest", "keep-nearest-open")
DISKS = ("blue", "yellow", "purple")


def collect(path, episodes=50, seed=0, experts=DEFAULT_EXPERTS):
    """Draw one destination per episode and save complete trajectories in expert-major order."""
    laws = ["spare-nearest" if name == "keep-nearest-open" else name for name in experts]
    if (
        episodes < 1
        or not laws
        or len(set(laws)) != len(laws)
        or any(k not in TITLES for k in laws)
    ):
        raise ValueError("Choose distinct catalog experts and a positive episode count")
    starts = np.random.default_rng(seed).uniform(-1, 1, size=(episodes, 2))
    obs_rows, action_rows, descriptors, finals = [], [], [], []
    probabilities, outcomes = [], []
    distance, rotation = 0.74, 0
    with FourWayPlungerEnv(hallways=3, render_mode=None) as env:
        env.reset(options={"scene": FourWayScene(distance, (0, 0), rotation)})
        centers = np.array([env.boxes[name] for name in DISKS])
        arms = np.argmax(centers @ env.geometry.axes.T, axis=1)
        for law in laws:
            # Keep each expert's stream independent of which other experts are collected.
            rng = np.random.default_rng([seed, 1, *law.encode("ascii")])
            for xy in starts:
                scene = FourWayScene(distance, tuple(xy), rotation)
                weights = disk_probabilities(law, xy, centers)
                choice = rng.choice(len(DISKS), p=weights)
                direction = env.directions[arms[choice]]
                obs, actions, descriptor, final = four_way_expert_episode(env, scene, direction)
                arm = env.directions.index(env.red_clear_side())
                achieved = int(np.flatnonzero(arms == arm).item())
                if not env.success() or achieved != choice:
                    raise RuntimeError("Physical trajectory did not achieve the sampled placement")
                obs_rows.append(obs)
                action_rows.append(actions)
                descriptors.append(descriptor)
                finals.append(final)
                probabilities.append(weights)
                outcomes.append(achieved)
    labels = ["keep-nearest-open" if k == "spare-nearest" else k for k in laws]
    atomic(
        Path(path),
        lambda f: np.savez_compressed(
            f,
            obs=np.concatenate(obs_rows),
            actions=np.concatenate(action_rows),
            episode_start=descriptors,
            final_obs=finals,
            duration=[len(a) for a in action_rows],
            scene=np.tile(starts, (len(laws), 1)),
            start_id=np.tile(np.arange(episodes), len(laws)),
            expert=np.repeat(labels, episodes),
            outcome=outcomes,
            outcome_names=DISKS,
            probabilities=probabilities,
            seed=seed,
            distance=distance,
            rotation=rotation,
        ),
    )
