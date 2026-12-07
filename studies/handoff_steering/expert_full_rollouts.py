"""Fit and evaluate request-conditioned chunk scoring from artificial-expert A→B/C rollouts."""

from contextlib import ExitStack

import numpy as np

from plunger_bc import MirroredPlungerEnv, MirroredScene, mirrored_expert_episode
from plunger_bc.files import digest as sha256
from plunger_bc.successors import DeliveryPolicy
from studies.handoff_steering.direct import features
from studies.handoff_steering.expert_roster import right_probability
from studies.handoff_steering.learned_comparison import (
    EXTRA_SEED,
    HASHES,
    REPEATS,
    TASKS,
    TEST_LAYOUTS,
    TEST_SEED,
    TRAIN_SEED,
    WEIGHTS,
    measure_successors,
    sample_scenes,
    save_data,
)

BUDGETS = (1, 2, 4, 8)
CHUNK = 4


def collect(split, destination, *, portable=None):
    seed, n = {
        "train": (TRAIN_SEED, 1024),
        "extra": (EXTRA_SEED, 2048),
        "test": (TEST_SEED, TEST_LAYOUTS),
    }[split]
    starts = sample_scenes(n, seed)
    if split == "test":
        starts = np.repeat(starts, REPEATS, axis=0)
    k = max(BUDGETS) if split == "test" else 1
    shape = (len(starts), k, 2)
    obs = np.empty((len(starts), 33), np.float32)
    chunks = np.empty((*shape, CHUNK, 2), np.float32)
    endpoint = np.empty((*shape, 33), np.float32)
    delivered = np.zeros((*shape, 2), bool)
    successor_steps = np.zeros_like(delivered, dtype=np.int16)
    ending = np.full(shape, -1, dtype=np.int8)
    a_steps = np.zeros(shape, np.int16)
    uniforms = np.random.default_rng([seed, 73148]).random(shape[:2])
    if split != "extra":
        if portable is None:
            paths = [WEIGHTS / f"skill-{t}.zip" for t in TASKS]
            assert tuple(sha256(p) for p in paths) == HASHES[1:]
            successors = [DeliveryPolicy(p) for p in paths]
        else:
            successors = portable
        assert tuple(p.task for p in successors) == TASKS

    # Execute matched potential outcomes in batches. Each policy will expose only the
    # branch drawn by its law, one ordinary A episode per training layout.
    rows_per_batch = 32
    for first in range(0, len(starts), rows_per_batch):
        with ExitStack() as stack:
            envs, keys = [], []
            for row in range(first, min(first + rows_per_batch, len(starts))):
                scene = MirroredScene(*starts[row])
                prefix = None
                for j in range(k):
                    for side in (0, 1):
                        env = stack.enter_context(MirroredPlungerEnv(render_mode=None))
                        states, actions, _, terminal = mirrored_expert_episode(
                            env,
                            scene,
                            2 * side - 1,
                            np.random.default_rng([seed, row, 3101]),
                            placement_rng=np.random.default_rng([seed, row, j, 743]),
                        )
                        # Observation indices 9 and 19 mean red held and plunger idle.
                        at = np.flatnonzero((states[:, 9] == 1) & (states[:, 19] == 1))[0]
                        if prefix is None:
                            prefix = (states[: at + 1], actions[:at])
                            obs[row] = states[at]
                        else:
                            np.testing.assert_array_equal(states[: at + 1], prefix[0])
                            np.testing.assert_array_equal(actions[:at], prefix[1])
                        key = (row, j, side)
                        endpoint[key] = terminal
                        chunks[key] = actions[at : at + CHUNK]
                        assert env.success()
                        ending[key] = int(env.red_clear_side() == "right")
                        assert ending[key] == side
                        a_steps[key] = env.steps
                        envs.append(env)
                        keys.append(key)
            if split != "extra":
                d, cost = measure_successors(envs, successors, (0, 1))
                idx = tuple(np.array(keys).T)
                delivered[idx] = d
                successor_steps[idx] = cost
    destination.mkdir(parents=True, exist_ok=True)
    labels = {} if split == "extra" else dict(delivered=delivered, successor_steps=successor_steps)
    save_data(
        destination / f"{split}.npz",
        starts=starts,
        uniforms=uniforms,
        obs=obs,
        chunks=chunks,
        endpoint=endpoint,
        **labels,
        a_steps=a_steps,
        ending=ending,
    )
    print(split, shape, "completed", flush=True)


def proposal_indices(bank, name):
    starts, u = bank["starts"], bank["uniforms"]
    p = right_probability(name, *starts.T)
    side = (u < p[:, None]).astype(int)
    rows, cols = np.indices(side.shape)
    idx = (rows, cols, side)
    assert np.array_equal(bank["ending"][idx], side)
    return idx, p


def proposals(bank, name):
    idx, p = proposal_indices(bank, name)
    rows, _, side = idx
    return (
        features(
            bank["starts"][rows.ravel()],
            bank["obs"][rows.ravel()],
            bank["chunks"][idx].reshape(-1, CHUNK, 2),
        ),
        bank["delivered"][idx] if "delivered" in bank else None,
        side,
        p,
    )
