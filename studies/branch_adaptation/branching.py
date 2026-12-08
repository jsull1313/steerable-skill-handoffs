"""On-policy action-chunk credit from independent futures at random visited histories."""

from copy import deepcopy

import numpy as np
import torch

from plunger_bc.batched import MirroredBatch
from plunger_bc.rollout_evaluation import rollout
from studies.policy_adaptation import lucas

PARENTS = 2
SIBLINGS = 3
# MirroredBatch constructs the static layout and obstacles from coords. These fields evolve.
STATE = ("x", "red", "y", "contact", "phase", "op", "sub", "hold", "done", "outcome", "steps")


def sample_histories(actor, layouts, index, noise_seed):
    """Roll independent reference and parent episodes. Select one live chunk per parent."""
    group = lucas.REFERENCES + PARENTS
    coords = np.repeat(layouts, group, axis=0)
    parent = np.flatnonzero(np.arange(len(coords)) % group >= lucas.REFERENCES)
    snapshots = []

    def observe(tick, env):
        if tick % actor.chunk == 0:
            snapshots.append({name: getattr(env, name)[parent] for name in STATE})

    # Use the original Lucas pilot's first nine episode streams for each training layout.
    ids = (
        (index * len(layouts) + np.arange(len(layouts)))[:, None] * lucas.GROUP + np.arange(group)
    ).ravel()
    outcome, duration, _, _ = rollout(
        actor, coords, 0, episode_ids=ids, noise_seed=noise_seed, on_action=observe
    )
    lengths = duration[parent].astype(int)
    chunks = (lengths + actor.chunk - 1) // actor.chunk
    rng = np.random.default_rng([noise_seed, index, 107])
    selected = rng.integers(chunks)
    snapshot = {
        key: np.array([snapshots[t][key][i] for i, t in enumerate(selected)]) for key in STATE
    }
    assert not snapshot["done"].any()
    np.testing.assert_array_equal(snapshot["steps"], selected * actor.chunk)
    return (
        outcome.reshape(-1, group),
        int(duration.sum()),
        coords[parent],
        lengths,
        chunks,
        snapshot,
    )


def continue_siblings(actor, coords, snapshot, siblings, index, noise_seed):
    repeated = np.repeat(coords, siblings, axis=0)
    env = MirroredBatch(repeated)
    reset = env.raw() / np.float32(2)
    for key, values in snapshot.items():
        getattr(env, key)[:] = np.repeat(values, siblings)
    tape = []

    def observe(active, enc, x, step, nxt, mean):
        if len(tape) < actor.denoise:
            tape.append((torch.from_numpy(active), enc, x, step, nxt, mean))

    # Each sibling has its own independent noise for its next chunk and the entire suffix.
    # Stable identifiers keep common streams paired across the two budget settings.
    ids = (np.arange(len(coords))[:, None] * 64 + np.arange(siblings)).ravel()
    o, d, _, _ = rollout(
        actor,
        repeated,
        0,
        batch_factory=lambda _: env,
        initial_condition=reset,
        noise_seed=noise_seed + 1_000_000,
        episode_ids=index * len(coords) * 64 + ids,
        on_denoise=observe,
    )
    return o.reshape(-1, siblings), int(d.sum()), tape


def advantages(reference, endings, eta):
    rewards = np.zeros(endings.shape, np.float32)
    for side in (0, 1):
        count = (reference == side).sum(1)
        bonus = 0.5 * (lucas.REFERENCES + 3) / (count + 1)
        rewards += (endings == side) * (eta + np.repeat(bonus, PARENTS)[:, None])
    return rewards - (rewards.sum(1, keepdims=True) - rewards) / (endings.shape[1] - 1)


def train(source, layouts, seed, noise_seed, floor, step_targets=None):
    """Fix the number of completions, or track an observed cumulative simulator-step budget."""
    source.requires_grad_(False)
    actor = deepcopy(source).requires_grad_(True)
    optimizer = torch.optim.Adam(actor.parameters(), lr=8e-5)
    generator = torch.Generator().manual_seed(seed + 7213)
    log = []
    eta, used = 1.0, 0
    for index, coords in enumerate(layouts):
        roots, root_steps, parent_coords, lengths, chunks, snapshot = sample_histories(
            actor, coords, index, noise_seed
        )
        siblings = SIBLINGS
        if step_targets is not None:
            # Choose a common group size before observing any branch returns. All futures finish.
            remaining = int((lengths - snapshot["steps"]).sum())
            siblings = int(
                np.clip(round((step_targets[index] - used - root_steps) / remaining), 2, 32)
            )
        endings, suffix_steps, tape = continue_siblings(
            actor, parent_coords, snapshot, siblings, index, noise_seed
        )
        adv = advantages(roots[:, : lucas.REFERENCES], endings, eta)
        # Uniform sampling among a parent's T visited chunks has inclusion probability 1/T.
        # Weight both the PPO gain and its source KL to recover the episode sum in expectation.
        weights = torch.from_numpy(np.repeat(chunks, siblings).astype(np.float32))
        lucas.update(
            actor,
            source,
            optimizer,
            tape,
            torch.from_numpy(adv.ravel()),
            generator,
            history_weight=weights,
        )
        used += root_steps + suffix_steps
        distinct = np.any(endings != endings[:, :1], axis=1)
        both = (endings == 0).any(1) & (endings == 1).any(1)
        log.append(
            dict(
                round=index + 1,
                eta=eta,
                root_steps=root_steps,
                suffix_steps=suffix_steps,
                full_episodes=int(roots.size),
                continuations=int(endings.size),
                histories=len(endings),
                siblings=siblings,
                mixed_outcomes=int(distinct.sum()),
                both_sides=int(both.sum()),
                prefix_steps=snapshot["steps"].tolist(),
                successful_roots=int((roots >= 0).sum()),
            )
        )
        # The reset trajectories give an unbiased native success estimate for the dual update.
        eta = max(0.0, eta + 0.5 * (floor - (roots >= 0).mean()))
    return actor, log
