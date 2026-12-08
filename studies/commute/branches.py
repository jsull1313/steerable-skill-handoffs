"""Counterfactual chunks at native learner histories with independent, tagged suffixes."""

import sys
from pathlib import Path

import numpy as np
import torch

from plunger_bc.batched import MirroredBatch
from plunger_bc.environment import PlungerEnv
from plunger_bc.rollout_evaluation import rollout
from studies.atlas_bc.study import uniform
from studies.branch_adaptation.branching import STATE
from studies.commute.base import ROOT, SOURCE, TEACHER, digest, load_policy, read, record, trial

H = PlungerEnv.max_steps
RULES = ("learner", "reference", "mixed")


def frozen(seed):
    if seed < 0:
        return SOURCE / "models/clearance-right90-rebalanced.pt"
    return Path(read(ROOT / f"baseline/adapt/s{seed}-w128-scratch/checkpoint-2500.json")["path"])


def restore(xy, state, indices):
    env = MirroredBatch(xy[indices])
    for key in STATE:
        getattr(env, key)[:] = state[key][indices]
    return env


def sample(actor, obs, start, gen):
    with torch.no_grad():
        return actor.sample(actor.encode(obs, start), generator=gen).numpy()


def run(seed, split):
    pilot = seed < 0
    salt = 414000 + (seed + 1) * 1000 + {"train": 0, "test": 100, "audit": 200}[split]
    rng = np.random.default_rng(salt)
    gen = torch.Generator().manual_seed(salt + 1)
    actor_path = frozen(seed)
    actor = load_policy(actor_path)
    reference = load_policy(TEACHER)
    layout = uniform(8 if pilot else 128, salt + 2)
    xy = np.repeat(layout, 5, axis=0)
    parent = np.flatnonzero(np.arange(len(xy)) % 5 >= 3)
    size = len(parent)
    snapshots = []
    obs = np.empty((size, H + 1, 33), np.float32)

    def capture(t, env):
        obs[:, t] = env.features()[parent]
        if t % 4 == 0:
            snapshots.append({k: getattr(env, k)[parent].copy() for k in STATE})

    o, d, act, final = rollout(actor, xy, 0, noise_seed=salt + 3, on_action=capture)
    ends = np.r_[0, np.cumsum(d, dtype=int)]
    full = act[np.minimum(ends[parent, None] + np.arange(H), ends[parent + 1, None] - 1)]
    obs[np.arange(size), d[parent]] = final[parent]
    cut = rng.integers((d[parent].astype(int) + 3) // 4) * 4
    idx = np.arange(size)
    state = {k: np.asarray([snapshots[t // 4][k][i] for i, t in enumerate(cut)]) for k in STATE}
    resets = xy[parent]
    starts = MirroredBatch(resets).raw() / 2
    env = restore(resets, state, idx)
    now = env.features()
    np.testing.assert_array_equal(now, obs[idx, cut])
    env.step(full[idx, cut])
    np.testing.assert_array_equal(env.features(), obs[idx, cut + 1])
    peers = np.repeat(o.reshape(-1, 5)[:, :3], 2, axis=0)
    previous = full[idx, np.maximum(cut - 1, 0)].copy()
    previous[cut == 0] = 0
    history = np.column_stack((starts, now, previous, cut / H)).astype(np.float32)
    candidates = np.stack([sample(m, now, starts, gen) for m in (actor, actor, reference)], axis=1)
    out = ROOT / "branches" / f"s{seed}" / split
    # Zero-fill unexecuted padding before saving training evidence.
    prefix_obs = np.where((np.arange(H) < cut[:, None])[:, :, None], obs[:, :H], 0)
    prefix_act = np.where((np.arange(H) < cut[:, None])[:, :, None], full, 0)
    trial.write_npz(
        out / "histories.npz",
        xy=resets,
        start=starts,
        obs=now,
        hist=history,
        cut=cut,
        candidates=candidates,
        peers=peers,
        prefix_obs=prefix_obs,
        prefix_act=prefix_act,
    )
    reps = 2 if split == "train" else 6
    log = {}
    for rule in RULES if split == "train" else ("learner",):
        owners = np.repeat(idx, 3 * reps)
        candidate = np.tile(np.repeat(np.arange(3), reps), size)
        use_ref = (
            np.full(len(owners), rule == "reference")
            if rule != "mixed"
            else rng.random(len(owners)) < 0.5
        )
        outcomes = []
        steps = []
        actions = []
        features = []
        for lo in range(0, len(owners), 96):
            owner = owners[lo : lo + 96]
            which = candidate[lo : lo + 96]
            ref = use_ref[lo : lo + 96]
            env = restore(resets, state, owner)
            local_obs = np.empty((len(owner), H, 33), np.float32)
            local_act = np.empty((len(owner), H, 2), np.float32)
            moves = candidates[owner, which].copy()
            for t in range(H):
                if env.done.all():
                    break
                if t and t % 4 == 0:
                    for label, model in ((False, actor), (True, reference)):
                        live = (ref == label) & ~env.done
                        if live.any():
                            moves[live] = sample(
                                model, env.features()[live], starts[owner[live]], gen
                            )
                local_obs[:, t] = env.features()
                local_act[:, t] = moves[:, t % 4]
                env.step(moves[:, t % 4])
            assert env.done.all()
            duration = env.steps - cut[owner]
            active = np.arange(H) < duration[:, None]
            outcomes.append(env.outcome.copy())
            steps.append(duration)
            if split == "train":
                features.append(local_obs[active])
                actions.append(local_act[active])
        tags = dict(
            outcomes=np.concatenate(outcomes).reshape(size, 3, reps),
            duration=np.concatenate(steps),
            owner=owners,
            candidate=candidate,
            reference=use_ref,
        )
        if split == "train":
            tags.update(actions=np.concatenate(actions), obs=np.concatenate(features))
        trial.write_npz(out / (rule + ".npz"), **tags)
        log[rule] = dict(
            suffixes=len(owners),
            steps=int(tags["duration"].sum()),
            failures=int((tags["outcomes"] < 0).sum()),
            histories_with_different_observed_endings=int(
                (np.ptp(tags["outcomes"].reshape(size, -1), axis=1) > 0).sum()
            ),
        )
    record(
        out / "receipt.json",
        dict(
            policy=digest(actor_path),
            reference=digest(TEACHER),
            layout_seed=salt + 2,
            prefixes=size,
            peer_and_parent_steps=int(d.sum()),
            candidate_teacher_queries=size,
            rules=log,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]), sys.argv[2])
