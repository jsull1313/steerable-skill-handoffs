"""Grouped native collections. Preserve failed attempts and the full replay seed receipt."""

import sys

import numpy as np
import torch

from plunger_bc.batched import MirroredBatch
from plunger_bc.environment import PlungerEnv
from plunger_bc.files import digest, read, record
from plunger_bc.rollout_evaluation import rollout
from studies.atlas_bc.study import uniform
from studies.commute.base import ROOT, TEACHER, focus_view, load_policy, trial


def collect(folder, path, seed, *, initial=False, step_limit=None):
    if (folder / "collection.json").exists():
        meta = read(folder / "collection.json")
        if (meta["policy"], meta["seed"], meta["limit"]) != (digest(path), seed, step_limit):
            raise ValueError("Collection receipt mismatch")
        return meta
    policy = load_policy(path)
    group = 8 if initial else 4
    starts = uniform(128 if initial else 16384, seed)
    keys = ("obs", "actions", "episode_start", "duration", "scene", "side", "credit")
    arrays = {k: [] for k in keys}
    labels, durations, used = [], [], []
    total = 0
    for pos in range(0, len(starts), 16):
        xy = np.repeat(starts[pos : pos + 16], group, axis=0)
        obs = np.empty((len(xy), PlungerEnv.max_steps, policy.obs_dim), np.float32)

        def trace(t, env, obs=obs):
            obs[:, t] = env.features()

        o, d, actions, _ = rollout(policy, xy, pos * group, noise_seed=seed + 1, on_action=trace)
        labels.append(o)
        durations.append(d)
        used.append(xy)
        total += int(d.sum())
        good = o >= 0
        unique = np.zeros(o.shape, bool)
        grouped = o.reshape(-1, group)
        for label in np.unique(o[good]):
            hits = grouped == label
            unique |= (hits & (hits.sum(1, keepdims=True) == 1)).ravel()
        vals = (
            obs[(np.arange(PlungerEnv.max_steps) < d[:, None]) & good[:, None]],
            actions[np.repeat(good, d)],
            (MirroredBatch(xy).raw() / 2)[good],
            d[good].astype(np.int64),
            xy[good],
            o[good] == 1,
            unique[good].astype(np.float32) / 2,
        )
        for k, v in zip(keys, vals, strict=True):
            arrays[k].append(v)
        if step_limit is not None and total >= step_limit:
            break
    cache = folder / "original"
    cache.mkdir(parents=True, exist_ok=True)
    for k, parts in arrays.items():
        np.save(cache / (k + ".npy"), np.concatenate(parts))
    o = np.concatenate(labels)
    d = np.concatenate(durations)
    if step_limit is not None and total < step_limit:
        raise ValueError("Collection exhausted starts before its step target")
    trial.write_npz(folder / "attempts.npz", xy=np.concatenate(used), outcomes=o, durations=d)
    meta = dict(
        policy=digest(path),
        seed=seed,
        limit=step_limit,
        attempts=len(o),
        simulator_steps=total,
        group=group,
        failures=int((o < 0).sum()),
        unique_credit_fraction=float(np.load(cache / "credit.npy").sum() * 2 / len(o)),
    )
    record(folder / "collection.json", meta)
    return meta


def native(seed):
    folder = ROOT / f"native/s{seed}"
    collect(folder, TEACHER, 940001 + seed * 100, initial=True)
    data = trial.bank(folder / "original")
    rng = np.random.default_rng(831003 + seed)
    episodes, ledger = trial.generate(data, rng, min(1024, len(data["side"])))
    verification = 0
    for lo in range(0, len(ledger), 128):
        batch = ledger[lo : lo + 128]
        rid, did, rcut, dcut, rank, out = batch.T
        props = np.column_stack((rid, rcut, did, dcut, ~data["side"][rid])).astype(int)
        observed, _, steps = replay_steps(data, props)
        np.testing.assert_array_equal(observed, out)
        verification += int(steps.sum())
    groups = trial.add_episodes(folder / "augmented", data, episodes)
    focus_view(folder, folder / "augmented", groups)
    trial.write_npz(folder / "joins.npz", attempts=ledger)
    record(
        folder / "verification.json",
        dict(steps=verification, attempts=len(ledger), accepted=len(episodes)),
    )


def replay_steps(data, proposals):
    from studies.atlas_bc.splice_replay import replay_batch

    return replay_batch(data, proposals, return_steps=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    native(int(sys.argv[1]))
