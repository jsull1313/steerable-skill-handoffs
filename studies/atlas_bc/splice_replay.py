"""Claw-specific execution and outcome verification of offline splice proposals."""

import numpy as np

from plunger_bc.batched import MirroredBatch, verify_native
from plunger_bc.environment import PlungerEnv
from studies.atlas_bc.verified_splices import propose


def replay_batch(data, proposals, *, return_steps=False):
    recipients, rcuts, donors, dcuts, targets = proposals.T
    xy, ends, actions = (data[k] for k in ("xy", "ends", "actions"))
    env = MirroredBatch(xy[recipients])
    lens = np.minimum(PlungerEnv.max_steps, rcuts + np.diff(ends)[donors] - dcuts)
    starts = env.raw() / np.float32(2)
    obs = np.empty((len(lens), max(lens), data["obs"].shape[1]), np.float32)
    acts = np.empty((len(lens), max(lens), actions.shape[1]), np.float32)
    for t in range(max(lens)):
        idx = np.where(t < rcuts, ends[recipients] + t, ends[donors] + dcuts + t - rcuts)
        cmd = actions[idx.clip(0, len(actions) - 1)].copy()
        cmd[t >= lens] = 0
        obs[:, t] = env.features()
        acts[:, t] = cmd
        env.step(cmd)
    hit = env.done & (env.steps <= lens) & (env.steps > rcuts)
    outcomes = np.where(hit, env.outcome, -1)
    saved = []
    for i in np.flatnonzero(outcomes == targets):
        length = env.steps[i]
        if not saved:
            verify_native(xy[recipients[i]], acts[i, :length], env.features()[i], outcomes[i])
        saved.append(
            (
                int(recipients[i]),
                int(donors[i]),
                int(outcomes[i]),
                obs[i, :length].copy(),
                acts[i, :length].copy(),
                starts[i],
            )
        )
    if return_steps:
        return outcomes, saved, np.minimum(env.steps, lens)
    return outcomes, saved


def generate(data, rng, budget):
    proposals = {}
    trajectories = {key: data[key] for key in ("obs", "actions", "ends")}
    for row in propose(trajectories, data["side"], rng, budget):
        proposals.setdefault(row[0], []).append(row)
    episodes, ledger, completed = [], [], set()
    for rank in range(max(map(len, proposals.values()), default=0)):
        pending = [
            rows[rank]
            for rid, rows in proposals.items()
            if rid not in completed and rank < len(rows)
        ]
        for lo in range(0, len(pending), 256):
            batch = np.array(pending[lo : lo + 256], dtype=np.int64)
            outcomes, saved = replay_batch(data, batch)
            for (rid, rcut, did, dcut, _), outcome in zip(batch, outcomes, strict=True):
                ledger.append((rid, did, rcut, dcut, rank, outcome))
            episodes.extend(saved)
            completed.update(row[0] for row in saved)
    return episodes, np.asarray(ledger, dtype=np.int64).reshape(-1, 6)
