"""Factorial use of the paid-for reference and parent rollouts in C2."""

import sys

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from plunger_bc.policy import load_policy
from studies.atlas_bc.study import uniform
from studies.claw_confirm.protocol import OUT, PREVIOUS, adaptation, panel
from studies.claw_round.episodes import ep, load_bank, native, write_bank
from studies.commute.base import paths
from studies.commute.learning import Episodes, Learner


def restore_bank(folder):
    with np.load(folder / "bank.npz") as z:
        return [ep(zxy, obs, act, st, side, line) for zxy, obs, act, st, side, line in unpack(z)]


def unpack(z):
    xy, obs, act, st, side, line, ends = (
        z[k] for k in ("xy", "obs", "actions", "episode_start", "side", "lineage", "ends")
    )
    for i, (lo, hi) in enumerate(zip(ends[:-1], ends[1:], strict=True)):
        yield xy[i], obs[lo:hi], act[lo:hi], st[i], side[i], line[i]


def prepare(seed):
    src = PREVIOUS / f"acquire/s{seed}"
    dest = OUT / f"reuse/s{seed}"
    arms = ("random", "decision", "critic", "critic-total")
    costs = {a: read(src / a / "cost.json") for a in arms}
    actorpath = adaptation(seed, "source")
    actor = load_policy(actorpath)
    if any(c["collector"] != digest(actorpath) for c in costs.values()):
        raise ValueError("Different collection actor")
    layouts = uniform(2048, 764001 + seed * 100)
    with np.load(src / "paired-choices.npz") as z:
        recorded = z["rows"]
    native_eps = []
    peers = []
    for pos in range(0, max(c["attempts"] // 2 for c in costs.values()), 16):
        xy = np.repeat(layouts[pos : pos + 16], 5, axis=0)
        o, d, obs, act, st, _ = native(actor, xy, pos * 5, 764002 + seed * 100)
        rng = np.random.default_rng(771203 + seed * 3000 + pos)
        rng.integers((d.reshape(-1, 5)[:, 3:].ravel() + 3) // 4)
        block = recorded[2 * pos : 2 * pos + 32]
        np.testing.assert_array_equal(block[:, 1], rng.uniform(0, 1e-10, (32, 4)).argmax(1))
        peers.extend(o.reshape(-1, 5)[:, :3].copy())
        for i in range(len(xy)):
            if o[i] >= 0:
                native_eps.append(
                    ep(xy[i], obs[i, : d[i]], act[i, : d[i]], st[i], o[i], pos + i // 5)
                )
    for arm in arms:
        cost = costs[arm]
        n = cost["attempts"] // 2
        old = restore_bank(src / arm)
        which = {"random": 4, "decision": 5, "critic": 6, "critic-total": 6}[arm]
        outputs = recorded[: 2 * n, which].reshape(n, 2)
        refs = np.asarray(peers)[:n]
        np.testing.assert_array_equal([r[4] for r in old], outputs[outputs >= 0])
        np.testing.assert_array_equal(
            [r[5] for r in old], np.repeat(np.arange(n), 2)[outputs.ravel() >= 0]
        )
        missing = np.stack([(refs != j).all(1) for j in (0, 1)], axis=1)
        supplied = np.stack([(outputs == j).any(1) for j in (0, 1)], axis=1)
        new_count = int((missing & supplied).sum())
        added = [r for r in native_eps if r[5] < n]
        out = dest / arm
        write_bank(out / "all.npz", old + added)
        total = cost["acquisition_steps"] + cost["prior_critic_labels"]
        record(
            out / "evidence.json",
            dict(
                bank=digest(src / arm / "bank.npz"),
                actor=digest(actorpath),
                branch_count=len(old),
                successful_peers_and_parents=len(added),
                training_resets=n,
                new_reset_bucket_pairs=new_count,
                new_pairs_per_1000_steps=1000 * new_count / cost["acquisition_steps"],
                new_pairs_per_1000_steps_including_labels=1000 * new_count / total,
                acquisition_steps=cost["acquisition_steps"],
                label_steps=cost["prior_critic_labels"],
                replay="deterministic reconstruction of prior interactions",
            ),
        )
    record(dest / "ready.json", dict(source=digest(actorpath), arms=arms))


def fit(seed, arm, retain):
    dest = OUT / f"reuse/s{seed}/{arm}/{retain}"
    if retain == "existing":
        path = adaptation(seed, arm)
    else:
        base = Episodes.base(paths("adapt", seed))
        added = None if arm == "continue" else load_bank(OUT / f"reuse/s{seed}/{arm}/all.npz")
        learner = Learner(adaptation(seed, "source"), seed)
        path = learner.update(base, added, 25000, dest, checkpoints=(2500,))
    panel(dest / "eval", path, "reuse")
    record(
        dest / "result.json",
        dict(actor=digest(path), arm=arm, retain=retain, source=digest(adaptation(seed, "source"))),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    stage, seed, *args = sys.argv[1:]
    if stage == "prepare":
        prepare(int(seed))
    elif stage == "fit":
        fit(int(seed), *args)
    else:
        raise ValueError(stage)
