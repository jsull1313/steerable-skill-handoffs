"""N6 compares equal-cost reset allocation over the same #17 training recipient pool."""

import sys
from collections import defaultdict

import numpy as np
import torch
from scipy.spatial import cKDTree

from plunger_bc.files import digest, read, record
from plunger_bc.policy import load_policy
from studies.atlas_bc.splice_replay import replay_batch
from studies.atlas_bc.verified_splices import propose
from studies.claw_round.common import OUT, PRIOR, checkpoint, score
from studies.claw_round.episodes import ep, load_bank, native, write_bank
from studies.commute.base import ARCHIVE, paths, trial
from studies.commute.learning import Episodes, Learner


def pool():
    data = trial.bank(ARCHIVE / "e17/original")
    proposals = list(
        propose(
            data, data["side"], np.random.default_rng(215853), len(data["side"]), order_rule="score"
        )
    )
    trial.write_npz(OUT / "deficit/pool.npz", proposals=np.asarray(proposals, int))


def screen(seed):
    data = trial.bank(ARCHIVE / "e17/original")
    path = checkpoint("10k", seed)
    actor = load_policy(path)
    n = len(data["side"])
    ids = np.random.default_rng(150913 + seed).choice(n, 512, replace=False)
    outcomes = []
    cost = 0
    for lo in range(0, len(ids), 32):
        xy = np.repeat(data["xy"][ids[lo : lo + 32]], 4, axis=0)
        o, d, *_ = native(actor, xy, lo * 4, 1483291 + seed)
        outcomes.append(o.reshape(-1, 4))
        cost += int(d.sum())
    o = np.concatenate(outcomes)
    x = data["episode_start"]
    scale = x.std(0)
    x = x / np.where(scale > 1e-7, scale, 1)
    nn = cKDTree(x[ids]).query(x, k=16)[1]
    missed = np.stack([(o != j).sum(1) for j in (0, 1)], axis=1)
    # Average over the four possible triples from independent same-reset reference draws.
    miss3 = missed * (missed - 1) * (missed - 2) / 24
    deficit = miss3[nn].mean(1)[np.arange(n), 1 - data["side"].astype(int)]
    target = deficit / deficit.sum() if deficit.sum() else np.full(n, 1 / n)
    prob = 0.5 / n + 0.5 * target
    assert np.isclose(prob.sum(), 1) and prob.min() >= 0.5 / n
    folder = OUT / f"deficit/s{seed}"
    trial.write_npz(
        folder / "probabilities.npz", prob=prob, deficit=deficit, reference_ids=ids, outcomes=o
    )
    record(
        folder / "screen.json",
        dict(steps=cost, actor=digest(path), reference_starts=512, repeats=4, neighbours=16),
    )


def acquire(seed, arm):
    source = ARCHIVE / "e17/original"
    data = trial.bank(source)
    n = len(data["side"])
    folder = OUT / f"deficit/s{seed}"
    dest = folder / arm
    with np.load(OUT / "deficit/pool.npz") as z:
        rows = z["proposals"]
    proposals = defaultdict(list)
    for r in rows:
        proposals[int(r[0])].append(r)
    with np.load(folder / "probabilities.npz") as z:
        target = z["prob"]
    prob = target if arm == "targeted" else np.full(n, 1 / n)
    # Uniform-gross spends the entire allowance on acquisition. Uniform-screen
    # is a second control with the exact same number of screening steps charged.
    screen_cost = 0 if arm == "uniform-gross" else read(folder / "screen.json")["steps"]
    budget = read(PRIOR / f"online/10k/s{seed}/budget.json")["steps"]
    path = checkpoint("10k", seed)
    actor = load_policy(path)
    rng = np.random.default_rng(138591 + seed)
    spent = screen_cost
    draws = []
    accepted = []
    weights = []
    native_steps = replays = 0
    while spent < budget:
        first = len(draws)
        ids = rng.choice(n, size=8, p=prob)
        xy = np.repeat(data["xy"][ids], 4, axis=0)
        o, d, obs, actions, start, _ = native(actor, xy, first * 4, 184503 + seed)
        native_steps += int(d.sum())
        spent += int(d.sum())
        added = {}
        cost = np.zeros(len(ids), int)
        for rank in range(6):
            active = [
                j for j, rid in enumerate(ids) if j not in added and rank < len(proposals[rid])
            ]
            if not active:
                break
            batch = np.array([proposals[ids[j]][rank] for j in active])
            end, saved, steps = replay_batch(data, batch, return_steps=True)
            cost[active] += steps
            hits = [j for j, hit in zip(active, end == batch[:, 4], strict=True) if hit]
            for j, (rid, did, side, ob, act, st) in zip(hits, saved, strict=True):
                added[j] = ep(data["xy"][rid], ob, act, st, side, did)
        replays += int(cost.sum())
        spent += int(cost.sum())
        for j, rid in enumerate(ids):
            copies = []
            for i in range(j * 4, j * 4 + 4):
                if o[i] >= 0:
                    copies.append(
                        ep(xy[i], obs[i, : d[i]], actions[i, : d[i]], start[i], o[i], rid)
                    )
            if j in added:
                copies.append(added[j])
            draws.append(
                (rid, prob[rid], int(d[j * 4 : j * 4 + 4].sum()), cost[j], int(j in added))
            )
            if copies:
                labels = np.array([e[4] for e in copies])
                # Each draw gets inverse-propensity mass. Share it over the
                # supported endings at the draw, then over equivalent trajectories.
                counts = np.bincount(labels, minlength=2)
                k = (counts > 0).sum()
                weights.extend(1 / (n * prob[rid] * k * counts[labels]))
                accepted.extend(copies)
    write_bank(dest / "bank.npz", accepted, weights)
    trial.write_npz(dest / "draws.npz", draws=np.asarray(draws))
    record(
        dest / "cost.json",
        dict(
            arm=arm,
            cap=budget,
            spent=spent,
            start_draws=len(draws),
            distinct_starts=len(set(r[0] for r in draws)),
            accepted=len(accepted),
            screening_steps=screen_cost,
            ordinary_steps=native_steps,
            verification_steps=replays,
            verified_splices=sum(int(r[-1]) for r in draws),
            repeat_depth=4,
        ),
    )


def fit(seed, arm):
    folder = OUT / f"deficit/s{seed}/{arm}"
    learner = Learner(checkpoint("10k", seed), seed)
    policy = learner.update(
        Episodes.base(paths("10k", seed)),
        load_bank(folder / "bank.npz"),
        25000,
        folder,
        checkpoints=(2500,),
    )
    score(folder / "eval", policy)
    record(
        folder / "result.json",
        dict(
            actor=digest(policy), bank=digest(folder / "bank.npz"), cost=read(folder / "cost.json")
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    stage = sys.argv[1]
    if stage == "pool":
        pool()
    elif stage == "screen":
        screen(int(sys.argv[2]))
    elif stage == "acquire":
        acquire(int(sys.argv[2]), sys.argv[3])
    else:
        fit(int(sys.argv[2]), sys.argv[3])
