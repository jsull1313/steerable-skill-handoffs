"""C2 same-pool decisions, physically executed with the critic's continuation actor."""

import sys
from collections import defaultdict

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from plunger_bc.policy import load_policy
from studies.atlas_bc import learned_decisions as dec
from studies.atlas_bc.splice_replay import replay_batch
from studies.atlas_bc.study import uniform
from studies.atlas_bc.verified_splices import propose
from studies.claw_round.common import OUT, PRIOR, checkpoint, critic, score
from studies.claw_round.episodes import H, arrays, ep, load_bank, native, write_bank
from studies.commute.base import paths, trial
from studies.commute.branches import restore, sample
from studies.commute.learning import Episodes, Learner

ARMS = ("random", "decision", "critic")


def decision_rule(seed):
    _, cache, _ = paths("adapt", seed)
    d = trial.bank(cache)
    episodes = np.flatnonzero(d["duration"] >= 4)
    ctx, moves, _, bounds = dec._chunks(d["obs"], d["actions"], d["ends"], episodes, 4)
    y = np.repeat(d["side"][episodes].astype(int), np.diff(bounds))
    before = dec._fit(ctx, y, 2)
    after = dec._fit(np.column_stack((ctx, moves)), y, 2)

    def scores(context, cs, missing):
        n, k = cs.shape[:2]
        c = np.repeat(context, k, axis=0)
        joint = np.column_stack((c, cs.reshape(n * k, 8)))
        gain = []
        for j in (0, 1):
            labels = np.full(n * k, j)
            gain.append(
                (
                    dec._log_probability(after, joint, labels)
                    - dec._log_probability(before, c, labels)
                ).reshape(n, k)
            )
        return (np.stack(gain, axis=-1) * missing[:, None, :]).sum(-1)

    return scores


def finish(actor, xy, state, starts, first_chunk, noise):
    ids = np.arange(len(xy))
    env = restore(xy, state, ids)
    initial = env.steps.copy()
    obs = np.zeros((len(xy), H, 33), np.float32)
    act = np.zeros((len(xy), H, 2), np.float32)
    gen = torch.Generator().manual_seed(noise)
    chunk = first_chunk
    for t in range(H):
        if env.done.all():
            break
        obs[:, t] = env.features()
        if t and t % 4 == 0:
            chunk = sample(actor, obs[:, t], starts, gen)
        act[:, t] = chunk[:, t % 4]
        env.step(act[:, t])
    assert env.done.all()
    return env.outcome.copy(), env.steps - initial, obs, act


def collect(seed):
    folder = OUT / f"acquire/s{seed}"
    src = checkpoint("adapt", seed, 2500)
    actor = load_policy(src)
    predict, chash = critic(seed)
    decision = decision_rule(seed)
    cap = read(PRIOR / f"online/adapt/s{seed}/budget.json")["steps"]
    costs = read(PRIOR / f"branches/s{seed}/train/receipt.json")
    labels = costs["peer_and_parent_steps"] + costs["rules"]["learner"]["steps"]
    modes = (*ARMS, "critic-total")
    budgets = {m: cap - (labels if m == "critic-total" else 0) for m in modes}
    spent = defaultdict(int)
    attempts = defaultdict(int)
    episodes = defaultdict(list)
    all_xy = uniform(2048, 764001 + seed * 100)
    total_sim = 0
    archives = []
    for pos in range(0, len(all_xy), 16):
        layouts = all_xy[pos : pos + 16]
        xy = np.repeat(layouts, 5, axis=0)
        o, d, ob, act, start, snap = native(actor, xy, pos * 5, 764002 + seed * 100, True)
        total_sim += int(d.sum())
        parent = np.flatnonzero(np.arange(len(xy)) % 5 >= 3)
        rows = np.arange(len(parent))
        rng = np.random.default_rng(771203 + seed * 3000 + pos)
        cut = 4 * rng.integers((d[parent] + 3) // 4)
        reset = xy[parent]
        starts = start[parent]
        state = {
            k: np.array([snap[t // 4][k][i] for t, i in zip(cut, parent, strict=True)])
            for k in snap[0]
        }
        env = restore(reset, state, rows)
        obs = env.features()
        np.testing.assert_array_equal(obs, ob[parent, cut])
        prev = act[parent[:, None], np.maximum(cut[:, None] + np.arange(-4, 0), 0)].copy()
        prev[cut == 0] = 0
        hist = np.column_stack((starts, obs, prev[:, -1], cut / H))
        context = np.column_stack((ob[parent, 0], obs, prev.reshape(-1, 8)))
        gen = torch.Generator().manual_seed(910473 + pos + seed * 3000)
        cs = np.stack([sample(actor, obs, starts, gen) for _ in range(4)], axis=1)
        peers = np.repeat(o.reshape(-1, 5)[:, :3], 2, axis=0)
        missing = np.stack([(peers != j).all(1) for j in (0, 1)], axis=-1)
        tie = rng.uniform(0, 1e-10, (len(parent), 4))
        choices = {
            "random": tie.argmax(1),
            "decision": (decision(context, cs, missing) + tie).argmax(1),
            "critic": ((predict(hist, cs)[:, :, :2] * missing[:, None, :]).sum(-1) + tie).argmax(1),
        }
        block = {}
        for arm in ARMS:
            block[arm] = finish(
                actor, reset, state, starts, cs[rows, choices[arm]], 880720 + 3000 * seed + pos
            )
            total_sim += int(block[arm][1].sum())
        archives.append(
            np.column_stack(
                (
                    np.repeat(np.arange(pos, pos + len(layouts)), 2),
                    *choices.values(),
                    *[block[m][0] for m in ARMS],
                )
            )
        )
        for i in range(len(layouts)):
            for m in modes:
                if spent[m] >= budgets[m]:
                    continue
                arm = "critic" if m == "critic-total" else m
                end, length, fo, fa = block[arm]
                spent[m] += int(d[i * 5 : i * 5 + 5].sum() + length[i * 2 : i * 2 + 2].sum())
                attempts[m] += 2
                for ix in (i * 2, i * 2 + 1):
                    if end[ix] < 0:
                        continue
                    j = parent[ix]
                    t = cut[ix]
                    n = length[ix]
                    episodes[m].append(
                        ep(
                            reset[ix],
                            np.vstack((ob[j, :t], fo[ix, :n])),
                            np.vstack((act[j, :t], fa[ix, :n])),
                            starts[ix],
                            end[ix],
                            pos + i,
                        )
                    )
        if all(spent[m] >= budgets[m] for m in modes):
            break
    assert all(spent[m] >= budgets[m] for m in modes)
    trial.write_npz(folder / "paired-choices.npz", rows=np.concatenate(archives))
    for m in modes:
        write_bank(folder / m / "bank.npz", episodes[m])
        record(
            folder / m / "cost.json",
            dict(
                attempts=attempts[m],
                accepted=len(episodes[m]),
                acquisition_steps=spent[m],
                budget=budgets[m],
                prior_critic_labels=labels if m.startswith("critic") else 0,
                collector=digest(src),
                critic=chash,
            ),
        )
    record(
        folder / "collection.json",
        dict(
            physical_shared_executions=total_sim,
            common_total_cap=cap,
            prior_critic_label_steps=labels,
        ),
    )


def standard(seed):
    folder = OUT / f"acquire/s{seed}/splice"
    actor = load_policy(checkpoint("adapt", seed, 2500))
    cap = read(PRIOR / f"online/adapt/s{seed}/budget.json")["steps"]
    xy = uniform(8192, 764001 + seed * 100)
    episodes = []
    spent = 0
    first = 0

    def gather(limit):
        nonlocal first, spent
        while spent < limit:
            batch = np.repeat(xy[first : first + 8], 4, axis=0)
            o, d, obs, act, starts, _ = native(actor, batch, first * 4, 772101 + seed)
            for j in np.flatnonzero(o >= 0):
                episodes.append(
                    ep(batch[j], obs[j, : d[j]], act[j, : d[j]], starts[j], o[j], first + j // 4)
                )
            spent += int(d.sum())
            first += 8

    gather(0.60 * cap)
    data = arrays(episodes)
    pending = defaultdict(list)
    for r in propose(
        data, data["side"], np.random.default_rng(772201 + seed), min(2048, len(episodes))
    ):
        pending[r[0]].append(r)
    done = set()
    new = []
    replay_steps = 0
    for rank in range(6):
        options = [v[rank] for i, v in pending.items() if rank < len(v) and i not in done]
        for pos in range(0, len(options), 16):
            if spent >= cap:
                break
            batch = np.array(options[pos : pos + 16], int)
            _, saved, steps = replay_batch(data, batch, return_steps=True)
            spent += int(steps.sum())
            replay_steps += int(steps.sum())
            for rid, did, end, obs, act, start in saved:
                new.append(ep(data["xy"][rid], obs, act, start, end, data["lineage"][did]))
                done.add(rid)
        if spent >= cap:
            break
    gather(cap)
    episodes.extend(new)
    write_bank(folder / "bank.npz", episodes)
    record(
        folder / "cost.json",
        dict(
            budget=cap,
            acquisition_steps=spent,
            verification_steps=replay_steps,
            accepted_splices=len(new),
            accepted=len(episodes),
        ),
    )


def fit(seed, method):
    folder = OUT / f"acquire/s{seed}/{method}"
    actor = Learner(checkpoint("adapt", seed, 2500), seed)
    base = Episodes.base(paths("adapt", seed))
    bank = load_bank(folder / "bank.npz")
    path = actor.update(base, bank, 25000, folder, checkpoints=(2500,))
    score(folder / "eval", path)
    record(
        folder / "result.json",
        dict(actor=digest(path), bank=digest(folder / "bank.npz"), cost=read(folder / "cost.json")),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    stage = sys.argv[1]
    seed = int(sys.argv[2])
    if stage == "collect":
        collect(seed)
    elif stage == "standard":
        standard(seed)
    else:
        fit(seed, sys.argv[3])
