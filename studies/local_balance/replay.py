"""Collect outcome-labelled native actions and test transfer between starting scenes.

Only actions and terminal outcomes of the specified source policy are needed.
A donor is replayed open loop at a new reset, and accepted only after native
success. Test-time execution never consults donors.
"""

import argparse
import time

import numpy as np
import torch
from core import OUT, SCENES, Batch, array_record, load_policy, record, rollout, sha, source
from filelock import FileLock


def separate(history, n):
    plans = [[] for _ in range(n)]
    for active, _, chunks, used in history:
        for i, chunk, k in zip(active, chunks, used, strict=True):
            plans[i].append(chunk[:k].copy())
    return [np.concatenate(p) for p in plans]


def play(cells, plans, *, features=False):
    env = Batch([SCENES[int(i)] for i in cells], 1)
    n = len(cells)
    limit = max(map(len, plans))
    actions = np.zeros((limit, n, 2), np.float32)
    for i, p in enumerate(plans):
        actions[: len(p), i] = p
    obs = []
    zero = np.zeros((n, 2), np.float32)
    for tick in range(200):
        if env.done.all():
            break
        if features:
            obs.append(env.features())
        env.step(actions[tick] if tick < limit else zero)
    if not env.done.all():
        raise RuntimeError("Incomplete replay")
    return env.outcome, env.steps, obs


def save_plans(dest, entries):
    cells, labels, plans = zip(*entries, strict=True)
    array_record(
        dest,
        cell=np.array(cells, np.int16),
        side=np.array(labels, np.int8),
        duration=np.array(list(map(len, plans)), np.int16),
        actions=np.concatenate(plans),
    )


def read_plans(path):
    with np.load(path) as f:
        ends = np.r_[0, np.cumsum(f["duration"])]
        acts = f["actions"]
        return [
            (int(c), int(s), acts[a:b])
            for c, s, a, b in zip(f["cell"], f["side"], ends[:-1], ends[1:], strict=True)
        ]


def training_ids(subset):
    if subset == "all":
        return np.arange(960)
    dims = {
        "16": (2, 4),
        "32": (2, 8),
        "64": (2, 16),
        "128": (4, 16),
        "256": (8, 16),
        "480": (15, 16),
    }
    nx, ny = dims[subset]
    band = np.unique(np.rint(np.linspace(0, 14, nx)).astype(int))
    columns = np.r_[band, 29 - band[::-1]]
    rows = np.unique(np.rint(np.linspace(0, 31, ny)).astype(int))
    return (columns[:, None] * 32 + rows).ravel()


def collect(name, seed=916100, draws=8, quota=4, rounds=16, subset="all"):
    torch.set_num_threads(1)
    suffix = "" if subset == "all" else "-cells" + subset
    dest = OUT / "replay" / (f"s{seed}-n{draws}-q{quota}-r{rounds}" + suffix) / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "collection.json").exists():
            return dest
        start = time.monotonic()
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed + 13)
        model = load_policy(source(name))
        all_native = []
        native_steps = 0
        training = training_ids(subset)
        for k in range(0, len(training), 24):
            ids = training[k : k + 24]
            o, d, _, history = rollout(model, [SCENES[i] for i in ids], draws, gen, histories=True)
            plans = separate(history, o.size)
            for cell, side, plan in zip(np.repeat(ids, draws), o.ravel(), plans, strict=True):
                if side >= 0:
                    all_native.append((cell, int(side), plan))
            native_steps += int(d.sum())
        save_plans(dest / "native.npz", all_native)
        buckets = [[[] for _ in range(2)] for _ in SCENES]
        donors = [[[] for _ in range(2)] for _ in range(32)]
        for cell, side, plan in all_native:
            buckets[cell][side].append(plan)
            donors[cell % 32][side].append((cell, side, plan))

        def empty_count():
            return sum(not items for cell in training for items in buckets[cell])

        empty_before = empty_count()
        replay_trials = replay_steps = 0
        history_counts = []
        for round_id in range(rounds):
            missing = [
                (cell, side)
                for cell in training
                for side, lst in enumerate(buckets[cell])
                if len(lst) < quota
            ]
            if not missing:
                break
            attempts = []
            for cell, side in missing:
                pool = donors[cell % 32][side]
                if pool:
                    donor = pool[rng.integers(len(pool))]
                    attempts.append((cell, side, donor[2]))
            before = replay_trials
            hits = 0
            for k in range(0, len(attempts), 256):
                cs, ss, ps = zip(*attempts[k : k + 256], strict=True)
                o, d, _ = play(cs, ps)
                replay_trials += len(cs)
                replay_steps += int(d.sum())
                for cell, side, p, actual, used in zip(cs, ss, ps, o, d, strict=True):
                    if actual >= 0 and len(buckets[cell][actual]) < quota:
                        if used > len(p):
                            p = np.pad(p, ((0, used - len(p)), (0, 0)))
                        buckets[cell][actual].append(p[:used])
                        hits += actual == side
            history_counts.append(
                dict(
                    round=round_id + 1,
                    attempts=replay_trials - before,
                    intended_hits=int(hits),
                    empty=empty_count(),
                )
            )
            if before == replay_trials:
                break
        entries = [
            (cell, side, p)
            for cell, bs in enumerate(buckets)
            for side, lst in enumerate(bs)
            for p in lst[:quota]
        ]
        save_plans(dest / "transfer.npz", entries)
        record(
            dest / "collection.json",
            dict(
                source=name,
                source_hash=sha(source(name)),
                seed=seed,
                draws=draws,
                quota=quota,
                native_trials=len(training) * draws,
                native_steps=native_steps,
                native_successes=len(all_native),
                empty_native_pairs=empty_before,
                transfer_trials=replay_trials,
                transfer_steps=replay_steps,
                empty_final_pairs=empty_count(),
                train_ids=training.tolist(),
                rounds=history_counts,
                seconds=time.monotonic() - start,
            ),
        )
        print(name, "collection", empty_before, "->", empty_count(), "missing pairs", flush=True)
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--seed", type=int, default=916100)
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--quota", type=int, default=4)
    p.add_argument("--rounds", type=int, default=16)
    collect(**vars(p.parse_args()))
