"""Build a small corpus by composing previously successful action segments.

Pick-up and transport are separated at the first observed attachment. Prefixes
are indexed by starting plunger position. Native tests rank action suffixes by
how often they work after other prefixes and in different purple layouts.
Deployment subsequently uses a learned state-feedback motor.
"""

import time

import numpy as np
from core import record
from filelock import FileLock
from replay import play, read_plans, save_plans


def phase_split(entries):
    candidates = []
    for i in range(0, len(entries), 192):
        cells, sides, plans = zip(*entries[i : i + 192], strict=True)
        o, d, obs = play(cells, plans, features=True)
        assert np.array_equal(o, sides)
        hold = np.stack(obs)[:, :, 9] > 0.5
        for j, (cell, side, plan) in enumerate(zip(cells, sides, plans, strict=True)):
            assert hold[: d[j], j].any()
            event = int(np.argmax(hold[: d[j], j]))
            candidates.append((cell, side, plan[:event], plan[event:]))
    return candidates


def evaluate_plans(candidates):
    if not candidates:
        return np.empty(0, int), np.empty(0, int)
    outcomes = []
    steps = []
    for i in range(0, len(candidates), 256):
        cells, plans = zip(*candidates[i : i + 256], strict=True)
        o, d, _ = play(cells, plans)
        outcomes.extend(o)
        steps.extend(d)
    return np.array(outcomes), np.array(steps)


def build(folder, *, seed=916171):
    receipt = folder / "portable.json"
    with FileLock(folder / "portable.lock"):
        if receipt.exists():
            return
        tic = time.monotonic()
        rng = np.random.default_rng(seed)
        all_native = read_plans(folder / "native.npz")
        chunks = phase_split(all_native)
        by_y = [
            [i for i, (cell, side, pre, post) in enumerate(chunks) if cell % 32 == y]
            for y in range(32)
        ]
        if not all(by_y):
            raise ValueError("Need a successful pickup example at each sampled plunger position")
        prefix = {}
        for y, indices in enumerate(by_y):
            # Short prefixes have fewer idle/stuck commands. Test for actual
            # attachment by verifying the composite rollout on each scene.
            pool = sorted(indices, key=lambda i: len(chunks[i][2]))
            middle = len(pool) // 2
            prefix[y] = [chunks[i][2] for i in (pool[0], pool[middle], pool[-1])]
        pilot_cells = np.array(
            [x * 32 + y for x in [0, 12, 14, 15, 17, 29] for y in [0, 7, 16, 25, 31]]
        )
        pilots = 0
        pilot_steps = 0
        attempts = 0
        environment_steps = 0
        accepted = []
        remaining = []
        for side in [0, 1]:
            eligible = [i for i, (_, s, _, _) in enumerate(chunks) if s == side]
            if not eligible:
                remaining.extend((cell, side) for cell in range(960))
                continue
            # Candidate library includes the tight inner-band scenes when
            # present as well as a random sample across all source executions.
            narrow = [i for i in eligible if chunks[i][0] // 32 in (14, 15)]
            ix = np.unique(
                np.r_[
                    rng.choice(eligible, min(48, len(eligible)), replace=False),
                    rng.choice(narrow, min(16, len(narrow)), replace=False),
                ]
            ).astype(int)
            suffixes = [chunks[i][3] for i in ix]
            probes = [
                (int(c), np.concatenate([prefix[c % 32][0], suf]))
                for suf in suffixes
                for c in pilot_cells
            ]
            o, d = evaluate_plans(probes)
            pilots += len(o)
            pilot_steps += int(d.sum())
            o = o.reshape(len(ix), -1)
            d = d.reshape(len(ix), -1)
            order = np.lexsort((np.arange(len(ix)), d.mean(1), -(o == side).sum(1)))
            # A small, consistent set of actions reduces the conflicting
            # supervision of many equally successful but differently timed paths.
            current = np.arange(960)
            for k in range(min(24, len(order))):
                if not len(current):
                    break
                suf = suffixes[order[k]]
                ps = [np.concatenate([prefix[c % 32][0 if k < 8 else k % 3], suf]) for c in current]
                o, d = evaluate_plans(list(zip(current, ps, strict=True)))
                attempts += len(o)
                environment_steps += int(d.sum())
                for c, p, n in zip(
                    current[o == side],
                    [p for p, h in zip(ps, o == side, strict=True) if h],
                    d[o == side],
                    strict=True,
                ):
                    if n > len(p):
                        p = np.pad(p, ((0, n - len(p)), (0, 0)))
                    accepted.append((int(c), side, p[:n]))
                current = current[o != side]
            remaining.extend((int(c), side) for c in current)
        if remaining:
            fallback = {}
            for c, s, p in read_plans(folder / "transfer.npz"):
                fallback.setdefault((c, s), p)
            accepted.extend((c, s, fallback[c, s]) for c, s in remaining if (c, s) in fallback)
        save_plans(folder / "portable.npz", accepted)
        record(
            receipt,
            dict(
                native_successes_replayed=len(all_native),
                replay_check_steps=sum(len(p) for _, _, p in all_native),
                pilot_trials=pilots,
                pilot_steps=pilot_steps,
                composition_trials=attempts,
                composition_steps=environment_steps,
                pairs_missing_before_fallback=len(remaining),
                missing_final=1920 - len(accepted),
                seed=seed,
                seconds=time.monotonic() - tic,
            ),
        )
