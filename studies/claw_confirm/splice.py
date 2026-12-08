"""Independent splice banks, equal simulator cost and equal accepted-count fits."""

import sys
from collections import defaultdict

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from studies.atlas_bc import verified_trial as trial
from studies.atlas_bc.fair_training import fit_weighted_bank, learned_sampler
from studies.atlas_bc.splice_replay import replay_batch
from studies.atlas_bc.verified_splices import propose
from studies.claw_confirm.protocol import (
    ACTOR_SEEDS,
    BANK_SEEDS,
    OUT,
    PRIOR,
    RULES,
    panel,
    verified,
)
from studies.claw_round.banks import generic
from studies.commute.base import ARCHIVE


def root(case, rep):
    return OUT / "banks" / case / f"b{rep}"


def resolved(rule):
    return read(OUT / "selection.json")["rule"] if rule == "winner" else rule


def ledger(case, rep, rule, *, original=None):
    data = trial.bank(ARCHIVE / case / "original" if original is None else original)
    groups = defaultdict(list)
    seed = 3927721 + rep * 1301 + int(case[1:])
    for row in propose(
        data,
        data["side"],
        np.random.default_rng(seed),
        2048,
        order_rule=rule,
        ordering_seed=seed + 1,
    ):
        groups[row[0]].append(row)
    seen = set()
    attempts = []
    for rank in range(6):
        options = [v[rank] for key, v in groups.items() if key not in seen and rank < len(v)]
        for lo in range(0, len(options), 128):
            block = np.asarray(options[lo : lo + 128], int)
            end, hits, steps = replay_batch(data, block, return_steps=True)
            attempts.append(np.column_stack((block, end, steps)))
            seen.update(r[0] for r in hits)
    trial.write_npz(
        root(case, rep) / rule / "ledger.npz",
        rows=np.concatenate(attempts) if attempts else np.empty((0, 7), dtype=int),
        recipients=np.array(sorted(groups)),
    )


def prepare(case, rep, arm, *, original=None, full_only=False):
    rule = resolved(arm)
    home = root(case, rep)
    data = trial.bank(ARCHIVE / case / "original" if original is None else original)
    ledgers = {}
    recipients = None
    for name in RULES:
        with np.load(home / name / "ledger.npz") as f:
            if recipients is not None:
                np.testing.assert_array_equal(recipients, f["recipients"])
            recipients = f["recipients"]
            ledgers[name] = f["rows"]
    cap = min(int(x[:, -1].sum()) for x in ledgers.values())
    clipped = {k: a[a[:, -1].cumsum() <= cap] for k, a in ledgers.items()}
    valid = {k: a[a[:, 4] == a[:, 5], :5] for k, a in clipped.items()}
    min_count = min(map(len, valid.values()))
    hits = valid[rule]
    if min_count < 1 and not full_only:
        raise ValueError("Empty matched splice bank")
    for kind in ("full",) if arm == "winner" or full_only else ("full", "matched"):
        dest = home / rule / kind
        if kind == "matched" and len(hits) == min_count:
            if not dest.exists():
                dest.symlink_to(home / rule / "full", target_is_directory=True)
            continue
        indexes = np.arange(len(hits))
        if kind == "matched":
            indexes = np.sort(
                np.random.default_rng(54031 + rep).choice(indexes, min_count, replace=False)
            )
        selected = hits[indexes]
        episodes = []
        for lo in range(0, len(selected), 128):
            batch = selected[lo : lo + 128]
            end, saved = replay_batch(data, batch)
            np.testing.assert_array_equal(end, batch[:, 4])
            episodes.extend(saved)
        cache = dest / "augmented"
        lineage = trial.add_episodes(cache, data, episodes)
        bank = trial.bank(cache)
        groups = trial.independent_groups(bank["episode_start"], lineage)
        anchors, gains = trial.learned_anchors(
            bank["obs"], bank["actions"], bank["ends"], bank["side"], groups
        )
        trial.write_npz(cache / "learned-focus.npz", anchors=anchors, gain_bits=gains, chunk=4)
        np.save(cache / "lineage.npy", lineage)
        key = digest(cache / "learned-focus.npz")
        record(cache / "ready.json", dict(bank=key, focus_sha256=key))
        generic(f"{case}/b{rep}/{rule}", kind)
        trial.write_npz(dest / "accepted.npz", proposals=selected)
        record(
            dest / "bank.json",
            dict(
                rule=rule,
                budget=cap,
                steps=int(clipped[rule][:, -1].sum()),
                accepted=len(selected),
                donors=len(np.unique(selected[:, 2])),
                matched=min_count,
            ),
        )


def fit(case, rep, arm, seed):
    rule = resolved(arm)
    home = root(case, rep) / rule
    for kind in ("full",) if arm == "winner" else ("full", "matched"):
        path = home / kind
        if path.is_symlink():
            continue
        fitdir = fit_weighted_bank(
            path / "generic", path / "augmented", "self", seed, 200000, learned_sampler
        )
        for step in (25000, 200000):
            panel(path / f"s{seed}/val-{step}", verified(fitdir / f"ema-{step}.pt"), "validation")
        if case == "e11":
            panel(path / f"s{seed}/test", verified(fitdir / "ema-200000.pt"), "confirm")


def ref(case, name):
    base = (
        ARCHIVE if name != "historical" else PRIOR.parent / "atlas-verified-handoff-20261207-IpPdSx"
    )
    recipe = "splice-adaptive" if name == "historical" else name
    path = verified(
        base / case / recipe / "fits" / f"expert-{case[1:]}-nearest-s0" / "ema-200000.pt"
    )
    for part in ("validation", "confirm"):
        panel(OUT / "references" / case / name / part, path, part)


def select():
    results = {}
    for rule in RULES:
        metrics = []
        for case in ("e04", "e17"):
            files = [
                root(case, r) / rule / "full" / f"s{s}/val-200000/metrics.json"
                for r in BANK_SEEDS
                for s in ACTOR_SEEDS
            ]
            rows = [read(p) for p in files]
            metrics.append(
                (
                    float(np.mean([m["J4"] for m in rows])),
                    float(np.mean([m["success"] for m in rows])),
                )
            )
        allowed = all(
            v[1]
            >= read(OUT / "references" / case / "splice-adaptive/validation/metrics.json")[
                "success"
            ]
            - 0.005
            for case, v in zip(("e04", "e17"), metrics, strict=True)
        )
        results[rule] = dict(
            J4=float(np.mean([v[0] for v in metrics])), clearance_ok=allowed, per_case=metrics
        )
    winner = max(RULES, key=lambda r: (results[r]["clearance_ok"], results[r]["J4"]))
    record(
        OUT / "selection.json",
        dict(rule=winner, validation=results, meets_clearance=results[winner]["clearance_ok"]),
    )


def confirm(case, rep, seed):
    home = root(case, rep) / resolved("winner") / "full"
    fitdir = home / "generic/fits" / f"self-nearest-s{seed}"
    panel(home / f"s{seed}/test", verified(fitdir / "ema-200000.pt"), "confirm")


if __name__ == "__main__":
    torch.set_num_threads(1)
    op, *a = sys.argv[1:]
    if op == "ledger":
        ledger(a[0], int(a[1]), a[2])
    elif op == "prepare":
        prepare(a[0], int(a[1]), a[2])
    elif op == "fit":
        fit(a[0], int(a[1]), a[2], int(a[3]))
    elif op == "select":
        select()
    elif op == "ref":
        ref(*a)
    elif op == "confirm":
        confirm(a[0], int(a[1]), int(a[2]))
    else:
        raise ValueError(op)
