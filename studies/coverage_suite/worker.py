"""Train and evaluate the four sampling recipes across all covered starts."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from anchors import episode_ids, observe, prepare
from design import PER_SIDE, X, Y, digest, read, record
from evaluate import SHARDS, panel
from evaluate_imbalance import evaluate_panel
from fit_imbalance import get_indices, train_policy
from learning import open_data, sample
from suite import (
    DENSE,
    FAIR_RUN,
    FOCUS,
    GLOBAL,
    LOCAL,
    NATIVE,
    RECIPES,
    STEPS,
    counts,
    matrix,
    worklist,
)
from summarize import csvfile, metrics


def propose_sides(ncells, rng, size, paired):
    if paired:
        cells = np.repeat(rng.integers(ncells, size=size // 2), 2)
        u = rng.random(size // 2)
        proposed = np.column_stack((u < 0.5, u >= 0.5)).ravel()
    else:
        cells = rng.integers(ncells, size=size)
        proposed = rng.random(size) < 0.5
    return cells, proposed


def locations(right_counts, total, rng, size, paired=False):
    """A uniform start, a uniform supported side, and a uniform local demonstration."""
    cells, proposed = propose_sides(len(right_counts), rng, size, paired)
    nr = right_counts[cells]
    nl = total - nr
    right = (nr > 0) & ((nl == 0) | proposed)
    rep = (rng.random(size) * np.where(right, nr, nl)).astype(np.int64)
    slots = rep + right * nl
    return cells, slots, episode_ids(cells, slots, nr, total)


def global_episodes(rng, cumulative, size):
    """Choose a side globally, then a uniform retained trajectory on that side."""
    pool_sizes = cumulative[:, -1]
    side = rng.integers(2, size=size)
    if pool_sizes.min() == 0:
        side.fill(pool_sizes.argmax())
    rank = rng.integers(pool_sizes[side])
    starts = np.empty(size, np.int64)
    replicates = np.empty_like(starts)
    for label, ends in enumerate(cumulative):
        mask = side == label
        cells = np.searchsorted(ends, rank[mask], side="right")
        starts[mask] = cells
        replicates[mask] = rank[mask] - np.where(cells > 0, ends[cells - 1], 0)
    return starts, 2 * PER_SIDE * starts + PER_SIDE * side + replicates


def make_sampler(data, nr, total, indices, recipe=LOCAL):
    enhanced = indices is not None
    # For these native banks ordinary episode sampling *is* the required law.
    # Use the original implementation so older seed-zero fits have identical draws.
    native = recipe == NATIVE or (
        recipe == LOCAL and not enhanced and np.all((nr == 0) | (nr == total) | (2 * nr == total))
    )
    cumulative = np.cumsum(np.stack((total - nr, nr)), axis=1) if recipe == GLOBAL else None
    weights = np.ones(256, dtype=np.float32)

    def sample_batch(ordinary, focused):
        if native and total == PER_SIDE:
            return (*sample(data, nr, ordinary), weights)
        if native:
            cells, slots = np.divmod(ordinary.integers(len(nr) * total, size=256), total)
            eps = episode_ids(cells, slots, nr[cells], total)
        elif recipe == GLOBAL:
            cells, eps = global_episodes(ordinary, cumulative, 256)
        else:
            cells, _, eps = locations(nr, total, ordinary, 192 if enhanced else 256)
        ends = data["ends"]
        anchors = ordinary.integers(ends[eps], ends[eps + 1])
        if enhanced:
            fc, slots, fe = locations(nr, total, focused, 64, paired=True)
            anchors = np.r_[anchors, indices[fc, slots]]
            cells = np.r_[cells, fc]
            eps = np.r_[eps, fe]
        rows = anchors[:, None] + np.arange(4)
        stop = ends[eps + 1, None]
        actions = data["actions"][np.minimum(rows, stop - 1)].reshape(len(rows), 8)
        mask = np.repeat(rows < stop, 2, axis=1)
        return observe(data, anchors), data["starts"][cells], actions, mask, weights

    return sample_batch


def fit(root, row, cache, steps=STEPS):
    name = row["bank"]
    nr, total = counts(root, name)
    data = open_data(cache)
    enhanced = row["recipe"] == FOCUS
    indices, fingerprints = (
        get_indices(root, nr, data["ends"], total, name) if enhanced else (None, [])
    )
    config = dict(
        bank=name,
        recipe=row["recipe"],
        seed=0,
        width=128,
        updates=list(steps),
        per_start=total,
        counts_sha256=hashlib.sha256(nr.tobytes()).hexdigest(),
        source=read(root / "source-cache.json"),
        anchor_hashes=fingerprints,
    )
    train_policy(
        root / "fits" / name / row["recipe"],
        f"{name} {row['recipe']}",
        config,
        0,
        steps,
        make_sampler(data, nr, total, indices, row["recipe"]),
        use_ema=True,
    )


def checkpoint(root, row, weights="raw"):
    if row["prior_weights"]:
        path = root.parent / row["prior_weights"]
        if weights == "raw":
            return path
        if row["prior_weights"].startswith(DENSE + "/"):
            raise ValueError(f"The archived {row['bank']} fit has no EMA history.")
        return path.with_name(f"ema-{STEPS[-1]}.pt")
    return root / "fits" / row["bank"] / row["fit_recipe"] / f"{weights}-{STEPS[-1]}.pt"


def outcome_file(root, row, name, shard, weights="raw"):
    prior = row["prior_final"] if weights == "raw" else ""
    if prior.startswith(FAIR_RUN + "/"):
        return root.parent / prior / f"{name}-250000-0-{shard}.npz"
    directory = (
        root.parent / prior if prior else root / "eval" / weights / row["bank"] / row["fit_recipe"]
    )
    return directory / f"{name}-250000-{shard}.npz"


def final_counts(root, row, name):
    left, right = [], []
    for shard in range(SHARDS):
        ids, scenes, n, _ = panel(name, shard)
        with np.load(outcome_file(root, row, name, shard)) as f:
            np.testing.assert_array_equal(f["ids"], ids)
            np.testing.assert_array_equal(f["points"], [[s.purple, s.plunger] for s in scenes])
            assert int(f["step"]) == STEPS[-1]
            out = f["outcomes"]
            if row["prior_final"].startswith(FAIR_RUN + "/"):
                out = out[0]  # ordinary/raw, seed 0
            if out.shape != (len(ids), n) or not np.isin(out, [-1, 0, 1]).all():
                raise ValueError("Invalid final rollout panel")
            left.append((out == 0).sum(1))
            right.append((out == 1).sum(1))
    return np.concatenate(left), np.concatenate(right), n


def verify_archive(root):
    """Verify bank identity, checkpoint receipts and comparable archived evaluation panels."""
    source = root.parent / DENSE
    assert read(root / "source-cache.json") == read(source / "cache/manifest.json")
    oldmaps = np.load(source / "right_counts.npy")
    olddesign = read(source / "design.json")
    with np.load(root / "suite-counts.npz") as d:
        np.testing.assert_array_equal(d["purple"], X)
        np.testing.assert_array_equal(d["plunger"], Y)
    audited = []
    for row in matrix(root):
        nr, total = counts(root, row["bank"])
        if row["train"] != "reuse":
            continue
        weight = checkpoint(root, row)
        h = digest(weight)
        if row["prior_weights"].startswith(DENSE + "/"):
            receipt = read(weight.with_suffix(".json"))
            assert (
                h == receipt["sha256"]
                and receipt["width"] == 128
                and receipt["updates"] == STEPS[-1]
            )
            np.testing.assert_array_equal(
                nr, oldmaps[olddesign["patterns"].index(receipt["pattern"])]
            )
            assert total == 1000
            if row["recipe"] == LOCAL:
                assert np.isin(nr, [0, total]).all()
        elif row["prior_weights"].startswith(FAIR_RUN + "/"):
            assert np.all(nr == 500) and total == 1000 and row["recipe"] == LOCAL
        else:
            conf = read(weight.parent / "manifest.json")
            assert conf["seed"] == 0 and conf["width"] == 128 and conf["method"] == "balanced"
            assert np.all(nr == conf["right_per_start"]) and total == conf["per_start"]
            assert (
                conf["source"] == read(root / "source-cache.json")
                and conf["updates"][-1] == STEPS[-1]
            )
        if row["prior_final"]:
            for name in ("grid", "heldout"):
                final_counts(root, row, name)
        audited.append(
            dict(
                bank=row["bank"],
                recipe=row["recipe"],
                weights_sha256=h,
                rollout_panels_reused=bool(row["prior_final"]),
            )
        )
    assert len(audited) == 7
    record(root / "archive-audit.json", audited)


def report(root):
    rows = []
    for row in matrix(root):
        nr, total = counts(root, row["bank"])
        for name in ("grid", "heldout"):
            lcount, rcount, n = final_counts(root, row, name)
            groups = {"all": np.ones(len(lcount), bool)}
            if name == "grid":
                groups.update(
                    left_only=nr == 0, right_only=nr == total, both=(nr > 0) & (nr < total)
                )
            for group, mask in groups.items():
                if mask.any():
                    rows.append(
                        dict(
                            bank=row["bank"],
                            recipe=row["recipe"],
                            fit_recipe=row["fit_recipe"],
                            weights="raw",
                            seed=0,
                            panel=name,
                            group=group,
                            starts=int(mask.sum()),
                            **metrics(lcount[mask], rcount[mask], n, 0.5),
                        )
                    )
    output = root / "results"
    output.mkdir(exist_ok=True)
    csvfile(output / "final.csv", rows)
    record(
        output / "complete.json",
        dict(conditions=len(matrix(root)), panels=2 * len(matrix(root)), rows=len(rows)),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["verify", "anchors", "base", "enhanced", "eval", "eval-one", "report"]
    )
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--task", type=int, default=0)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--bank")
    parser.add_argument("--recipe", choices=RECIPES)
    parser.add_argument("--weights", choices=["raw", "ema"], default="raw")
    args = parser.parse_args()
    root = args.root.resolve()
    if args.stage == "eval-one":
        torch.set_num_threads(1)
        matching = [r for r in matrix(root) if (r["bank"], r["recipe"]) == (args.bank, args.recipe)]
        if len(matching) != 1 or not 0 <= args.task < SHARDS:
            parser.error("Choose a suite bank, recipe and shard 0–7")
        row = matching[0]
        for name in ("grid", "heldout"):
            evaluate_panel(
                checkpoint(root, row, args.weights),
                outcome_file(root, row, name, args.task, args.weights),
                name,
                STEPS[-1],
                args.task,
            )
        return
    if args.weights != "raw" or args.bank or args.recipe:
        parser.error("Per-policy weight selection is available with eval-one")
    if args.stage == "verify":
        verify_archive(root)
        return
    if args.stage == "report":
        report(root)
        return
    rows = worklist(matrix(root), args.stage)
    width = {"anchors": 2, "eval": SHARDS}.get(args.stage, 1)
    if not 0 <= args.task < len(rows) * width:
        parser.error("Array index outside this stage")
    i, shard = divmod(args.task, width)
    row = rows[i]
    if args.stage == "eval":
        torch.set_num_threads(1)
        for name in ("grid", "heldout"):
            evaluate_panel(
                checkpoint(root, row), outcome_file(root, row, name, shard), name, STEPS[-1], shard
            )
    else:
        if args.cache is None:
            parser.error("This stage requires the demonstration cache")
        if args.stage == "anchors":
            nr, total = counts(root, row["bank"])
            prepare(
                args.cache,
                root / "indices",
                nr,
                shard,
                total,
                row["bank"],
                keep_predictors=bool(np.any((nr == 0) | (nr == total))),
            )
        else:
            torch.set_num_threads(1)
            fit(root, row, args.cache)


if __name__ == "__main__":
    main()
