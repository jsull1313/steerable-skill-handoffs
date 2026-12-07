"""Run the augmentation, matched policy fits, and final EMA rollout panels."""

import argparse
from pathlib import Path

import numpy as np
import torch
from anchors import observe
from design import PER_SIDE, digest, read
from evaluate import SHARDS
from evaluate_imbalance import evaluate_panel
from fit_imbalance import get_indices, train_policy
from learning import open_data
from splice import SPLICE, eligible, generate_bank, path_for
from suite import FOCUS, STEPS, counts, matrix
from worker import checkpoint, outcome_file, propose_sides


def make_sampler(data, nr, total, indices, extra):
    cells = extra["cells"]
    if np.any(np.where(extra["right"], nr[cells], total - nr[cells]) != 0):
        raise ValueError("Verified replay does not supply a missing side")
    n_extra = np.bincount(cells, minlength=len(nr))
    offsets = np.r_[0, n_extra.cumsum()]
    order = cells.argsort(kind="stable")
    available = np.stack([total - nr, nr])
    combined = available + np.where(available == 0, n_extra, 0)
    weights = np.ones(256, np.float32)
    horizon = np.arange(4)

    def draw(rng, size, paired):
        cell, proposed = propose_sides(len(nr), rng, size, paired)
        side = (combined[1, cell] > 0) & ((combined[0, cell] == 0) | proposed)
        rep = (rng.random(size) * combined[side.astype(int), cell]).astype(int)
        synth = available[side.astype(int), cell] == 0
        ep = 2 * PER_SIDE * cell + PER_SIDE * side + rep
        ep[synth] = order[offsets[cell[synth]] + rep[synth]]
        return cell, side, rep, synth, ep

    def sample_batch(ordinary, focused):
        draws = (draw(ordinary, 192, False), draw(focused, 64, True))
        cell, side, rep, synth, ep = (np.concatenate(pair) for pair in zip(*draws, strict=True))
        start = np.empty(256, np.int64)
        stop = np.empty_like(start)
        anchor = np.empty_like(start)
        focus = np.arange(256) >= 192
        for mask, store in ((~synth, data), (synth, extra)):
            start[mask] = store["ends"][ep[mask]]
            stop[mask] = store["ends"][ep[mask] + 1]
        anchor[:192] = ordinary.integers(start[:192], stop[:192])
        real_f = ~synth & focus
        slot = rep[real_f] + side[real_f] * (total - nr[cell[real_f]])
        anchor[real_f] = indices[cell[real_f], slot]
        anchor[synth & focus] = extra["focus"][ep[synth & focus]]
        rows = anchor[:, None] + horizon
        valid = np.repeat(rows < stop[:, None], 2, axis=1)
        rows = np.minimum(rows, stop[:, None] - 1)
        obs = np.empty((256, 26), np.float32)
        acts = np.empty((256, 4, 2), np.float32)
        for mask, store in ((~synth, data), (synth, extra)):
            obs[mask] = observe(store, anchor[mask])
            acts[mask] = store["actions"][rows[mask]]
        return obs, data["starts"][cell], acts.reshape(256, 8), valid, weights

    return sample_batch


def fit(root, row, cache):
    name = row["bank"]
    path = path_for(root, name)
    receipt = read(path.with_suffix(".json"))
    if digest(path) != receipt["sha256"]:
        raise ValueError("Replay bank does not match its receipt")
    if not receipt["accepted"]:
        return  # the evaluation and report use the bit-identical control
    with np.load(path) as f:
        extra = {k: f[k] for k in ("cells", "ends", "right", "focus", "actions", "obs")}
    data = open_data(cache)
    nr, total = counts(root, name)
    indices, hashes = get_indices(root, nr, data["ends"], total, name)
    config = dict(
        bank=name,
        recipe=SPLICE,
        seed=0,
        width=128,
        updates=list(STEPS),
        per_start=total,
        anchor_hashes=hashes,
        replay_sha256=receipt["sha256"],
        source=read(root / "source-cache.json"),
    )
    train_policy(
        root / "fits" / name / SPLICE,
        name + " splice",
        config,
        0,
        STEPS,
        make_sampler(data, nr, total, indices, extra),
        use_ema=True,
    )


def ema_work(rows):
    controls = [r for r in rows if r["recipe"] == FOCUS and not r["prior_weights"]]
    return [(r, False) for r in controls] + [(r, True) for r in eligible(rows)]


def panel_path(root, row, augmented, panel, shard):
    if augmented:
        return root / "eval" / "ema" / row["bank"] / SPLICE / f"{panel}-{STEPS[-1]}-{shard}.npz"
    if row["prior_weights"]:
        old = Path(row["prior_weights"])
        return (
            root.parent
            / old.parents[2]
            / "eval"
            / old.parent.name
            / f"{panel}-{STEPS[-1]}-{shard}.npz"
        )
    return outcome_file(root, row, panel, shard, "ema")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("splice-gen", "splice-fit", "splice-eval", "splice-report"))
    cli.add_argument("--root", type=Path, default=Path.cwd())
    cli.add_argument("--task", type=int, default=0)
    cli.add_argument("--cache", type=Path)
    args = cli.parse_args()
    root = args.root.resolve()
    rows = matrix(root)
    torch.set_num_threads(1)
    if args.stage == "splice-report":
        from splice_report import report

        return report(root)
    if args.stage == "splice-eval":
        i, shard = divmod(args.task, SHARDS)
        row, augmented = ema_work(rows)[i]
        if augmented:
            if not read(path_for(root, row["bank"]).with_suffix(".json"))["accepted"]:
                return
            weights = root / "fits" / row["bank"] / SPLICE / f"ema-{STEPS[-1]}.pt"
        else:
            weights = checkpoint(root, row, "ema")
        for name in ("grid", "heldout"):
            evaluate_panel(
                weights, panel_path(root, row, augmented, name, shard), name, STEPS[-1], shard
            )
    else:
        if args.cache is None:
            cli.error("The demonstration cache is required")
        row = eligible(rows)[args.task]
        (generate_bank if args.stage == "splice-gen" else fit)(root, row, args.cache)


if __name__ == "__main__":
    main()
