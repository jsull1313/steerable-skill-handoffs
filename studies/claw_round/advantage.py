"""C3 comparisons on the same executed branch bank, with honest, grouped predictions."""

import sys

import numpy as np
import torch

from plunger_bc.files import digest, record
from studies.claw_round.common import OUT, PRIOR, checkpoint, score
from studies.commute.base import paths, trial
from studies.commute.fork_fit import complete, features, fit_probs, load
from studies.commute.learning import Chunks, Episodes, Learner


def prepare(seed):
    home = PRIOR / f"branches/s{seed}/train"
    h, a = load(home, "learner")
    ends = a["outcomes"]
    labels = np.stack([(ends == j).mean(-1) for j in (0, 1, -1)], axis=-1)
    groups = trial.independent_groups(h["xy"])
    features_by_history = features(h, "chunk").reshape(len(groups), 3, -1)
    predictions = np.full(labels.shape, np.nan)
    assignment = np.full(len(groups), -1)
    for f, held in enumerate(
        np.array_split(np.random.default_rng(seed + 834121).permutation(np.unique(groups)), 4)
    ):
        test = np.isin(groups, held)
        assert not set(groups[~test]) & set(groups[test])
        x = features_by_history[~test].reshape(-1, features_by_history.shape[-1])
        predict, *_ = fit_probs(x, labels[~test], 128, seed * 4 + f)
        predictions[test] = predict(features_by_history[test].reshape(-1, x.shape[1]))
        assignment[test] = f
    assert np.isfinite(predictions).all() and (assignment >= 0).all()
    missing = np.stack([(h["peers"] != j).all(axis=1) for j in (0, 1)], axis=-1)
    utility = (predictions[:, :, :2] * missing[:, None, :]).sum(-1) / 2
    advantage = utility - utility[:, :2].mean(axis=1, keepdims=True)
    w = np.exp(np.clip(2 * advantage, -1, 1))
    w /= w.mean(axis=1, keepdims=True)
    folder = OUT / f"advantage/s{seed}"
    trial.write_npz(folder / "oof.npz", weights=w, fold=assignment, predictions=predictions)
    record(
        folder / "bank.json",
        dict(
            histories=len(groups),
            independent_groups=len(set(groups)),
            source=digest(home / "learner.npz"),
            fold_unit="reset and shared prefix; native branches have no spliced donors",
            auxiliary_scale=0.25,
        ),
    )


def fit(seed, arm):
    home = PRIOR / f"branches/s{seed}/train"
    h, a = load(home, "learner")
    folder = OUT / f"advantage/s{seed}"
    with np.load(folder / "oof.npz") as f:
        w = f["weights"]
    auxiliary = None
    if arm != "full":
        weights = w if arm == "weighted" else np.ones_like(w)
        duration = a["duration"].reshape(a["outcomes"].shape).max(-1)
        mask = np.repeat(np.arange(4) < duration[:, :, None], 2, axis=2)
        auxiliary = Chunks(
            np.repeat(h["obs"], 3, axis=0),
            np.repeat(h["start"], 3, axis=0),
            h["candidates"].reshape(-1, 4, 2),
            mask.reshape(-1, 8),
            weights.ravel(),
        )
    src = checkpoint("adapt", seed, 2500)
    bank = complete(h, a)
    base = Episodes.base(paths("adapt", seed))
    learner = Learner(src, seed)
    dest = folder / arm
    policy = learner.update(base, bank, 25000, dest, checkpoints=(2500,), auxiliary=auxiliary)
    score(dest / "eval", policy)
    record(
        dest / "result.json",
        dict(actor=digest(policy), source=digest(src), bank=digest(home / "learner.npz"), arm=arm),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "prepare":
        prepare(int(sys.argv[2]))
    else:
        fit(int(sys.argv[2]), sys.argv[3])
