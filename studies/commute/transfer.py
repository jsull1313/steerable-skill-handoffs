"""Transfer check for adaptive sampling with deployment anchors and categorical labels."""

import numpy as np
import torch
from scipy.spatial import cKDTree

from studies.atlas_bc.verified_trial import mixture


def weights(starts, labels, groups, probe, anchors):
    classes = list(dict.fromkeys(labels.tolist()))
    scale = starts.std(axis=0)
    scale = np.where(scale > 1e-7, scale, 1)
    x = starts / scale
    anchors = anchors / scale
    weights = np.zeros(len(x))
    detail = []
    for c in classes:
        rng = np.random.default_rng(75813)
        ii = np.flatnonzero(labels == c)
        cal = rng.choice(ii, min(4096, len(ii)), replace=False)
        gid = rng.permutation(np.unique(groups[cal]))
        ratios = np.array([0, 0.25, 1, 4, 16])
        loss = np.zeros(len(ratios))
        for fold in np.array_split(gid, 4):
            held = np.isin(groups[cal], fold)
            train = cal[~held]
            if not len(train) or not held.any():
                continue
            dist, nn = cKDTree(x[train]).query(
                x[cal[held]], k=list(range(1, min(12, len(train)) + 1))
            )
            cand = train[nn]
            radius = np.median(dist[:, -1])
            for i, mult in enumerate(ratios):
                w = mixture(dist, groups[cand], mult * radius)
                loss[i] += np.square((w * probe[cand]).sum(1) - probe[cal[held]]).sum()
        tree = cKDTree(x[ii])
        mult = ratios[loss.argmin()]
        for lo in range(0, len(anchors), 1024):
            dist, nn = tree.query(anchors[lo : lo + 1024], k=list(range(1, min(12, len(ii)) + 1)))
            cand = ii[nn]
            w = mixture(dist, groups[cand], mult * np.median(dist[:, -1]))
            np.add.at(weights, cand.ravel(), w.ravel() / (len(anchors) * len(classes)))
        detail.append(dict(label=int(c), ratio=float(mult), n=len(ii)))
    return weights, detail


def prepare():
    from plunger_bc.batched import MirroredBatch
    from plunger_bc.policy import DiffusionPolicy
    from studies.atlas_bc.study import uniform
    from studies.commute.base import ROOT, digest, paths, read, record, trial

    rng = np.random.default_rng(95305)
    features = rng.uniform(size=(900, 6))
    labels = np.tile([1, 3, 7], 300)
    groups = np.arange(900)
    probe = rng.random(900)
    anchors = rng.uniform(size=(500, 6))
    a, _ = weights(features, labels, groups, probe, anchors)
    b, _ = weights(features, 10 - labels, groups, probe, anchors)
    np.testing.assert_allclose(a, b)
    np.testing.assert_allclose([a[labels == k].sum() for k in (1, 3, 7)], [1 / 3] * 3)
    folder = ROOT / "transfer"
    record(
        folder / "categorical-check.json",
        dict(dimensions=6, successful_buckets=3, max_weight_change=float(np.max(abs(a - b)))),
    )
    _, cache, name = paths("10k", 0)
    d = trial.bank(cache)
    lineage = trial.independent_groups(d["episode_start"], np.load(cache / "lineage.npy"))
    torch.manual_seed(633023)
    model = DiffusionPolicy(hidden=128, obs_dim=33, start_dim=30).eval()
    probe = trial.probe_losses(d, np.arange(len(d["side"])), model)
    anchors = MirroredBatch(uniform(65536, 81453)).raw() / 2
    w, meta = weights(d["episode_start"], d["side"], lineage, probe, anchors)
    np.testing.assert_allclose(w.sum(), 1)
    spec = folder / "banks" / name
    trial.write_npz(spec / "view.npz", ids=np.arange(len(w)), episode_weight=w)
    record(
        spec / "ready.json",
        dict(view_sha256=digest(spec / "view.npz"), cache_id=read(cache / "ready.json")["bank"]),
    )
    record(folder / "weights.json", meta)


def fit(seed):
    from studies.atlas_bc.fair_training import fit_weighted_bank, learned_sampler
    from studies.commute.base import ROOT, paths, score

    _, cache, name = paths("10k", seed)
    folder = ROOT / "transfer"
    fits = fit_weighted_bank(folder, cache, name, seed, 200000, learned_sampler)
    score(folder / f"eval-s{seed}", fits / "ema-200000.pt")


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    if sys.argv[1] == "prepare":
        prepare()
    else:
        fit(int(sys.argv[2]))
