"""Estimate a desired 30-by-32 outcome surface from sparse binary demonstration counts."""

import argparse
from pathlib import Path

import numpy as np
from core import SCENES, array_record
from targets import design, sigmoid


def groups():
    col, row = np.indices((30, 32)).reshape(2, -1)
    out = {"constant": np.zeros(960, int)}
    for xbins in (1, 2, 4, 8, 15):
        for ybins in (1, 2, 4, 8, 16):
            out[f"rectangles-{xbins}x{ybins}"] = (col * xbins // 30) * ybins + row * ybins // 32
    for xsize in (1, 2, 3, 4, 5, 6, 32):
        for ysize in (1, 2, 3, 4, 5, 6, 32):
            out[f"alternating-tiles-{xsize}x{ysize}"] = (col // xsize + row // ysize) % 2
    return out


GROUPS = groups()
XY = np.array([(s.purple, s.plunger) for s in SCENES])
SMOOTH = design(*XY.T)
X, Y = XY[:, 0] / 0.95, XY[:, 1] / 0.93
XF = np.column_stack(
    [np.ones(960), X, *[f(k * np.pi * X) for k in (1, 2) for f in (np.sin, np.cos)]]
)
YF = np.column_stack(
    [np.ones(960), Y, *[f(k * np.pi * Y) for k in (1, 2) for f in (np.sin, np.cos)]]
)
FOURIER = (XF[:, :, None] * YF[:, None, :]).reshape(960, -1)


def smooth_prediction(arr, right, total, use):
    f = arr[use]
    r = right[use]
    n = total[use]
    w = np.zeros(f.shape[1])
    ridge = np.full(len(w), 1.0)
    ridge[0] = 0.0001

    def loss(v):
        z = f @ v
        return np.sum(n * np.logaddexp(0, z) - r * z) + 0.5 * np.dot(ridge * v, v)

    for _ in range(35):
        p = sigmoid(f @ w)
        g = f.T @ (n * p - r) + ridge * w
        H = f.T @ ((n * p * (1 - p))[:, None] * f) + np.diag(ridge)
        delta = np.linalg.solve(H, g)
        previous = loss(w)
        for scale in (1, 0.5, 0.25, 0.125, 0.0625):
            proposal = w - scale * delta
            if loss(proposal) <= previous + 1e-10:
                w = proposal
                break
        if np.abs(scale * delta).max() < 1e-7:
            break
    return sigmoid(arr @ w)


def spatial_candidates(right, total, train):
    mean = (right[train].sum() + 0.5) / (total[train].sum() + 1)
    estimates = {}
    for name, idx in GROUPS.items():
        length = idx.max() + 1
        n = np.bincount(idx[train], total[train], minlength=length)
        r = np.bincount(idx[train], right[train], minlength=length)
        estimates[name] = ((r + 0.25 * mean) / (n + 0.25))[idx]
    for label, features in (("smooth-logistic", SMOOTH), ("fourier-logistic", FOURIER)):
        estimates[label] = smooth_prediction(features, right, total, train)
    return estimates


def fit(right, total, seed=998801, *, conservative=False):
    arrays = [np.asarray(v, dtype=float) for v in (right, total)]
    if any(v.shape not in ((960,), (30, 32)) for v in arrays):
        raise ValueError("Use flat cells or shape (30 purple positions, 32 plunger positions)")
    r, n = (v.reshape(960) for v in arrays)
    if (
        not np.all(np.isfinite(r + n))
        or np.any((r < 0) | (n < r))
        or np.any((r != np.floor(r)) | (n != np.floor(n)))
    ):
        raise ValueError("Supply finite integer counts with 0 <= right <= total")
    used = np.flatnonzero(n)
    if not len(used):
        raise ValueError("At least one observed target label is required")
    final = spatial_candidates(r, n, used)
    if len(used) < 2:
        pred = final["constant"].copy()
        pred[used] = r[used] / n[used]
        return pred, dict(spatial_model="constant", local_weight=1.0, observed_cells=len(used))
    oof = {k: np.zeros(960) for k in final}
    for val in np.array_split(np.random.default_rng(seed).permutation(used), min(4, len(used))):
        train = np.setdiff1d(used, val)
        predictions = spatial_candidates(r, n, train)
        for name, values in predictions.items():
            oof[name][val] = values[val]
    # Equal weight per observed start. The omitted Bernoulli variance is a
    # common additive term across spatial candidates in validation Brier loss.
    name = min(oof, key=lambda k: np.mean((oof[k][used] - r[used] / n[used]) ** 2))
    if conservative and name != "constant":
        truth = r[used] / n[used]
        gain = (oof["constant"][used] - truth) ** 2 - (oof[name][used] - truth) ** 2
        # This is a model-selection safeguard, not an inferential confidence
        # test. Prefer a constant gate when a spatial gain is poorly resolved.
        if gain.mean() <= 3 * gain.std(ddof=1) / np.sqrt(len(used)):
            name = "constant"
    p = final[name].copy()
    local = used[n[used] >= 2]
    weight = 0.0
    if len(local):
        # Evaluate the empirical local mean leaving out each individual label.
        # A held-out right and left have different remaining counts.
        q = oof[name][local]
        hits = r[local]
        size = n[local]
        freq = hits / size
        dr = (hits - 1) / (size - 1) - q
        dl = hits / (size - 1) - q
        numerator = np.sum(freq * (1 - q) * dr + (1 - freq) * (-q) * dl)
        denom = np.sum(freq * dr**2 + (1 - freq) * dl**2)
        if denom > 1e-12:
            weight = float(np.clip(numerator / denom, 0, 1))
        p[local] = (1 - weight) * p[local] + weight * freq
    return p, dict(spatial_model=name, local_weight=weight, observed_cells=len(used))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "counts", type=Path, help="NPZ containing right and total counts, shape (30,32) or (960,)"
    )
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=998801)
    parser.add_argument(
        "--conservative",
        action="store_true",
        help="Require a resolved cross-validated improvement over the constant gate",
    )
    a = parser.parse_args()
    with np.load(a.counts, allow_pickle=False) as f:
        q, detail = fit(f["right"], f["total"], a.seed, conservative=a.conservative)
    array_record(a.output, probabilities=q.reshape(30, 32))
    print(detail)
