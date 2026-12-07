"""Recompute the published measurements from categorical rollout outcomes."""

import csv
import json
from pathlib import Path

import numpy as np

from .datasets import make_views
from .environment import PLUNGER, PURPLE
from .evaluation import scene_metrics


def midpoint_geometry():
    rows = np.flatnonzero(PURPLE[:-1] * PURPLE[1:] > 0)
    i, j = np.meshgrid(rows, np.arange(len(PLUNGER) - 1), indexing="ij")
    i, j = i.ravel(), j.ravel()
    points = np.column_stack(((PURPLE[i] + PURPLE[i + 1]) / 2, (PLUNGER[j] + PLUNGER[j + 1]) / 2))
    corners = np.stack(
        [(i + di) * len(PLUNGER) + (j + dj) for di, dj in ((0, 0), (0, 1), (1, 0), (1, 1))], axis=1
    )
    return points, corners


def weighted_rates(outcomes, weights):
    good = outcomes >= 0
    right = outcomes == 1
    weights = weights / weights.sum()
    success = weights @ good.mean(1)
    right_all = weights @ right.mean(1)
    share = right_all / success
    influence = (right.astype(float) - share * good) / success
    variances = [
        (weights**2) @ a.var(axis=1, ddof=1) / a.shape[1] for a in (good, right, influence)
    ]
    return (success, right_all, share), variances


def read_csv(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def check(row, values):
    for key, value in values.items():
        np.testing.assert_allclose(float(row[key]), value, rtol=0, atol=1e-12, err_msg=key)


def verify(root: Path):
    index = json.loads((root / "experiments/checkpoints.json").read_text())
    griddata = {}
    verified = 0
    for group, views in zip(("splits", "patterns"), make_views(), strict=True):
        run = root / "experiments" / group
        with np.load(run / "views.npz") as saved:
            for k, v in views.items():
                np.testing.assert_array_equal(saved[k], v)
        for row in read_csv(run / "grid.csv"):
            if group == "patterns":
                p = row["pattern"]
                name = f"{p}-w{row['width']}-u{row['updates']}"
                target = views["right_counts"][views["names"].tolist().index(p)] / 50
            else:
                name = row["model"]
            if index[f"{group}/{name}.pt"] != row["sha256"]:
                raise ValueError(f"Bad weight identity: {name}")
            with np.load(run / "outcomes/grid" / f"{name}.npz") as f:
                o = f["outcomes"]
                np.testing.assert_array_equal(f["purple"], PURPLE)
                np.testing.assert_array_equal(f["plunger"], PLUNGER)
                if group == "patterns":
                    np.testing.assert_array_equal(target, f["target_right"])
            if o.shape != (30, 32, 32) or not np.isin(o, [-1, 0, 1]).all():
                raise ValueError(name)
            good = (o >= 0).sum(2)
            right = (o == 1).sum(2)
            if group == "patterns":
                check(row, scene_metrics(o, target))
                valid = good > 1
                check(
                    row,
                    dict(
                        mean_scene_absolute_error=np.abs(
                            right[valid] / good[valid] - target[valid]
                        ).mean(),
                        observed_both_scenes=((right > 0) & (right < good)).sum(),
                    ),
                )
            else:
                griddata[name] = o.reshape(960, 32)
                check(
                    row,
                    dict(
                        scenes_with_success=(good > 0).sum(),
                        scenes_both_seen=((right > 0) & (right < good)).sum(),
                    ),
                )
            check(
                row,
                dict(
                    trials=o.size,
                    success=(o >= 0).mean(),
                    right_given_success=right.sum() / good.sum(),
                ),
            )
            verified += 1
    run = root / "experiments/splits"
    for row in read_csv(run / "held-out.csv"):
        name = row["name"]
        with np.load(run / "outcomes/held-out" / f"{name}.npz") as f:
            o = f["outcomes"]
            np.testing.assert_array_equal(f["points"], np.load(run / "held-out-points.npy"))
        if o.shape != (256, 64) or not np.isin(o, [-1, 0, 1]).all():
            raise ValueError(name)
        good = (o >= 0).sum(1)
        right = (o == 1).sum(1)
        q = right[good > 0] / good[good > 0]
        prob = np.stack([q, 1 - q])
        entropy = -(prob * np.log2(np.where(prob > 0, prob, 1))).sum(0)
        check(
            row,
            dict(
                trials=o.size,
                success=(o >= 0).mean(),
                left=(o == 0).sum(),
                right=right.sum(),
                failed=(o < 0).sum(),
                right_given_success=right.sum() / good.sum(),
                mean_scene_right=q.mean(),
                mean_scene_entropy_bits=entropy.mean(),
                fraction_scenes_both_seen=((right > 0) & (right < good)).mean(),
            ),
        )
        verified += 1
    points, corners = midpoint_geometry()
    np.testing.assert_array_equal(points, np.load(run / "midpoints-points.npy"))
    for row in read_csv(run / "midpoints.csv"):
        name = row["name"]
        with np.load(run / "outcomes/midpoints" / f"{name}.npz") as f:
            np.testing.assert_array_equal(f["points"], points)
            o = f["outcomes"]
        if o.shape != (868, 32) or not np.isin(o, [-1, 0, 1]).all():
            raise ValueError(name)
        keep = {
            "all": np.ones(len(points), bool),
            "plunger_center": points[:, 1] == 0,
            "off_center": points[:, 1] != 0,
        }[row["group"]]
        a, va = weighted_rates(o[keep], np.ones(keep.sum()))
        b, vb = weighted_rates(griddata[name], np.bincount(corners[keep].ravel(), minlength=960))
        for k, u, v, var1, var2 in zip(
            ("success", "right_all_runs", "right_given_success"), a, b, va, vb, strict=True
        ):
            margin = 1.96 * np.sqrt(var1 + var2)
            check(
                row,
                {
                    k: u,
                    "corner_" + k: v,
                    "delta_" + k: u - v,
                    "delta_" + k + "_lo95": u - v - margin,
                    "delta_" + k + "_hi95": u - v + margin,
                },
            )
        if row["group"] == "all":
            verified += 1
    if verified != 264:
        raise ValueError(f"Expected 264 evaluation panels; verified {verified}")
    print("Verified 228 checkpoints, 264 evaluation panels, and every expert-view selection.")
