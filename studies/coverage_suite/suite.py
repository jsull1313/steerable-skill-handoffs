"""Frozen demonstration counts and the seed-zero run matrix. No job submission here."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

STEPS = (50000, 100000, 150000, 200000, 250000)
FAIR_RUN = "bc-ema-decision-v1"
SKEW_RUN = "imbalance-gdf-20261206a"
RARE_RUN = "imbalance99-gdf-20261206a"
DENSE = "dense-20261206a"
NATIVE = "no-upsampling"
GLOBAL = "global-upsampling"
LOCAL = "per-start-upsampling"
FOCUS = "per-start-upsampling-decision-focused"
RECIPES = (NATIVE, GLOBAL, LOCAL, FOCUS)
MIXED = "mixed-60-90-clumped"
CONSTANTS = {
    "constant-50": (500, 500),
    "constant-60": (400, 600),
    "constant-90": (100, 900),
    "constant-99": (1, 99),
}
EXISTING = {
    ("constant-50", LOCAL): (f"{FAIR_RUN}/fits/ordinary-0/raw-250000.pt", f"{FAIR_RUN}/eval"),
    ("one-side-random", LOCAL): (f"{DENSE}/fits/balanced-shuffle-w128/u250000.pt", ""),
    ("one-side-fine", LOCAL): (f"{DENSE}/fits/single-cell-checkerboard-w128/u250000.pt", ""),
}
EXISTING["constant-90", NATIVE] = (f"{DENSE}/fits/constant-90-w128/u250000.pt", "")
for bank, run, right in [
    ("constant-60", SKEW_RUN, 600),
    ("constant-90", SKEW_RUN, 900),
    ("constant-99", RARE_RUN, 99),
]:
    sub = f"right{right}-balanced-seed0"
    EXISTING[bank, FOCUS] = (f"{run}/fits/{sub}/raw-250000.pt", "")


def mixed_maps(purple, plunger):
    """Pair the original shuffle with its spatially clustered version (right counts)."""
    rng = np.random.default_rng(751890)
    fine = np.empty((len(purple), len(plunger)), np.int16)
    clumped = np.empty_like(fine)
    for band in (purple < 0, purple > 0):
        shape = (int(band.sum()), len(plunger))
        quota = np.repeat([600, 900], np.prod(shape) // 2)
        shuffled = rng.permutation(quota).reshape(shape)
        fine[band] = shuffled

        # The Gaussian width is 0.09 in the physical coordinates of either axis.
        # Reflect only within each feasible band, including at the central gap.
        field = shuffled.astype(float)
        for axis, step in enumerate((np.diff(purple[band])[0], np.diff(plunger)[0])):
            sigma = 0.09 / step
            radius = int(np.ceil(3 * sigma))
            offsets = np.arange(-radius, radius + 1)
            kernel = np.exp(-0.5 * (offsets / sigma) ** 2)
            padded = [(0, 0), (0, 0)]
            padded[axis] = (radius, radius)
            field = np.apply_along_axis(
                np.convolve,
                axis,
                np.pad(field, padded, mode="reflect"),
                kernel / kernel.sum(),
                "valid",
            )
        order = np.argsort(field, axis=None, kind="stable")
        counts = np.full(field.size, 600, np.int16)
        counts[order[field.size // 2 :]] = 900
        clumped[band] = counts.reshape(shape)
    return fine, clumped


def build(source, dest):
    with np.load(source) as data:
        names = list(CONSTANTS)
        shape = (len(data["purple"]), len(data["plunger"]))
        left = [np.full(shape, lcount, np.int16) for lcount, _ in CONSTANTS.values()]
        right = [np.full(shape, rcount, np.int16) for _, rcount in CONSTANTS.values()]
        for name, lcount, rcount in zip(data["names"], data["left"], data["right"], strict=True):
            if (lcount + rcount > 0).all():
                names.append(str(name))
                left.append(lcount)
                right.append(rcount)
        _, mixed = mixed_maps(data["purple"], data["plunger"])
        names.append(MIXED)
        right.append(mixed)
        left.append(1000 - mixed)
        assert len(names) == len(set(names)) == 18 and shape == (60, 64)
        np.savez_compressed(
            dest / "suite-counts.npz",
            names=np.array(names),
            purple=data["purple"],
            plunger=data["plunger"],
            axis_order=data["axis_order"],
            left=left,
            right=right,
        )
    rows = []
    for name, left_map, right_map in zip(names, left, right, strict=True):
        total = np.unique(left_map + right_map)
        assert total.size == 1 and total[0] == (100 if name == "constant-99" else 1000)
        for recipe in RECIPES:
            canonical = recipe
            native_matches_local = np.all(
                (left_map == right_map) | (left_map == 0) | (right_map == 0)
            )
            if recipe == GLOBAL:
                if np.all(right_map == right_map.flat[0]):
                    canonical = LOCAL
                elif right_map.sum() == left_map.sum():
                    canonical = NATIVE
            if canonical == NATIVE and native_matches_local:
                canonical = LOCAL
            weight, result = EXISTING.get((name, canonical), ("", ""))
            alias = canonical != recipe
            rows.append(
                dict(
                    bank=name,
                    recipe=recipe,
                    fit_recipe=canonical,
                    default_weights="raw",
                    seed=0,
                    demos_per_start=int(total[0]),
                    left_only=int((right_map == 0).sum()),
                    right_only=int((left_map == 0).sum()),
                    train="shared" if alias else ("reuse" if weight else "new"),
                    final_eval="shared" if alias else ("reuse" if result else "new"),
                    prior_weights=weight,
                    prior_final=result,
                )
            )
    with (dest / "run-matrix.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def matrix(root):
    with (root / "run-matrix.csv").open() as f:
        return list(csv.DictReader(f))


def counts(root, name):
    with np.load(root / "suite-counts.npz") as d:
        i = d["names"].tolist().index(name)
        left, right = d["left"][i].flatten(), d["right"][i].flatten()
        unique = np.unique(left + right)
        if len(unique) != 1 or unique[0] <= 0 or min(left.min(), right.min()) < 0:
            raise ValueError("Bank requires positive, equal demonstration budgets at every start")
        return right.astype(np.int64), int(unique[0])


def worklist(rows, stage):
    if stage in ("base", "enhanced", "anchors"):
        focused = stage in ("enhanced", "anchors")
        return [r for r in rows if r["train"] == "new" and (r["recipe"] == FOCUS) == focused]
    if stage == "eval":
        return [r for r in rows if r["final_eval"] == "new"]
    raise ValueError(stage)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-counts", type=Path, required=True)
    parser.add_argument("--dest", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    build(args.from_counts, args.dest)
    rows = matrix(args.dest)
    print(json.dumps({k: len(worklist(rows, k)) for k in ("base", "enhanced", "eval")}))
