"""Export the suite's grid rollout counts and realized augmentation, using the report readers."""

import json
import sys
from pathlib import Path

import numpy as np
from splice import path_for
from splice_report import load_panel
from suite import FOCUS, RECIPES, counts, matrix
from worker import final_counts


def export(root, destination):
    rows = matrix(root)
    banks = list(dict.fromkeys(row["bank"] for row in rows))
    with np.load(root / "suite-counts.npz") as data:
        x, y = data["purple"], data["plunger"]
        assert banks == data["names"].tolist()
        expert = np.stack((data["left"], data["right"]), axis=-1)
    shape = (len(banks), len(x), len(y), 2)
    extra = np.zeros(shape, dtype=np.uint16)
    rollout = np.zeros((len(banks), 6, *shape[1:]), dtype=np.uint16)
    for i, bank in enumerate(banks):
        by_recipe = {r["recipe"]: r for r in rows if r["bank"] == bank}
        for j, recipe in enumerate(RECIPES):
            left, right, n = final_counts(root, by_recipe[recipe], "grid")
            assert n == 256 and np.all(left + right <= n)
            rollout[i, j] = np.stack((left, right), axis=-1).reshape(shape[1:])
        path = path_for(root, bank)
        nr, budget = counts(root, bank)
        if np.any((nr == 0) | (nr == budget)):
            with np.load(path) as d:
                cells, side = d["cells"], d["right"].astype(int)
                np.add.at(extra[i].reshape(-1, 2), (cells, side), 1)
            assert (
                int(extra[i].sum()) == json.loads(path.with_suffix(".json").read_text())["accepted"]
            )
            assert not np.any((extra[i] > 0) & (expert[i] > 0))
        for j, augmented in ((4, False), (5, True)):
            if augmented and not extra[i].any():
                rollout[i, j] = rollout[i, 4]
            else:
                out = load_panel(root, by_recipe[FOCUS], augmented, "grid")
                assert out.shape == (len(x) * len(y), 256)
                rollout[i, j] = np.stack(((out == 0).sum(1), (out == 1).sum(1)), axis=-1).reshape(
                    shape[1:]
                )
    np.savez_compressed(
        destination, banks=banks, x=x, y=y, expert=expert, extra=extra, rollout=rollout
    )


if __name__ == "__main__":
    export(Path.cwd(), sys.stdout.buffer)
