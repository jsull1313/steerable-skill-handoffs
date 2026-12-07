"""Export audited per-start outcomes for every checkpoint of a completed sparse study."""

import argparse
from pathlib import Path

import numpy as np

from studies.dense_grid.scene_map_snapshot import digest, read_json, verified_counts


def export(run, destination):
    design_path = run / "design.json"
    design = read_json(design_path)
    signature = digest(design_path)
    bank_path = run / "expert-counts.npz"
    if digest(bank_path) != design["counts_sha256"]:
        raise ValueError("The expert archive differs from the training design")

    names = list(design["banks"])
    widths, steps, repeats = design["widths"], design["steps"], design["rollouts"]
    with np.load(bank_path) as archive:
        x, y = archive["purple"], archive["plunger"]
        bank_names = archive["names"].tolist()
        left_demo, right_demo = archive["left"], archive["right"]

    shape = (len(names), len(widths), len(steps), len(x), len(y))
    left = np.empty(shape, dtype=np.min_scalar_type(repeats))
    right = np.empty_like(left)
    weight_hash = np.empty(shape[:3], dtype="U64")
    outcome_hash = np.empty_like(weight_hash)

    for i, name in enumerate(names):
        bank = bank_names.index(name)
        total = left_demo[bank] + right_demo[bank]
        empirical = np.divide(
            right_demo[bank], total, out=np.full(total.shape, np.nan), where=total > 0
        )
        for j, width in enumerate(widths):
            for k, step in enumerate(steps):
                path = run / "evaluation" / f"{name}-w{width}" / f"u{step}.json"
                receipt = read_json(path)
                if (
                    receipt["bank"],
                    receipt["width"],
                    receipt["updates"],
                    receipt["signature"],
                ) != (name, width, step, signature):
                    raise ValueError(f"Receipt does not match the run design at {path}")
                n_right, n_success = verified_counts(run, path, empirical, x, y, repeats)
                right[i, j, k] = n_right
                left[i, j, k] = n_success - n_right
                weight_hash[i, j, k] = receipt["weights"]
                outcome_hash[i, j, k] = receipt["data"]

    np.savez_compressed(
        destination,
        banks=names,
        widths=widths,
        updates=steps,
        purple=x,
        plunger=y,
        repeats=repeats,
        left=left,
        right=right,
        weights_sha256=weight_hash,
        outcomes_sha256=outcome_hash,
        design_sha256=signature,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export(args.run, args.destination)
