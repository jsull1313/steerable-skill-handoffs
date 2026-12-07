"""Freeze the actual retained episode IDs and match the archived overnight protocol."""

from pathlib import Path

import numpy as np

from design import ROOT, REPEATS, STEPS, X, Y, atomic, digest, read, record
from masked_distributions import MAX_COUNT, PARENTS, SEED, demo_order, parent_order

DENSE = ROOT.parent / "dense-20261206a"
WIDTHS = (32, 128, 384)


def suite_masks(banks):
    """Preserve mask order and verify that each expert has the same complete set."""
    masks = [str(mask) for parent, mask in zip(banks["parent"], banks["mask"], strict=True)
             if parent == PARENTS[0] and mask != "full"]
    names = banks["names"].tolist()
    expected = {f"{parent}-{mask}" for parent in PARENTS for mask in ["full", *masks]}
    if not masks or len(set(masks)) != len(masks) or len(names) != len(expected) or set(names) != expected:
        raise ValueError("Expected one reference and one bank per selected mask for each expert")
    return masks


def main():
    original = read(DENSE / "design.json")
    steps = [s for s in original["updates"] if s <= 500_000]
    assert steps == [s for s in STEPS if s <= 500_000] and len(steps) == 20
    assert list(WIDTHS) == original["widths"][:3] and REPEATS == original["rollouts"] == 32
    assert original["per_side"] == MAX_COUNT and read(DENSE / "cache/manifest.json")["episodes"] == len(X)*len(Y)*2*MAX_COUNT
    noise = np.load(DENSE / "noise/noise.npy", mmap_mode="r")
    assert noise.shape == (len(X)*len(Y)*REPEATS, 50, 9, 8)
    assert read(DENSE / "cache/manifest.json")["source_design"] == digest(DENSE / "design.json")
    with np.load(ROOT / "expert-counts.npz") as archive:
        banks = dict(archive)
    for axis, values in (("purple", X), ("plunger", Y)):
        np.testing.assert_array_equal(banks[axis], values)
        np.testing.assert_array_equal(original[axis], values)
    assert banks["sampling_seed"] == SEED
    names = banks["names"].tolist()
    masks = suite_masks(banks)
    summary = {}
    cells = len(X) * len(Y)
    cell_ids = np.arange(cells, dtype=np.int32)
    for parent in PARENTS:
        full = names.index(f"{parent}-full")
        left, right = (banks[key][full].ravel() for key in ("left", "right"))
        np.testing.assert_array_equal(left + right, MAX_COUNT)
        permutation = np.stack([
            parent_order(demo_order(c), left[c], right[c]) for c in range(cells)
        ]).astype(np.int32)
        for mask in masks:
            name = f"{parent}-{mask}"
            i = names.index(name)
            nleft, nright = (banks[key][i].ravel() for key in ("left", "right"))
            counts = nleft + nright
            eligible = np.arange(MAX_COUNT) < counts[:, None]
            # Sorting keeps canonical archived episode order within the allowed subset.
            pool = np.sort((cell_ids[:, None] * (2*MAX_COUNT) + permutation)[eligible])
            assert pool.size == counts.sum() and np.all(pool[1:] > pool[:-1])
            cell = pool // (2 * MAX_COUNT)
            goes_right = pool % (2 * MAX_COUNT) >= MAX_COUNT
            np.testing.assert_array_equal(np.bincount(cell[goes_right], minlength=cells), nright)
            np.testing.assert_array_equal(np.bincount(cell[~goes_right], minlength=cells), nleft)
            path = ROOT / "episodes" / f"{name}.npy"
            atomic(path, lambda f: np.save(f, pool))
            summary[name] = dict(parent=parent, mask=mask, episodes=len(pool),
                                 empty_starts=int((counts == 0).sum()), pool_sha256=digest(path))
    config = dict(widths=WIDTHS, steps=steps, banks=summary, masks=masks, parents=PARENTS,
                  scenes=cells, rollouts=REPEATS, bank_seed=SEED, counts_sha256=digest(ROOT/"expert-counts.npz"),
                  reference=str(DENSE), original_design_sha256=digest(DENSE/"design.json"),
                  cache_manifest=digest(DENSE/"cache/manifest.json"), noise_manifest=digest(DENSE/"noise/manifest.json"),
                  source_sha256=digest(ROOT/"source.sha256"), original_source_manifest=digest(DENSE/"source.sha256"),
                  sampling="Uniform retained demonstration, then uniform anchor within that demonstration",
                  weights="raw", **{k:original[k] for k in ("initialization_seed", "sampler_seed", "corruption_seed",
                                                            "learning_rate", "batch", "noise_seed")})
    record(ROOT / "design.json", config)
    print(f"Validated {len(summary)} banks, {len(WIDTHS)} widths, and {len(steps)} evaluation steps.", flush=True)
    print(f"Slurm array for this suite: 0-{len(masks)-1}", flush=True)


if __name__ == "__main__":
    main()
