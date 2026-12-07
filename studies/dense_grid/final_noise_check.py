"""Paired diagnostic of final-step diffusion noise on three frozen BC checkpoints."""

import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
from design import X, Y, atomic, digest
from success_confirm import DEST, MODELS, model, shard


def compare(spec):
    path, _, _ = spec
    actor = model(path)
    original_std = actor.std[0].item()
    try:
        ids, baseline = shard(spec)
        actor.std[0] = 0
        _, clean_last = shard(spec)
    finally:
        actor.std[0] = original_std
    return ids, baseline, clean_last


def run():
    rng = np.random.default_rng(610225)
    # One uniformly sampled start per purple column and plunger-position quartile.
    cells = np.arange(len(X) * len(Y)).reshape(len(X), 4, -1)
    strata = rng.integers(cells.shape[-1], size=(*cells.shape[:2], 1))
    grid_panel = np.take_along_axis(cells, strata, axis=-1).ravel()
    with (
        tempfile.TemporaryDirectory() as tmp,
        tarfile.open(DEST / "weights.tar") as archive,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        for width, updates in MODELS:
            name = f"w{width}-u{updates}"
            path = Path(tmp) / f"{name}.pt"
            path.write_bytes(archive.extractfile(f"fits/constant-50-w{width}/u{updates}.pt").read())
            with np.load(DEST / f"fresh-{name}.npz") as reference:
                assert digest(path) == str(reference["checkpoint_sha256"])
                ids = grid_panel if width == 128 else reference["ids"]
                previous = reference["outcomes"][np.searchsorted(reference["ids"], ids)]
                repeats = previous.shape[1]
            tasks = [(str(path), ids[i : i + 4], repeats) for i in range(0, len(ids), 4)]
            batches = list(pool.map(compare, tasks))
            assert np.array_equal(np.concatenate([b[0] for b in batches]), ids)
            baseline = np.concatenate([b[1] for b in batches])
            clean_last = np.concatenate([b[2] for b in batches])
            assert np.isin(baseline, [-1, 0, 1]).all() and np.isin(clean_last, [-1, 0, 1]).all()
            atomic(
                DEST / f"paired-final-noise-{name}.npz",
                partial(
                    np.savez_compressed,
                    ids=ids,
                    baseline=baseline,
                    clean_last=clean_last,
                    checkpoint_sha256=digest(path),
                ),
            )
            print(
                name,
                baseline.shape,
                "baseline differences from previous",
                np.count_nonzero(baseline != previous),
                "failures with/without final noise",
                np.count_nonzero(baseline < 0),
                np.count_nonzero(clean_last < 0),
                flush=True,
            )


if __name__ == "__main__":
    run()
