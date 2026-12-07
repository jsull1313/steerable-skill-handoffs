"""Independently measure per-start balance for the frozen width-128, 250k behavior clone."""

import json
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from design import SCENES, X, Y, atomic, digest
from measure import batch_outcomes
from success_confirm import DEST, OUT, model

BLOCK_SIZE = 64
BLOCKS = 32
# This range of 32-bit seeds is disjoint from the seeds of both prior evaluations.
BASE_SEED = 4_175_200_000
RUN = DEST / "precision-w128-u250000"


def simulate(path, first):
    actor = model(path)
    cells = range(first, min(first + 8, len(SCENES)))
    scenes = [SCENES[cell] for cell in cells]
    blocks = []
    noise = torch.empty(len(cells), BLOCK_SIZE, 50, actor.denoise + 1, actor.dim)
    for block in range(BLOCKS):
        for i, cell in enumerate(cells):
            seed = BASE_SEED + cell * BLOCKS + block
            noise[i].normal_(generator=torch.Generator().manual_seed(seed))
        blocks.append(batch_outcomes(actor, scenes, noise.flatten(0, 1).numpy(), BLOCK_SIZE))
    return np.concatenate(blocks, axis=1)


def run():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "w128-u250000.pt"
        with tarfile.open(DEST / "weights.tar") as bundle:
            path.write_bytes(bundle.extractfile("fits/constant-50-w128/u250000.pt").read())
        sha = digest(path)
        with tarfile.open(OUT / "oscar-rollouts.tar.gz") as original:
            receipt = json.load(original.extractfile("evaluation/constant-50-w128/u250000.json"))
            assert receipt["weights"] == sha
        with np.load(DEST / "fresh-w128-u250000.npz") as previous:
            assert str(previous["checkpoint_sha256"]) == sha
        parts = []
        starts = range(0, len(SCENES), 8)
        with ProcessPoolExecutor(max_workers=7) as pool:
            for i, part in enumerate(pool.map(partial(simulate, str(path)), starts), 1):
                parts.append(part)
                if i % 60 == 0:
                    print(f"Completed {i * 8}/{len(SCENES)} starts", flush=True)
    outcomes = np.concatenate(parts)
    assert outcomes.shape == (len(SCENES), BLOCK_SIZE * BLOCKS)
    assert np.isin(outcomes, [-1, 0, 1]).all()
    atomic(
        RUN / "outcomes.npz",
        partial(
            np.savez_compressed,
            outcomes=outcomes,
            ids=np.arange(len(SCENES)),
            purple=X,
            plunger=Y,
            checkpoint_sha256=sha,
            base_seed=BASE_SEED,
            block_size=BLOCK_SIZE,
            blocks=BLOCKS,
        ),
    )


if __name__ == "__main__":
    run()
