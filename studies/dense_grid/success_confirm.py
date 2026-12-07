"""Independently repeat a 50/50 candidate on-grid and recheck a late failure cluster."""

import io
import json
import tarfile
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
from pathlib import Path

import numpy as np
import torch
from design import SCENES, atomic, digest
from measure import batch_outcomes

from plunger_bc.policy import load_policy

OUT = Path(__file__).resolve().parents[2] / "outputs/dense-grid/constant-splits"
DEST = OUT / "success-50"
SEED = 312062599
MODELS = [(128, 250000), (384, 950000), (384, 1000000)]


@lru_cache(maxsize=3)
def model(path):
    torch.set_num_threads(1)
    return load_policy(path)


def shard(spec):
    path, ids, repeats = spec
    actor = model(path)
    blocks = []
    for k in range(0, repeats, 64):
        batch = []
        for cell in ids:
            generator = torch.Generator().manual_seed(SEED + 1000003 * int(cell) + 7919 * (k // 64))
            batch.append(torch.randn((64, 50, actor.denoise + 1, actor.dim), generator=generator))
        noise = torch.cat(batch).numpy()
        blocks.append(batch_outcomes(actor, [SCENES[i] for i in ids], noise, 64))
    return ids, np.concatenate(blocks, axis=1)


def run():
    with tarfile.open(OUT / "oscar-rollouts.tar.gz", "r|gz") as t:
        archive = {
            m.name: t.extractfile(m).read() for m in t if m.isfile() and "constant-50" in m.name
        }
    with np.load(io.BytesIO(archive["evaluation/constant-50-w384/u950000.npz"])) as a:
        counts = (a["outcomes"] >= 0).sum(-1).ravel()
    tie_break = np.random.default_rng(SEED).permutation(len(counts))
    worst = np.sort(np.lexsort((tie_break, counts))[:32])
    with (
        tempfile.TemporaryDirectory() as tmp,
        tarfile.open(DEST / "weights.tar") as weights,
        ProcessPoolExecutor(max_workers=4) as pool,
    ):
        for width, step in MODELS:
            key = f"fits/constant-50-w{width}/u{step}"
            path = Path(tmp) / f"w{width}-u{step}.pt"
            path.write_bytes(weights.extractfile(key + ".pt").read())
            assert digest(path) == json.loads(archive[key + ".json"])["sha256"]
            receipt = json.loads(archive[key.replace("fits/", "evaluation/") + ".json"])
            assert digest(path) == receipt["weights"]
            ids = np.arange(len(SCENES)) if width == 128 else worst
            repeats = 256 if width == 128 else 512
            tasks = [(str(path), ids[q : q + 4], repeats) for q in range(0, len(ids), 4)]
            values = np.empty((len(ids), repeats), dtype=np.int8)
            for seen, block in pool.map(shard, tasks):
                values[np.searchsorted(ids, seen)] = block
            target = DEST / f"fresh-w{width}-u{step}.npz"
            assert np.isin(values, [-1, 0, 1]).all()
            atomic(
                target,
                partial(
                    np.savez_compressed,
                    ids=ids,
                    outcomes=values,
                    checkpoint_sha256=digest(path),
                    seed=SEED,
                ),
            )
            print(width, step, values.shape, (values >= 0).mean(), flush=True)


if __name__ == "__main__":
    run()
