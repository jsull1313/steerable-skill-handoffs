"""Paired high-precision off-grid validation of the original diffusion interface."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import load
from confirm_structured import positions
from core import OUT, array_record, evaluate, load_policy, metrics, record, sha
from exhaustive_native import CK
from filelock import FileLock
from package_policy import NAME, ORDINARY
from precision import fixed_grid_interval

from plunger_bc.environment import Scene

SEED = 2001000037
SCENES_PER_PANEL = 512
REPEATS = 2048
DEST = OUT / "native_continuous" / f"s{SEED}-n{REPEATS}"
PATHS = {"before": OUT / "mixture" / ORDINARY / NAME / "selected.pt", "after": CK}


def shard(spec):
    panel, label, part = spec
    torch.set_num_threads(1)
    d = DEST / panel / label / f"part-{part}"
    d.mkdir(parents=True, exist_ok=True)
    path = PATHS[label]
    digest = sha(path)
    with FileLock(d / "writer.lock"):
        if (d / "receipt.json").exists() and load(d / "receipt.json")["sha256"] == digest:
            return
        actor = load_policy(path)
        xy = positions(SEED, SCENES_PER_PANEL)[panel]
        scenes = [Scene(*v) for v in xy]
        ids = np.array_split(np.arange(len(xy)), 8)[part]
        draws, steps = [], 0
        offset = 0 if panel == "uniform" else 3000000001
        for b in range(REPEATS // 64):
            o, s = evaluate(
                actor, ids, 64, SEED + offset + 7919 * (b + 1), scenes=scenes, return_steps=True
            )
            draws.append(o)
            steps += s
        array_record(d / "raw.npz", ids=ids, xy=xy[ids], outcomes=np.concatenate(draws, axis=1))
        record(d / "receipt.json", dict(sha256=digest, steps=steps))
        print(panel, label, part, flush=True)


def run():
    tasks = [(k, t, i) for i in range(8) for k in ("uniform", "tight") for t in PATHS]
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(shard, tasks))
    rows = []
    for panel in ("uniform", "tight"):
        xy = positions(SEED, SCENES_PER_PANEL)[panel]
        for label, path in PATHS.items():
            o = np.empty((SCENES_PER_PANEL, REPEATS), dtype=np.int8)
            steps = 0
            for i, ids in enumerate(np.array_split(np.arange(len(xy)), 8)):
                d = DEST / panel / label / f"part-{i}"
                info = load(d / "receipt.json")
                assert info["sha256"] == sha(path)
                steps += info["steps"]
                with np.load(d / "raw.npz") as a:
                    np.testing.assert_array_equal(ids, a["ids"])
                    np.testing.assert_array_equal(xy[ids], a["xy"])
                    o[ids] = a["outcomes"]
            array_record(DEST / panel / label / "outcomes.npz", positions=xy, outcomes=o)
            rows.append(
                dict(
                    panel=panel,
                    version=label,
                    path=str(path),
                    sha256=sha(path),
                    metrics=metrics(o),
                    uncertainty=fixed_grid_interval(o),
                    steps=steps,
                    episodes=o.size,
                )
            )
    record(DEST / "receipt.json", dict(seed=SEED, results=rows))
    print([(r["panel"], r["version"], r["metrics"]["rmse"]) for r in rows])


if __name__ == "__main__":
    run()
