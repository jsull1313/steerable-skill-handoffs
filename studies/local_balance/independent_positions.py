"""Use a different fresh continuous position panel for every fitted readout policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import FINAL_VARIANTS, REPORT, load, write_rows
from confirm_structured import positions
from core import OUT, array_record, record, sha
from filelock import FileLock
from policy import PreparedMotor
from sweep import sources
from waypoint import inspect

from plunger_bc.environment import Scene


def run_one(spec):
    index, name, variant, seed, n, root = spec
    torch.set_num_threads(1)
    path = OUT / "waypoint" / variant / name / "best.pt"
    dest = root / str(index) / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").is_file():
            old = load(dest / "receipt.json")
            if old["sha256"] != sha(path) or old["position_seed"] != seed:
                raise ValueError("Saved independent test references a different policy or seed")
            return old
        motor = PreparedMotor(path)
        row = dict(
            adaptation_seed=index,
            source=name,
            position_seed=seed,
            positions_per_panel=n,
            sha256=sha(path),
        )
        for k, xy in positions(seed, n).items():
            scenes = [Scene(*point) for point in xy]
            o, steps = inspect(motor.actor, np.arange(n), motor.decoder, motor.stride, scenes)
            bad = np.flatnonzero(np.any(o != [0, 1], axis=1))
            # The generator/seed reproduce the entire panel. Archive every raw
            # branch outcome and the physical coordinates of each exception.
            array_record(
                dest / (k + ".npz"), outcomes=o, error_indices=bad, error_positions=xy[bad]
            )
            row[k + "_incorrect_pairs"] = len(bad)
            row[k + "_incorrect_branches"] = int((o != [0, 1]).sum())
            row[k + "_native_failures"] = int((o < 0).sum())
            row[k + "_episodes"] = o.size
            row[k + "_steps"] = steps
        record(dest / "receipt.json", row)
        print(index, name, row["uniform_incorrect_pairs"], row["tight_incorrect_pairs"], flush=True)
        return row


def run(n, workers, shared=False):
    base = 2003000007 if shared else 998999
    root = OUT / "independent_positions" / f"base{base}-n{n}"
    variants = [v + "-irls" for v in FINAL_VARIANTS]
    if shared:
        variants = [v.replace("-b8-", "-b2-") + "-shared-even-n50-u60000" for v in variants]
    names = sorted(sources("factorial"))
    tasks = [
        (j, name, v, base + 1009 * (j * len(names) + i), n, root)
        for j, v in enumerate(variants, 1)
        for i, name in enumerate(names)
    ]
    assert len(set(t[3] for t in tasks)) == len(tasks)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(run_one, tasks))
    write_rows(
        REPORT / ("independent-positions-shared.csv" if shared else "independent-positions.csv"),
        rows,
    )
    record(
        root / "summary.json",
        dict(
            policies=len(rows),
            positions_per_panel=n,
            episodes=sum(r["uniform_episodes"] + r["tight_episodes"] for r in rows),
            uniform_incorrect_pairs=sum(r["uniform_incorrect_pairs"] for r in rows),
            tight_incorrect_pairs=sum(r["tight_incorrect_pairs"] for r in rows),
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=4096)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--shared", action="store_true")
    run(**vars(p.parse_args()))
