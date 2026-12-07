"""Transfer three frozen calibration settings to other ordinary diffusion policies."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import REPORT, load, write_rows
from core import OUT, array_record, evaluate, metrics, record, sha
from filelock import FileLock
from native_calibrate import DEST, ORIGINAL, adjusted
from package_policy import ORDINARY
from precision import fixed_grid_interval


def evaluate_source(spec):
    name, version, settings = spec
    torch.set_num_threads(1)
    source = OUT / "mixture" / ORDINARY / name / "selected.pt"
    dest = OUT / "native_transfer" / "s998941-n256" / version / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            return load(dest / "receipt.json")
        actor = adjusted(source, settings)
        blocks = []
        total = 0
        for b in range(4):
            o, d = evaluate(actor, np.arange(960), 64, 998941 + 7919 * b, return_steps=True)
            blocks.append(o)
            total += d
        o = np.concatenate(blocks, 1)
        array_record(dest / "outcomes.npz", outcomes=o)
        ci = fixed_grid_interval(o)
        result = dict(
            source=name,
            version=version,
            source_sha256=sha(source),
            settings=settings,
            episodes=o.size,
            steps=total,
            rmse_lower=ci["rmse_interval"][0],
            rmse_upper=ci["rmse_interval"][1],
            **metrics(o),
        )
        record(dest / "receipt.json", result)
        print(name, version, result["rmse"], result["success"], flush=True)
        return result


def run():
    selected = load(DEST / "selection.json")["selected"]["settings"]
    names = [
        "diagonal-gradient-w32-u2400",
        "right90-n50-u60000",
        "plunger-ramp-w128-u60000",
        "wavy-boundary-w384-u240000",
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(
            pool.map(
                evaluate_source,
                [
                    (n, a, v)
                    for n in names
                    for a, v in [("original", ORIGINAL), ("frozen-transfer", selected)]
                ],
            )
        )
    write_rows(REPORT / "native-calibration-transfer.csv", rows)


if __name__ == "__main__":
    run()
