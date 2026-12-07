"""Repeat selected complete fits in empty output directories and compare all learned tensors."""

import tempfile
from pathlib import Path

import core
import fit_policy
import mixture_motor
import replay
import torch
import waypoint
from analyze import BEST
from core import record, sha
from package_policy import NAME, ORDINARY


def run():
    torch.set_num_threads(1)
    original_out = core.OUT
    modules = (core, fit_policy, mixture_motor, replay, waypoint)
    cases = [
        (
            NAME,
            "readout",
            953011,
            927501,
            original_out / "waypoint" / (BEST + "-irls") / NAME / "best.pt",
        ),
        (
            "diagonal-gradient-w32-u2400",
            "readout",
            953011,
            927501,
            original_out
            / "waypoint"
            / (BEST + "-irls")
            / "diagonal-gradient-w32-u2400"
            / "best.pt",
        ),
        (NAME, "calibrated", 953011, 927501, original_out / "waypoint" / BEST / NAME / "best.pt"),
        (
            NAME,
            "ordinary",
            984011,
            927501,
            original_out / "mixture" / ORDINARY / NAME / "selected.pt",
        ),
    ]
    results = []
    for name, method, seed, cseed, ref in cases:
        with tempfile.TemporaryDirectory() as temporary:
            try:
                for mod in modules:
                    mod.OUT = Path(temporary)
                info = fit_policy.fit(name, method, seed, cseed)
            finally:
                for mod in modules:
                    mod.OUT = original_out
            ck = Path(info["path"])
            new = torch.load(ck, weights_only=True)["actor"]
            old = torch.load(ref, weights_only=True)["actor"]
            different = [key for key in old if not torch.equal(old[key], new[key])]
            row = dict(
                source=name,
                method=method,
                selected_updates=info["selected_updates"],
                source_sha256=sha(core.source(name)),
                reference_sha256=sha(ref),
                cold_file_sha256=sha(ck),
                different_tensors=different,
            )
            results.append(row)
            record(original_out / "cold_repeat" / "receipt.json", dict(cases=results))
            print(row, flush=True)
            if different:
                raise RuntimeError("Independent cold run produced different tensors")


if __name__ == "__main__":
    run()
