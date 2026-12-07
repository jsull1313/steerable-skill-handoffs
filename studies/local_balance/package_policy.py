"""Export verified example weights and immutable provenance for the report."""

import os
import shutil
import tempfile
from pathlib import Path

from analyze import BEST, SYM, load
from core import OUT, record, sha, source

NAME = "purple-side-split-w128-u240000"
ORDINARY = "s984011-lr0.001-u8192-tie1-rb1-ce1-n32-b0.015-constant-0.5"


def copy_checked(src, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as temp:
        with src.open("rb") as data:
            shutil.copyfileobj(data, temp)
    tmp = Path(temp.name)
    if sha(tmp) != sha(src):
        raise IOError("Export checksum mismatch")
    os.replace(tmp, dest)


def run():
    selected = OUT / "selected"
    records = {}
    shared = BEST.replace("-b8-", "-b2-") + "-irls-shared-even-n50-u60000"
    dense = "s1990400051-g12-k25-s927511-c927501-continuous-dense"
    for label, path, verification in [
        (
            "balanced-motor",
            OUT / "waypoint" / BEST / NAME / "best.pt",
            OUT / "verification" / "final-purple" / "receipt.json",
        ),
        (
            "readout-balanced-motor",
            OUT / "waypoint" / (BEST + "-irls") / NAME / "best.pt",
            OUT / "verification" / "readout-purple" / "receipt.json",
        ),
        (
            "self-only-motor",
            OUT / "symmetry" / SYM / NAME / "best.pt",
            OUT / "verification" / "sparse-purple" / "receipt.json",
        ),
        (
            "shared-readout-motor",
            OUT / "waypoint" / shared / NAME / "best.pt",
            OUT / "independent_positions" / "base2003000007-n4096" / "1" / NAME / "receipt.json",
        ),
        (
            "self-dense-motor",
            OUT / "reward_search" / dense / NAME / "best.pt",
            OUT
            / "continuous"
            / "s1990400027-n4096"
            / "reward_search"
            / dense
            / NAME
            / "receipt.json",
        ),
        (
            "ordinary-calibrated",
            OUT / "native_calibration" / "s998901" / "selected.pt",
            OUT / "exhaustive_native" / "s2000000011-n16384" / "receipt.json",
        ),
        (
            "ordinary-diffusion",
            OUT / "mixture" / ORDINARY / NAME / "selected.pt",
            OUT
            / "deep"
            / "s995121-n1024"
            / "mixture"
            / ORDINARY
            / NAME
            / "selected"
            / "receipt.json",
        ),
    ]:
        if not verification.exists():
            continue
        digest = sha(path)
        if load(verification)["sha256"] != digest:
            raise ValueError("Weights differ from the measured policy")
        target = selected / (label + ".pt")
        copy_checked(path, target)
        records[label] = dict(
            path=str(target),
            source_checkpoint=NAME,
            source_sha256=sha(source(NAME)),
            original_trained_path=str(path),
            sha256=digest,
            verification=str(verification),
        )
    record(selected / "manifest.json", records)
    print(list(records))


if __name__ == "__main__":
    run()
