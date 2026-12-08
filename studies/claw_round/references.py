"""Rescore archived comparison policies on exactly the same layouts as the new fits."""

import sys

import torch

from plunger_bc.files import digest, read
from studies.claw_round.common import OUT, PRIOR, checkpoint, score
from studies.commute.base import ARCHIVE


def reference(case, seed):
    if case.startswith("specialist-"):
        parent = ARCHIVE
        if case == "specialist-historical":
            parent = PRIOR.parent / "atlas-verified-handoff-20261207-IpPdSx"
        actor = parent / "e04/splice-adaptive/fits/expert-04-nearest-s0/ema-200000.pt"
        if digest(actor) != read(actor.with_suffix(".json"))["sha256"]:
            raise ValueError("Archived specialist checkpoint hash mismatch")
    elif case == "adapt-source":
        actor = checkpoint("adapt", seed, 2500)
    else:
        actor = checkpoint(case, seed)
    score(OUT / "references" / case / f"s{seed}", actor)


if __name__ == "__main__":
    torch.set_num_threads(1)
    reference(sys.argv[1], int(sys.argv[2]))
