"""Matched round-boundary evaluations for the DAgger timing and teacher controls."""

import sys

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from studies.claw_round.common import OUT, PRIOR, SOURCE, checkpoint, score
from studies.commute import dagger
from studies.commute.base import TEACHER, paths
from studies.commute.learning import Chunks, Episodes, Learner

FAIR = SOURCE / "models/clearance-right90-rebalanced.pt"


def run(seed, arm):
    folder = OUT / f"dagger/s{seed}/{arm}"
    old = PRIOR / f"dagger/s{seed}"
    if arm == "calibrate":
        for label, path in (("native", TEACHER), ("balanced", FAIR)):
            score(folder / label, path)
        return
    if arm == "balanced":
        dagger.run(
            seed,
            home=folder,
            teacher_path=FAIR,
            arms=("teacher",),
            evaluate=score,
            score_rounds=range(4),
        )
        return
    if arm == "biased":
        for n in (6250, 12500, 18750, 25000):
            score(folder / f"eval-{n}", old / f"teacher/ema-{n}.pt")
        record(folder / "result.json", dict(reused=str(old), round_costs=read(old / "result.json")))
        return
    base = Episodes.base(paths("adapt", seed))
    learner = Learner(checkpoint("adapt", seed, 256), seed)
    costs = read(old / "result.json")[0]
    for rnd in range(4):
        new = None
        if arm == "early" and rnd == 0:
            with np.load(old / "labels-0.npz") as z:
                new = Chunks(z["obs"], z["start"], z["teacher"], z["mask"], np.ones(len(z["obs"])))
        torch.manual_seed(109321 + seed + 100 * rnd)
        path = learner.update(base, new, 6250, folder)
        if arm == "early" and rnd == 0:
            archived = torch.load(
                old / "teacher/ema-6250.pt", map_location="cpu", weights_only=True
            )["actor"]
            for k, t in learner.ema.state_dict().items():
                torch.testing.assert_close(t, archived[k], rtol=0, atol=0)
        score(folder / f"eval-{learner.steps}", path)
    record(
        folder / "result.json",
        dict(
            steps=25000,
            teacher_queries=costs["total_teacher_queries"] if arm == "early" else 0,
            simulator_steps=costs["total_simulator_steps"] if arm == "early" else 0,
            actor=digest(path),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]), sys.argv[2])
