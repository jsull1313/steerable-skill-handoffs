"""Measure the source with the new decoder and the calibrated training teacher itself."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from confirm_structured import positions
from core import OUT, SCENES, Batch, array_record, load_policy, record, source
from hindsight import branch_outcomes, transition_metrics
from sweep import sources
from waypoint import calibrate, control

from plunger_bc.environment import Scene


def run(spec):
    name, seed = spec
    torch.set_num_threads(1)
    dest = OUT / "controls" / f"s{seed}" / name
    if (dest / "receipt.json").exists():
        return
    cal = calibrate(name, 927501, 2, True)
    actor = load_policy(source(name))
    result = {}
    for panel, scenes in [
        ("grid", SCENES),
        ("uniform", [Scene(*p) for p in positions(seed, 1024)["uniform"]]),
    ]:
        codes = np.tile([-1, 1], len(scenes))
        env = Batch(scenes, 2)
        while not env.done.all():
            env.step(control(env, codes, cal["distance"], cal["gain"]))
        teacher = env.outcome.reshape(-1, 2)
        source_motor = branch_outcomes(actor, np.arange(len(scenes)), "mirror-compact", scenes, 1)
        array_record(dest / (panel + ".npz"), teacher=teacher, source=source_motor)
        result[panel] = dict(
            teacher=transition_metrics(teacher),
            source_with_decoder=transition_metrics(source_motor),
            teacher_environment_steps=int(env.steps.sum()),
            episodes_per_motor=teacher.size,
        )
    record(
        dest / "receipt.json",
        dict(name=name, seed=seed, distance=cal["distance"], gain=cal["gain"], panels=result),
    )
    print(
        name,
        result["grid"]["source_with_decoder"]["correct_pairs"],
        result["grid"]["teacher"]["correct_pairs"],
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=995201)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run, [(n, a.seed) for n in sources("factorial")]))
