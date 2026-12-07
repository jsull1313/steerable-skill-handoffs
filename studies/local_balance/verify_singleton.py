"""Exercise the deployed one-environment, one-network-row API for every grid start."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from core import OUT, SCENES, array_record, record, sha
from hindsight import transition_metrics
from policy import PreparedMotor
from targets import probability
from verify_policy import panels


def run(path, tag, seed, offgrid):
    torch.set_num_threads(1)
    motor = PreparedMotor(path)
    dest = OUT / "singleton" / tag
    result = {}
    for panel, scenes in [
        ("grid", SCENES),
        ("continuous", panels(seed)["fresh_offgrid"][:offgrid]),
    ]:
        tic = time.monotonic()
        out = []
        steps = errors = 0
        sample = []
        xy = np.array([(s.purple, s.plunger) for s in scenes])
        t = probability("asymmetric-wave", *xy.T)
        for i, scene in enumerate(scenes):
            results = [
                motor.run(scene, p, seed + 17 * i + j) for j, p in enumerate((0.0, 1.0, t[i]))
            ]
            obs = [{"left": 0, "right": 1, "failure": -1}[r["outcome"]] for r in results]
            out.append(obs[:2])
            sample.append(obs[2])
            errors += sum(r["side_drawn"] != r["outcome"] for r in results)
            steps += sum(r["steps"] for r in results)
        o = np.array(out, np.int8)
        sample = np.array(sample, np.int8)
        array_record(dest / (panel + ".npz"), positions=xy, branches=o, sampled=sample, target=t)
        result[panel] = dict(
            exact=transition_metrics(o),
            target_exact=transition_metrics(o, t),
            steps=steps,
            episodes=3 * len(scenes),
            actual_row_batch_size=1,
            command_errors=errors,
            sampled_right=int((sample == 1).sum()),
            expected_right=float(t.sum()),
            seconds=time.monotonic() - tic,
        )
        print(tag, panel, result[panel]["exact"], flush=True)
    record(
        dest / "receipt.json",
        dict(path=str(path.resolve()), sha256=sha(path), seed=seed, panels=result),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=994207)
    p.add_argument("--offgrid", type=int, default=1024)
    run(**vars(p.parse_args()))
