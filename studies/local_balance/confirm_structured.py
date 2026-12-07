"""Independent continuous-scene tests for every adapted source in a selected family."""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from core import OUT, array_record, record, rollout, sha
from hindsight import transition_metrics
from policy import PreparedMotor
from verify_policy import scalar_batch

from plunger_bc.environment import Scene


def positions(seed, n):
    rng = np.random.default_rng(seed)
    sign = rng.choice([-1.0, 1.0], size=n)
    y = rng.uniform(-0.93, 0.93, n)
    uniform = np.c_[sign * rng.uniform(0.32, 0.95, n), y]
    # Independently vary both coordinates near the two inner purple boundaries.
    tight = np.c_[
        rng.choice([-1.0, 1.0], size=n) * (0.32 + 0.04 * rng.random(n) ** 3),
        rng.uniform(-0.93, 0.93, n),
    ]
    return dict(uniform=uniform, tight=tight)


def test(spec):
    path, seed, n, scalar = spec
    torch.set_num_threads(1)
    family, variant, name = path.parts[-4:-1]
    dest = OUT / "continuous" / f"s{seed}-n{n}" / family / variant / name
    digest = sha(path)
    receipt = dest / "receipt.json"
    if receipt.exists() and json.loads(receipt.read_text())["sha256"] == digest:
        return
    motor = PreparedMotor(path)
    summary = {}
    for panel, xy in positions(seed, n).items():
        ss = [Scene(*row) for row in xy]
        out = []
        steps = 0
        for i in range(0, n, 128):
            part = ss[i : i + 128]
            codes = np.tile([-1, 1], len(part))
            b, d, *_ = rollout(
                motor.actor, part, 2, None, codes=codes, decoder=motor.decoder, stride=motor.stride
            )
            out.append(b)
            steps += int(d.sum())
        branches = np.concatenate(out)
        m = transition_metrics(branches)
        cross = None
        if scalar:
            limit = min(64, len(ss))
            subset = np.linspace(0, len(ss) - 1, limit, dtype=int)
            repeated = [ss[i] for i in np.repeat(subset, 2)]
            cross = scalar_batch(motor, repeated, np.tile([-1, 1], len(subset))).reshape(-1, 2)
            m["scalar_subset"] = transition_metrics(cross)
            m["scalar_differences"] = int((cross != branches[subset]).sum())
        array_record(dest / (panel + ".npz"), positions=xy, outcomes=branches)
        summary[panel] = dict(metrics=m, episodes=branches.size, environment_steps=steps)
    if sha(path) != digest:
        raise RuntimeError("Checkpoint changed during independent evaluation")
    record(dest / "receipt.json", dict(path=str(path), sha256=digest, seed=seed, panels=summary))
    print(name, [item["metrics"]["correct_pairs"] for item in summary.values()], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("family")
    p.add_argument("variant")
    p.add_argument("--seed", type=int, default=963017)
    p.add_argument("--n", type=int, default=1024)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--scalar", action="store_true")
    a = p.parse_args()
    paths = sorted(
        f
        for f in (OUT / a.family / a.variant).glob("*/best.pt")
        if (f.parent / "result.json").exists()
    )
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(test, [(x, a.seed, a.n, a.scalar) for x in paths]))
