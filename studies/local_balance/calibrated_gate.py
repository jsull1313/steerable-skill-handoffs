"""Calibrate an imperfect two-branch motor on the native left/right/failure simplex."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from core import OUT, SCENES, array_record, evaluate, load_policy, metrics, record, sha
from filelock import FileLock
from targets import probability


def branch_mass(outcomes):
    # Jeffreys smoothing is used only in the calibration panel.
    counts = np.stack([(outcomes == v).sum(1) for v in [0, 1, -1]], axis=1)
    return (counts + 0.5) / (outcomes.shape[1] + 1.5)


def gated(target, b_left, b_right):
    desired = np.stack([1 - target, target, np.zeros_like(target)], 1)
    delta = b_right - b_left
    square = (delta**2).sum(1)
    joint = np.clip(
        np.divide(
            ((desired - b_left) * delta).sum(1), square, out=target.copy(), where=square > 1e-12
        ),
        0,
        1,
    )
    a = b_left[:, :2].sum(1)
    da = delta[:, :2].sum(1)
    den = delta[:, 1] - target * da
    raw = np.divide(target * a - b_left[:, 1], den, out=target.copy(), where=abs(den) > 1e-8)
    # If the desired conditional probability lies outside the attainable
    # interval, choose the closer endpoint; the inverse may reverse outside it.
    ql = b_left[:, 1] / a
    qr = b_right[:, 1] / b_right[:, :2].sum(1)
    feasible = (target >= np.minimum(ql, qr)) & (target <= np.maximum(ql, qr))
    endpoint = (abs(qr - target) < abs(ql - target)).astype(float)
    cond = np.where(feasible, np.clip(raw, 0, 1), endpoint)
    same = abs(qr - ql) < 1e-9
    cond[same] = joint[same]
    return {"naive": target, "conditional": cond, "joint": joint}, int(feasible.sum())


def run(spec):
    name, step, targets, seed, calreps, testreps = spec
    torch.set_num_threads(1)
    path = (
        OUT
        / "hindsight"
        / "transfer-stochastic-s916120-lr0.0003-n8-q4-r16-c916100"
        / name
        / f"u{step}.pt"
    )
    dest = OUT / "gate_calibration" / f"s{seed}-n{calreps}-test{testreps}" / name / f"u{step}"
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            return
        tic = time.monotonic()
        model = load_policy(path)
        ids = np.arange(960)
        branches = []
        cal_steps = 0
        for k, p in enumerate((0.0, 1.0)):
            o, d = evaluate(
                model, ids, calreps, seed + 13 * k, code_probability=p, return_steps=True
            )
            branches.append(branch_mass(o))
            cal_steps += d
            array_record(dest / f"branch{k}.npz", outcomes=o)
        xy = np.array([(s.purple, s.plunger) for s in SCENES])
        results = {}
        for name_t in targets:
            target = probability(name_t, *xy.T)
            gates, feasible = gated(target, *branches)
            measured = {}
            for kind, g in gates.items():
                # Common independent network noise and uniform scalar for the
                # reset coin provide a paired comparison between gate rules.
                o, d = evaluate(
                    model, ids, testreps, seed + 1009, code_probability=g, return_steps=True
                )
                array_record(
                    dest / f"{name_t}-{kind}.npz",
                    probabilities=g.reshape(30, 32),
                    target=target,
                    outcomes=o,
                )
                measured[kind] = dict(
                    metrics=metrics(o, target), episodes=o.size, environment_steps=d
                )
            results[name_t] = dict(calibration_feasible_cells=feasible, measurement=measured)
            print(
                name,
                step,
                name_t,
                [(k, round(m["metrics"]["joint_rmse"], 4)) for k, m in measured.items()],
                flush=True,
            )
        record(
            dest / "receipt.json",
            dict(
                name=name,
                path=str(path),
                sha256=sha(path),
                seed=seed,
                calibration_episodes=1920 * calreps,
                calibration_steps=cal_steps,
                seconds=time.monotonic() - tic,
                targets=results,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--names",
        nargs="+",
        default=["purple-side-split-w128-u240000", "wavy-boundary-w384-u240000"],
    )
    p.add_argument("--steps", type=int, nargs="+", default=[128, 2048])
    p.add_argument("--targets", nargs="+", default=["constant-0.5", "constant-0.9", "plunger-ramp"])
    p.add_argument("--seed", type=int, default=995401)
    p.add_argument("--cal", type=int, default=64)
    p.add_argument("--test", type=int, default=64)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                run, [(n, u, a.targets, a.seed, a.cal, a.test) for n in a.names for u in a.steps]
            )
        )
