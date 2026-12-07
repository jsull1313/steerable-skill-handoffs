"""Measure exact and sampled target tracking, including fits from target examples."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from core import OUT, SCENES, array_record, metrics, record, rollout, sha
from hindsight import branch_outcomes, transition_metrics
from policy import PreparedMotor
from targets import design, fit_gate, grids, probability, sigmoid
from verify_policy import panels


def draw(motor, scenes, target, repeats, rng):
    outcomes = []
    commands = []
    steps = 0
    for i in range(0, len(scenes), 16):
        s = scenes[i : i + 16]
        codes = np.where(rng.random((len(s), repeats)) < target[i : i + len(s), None], 1, -1)
        o, d, *_ = rollout(
            motor.actor,
            s,
            repeats,
            None,
            codes=codes.ravel(),
            decoder=motor.decoder,
            stride=motor.stride,
        )
        outcomes.append(o)
        commands.append(codes)
        steps += int(d.sum())
    return np.concatenate(outcomes), np.concatenate(commands), steps


def run(path, seed, repeats):
    torch.set_num_threads(1)
    motor = PreparedMotor(path)
    if (
        motor.decoder not in ("direct", "mean", "mirror", "mirror-compact", "mirror-minimal")
        or not motor.condition
    ):
        raise ValueError("Requires deterministic, conditionally controlled motor")
    rng = np.random.default_rng(seed)
    dest = OUT / "targets" / f"s{seed}"
    names = list(grids()) + [
        "constant-0.1",
        "constant-0.9",
        "constant-0.99",
        "asymmetric-wave",
        "continuous-ramp",
    ]
    summary = {}
    for panel, scenes in [("grid", SCENES), ("offgrid", panels(seed + 7)["fresh_offgrid"][:1024])]:
        xy = np.array([(s.purple, s.plunger) for s in scenes])
        branches = branch_outcomes(
            motor.actor, np.arange(len(scenes)), motor.decoder, scenes, motor.stride
        )
        selected_names = (
            names if panel == "grid" else ["asymmetric-wave", "continuous-ramp", "constant-0.9"]
        )
        for name in selected_names:
            tic = time.monotonic()
            target = probability(name, *xy.T)
            o, c, d = draw(motor, scenes, target, repeats, rng)
            item = dict(
                exact=transition_metrics(branches, target),
                sampled=metrics(o, target),
                target_mean=float(target.mean()),
                ordinary_episodes=o.size,
                ordinary_steps=d,
                empirical_rmse=float(np.sqrt(np.mean(((o == 1).mean(1) - target) ** 2))),
                expected_sampling_rmse=float(np.sqrt(np.mean(target * (1 - target)) / repeats)),
                command_errors=int((o != (c > 0)).sum()),
                seconds=time.monotonic() - tic,
            )
            summary[f"{panel}/{name}"] = item
            array_record(
                dest / panel / (name + ".npz"),
                xy=xy,
                target=target,
                outcomes=o,
                codes=c.astype(np.int8),
                branches=branches,
            )
            print(panel, name, item["command_errors"], item["empirical_rmse"], flush=True)
    xy = np.array([(s.purple, s.plunger) for s in SCENES])
    f = design(*xy.T)
    training = np.sort(rng.choice(960, 192, replace=False))
    test = np.setdiff1d(np.arange(960), training)
    gate_study = {}
    for name in [
        "asymmetric-wave",
        "continuous-ramp",
        "balanced-shuffle",
        "single-cell-checkerboard",
    ]:
        target = probability(name, *xy.T)
        for labels in [4, 16, 64]:
            counts = rng.binomial(labels, target[training])
            coef = fit_gate(f[training], counts, labels)
            pred = sigmoid(f @ coef)
            o, c, d = draw(motor, [SCENES[i] for i in test], pred[test], repeats, rng)
            key = f"{name}-n{labels}"
            gate_study[key] = dict(
                training_cells=len(training),
                examples=labels * len(training),
                held_cells=len(test),
                held_rmse=float(np.sqrt(np.mean((pred[test] - target[test]) ** 2))),
                held_mean_target=float(target[test].mean()),
                held_mean_fitted=float(pred[test].mean()),
                held_realized=metrics(o, target[test]),
                native_episodes=o.size,
                environment_steps=d,
                command_errors=int((o != (c > 0)).sum()),
            )
            array_record(
                dest / "learned" / (key + ".npz"),
                coefficients=coef,
                prediction=pred,
                target=target,
                train=training,
                test=test,
                counts=counts,
                outcomes=o,
                features=f,
            )
    record(
        dest / "receipt.json",
        dict(
            path=str(path.resolve()),
            sha256=sha(path),
            seed=seed,
            repeats=repeats,
            known_targets=summary,
            fitted_targets=gate_study,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("--seed", type=int, default=927300)
    p.add_argument("--repeats", type=int, default=64)
    run(**vars(p.parse_args()))
