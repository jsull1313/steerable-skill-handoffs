"""Fresh closed-loop starts for maps and an independent repeated-layout panel for scores."""

import numpy as np
import torch

from plunger_bc.files import atomic, digest, record
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import rollout, scores, summarize
from studies.atlas_bc.experts import right_probability
from studies.atlas_bc.study import uniform
from studies.atlas_bc.surfaces import plot
from studies.lowdata_bc.design import (
    LAYOUT_SEED,
    NOISE_SEED,
    REPEAT_SEED,
    REPEAT_STARTS,
    REPEATS,
    SURFACE_STARTS,
)


def outcomes(actor, xy, seed):
    result = np.empty(len(xy), np.int8)
    for lo in range(0, len(xy), 256):
        block = xy[lo : lo + 256]
        result[lo : lo + len(block)] = rollout(actor, block, lo, noise_seed=seed)[0]
    return result


def evaluate(
    checkpoint,
    bank,
    expert,
    n,
    rep,
    method,
    meta,
    *,
    surface_n=SURFACE_STARTS,
    repeat_n=REPEAT_STARTS,
    repeats=REPEATS,
):
    raw = torch.load(checkpoint, weights_only=True, map_location="cpu")
    step = raw["step"]
    actor = load_policy(checkpoint)
    out = checkpoint.parent / f"u{step}"
    xy = uniform(surface_n, LAYOUT_SEED)
    panel = uniform(repeat_n, REPEAT_SEED)
    train_starts = np.load(bank / "original/scene.npy")
    all_xy = np.concatenate((xy, panel, train_starts))
    assert len(np.unique(all_xy, axis=0)) == len(all_xy)
    single = outcomes(actor, xy, NOISE_SEED)
    o = outcomes(actor, np.repeat(panel, repeats, axis=0), NOISE_SEED + 1).reshape(
        repeat_n, repeats
    )
    atomic(
        out / "outcomes.npz",
        lambda f: np.savez_compressed(
            f, starts=xy, outcomes=single, repeated_starts=panel, repeated_outcomes=o
        ),
    )
    fitted = plot(
        out,
        expert,
        actor.cfg["hidden"],
        step,
        xy,
        single,
        variant=None if method == "plain" else meta["label"],
    )
    metrics = summarize(o, panel, right_probability(expert, *panel.T))
    metrics["J4"] = (metrics["B_available_4"] + metrics["C_available_4"]) / 2
    record(
        out / "metrics.json",
        dict(
            expert=expert,
            originals=n,
            replicate=rep,
            updates=step,
            method=method,
            **meta,
            architecture=raw["architecture"],
            parameters=raw["n_parameters"],
            width=actor.cfg["hidden"],
            checkpoint_sha256=digest(checkpoint),
            surface_trials=surface_n,
            surface_scores=scores(single),
            fits=fitted,
            repeated=metrics,
            repeats=repeats,
            total_trials=surface_n + repeat_n * repeats,
            target="expert" if method == "plain" else "fair",
            target_rms_pp=metrics[("expert" if method == "plain" else "fair") + "_rms_pp"],
        ),
    )
