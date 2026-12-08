"""Evaluate the demonstration-based decision scorer on the C0 held-out branches."""

import sys

import numpy as np
import torch

from studies.atlas_bc import learned_decisions as decisions
from studies.commute.base import ROOT, paths, record, trial
from studies.commute.fork_fit import load, marginal


def run(seed):
    _, cache, _ = paths("adapt", seed)
    data = trial.bank(cache)
    episodes = np.flatnonzero(data["duration"] >= 4)
    ctx, moves, _, bounds = decisions._chunks(
        data["obs"], data["actions"], data["ends"], episodes, 4
    )
    labels = np.repeat(data["side"][episodes].astype(int), np.diff(bounds))
    before = decisions._fit(ctx, labels, 2)
    after = decisions._fit(np.column_stack((ctx, moves)), labels, 2)
    home = ROOT / "branches" / f"s{seed}"
    result = {}
    for split in ("test", "audit"):
        h, a = load(home / split, "learner")
        cut = h["cut"]
        idx = np.arange(len(cut))
        first = np.where((cut > 0)[:, None], h["prefix_obs"][:, 0], h["obs"])
        previous = h["prefix_act"][
            idx[:, None], np.maximum(cut[:, None] + np.arange(-4, 0), 0)
        ].reshape(-1, 8)
        previous[cut == 0] = 0
        context = np.repeat(np.column_stack((first, h["obs"], previous)), 3, axis=0)
        joint = np.column_stack((context, h["candidates"].reshape(-1, 8)))
        gains = []
        for j in (0, 1):
            y = np.full(len(context), j)
            gains.append(
                (
                    decisions._log_probability(after, joint, y)
                    - decisions._log_probability(before, context, y)
                ).reshape(-1, 3)
            )
        missing = np.stack([(h["peers"] != j).all(1) for j in (0, 1)], axis=1)
        ranks = (np.stack(gains, axis=-1) * missing[:, None, :]).sum(-1)
        jitter = np.random.default_rng(756).uniform(size=ranks.shape) * 1e-10
        selected = (ranks + jitter).argmax(1)
        executed = marginal(h["peers"], a["outcomes"])[idx, selected, 1::2].mean(1)
        trial.write_npz(
            home / "decision-control" / (split + ".npz"),
            selected=selected,
            ranks=ranks,
            executed_gain=executed,
        )
        result[split] = dict(selected_increment=float(executed.mean()), histories=len(idx))
    record(home / "decision-control/result.json", result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]))
