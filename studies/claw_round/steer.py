"""Frozen critic versus direct delivery and random selectors with common motor draws."""

import sys

import numpy as np
import torch

from plunger_bc.environment import PlungerEnv
from plunger_bc.files import digest, record
from plunger_bc.policy import load_policy
from studies.atlas_bc.study import uniform
from studies.atlas_bc.verified_trial import write_npz
from studies.claw_round.common import OUT, SOURCE, checkpoint, critic
from studies.handoff_steering.learned_comparison import run_panel
from studies.policy_adaptation.evaluation import steering_assets


def run(seed, student):
    path = (
        checkpoint("adapt", seed, 2500)
        if student == "source"
        else OUT / f"acquire/s{seed}/{student}/ema-25000.pt"
    )
    actor = load_policy(path)
    direct, successors = steering_assets(SOURCE)
    predict, critic_hash = critic(seed)
    folder = OUT / f"steering/s{seed}/{student}"
    starts = np.repeat(uniform(128, 9810456), 4, axis=0)
    random_choice = np.random.default_rng(979340).integers(4, size=len(starts))

    def select(xy, reset, obs, prev, cut, candidates, task, ids):
        history = np.column_stack((reset, obs, prev, np.full(len(xy), cut / PlungerEnv.max_steps)))
        probs = predict(history, candidates)
        target = (xy[:, 0] < 0).astype(int) ^ task
        return probs[np.arange(len(xy)), :, target].argmax(1)

    def random_selector(xy, reset, obs, prev, cut, candidates, task, ids):
        return random_choice[ids]

    results = {}
    for arm, k, selector in (
        ("ordinary", 1, None),
        ("random", 4, random_selector),
        ("direct", 4, None),
        ("critic", 4, select),
    ):
        for task in range(2):
            panel = run_panel(
                actor,
                successors,
                starts,
                9810457,
                task=task,
                k=k,
                mode="once",
                scorer=direct,
                selector=selector,
                tasks=(task,),
            )
            target = (starts[:, 0] < 0).astype(int) ^ task
            name = f"{arm}-{'BC'[task]}"
            write_npz(folder / (name + ".npz"), **panel)
            results[name] = dict(
                ending=float((panel["ending"] == target).mean()),
                delivery=float(panel["delivered"][:, task].mean()),
                clearance=float((panel["ending"] >= 0).mean()),
                reached=float((panel["first_tick"] >= 0).mean()),
            )
    record(
        folder / "result.json",
        dict(actor=digest(path), critic=critic_hash, starts=128, repeats=4, results=results),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]), sys.argv[2])
