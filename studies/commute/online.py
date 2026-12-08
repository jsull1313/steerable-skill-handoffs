"""N0–N2 step-matched online comparisons using one unconditioned actor."""

import sys

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from plunger_bc.rollout_evaluation import rollout
from studies.atlas_bc.study import uniform
from studies.commute.base import ROOT, TEACHER, initial, load_policy, paths, score, trial
from studies.commute.collect import collect
from studies.commute.learning import Episodes, Learner


def evidence(folders, rule):
    keys = ("scene", "obs", "actions", "episode_start", "duration", "side", "credit")
    d = {
        key: np.concatenate([np.load(f / "original" / (key + ".npy")) for f in folders])
        for key in keys
    }
    d["xy"] = d["scene"]
    d["ends"] = np.r_[0, np.cumsum(d["duration"], dtype=np.int64)]
    groups = trial.independent_groups(d["episode_start"])
    anchors, _ = trial.learned_anchors(d["obs"], d["actions"], d["ends"], d["side"], groups)
    if rule == "native":
        weights = np.ones(len(groups))
    else:
        weights, _ = trial.weights(d, groups, 60931)
        if rule == "credit":
            # An equal mixture of locally balanced BC and bounded unique-bucket denoising credit.
            w = d["credit"]
            if w.sum():
                weights = 0.5 * weights + 0.5 * w / w.sum()
    return Episodes(d, anchors, weights)


def location(case, seed):
    return ROOT / "online" / case / f"s{seed}"


def setup(case, seed):
    folder = location(case, seed)
    path = initial(case, seed)
    calibration = TEACHER if case == "adapt" else path
    actor = load_policy(calibration)
    starts = uniform(1920, 17234 + seed)
    steps = 0
    for lo in range(0, 1920, 64):
        xy = np.repeat(starts[lo : lo + 64], 4, axis=0)
        _, d, _, _ = rollout(actor, xy, lo * 4, noise_seed=93811 + seed)
        steps += int(d.sum())
    record(folder / "budget.json", dict(steps=steps, episodes=7680, source=digest(calibration)))
    collect(folder / "shared-r1", path, 87300 + 1000 * seed, step_limit=steps // 4)


def run(case, seed, arm):
    home = location(case, seed)
    folder = home / arm
    path = initial(case, seed)
    base = Episodes.base(paths(case, seed))
    learner = Learner(path, seed)
    budget = read(home / "budget.json")["steps"]
    banks = []
    spent = 0
    rules = {"native": "native", "credit": "credit"}
    one_shot = arm in ("oneshot", "original")
    reference_path = TEACHER if arm == "original" else path
    latest = path
    for rnd in range(4):
        if arm != "continue":
            # All arms using the round-zero learner share exactly the first groups.
            if rnd == 0 and arm != "original":
                bank = home / "shared-r1"
            else:
                bank = folder / f"collection-{rnd + 1}"
                collector = latest if arm in ("refresh", "credit", "native") else reference_path
                collect(
                    bank,
                    collector,
                    87300 + 1000 * seed + 100 * rnd,
                    step_limit=max(1, budget * (rnd + 1) // 4 - spent),
                )
            banks.append(bank)
            spent += read(bank / "collection.json")["simulator_steps"]
        if one_shot and rnd < 3:
            continue
        new = evidence(banks, rules.get(arm, "balance")) if banks else None
        latest = learner.update(
            base, new, 25000 if one_shot else 6250, folder, checkpoints=(256, 2500)
        )
        if rnd == 0 or rnd == 3:
            score(folder / f"eval-{learner.steps}", latest)
    for step in (256, 2500):
        score(folder / f"eval-{step}", folder / f"ema-{step}.pt")
    record(
        folder / "result.json",
        dict(
            case=case,
            arm=arm,
            seed=seed,
            steps=spent,
            limit=budget,
            policy=digest(latest),
            banks=[str(x) for x in banks],
            criterion="completed group batches",
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    stage, case, seed = sys.argv[1:4]
    if stage == "setup":
        setup(case, int(seed))
    else:
        run(case, int(seed), sys.argv[4])
