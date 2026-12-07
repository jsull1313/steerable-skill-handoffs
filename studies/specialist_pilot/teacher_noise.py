"""Local paired test of removing only the last reverse-step noise from teaching rollouts."""

import argparse

import numpy as np
import torch
from design import record
from pilot import QUOTA, ROOT, STUDENT_STEPS, npz, panels, run_fit
from rollouts import evaluate, generate
from summarize import metrics

from plunger_bc.environment import Scene

BANKS = {"original": "synthetic", "final_mean": "synthetic_final_mean", "expert": "expert_subset"}
BANKS["mixed"] = "mixed_expert_teacher"
SEEDS = (0, 1, 2)


def name_for(source, seed):
    if seed == 0 and source in ("original", "expert"):
        return {"original": "student", "expert": "expert_student"}[source]
    return f"teacher_noise_{source}_s{seed}"


def evaluation_panels():
    _, grid, held = panels()
    rng = np.random.default_rng(702916)
    fresh = [
        Scene(float(rng.uniform(0.32, 0.95) * rng.choice([-1, 1])), float(rng.uniform(-0.93, 0.93)))
        for _ in range(64)
    ]
    return [("grid", grid, 2000000), ("heldout", held, 3000000), ("fresh", fresh, 4000000)]


def mix_demonstrations():
    rng = np.random.default_rng(721064)
    sources = []
    for label in ("original", "expert"):
        with np.load(ROOT / f"{BANKS[label]}.npz") as data:
            sources.append(
                {k: data[k] for k in ("obs", "actions", "ends", "cell", "side", "starts")}
            )
    for k in ("cell", "side", "starts"):
        np.testing.assert_array_equal(sources[0][k], sources[1][k])
    obs, acts, provenance = [], [], []
    cells, sides = sources[0]["cell"], sources[0]["side"]
    for cell in range(len(sources[0]["starts"])):
        for side in (0, 1):
            pool = np.flatnonzero((cells == cell) & (sides == side))
            assert len(pool) == QUOTA
            for source_id, data in enumerate(sources):
                for ep in rng.choice(pool, QUOTA // 2, replace=False):
                    start, stop = data["ends"][ep : ep + 2]
                    obs.append(data["obs"][start:stop])
                    acts.append(data["actions"][start:stop])
                    provenance.append((source_id, ep))
    npz(
        ROOT / f"{BANKS['mixed']}.npz",
        starts=sources[0]["starts"],
        cell=cells,
        side=sides,
        obs=np.concatenate(obs),
        actions=np.concatenate(acts),
        ends=np.r_[0, np.cumsum([len(a) for a in acts])],
        source_and_episode=np.array(provenance),
    )
    record(
        ROOT / "teacher-mix-design.json",
        dict(
            selection_seed=721064,
            expert_per_side=16,
            original_teacher_per_side=16,
            student_seeds=list(SEEDS),
            updates=STUDENT_STEPS[-1],
            comparison="Follow-up after observing reduced final noise did not improve training-start RMS.",
        ),
    )


def run(source, seed):
    name = name_for(source, seed)
    if name not in ("student", "expert_student"):
        run_fit(name, bank=BANKS[source], seed=seed)
    missing = [p for p in evaluation_panels() if not (ROOT / f"eval-{name}-{p[0]}.npz").exists()]
    if missing:
        evaluate(name, scene_panels=missing)


def report():
    result = {}
    for source, bank in BANKS.items():
        with np.load(ROOT / f"{bank}.npz") as data:
            obs, action = data["obs"], data["actions"]
            holding, idle, picking = obs[:, 9] > 0.5, obs[:, 19] > 0.5, obs[:, 22] > 0.5
            command = np.abs(action[picking & ~idle & ~holding, 0])
            counts = np.bincount(2 * data["cell"] + data["side"], minlength=128)
            assert counts.shape == (128,) and np.all(counts == 32)
        result[source] = dict(mean_abs_pickup_command=float(command.mean()), panels={})
        for panel, _, _ in evaluation_panels():
            scores = []
            for seed in SEEDS:
                with np.load(ROOT / f"eval-{name_for(source, seed)}-{panel}.npz") as f:
                    outcomes = f["outcomes"]
                assert outcomes.shape == (64, 1024) and np.isin(outcomes, (-1, 0, 1)).all()
                s = metrics((outcomes == 0).sum(1), (outcomes == 1).sum(1), 1024, 0.5)
                scores.append(dict(seed=seed, **s))
            result[source]["panels"][panel] = scores
    record(ROOT / "teacher-noise-results.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=["generate", "mix", "report", *BANKS])
    parser.add_argument("--seed", type=int, choices=SEEDS, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.task == "generate":
        record(
            ROOT / "teacher-noise-design.json",
            dict(
                student_seeds=list(SEEDS),
                bank_by_source=BANKS,
                updates=STUDENT_STEPS[-1],
                teacher_std_override={"final_mean": {"reverse_step_0": 0}},
                fresh_panel=[[s.purple, s.plunger] for s in evaluation_panels()[-1][1]],
                primary="Noise-corrected per-start RMS, paired by student seed, on the fresh panel",
                secondary="Placement success and RMS on the pilot panels",
            ),
        )
        generate(omit_last_noise=True)
    elif args.task == "mix":
        mix_demonstrations()
    elif args.task == "report":
        report()
    else:
        run(args.task, args.seed)
