"""DAgger with paired executed-chunk controls on the same evolving learner roll-ins."""

import sys

import numpy as np
import torch

from plunger_bc.batched import MirroredBatch
from plunger_bc.environment import PlungerEnv
from plunger_bc.rollout_evaluation import rollout
from studies.atlas_bc.study import uniform
from studies.commute.base import (
    ROOT,
    TEACHER,
    initial,
    load_policy,
    paths,
    read,
    record,
    score,
    trial,
)
from studies.commute.learning import Chunks, Episodes, Learner


def run(
    seed,
    *,
    home=None,
    teacher_path=TEACHER,
    arms=("teacher", "executed"),
    evaluate=score,
    score_rounds=(0, 3),
):
    if home is None:
        home = ROOT / f"dagger/s{seed}"
    teacher = load_policy(teacher_path)
    start = initial("adapt", seed, early=True)
    base = Episodes.base(paths("adapt", seed))
    students = {a: Learner(start, seed) for a in arms}
    rows = {k: [] for k in ("obs", "start", "teacher", "executed", "mask")}
    budget = read(ROOT / f"online/adapt/s{seed}/budget.json")["steps"]
    rollin = load_policy(start)
    spent = 0
    logs = []
    for rnd in range(4):
        starts = uniform(32768, 2092100 + seed * 100 + rnd)
        noise = 305133 + seed * 100 + rnd
        gen = torch.Generator().manual_seed(noise + 300)
        for lo in range(0, len(starts), 64):
            xy = starts[lo : lo + 64]
            obs = np.empty((len(xy), PlungerEnv.max_steps, 33), np.float32)

            def observe(t, env, obs=obs):
                obs[:, t] = env.features()

            o, d, actions, _ = rollout(rollin, xy, lo, noise_seed=noise, on_action=observe)
            spent += int(d.sum())
            ends = np.r_[0, np.cumsum(d, dtype=int)]
            i, t = np.nonzero((np.arange(0, PlungerEnv.max_steps, 4)[None, :] < d[:, None]))
            t *= 4
            initial_state = (MirroredBatch(xy).raw() / 2)[i]
            target = ends[i, None] + t[:, None] + np.arange(4)
            mask = np.repeat(target < ends[i + 1, None], 2, axis=1)
            executed = actions[np.minimum(target, ends[i + 1, None] - 1)]
            with torch.no_grad():
                corrections = teacher.sample(
                    teacher.encode(obs[i, t], initial_state), generator=gen
                ).numpy()
            for key, values in zip(
                rows, (obs[i, t], initial_state, corrections, executed, mask), strict=True
            ):
                rows[key].append(values)
            if spent >= budget * (rnd + 1) // 4:
                break
        bank = {k: np.concatenate(v) for k, v in rows.items()}
        trial.write_npz(home / f"labels-{rnd}.npz", **bank)
        for arm, learner in students.items():
            torch.manual_seed(109321 + seed + 100 * rnd)
            chunks = Chunks(
                bank["obs"], bank["start"], bank[arm], bank["mask"], np.ones(len(bank["obs"]))
            )
            path = learner.update(base, chunks, 6250, home / arm, checkpoints=(256, 2500))
            if arm == "teacher":
                rollin = load_policy(path)
            if rnd in score_rounds:
                evaluate(home / arm / f"eval-{learner.steps}", path)
        logs.append(
            dict(round=rnd + 1, total_simulator_steps=spent, total_teacher_queries=len(bank["obs"]))
        )
    record(home / "result.json", logs)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]))
