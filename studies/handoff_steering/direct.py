"""Fit the direct full-rollout critic and evaluate one live choice per chain."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from plunger_bc.evaluation import episode_seed
from plunger_bc.files import digest as sha256
from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene
from plunger_bc.policy import load_policy
from plunger_bc.successors import DeliveryPolicy
from studies.handoff_steering.rollouts import can_steer, replay, sample_chunk, sample_scenes

TASKS = ("B", "C")
BUDGETS = (1, 2, 4, 8)


def deliver(env, task, policy):
    obs, info = env.begin_handoff(task)
    while not info["episode_done"]:
        obs, _, _, _, info = env.step(policy.act(obs))
    return info["success"], env.steps


def label_rollouts(bank, successors):
    successes = np.zeros((len(bank["ending"]), len(TASKS)), dtype=bool)
    steps = np.zeros_like(successes, dtype=int)
    with MirroredPlungerEnv(render_mode=None) as env:
        for row in range(len(successes)):
            if replay(env, bank, row):
                for col, task in enumerate(TASKS):
                    with deepcopy(env) as branch:
                        successes[row, col], steps[row, col] = deliver(
                            branch, task, successors[task]
                        )
    return successes, steps


def features(starts, obs, chunks):
    return torch.from_numpy(
        np.column_stack(
            (
                starts,
                obs,
                chunks.reshape(len(chunks), -1),
            )
        ).astype(np.float32)
    )


class ChunkScorer(nn.Module):
    """One output per requested delivery policy for the same candidate."""

    def __init__(self, x, tasks=2):
        super().__init__()
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0, unbiased=False).clamp_min(0.05))
        self.net = nn.Sequential(nn.Linear(x.shape[1], 64), nn.SiLU(), nn.Linear(64, tasks))

    def forward(self, x):
        return self.net((x - self.center) / self.scale)


def fit_scorer(bank, labels, seed):
    reached = bank["decision_step"] >= 0
    if not reached.any():
        raise ValueError("No trajectory reached the steering decision")
    x = features(
        bank["starts"][bank["scene_ids"][reached]],
        bank["decision_obs"][reached],
        bank["proposed_chunk"][reached],
    )
    torch.manual_seed(seed)
    scorer = ChunkScorer(x)
    optimizer = torch.optim.AdamW(scorer.parameters(), lr=0.002)
    y = torch.from_numpy(labels[reached].astype(np.float32))
    for _ in range(200):
        loss = nn.functional.binary_cross_entropy_with_logits(scorer(x), y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return scorer.eval()


@torch.inference_mode()
def evaluate_trial(actor, scorer, successor, layout, task, budget, seed):
    # Share the ordinary A stream across requests and budgets. Extra candidates
    # use a separate stream so unused proposals never change A's continuation.
    normal = torch.Generator().manual_seed(seed)
    extras = torch.Generator().manual_seed(seed ^ 0x5AFE)
    proposed = 0
    with MirroredPlungerEnv(render_mode=None) as env:
        obs, info = env.reset(options={"scene": MirroredScene(*layout)})
        descriptor = env.descriptor()[: actor.start_dim]
        while not info["episode_done"]:
            chunk = sample_chunk(actor, obs, descriptor, normal)
            if not proposed and can_steer(env):
                proposed = budget
                if budget > 1:
                    candidates = [chunk] + [
                        sample_chunk(actor, obs, descriptor, extras) for _ in range(budget - 1)
                    ]
                    x = features(
                        np.tile(layout, (budget, 1)),
                        np.tile(obs, (budget, 1)),
                        np.stack(candidates),
                    )
                    chunk = candidates[scorer(x)[:, TASKS.index(task)].argmax().item()]
            for action in chunk:
                obs, _, _, _, info = env.step(action)
                if info["episode_done"]:
                    break
        cleared, a_steps = info["success"], env.steps
        right = int(env.red_clear_side() == "right") if cleared else -1
        delivered, successor_steps = deliver(env, task, successor) if cleared else (False, 0)
        return cleared, delivered, right, a_steps, successor_steps, proposed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("bank", "skill_a", "skill_b", "skill_c", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--scenes", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--seed", type=int, default=91207)
    args = parser.parse_args()
    if args.output.exists() or min(args.scenes, args.repeats) < 1:
        parser.error("Use a fresh output directory and positive evaluation counts")
    torch.set_num_threads(1)
    with np.load(args.bank, allow_pickle=False) as source:
        bank = dict(source)
    if sha256(args.skill_a) != str(bank["checkpoint_sha256"]):
        parser.error("The A checkpoint must match the training rollouts")
    layouts = sample_scenes(args.scenes, args.seed)
    if (
        set(map(tuple, layouts)).intersection(map(tuple, bank["starts"]))
        or args.seed == bank["seed"]
    ):
        parser.error("Choose an evaluation seed independent of the training bank")
    successors = {
        task: DeliveryPolicy(path)
        for task, path in zip(TASKS, (args.skill_b, args.skill_c), strict=True)
    }
    if any(policy.task != task for task, policy in successors.items()):
        parser.error("Supply the B and C policies in that order")
    actor = load_policy(args.skill_a)
    args.output.mkdir(parents=True, exist_ok=False)
    labels, costs = label_rollouts(bank, successors)
    np.savez_compressed(
        args.output / "labels.npz",
        delivered=labels,
        successor_steps=costs,
        bank_sha256=sha256(args.bank),
        b_sha256=sha256(args.skill_b),
        c_sha256=sha256(args.skill_c),
    )
    scorer = fit_scorer(bank, labels, 1207)
    torch.save(scorer.state_dict(), args.output / "scorer.pt")
    rows = []
    for idx, layout in enumerate(layouts):
        for rep in range(args.repeats):
            seed = episode_seed(args.seed, idx, rep)
            for task in TASKS:
                for budget in BUDGETS:
                    result = evaluate_trial(
                        actor, scorer, successors[task], layout, task, budget, seed
                    )
                    rows.append((idx, rep, task, budget, *result))
    dtype = [
        ("layout", "i4"),
        ("repeat", "i4"),
        ("task", "U1"),
        ("budget", "i4"),
        ("cleared", "?"),
        ("delivered", "?"),
        ("right", "i1"),
        ("a_steps", "i4"),
        ("successor_steps", "i4"),
        ("proposed_at_decision", "i4"),
    ]
    np.savez_compressed(
        args.output / "evaluation.npz",
        layouts=layouts,
        seed=args.seed,
        trials=np.array(rows, dtype=dtype),
    )


if __name__ == "__main__":
    main()
