"""Train the full-rollout delivery critic and evaluate four chunks at every A decision."""

import argparse
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import rollout
from plunger_bc.successors import DeliveryPolicy
from studies.handoff_steering.direct import ChunkScorer
from studies.handoff_steering.learned_comparison import (
    HASHES,
    TASKS,
    WEIGHTS,
    A,
    fit_chunks,
    run_panel,
    save_data,
)
from studies.handoff_steering.rollouts import sample_scenes

TRAIN_LAYOUTS = TEST_LAYOUTS = 4096
NATIVE_REPEATS = 32
TRAIN_LAYOUT_SEED, TRAIN_NOISE_SEED = 3078101, 3078102
TEST_LAYOUT_SEED, TEST_NOISE_SEED, REFERENCE_NOISE_SEED = 3078103, 3078104, 3078105
K = 4


def train(out, actor, successors):
    starts = sample_scenes(TRAIN_LAYOUTS, TRAIN_LAYOUT_SEED)
    bank = run_panel(actor, successors, starts, TRAIN_NOISE_SEED, collect=True)
    steps = bank["a_steps"]
    decisions = (steps + actor.chunk - 1) // actor.chunk
    np.testing.assert_array_equal(np.bincount(bank["episode"]), decisions)
    np.testing.assert_array_equal(bank["delivered"][bank["ending"] < 0], False)
    save_data(out / "training.npz", **bank)
    critic = fit_chunks(bank, bank["delivered"], len(starts))
    atomic(out / "critic.pt", lambda f: torch.save(critic.state_dict(), f))
    record(
        out / "training.json",
        dict(
            training_layouts=len(starts),
            layout_seed=TRAIN_LAYOUT_SEED,
            noise_seed=TRAIN_NOISE_SEED,
            fit_seed=731,
            updates=650,
            chunks=int(decisions.sum()),
            A_steps=int(steps.sum()),
            A_failures=int((bank["ending"] < 0).sum()),
            successor_runs=int((bank["successor_steps"] > 0).sum()),
            delivered=bank["delivered"].sum(axis=0).tolist(),
            actor_B_C_sha256=HASHES,
            critic_sha256=digest(out / "critic.pt"),
            bank_sha256=digest(out / "training.npz"),
        ),
    )


def load_critic(path):
    state = torch.load(path, map_location="cpu", weights_only=True)
    critic = ChunkScorer(torch.zeros(1, state["center"].numel()))
    critic.load_state_dict(state)
    return critic.eval()


def execute(out, actor, successors, starts):
    critic_hash = digest(out / "critic.pt")
    if critic_hash != read(out / "training.json")["critic_sha256"]:
        raise ValueError("Critic differs from its training record")
    critic = load_critic(out / "critic.pt")
    for name, task in (("unsteered", None), ("steered-B", 0), ("steered-C", 1)):
        k = 1 if task is None else K
        bank = run_panel(
            actor,
            successors,
            starts,
            TEST_NOISE_SEED,
            task=task,
            k=k,
            mode="every",
            scorer=critic,
            tasks=(0, 1) if task is None else (task,),
        )
        decisions = (bank["a_steps"] + actor.chunk - 1) // actor.chunk
        np.testing.assert_array_equal(bank["motor_draws"], k * decisions)
        save_data(
            out / f"{name}.npz",
            **bank,
            critic_sha256=critic_hash if k > 1 else "",
            actor_sha256=HASHES[0],
        )
        print(f"Completed {name} on {len(starts)} layouts", flush=True)


def reference(out, actor, starts):
    # Independent ordinary A executions from each of the exact same test layouts.
    endings = np.empty((len(starts), NATIVE_REPEATS), dtype=np.int8)
    for first in range(0, endings.size, 512):
        ids = np.arange(first, min(first + 512, endings.size))
        coords = starts[ids // NATIVE_REPEATS]
        endings.flat[ids] = rollout(actor, coords, first, noise_seed=REFERENCE_NOISE_SEED)[0]
        if ids[-1] % 16384 == 16383:
            print(f"Reference {ids[-1] + 1}/{endings.size}", flush=True)
    save_data(out / "native.npz", starts=starts, endings=endings, actor_sha256=HASHES[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("train", "execute", "reference", "report", "all"))
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    paths = (A, *(WEIGHTS / f"skill-{name}.zip" for name in TASKS))
    if tuple(digest(path) for path in paths) != HASHES:
        raise ValueError("Frozen actor or successor checksum differs from the selected weights")
    torch.set_num_threads(1)
    actor = load_policy(A)
    starts = sample_scenes(TEST_LAYOUTS, TEST_LAYOUT_SEED)
    if args.stage in ("train", "execute", "all"):
        successors = [DeliveryPolicy(path) for path in paths[1:]]
        if tuple(s.task for s in successors) != TASKS:
            raise ValueError("Unexpected successor order")
        if args.stage in ("train", "all"):
            train(out, actor, successors)
        if args.stage in ("execute", "all"):
            execute(out, actor, successors, starts)
    if args.stage in ("reference", "all"):
        reference(out, actor, starts)
    if args.stage in ("report", "all"):
        from studies.handoff_steering.fair_rollout_report import report

        report(out)


if __name__ == "__main__":
    main()
