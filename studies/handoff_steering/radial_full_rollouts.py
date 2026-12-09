"""Fit a delivery-conditioned critic to complete radial A-to-delivery rollouts."""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from plunger_bc import FourWayPlungerEnv, FourWayScene
from plunger_bc.files import atomic, digest, record
from plunger_bc.policy import load_policy
from studies.handoff_steering.direct import features
from studies.handoff_steering.learned_comparison import fit_chunks, save_data

TASKS = ("B", "C", "D")
DISKS = ("blue", "yellow", "purple")
TRAIN_SEED, TEST_SEED = 391200, 391300


def deliver(env, task):
    """Execute a fixed controller from the physical endpoint through delivery or timeout."""
    _, info = env.begin_handoff(task)
    disk = env.task_box[task]
    carrying = False
    blocked = False
    while not info["episode_done"]:
        error = -env.boxes[disk] if carrying else env.boxes[disk] - env.claw
        distance = np.linalg.norm(error)
        if blocked:
            action = (0, 0, 1)
        elif distance <= 1e-8:
            action = (0, 0, int(not carrying))
        else:
            action = (*np.clip(error / max(env.step_size, distance), -1, 1), int(carrying))
        _, _, _, _, info = env.step(action)
        carrying = env.holding == disk
        blocked |= carrying and info["movement_event"] in ("wall_blocked", "transport_blocked")
    return info["success"]


@torch.inference_mode()
def panel(actor, scene_args, starts, seed, *, requests=None, scorer=None, k=1):
    """Run A to completion and execute the requested successor from the live state."""
    if k > 1 and (scorer is None or requests is None):
        raise ValueError("Candidate ranking needs a critic and successor requests")
    n = len(starts)
    steps = np.zeros(n, dtype=int)
    draws = np.zeros(n, dtype=int)
    cleared = np.zeros(n, dtype=bool)
    delivered = np.zeros((n, len(TASKS)), dtype=bool)
    training_x, training_episode = [], []
    for first in range(0, n, 128):
        batch = starts[first : first + 128]
        envs = [FourWayPlungerEnv(hallways=3, render_mode=None) for _ in batch]
        observations = np.stack(
            [
                env.reset(options={"scene": FourWayScene(scene_args[0], tuple(xy), scene_args[1])})[
                    0
                ]
                for env, xy in zip(envs, batch, strict=True)
            ]
        )
        descriptors = np.stack([env.descriptor() for env in envs])
        generators = [
            [
                torch.Generator().manual_seed(seed + (first + i) * 8 + candidate)
                for i in range(len(batch))
            ]
            for candidate in range(k)
        ]
        live = np.arange(len(batch))
        while len(live):
            encoded = actor.encode(observations[live], descriptors[live])
            candidates = np.stack(
                [
                    actor.sample(encoded, generator=[stream[i] for i in live]).numpy()
                    for stream in generators
                ]
            )
            candidates[..., 2] = np.clip(candidates[..., 2], 0, 1)
            if requests is None:
                training_x.append(
                    features(descriptors[live], observations[live], candidates[0]).numpy()
                )
                training_episode.append(first + live)
            choices = np.zeros(len(live), dtype=int)
            if k > 1:
                task = requests[first + live]
                row = np.arange(len(live))
                scores = torch.stack(
                    [
                        scorer(features(descriptors[live], observations[live], chunk))[row, task]
                        for chunk in candidates
                    ]
                )
                choices = scores.argmax(dim=0).numpy()

            continuing = []
            for i, chunk in zip(live, candidates[choices, np.arange(len(live))], strict=True):
                env = envs[i]
                index = first + i
                draws[index] += k
                for action in chunk:
                    observations[i], _, done, truncated, info = env.step(action)
                    if done or truncated:
                        steps[index] = env.steps
                        cleared[index] = info["success"]
                        if info["success"]:
                            tasks = range(len(TASKS)) if requests is None else (requests[index],)
                            for col in tasks:
                                branch = deepcopy(env) if requests is None else env
                                delivered[index, col] = deliver(branch, TASKS[col])
                        break
                else:
                    continuing.append(i)
            live = np.asarray(continuing, dtype=int)
    np.testing.assert_array_equal(draws, k * ((steps + actor.chunk - 1) // actor.chunk))
    result = dict(
        starts=starts, cleared=cleared, delivered=delivered, a_steps=steps, motor_draws=draws
    )
    if requests is None:
        result.update(x=np.concatenate(training_x), episode=np.concatenate(training_episode))
    return result


def experiment(actor_path, out, n_train, n_test):
    meta = torch.load(actor_path, map_location="cpu", weights_only=True)
    actor = load_policy(actor_path)
    scene_args = (meta["distance"], meta["rotation"])
    actor_hash = digest(actor_path)
    train_xy = np.random.default_rng(TRAIN_SEED).uniform(-1, 1, size=(n_train, 2))
    test_xy = np.random.default_rng(TEST_SEED).uniform(-1, 1, size=(n_test, 2))
    bank = panel(actor, scene_args, train_xy, TRAIN_SEED + 1)
    save_data(out / "training.npz", **bank)
    scorer = fit_chunks(bank, bank["delivered"], n_train)
    atomic(out / "critic.pt", lambda file: torch.save(scorer.state_dict(), file))
    print("Trained on", len(bank["x"]), "chunks", flush=True)
    starts = np.repeat(test_xy, len(TASKS), axis=0)
    requests = np.tile(np.arange(len(TASKS)), len(test_xy))
    runs = {}
    for k in (1, 4):
        result = panel(
            actor, scene_args, starts, TEST_SEED + 1, requests=requests, scorer=scorer, k=k
        )
        actual = result["delivered"][np.arange(len(starts)), requests].reshape(len(test_xy), -1)
        save_data(out / f"k{k}.npz", **result, requests=requests, actual=actual)
        runs[k] = dict(success=actual, clear=result["cleared"], draws=result["motor_draws"])
        print(k, actual.sum(axis=0), actual.mean(), flush=True)

    paired = (runs[4]["success"].astype(float) - runs[1]["success"]).mean(axis=1)
    rng = np.random.default_rng(TEST_SEED + 2)
    boot = paired[rng.integers(len(paired), size=(5000, len(paired)))].mean(axis=1)
    record(
        out / "summary.json",
        dict(
            actor_sha256=actor_hash,
            actor_updates=meta["updates"],
            critic_sha256=digest(out / "critic.pt"),
            train_starts=n_train,
            train_chunks=len(bank["x"]),
            train_clears=int(bank["cleared"].sum()),
            train_deliveries=bank["delivered"].sum(axis=0).tolist(),
            train_seed=TRAIN_SEED,
            test_seed=TEST_SEED,
            test_starts=n_test,
            disks=list(DISKS),
            runs={
                str(k): dict(
                    deliveries=value["success"].sum(axis=0).tolist(),
                    rate=float(value["success"].mean()),
                    clearance=float(value["clear"].mean()),
                    draws=float(value["draws"].mean()),
                )
                for k, value in runs.items()
            },
            gain=float(paired.mean()),
            paired_layout_interval=np.quantile(boot, [0.025, 0.975]).tolist(),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--train-starts", type=int, default=4096)
    parser.add_argument("--test-starts", type=int, default=1024)
    args = parser.parse_args()
    if args.train_starts < 1 or args.test_starts < 1:
        parser.error("Panel sizes must be positive")
    torch.set_num_threads(1)
    experiment(args.actor, args.output, args.train_starts, args.test_starts)
