"""Frozen mirrored A with direct chain labels and successor initiation-value supervision."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from torch import nn

from plunger_bc.files import atomic
from plunger_bc.files import digest as sha256
from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene
from plunger_bc.policy import load_policy
from plunger_bc.successors import DeliveryPolicy
from studies.handoff_steering.direct import ChunkScorer, features
from studies.handoff_steering.rollouts import can_steer, sample_scenes

A = Path("models/clearance-fair.pt")
WEIGHTS = Path("studies/successors/skills")
TASKS = ("B", "C")
HASHES = (
    "fcda02afe6a5a9586ed7fa4ee369897c316c3719da9e497aaa2149dfdbb4b401",
    "a0b8a410de554950d34aa0f82f529819d5aa0b6e120c48497052e3032c548ae7",
    "805d3d4a3be1e5b2091d89acfc2f6888856aa4d9ce3bd6e8629e22a9c514b0ce",
)
BATCH = 64
TEST_LAYOUTS = 192
REPEATS = 2
BUDGETS = (1, 2, 4, 8)
TRAIN_SEED, EXTRA_SEED, TEST_SEED = 306701, 306702, 306703


def save_data(path, **arrays):
    atomic(path, lambda stream: np.savez_compressed(stream, **arrays))


def load_data(path):
    with np.load(path, allow_pickle=False) as bank:
        return dict(bank)


@torch.inference_mode()
def measure_successors(envs, successors, tasks):
    success = np.zeros((len(envs), 2), dtype=bool)
    steps = np.zeros_like(success, dtype=np.int16)
    for col in tasks:
        rows = [i for i, e in enumerate(envs) if e.success()]
        branches = [copy.deepcopy(envs[i]) for i in rows]
        obs = [e.begin_handoff(TASKS[col])[0] for e in branches]
        active = np.arange(len(rows))
        while len(active):
            actions = successors[col].act(np.stack([obs[i] for i in active]))
            pending = []
            for i, action in zip(active, actions, strict=True):
                obs[i], _, done, _, info = branches[i].step(action)
                if done:
                    success[rows[i], col] = info["success"]
                    steps[rows[i], col] = branches[i].steps
                else:
                    pending.append(i)
            active = pending
        for branch in branches:
            branch.close()
    return success, steps


def innovation(seed, offset, tick, candidate):
    # Each candidate's full batch gets its own stream independent of rankings and K.
    sequence = np.random.SeedSequence([seed, offset, tick, candidate])
    key = int(sequence.generate_state(1, dtype=np.uint64)[0])
    return torch.Generator().manual_seed(key)


@torch.inference_mode()
def run_batch(
    actor,
    successors,
    starts,
    seed,
    offset,
    task=None,
    k=1,
    mode="ordinary",
    scorer=None,
    forced=None,
    collect=False,
    tasks=(0, 1),
    future_seed=None,
    selector=None,
):
    envs = [MirroredPlungerEnv(render_mode=None) for _ in starts]
    obs = np.stack(
        [
            e.reset(options={"scene": MirroredScene(*xy)})[0]
            for e, xy in zip(envs, starts, strict=True)
        ]
    )
    reset = np.stack([e.descriptor() for e in envs])
    n = len(envs)
    alive = np.ones(n, bool)
    first = np.full(n, -1, dtype=np.int16)
    draws = np.zeros(n, dtype=np.int16)
    previous_action = np.zeros((n, 2), dtype=np.float32)
    logs, ids, first_flags = [], [], []
    for tick in range(MirroredPlungerEnv.max_steps // actor.chunk):
        if not alive.any():
            break
        encoded = actor.encode(obs, reset)
        chunk = actor.sample(encoded, generator=innovation(seed, offset, tick, 0)).numpy()
        if future_seed is not None:
            past = (first >= 0) & (first < tick)
            alternative = actor.sample(encoded, generator=innovation(future_seed, offset, tick, 0))
            chunk[past] = alternative.numpy()[past]
        new = alive & (first == -1) & np.array([can_steer(env) for env in envs])
        first[new] = tick
        select = alive if mode == "every" else new
        if collect:
            ids.append(np.flatnonzero(alive) + offset)
            logs.append(features(starts[alive], obs[alive], chunk[alive]).numpy())
            first_flags.append(new[alive])
        if k > 1 and select.any():
            candidates = np.stack(
                [chunk]
                + [
                    actor.sample(encoded, generator=innovation(seed, offset, tick, j)).numpy()
                    for j in range(1, k)
                ],
                axis=1,
            )
            rows = np.flatnonzero(select)
            if selector is not None:
                choice = selector(
                    starts[rows],
                    reset[rows],
                    obs[rows],
                    previous_action[rows],
                    tick * actor.chunk,
                    candidates[rows],
                    task,
                    offset + rows,
                )
            elif forced is None:
                x = features(
                    np.repeat(starts[rows], k, axis=0),
                    np.repeat(obs[rows], k, axis=0),
                    candidates[rows].reshape(-1, actor.chunk, 2),
                )
                choice = scorer(x)[:, task].reshape(len(rows), k).argmax(1).numpy()
            else:
                choice = np.full(len(rows), forced)
            chunk = chunk.copy()
            chunk[rows] = candidates[rows, choice]
            draws[rows] += k - 1
        draws[alive] += 1
        if selector is not None:
            previous_action[alive] = chunk[alive, -1]
        for row in np.flatnonzero(alive):
            for action in chunk[row]:
                obs[row], _, done, _, _ = envs[row].step(action)
                if done:
                    alive[row] = False
                    break
    assert not alive.any()
    ending = np.array([int(e.red_clear_side() == "right") if e.success() else -1 for e in envs])
    delivered, costs = measure_successors(envs, successors, tasks)
    data = dict(
        starts=starts,
        endpoint=obs,
        ending=ending,
        delivered=delivered,
        successor_steps=costs,
        first_tick=first,
        motor_draws=draws,
        a_steps=np.array([e.steps for e in envs]),
    )
    if collect:
        data.update(
            x=np.concatenate(logs), episode=np.concatenate(ids), first=np.concatenate(first_flags)
        )
    for env in envs:
        env.close()
    return data


def run_panel(actor, successors, starts, seed, **kwargs):
    chunks = [
        run_batch(actor, successors, starts[i : i + BATCH], seed, i, **kwargs)
        for i in range(0, len(starts), BATCH)
    ]
    return {key: np.concatenate([chunk[key] for chunk in chunks]) for key in chunks[0]}


def fit(x, y, seed, weights=None, *, checkpoints=(), on_checkpoint=None, updates=650):
    torch.manual_seed(seed)
    x, y = torch.as_tensor(x), torch.as_tensor(y, dtype=torch.float32)
    model = ChunkScorer(x, tasks=y.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.003)
    gen = torch.Generator().manual_seed(seed + 1)
    if on_checkpoint is not None and 0 in checkpoints:
        on_checkpoint(0, model)
    for step in range(1, updates + 1):
        if weights is None:
            ids = torch.randint(len(x), (256,), generator=gen)
        else:
            ids = torch.multinomial(weights, 256, replacement=True, generator=gen)
        loss = nn.functional.binary_cross_entropy_with_logits(model(x[ids]), y[ids])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if on_checkpoint is not None and step in checkpoints:
            on_checkpoint(step, model)
    return model.eval()


def fit_chunks(data, targets, take):
    ids = data["episode"]
    rows = ids < take
    counts = np.bincount(ids[rows], minlength=take)
    weights = torch.tensor(1 / counts[ids[rows]], dtype=torch.float32)
    return fit(data["x"][rows], targets[ids[rows]], 731, weights)


def evaluate(actor, successors, out, name, model, mode, budgets):
    layouts = np.repeat(sample_scenes(TEST_LAYOUTS, TEST_SEED), REPEATS, axis=0)
    for k in budgets:
        for task in range(2):
            dest = out / f"{name}-{mode}-k{k}-{TASKS[task]}.npz"
            if dest.exists():
                continue
            bank = run_panel(
                actor,
                successors,
                layouts,
                TEST_SEED,
                task=task,
                k=k,
                mode=mode,
                scorer=model,
                tasks=(task,),
            )
            save_data(dest, **bank)
            print(dest.stem, bank["delivered"][:, task].mean(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["direct", "proposal", "oracle"])
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    paths = (A, *(WEIGHTS / f"skill-{task}.zip" for task in TASKS))
    assert tuple(sha256(p) for p in paths) == HASHES
    torch.set_num_threads(1)
    actor = load_policy(A)
    assert (actor.obs_dim, actor.start_dim, actor.chunk) == (33, 30, 4)
    successors = [DeliveryPolicy(p) for p in paths[1:]]
    assert tuple(s.task for s in successors) == TASKS
    train_path = out / "labeled-training.npz"
    if args.stage == "direct":
        if not train_path.exists():
            bank = run_panel(
                actor, successors, sample_scenes(1024, TRAIN_SEED), TRAIN_SEED, collect=True
            )
            save_data(train_path, **bank)
        train = load_data(train_path)
        assert (train["first_tick"] >= 0).mean() > 0.95
        evaluate(actor, successors, out, "unsteered", None, "ordinary", [1])
        for n in (1024, 64):
            model = fit_chunks(train, train["delivered"], n)
            torch.save(model.state_dict(), out / f"direct-{n}.pt")
            if n == 1024:
                evaluate(actor, successors, out, "direct-1024", model, "once", BUDGETS[1:])
            evaluate(
                actor,
                successors,
                out,
                f"direct-{n}",
                model,
                "every",
                BUDGETS[1:] if n == 1024 else [4],
            )
    elif args.stage == "proposal":
        train = load_data(train_path)
        extra_path = out / "a-only-training.npz"
        if not extra_path.exists():
            extra = run_panel(
                actor,
                successors,
                sample_scenes(2048, EXTRA_SEED),
                EXTRA_SEED,
                collect=True,
                tasks=(),
            )
            save_data(extra_path, **extra)
        extra = load_data(extra_path)
        for n in (1024, 64):
            clear = train["ending"][:n] >= 0
            classifier = fit(train["endpoint"][:n][clear], train["delivered"][:n][clear], 732)
            torch.save(classifier.state_dict(), out / f"endpoint-{n}.pt")
            # Predict targets on independent A-only trajectories; a failed A is a failed chain.
            with torch.inference_mode():
                targets = classifier(torch.from_numpy(extra["endpoint"])).sigmoid().numpy()
            targets[extra["ending"] < 0] = 0
            model = fit_chunks(extra, targets, len(targets))
            torch.save(model.state_dict(), out / f"proposal-{n}.pt")
            if n == 1024:
                evaluate(actor, successors, out, "proposal-1024", model, "once", BUDGETS[1:])
            evaluate(
                actor,
                successors,
                out,
                f"proposal-{n}",
                model,
                "every",
                BUDGETS[1:] if n == 1024 else [4],
            )
    else:
        starts = np.repeat(sample_scenes(TEST_LAYOUTS, TEST_SEED), REPEATS, axis=0)
        for j in range(8):
            for kind in ("branch", "simulation", "whole"):
                dest = out / f"{kind}-{j}.npz"
                if dest.exists():
                    continue
                if kind == "whole":
                    bank = run_panel(actor, successors, starts, TEST_SEED + 1000 * j)
                else:
                    bank = run_panel(
                        actor,
                        successors,
                        starts,
                        TEST_SEED,
                        k=j + 1,
                        mode="once",
                        forced=j,
                        future_seed=TEST_SEED + 801 if kind == "simulation" else None,
                    )
                save_data(dest, **bank)
            print("Completed candidate", j, flush=True)


if __name__ == "__main__":
    main()
