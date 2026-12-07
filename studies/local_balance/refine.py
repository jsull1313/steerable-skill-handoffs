"""Weights-only PPO from the original clone or a direction-masked replay warm start."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import torch
from core import (
    DEV,
    OUT,
    SCENES,
    array_record,
    evaluate,
    load_policy,
    metrics,
    record,
    rollout,
    save_actor,
    sha,
    source,
)
from filelock import FileLock
from rarity import episode_rewards, leave_one_out, optimize


def memory_credit(outcomes, previous, mode, eta):
    # Counts from prior batches are independent of the current action noise.
    sides = previous[:, :2] + 1.0
    total = previous.sum(1, keepdims=True) + 3.0
    p = sides / total
    q = sides / sides.sum(1, keepdims=True)
    if mode == "ema-rarity":
        bonus = 0.5 / p
    elif mode == "ema-entropy":
        surprise = -np.log(q)
        bonus = (surprise - (q * surprise).sum(1, keepdims=True)) / p.sum(1, keepdims=True)
    else:
        # Negative squared error in q; subtract its conditional expectation
        # over successful outcomes to account for conditioning on success.
        d = (0.5 - q[:, 1:2]) * 2
        bonus = d * (np.array([[0.0, 1.0]]) - q[:, 1:2]) / p.sum(1, keepdims=True)
        if mode == "ema-tail":
            bonus *= 1 + 6 * (2 * q[:, 1:2] - 1) ** 2
    return np.where(outcomes >= 0, np.take_along_axis(bonus, outcomes.clip(min=0), 1) + eta, 0.0)


def run(spec):
    name, init, mode, lr, beta, epochs, end, seed = spec
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 71)
    path = (
        source(name)
        if init == "source"
        else OUT
        / "hindsight"
        / "transfer-masked-s916120-lr0.0003-n8-q4-r16-c916100"
        / name
        / "u2048.pt"
    )
    tag = f"{init}-{mode}-lr{lr:g}-b{beta:g}-e{epochs}-s{seed}-u{end}"
    dest = OUT / "refine" / tag / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").is_file():
            return
        actor = load_policy(path)
        prior = deepcopy(actor).requires_grad_(False)
        opt = torch.optim.Adam(actor.parameters(), lr=lr)
        tic = time.monotonic()
        history = []
        eta = 1.0
        training_seconds = 0.0
        episodes = environment_steps = 0
        selection_episodes = selection_steps = 0
        counts = np.zeros((960, 3))
        best = None
        if mode.startswith("ema-"):
            # Seed running counts from four native executions per cell.
            for i in range(0, 960, 32):
                o, d, *_ = rollout(actor, SCENES[i : i + 32], 4, gen)
                counts[i : i + len(o)] = np.stack([(o == j).sum(1) for j in (0, 1, -1)], 1)
                episodes += o.size
                environment_steps += int(d.sum())
        for step in range(end + 1):
            if step:
                start = time.monotonic()
                groups = 30 if mode.startswith("ema-") else 8
                n = 120 // groups
                refs = 0 if groups == 30 else 7
                cells = rng.choice(960, groups, replace=False)
                o, d, tape, _ = rollout(actor, [SCENES[j] for j in cells], n, gen, ppo_skip=refs)
                if refs:
                    reward = episode_rewards(o, refs, mode, eta)
                else:
                    reward = memory_credit(o, counts[cells], mode, eta)
                    counts[cells] = 0.8 * counts[cells] + np.stack(
                        [(o == j).sum(1) for j in (0, 1, -1)], 1
                    )
                advantage = np.pad(leave_one_out(reward), ((0, 0), (refs, 0)))
                optimize(
                    actor,
                    prior,
                    opt,
                    tape,
                    torch.tensor(advantage.flatten(), dtype=torch.float32),
                    reward.size,
                    beta,
                    epochs,
                    gen,
                )
                eta = max(0.0, eta + 0.5 * (0.995 - (o >= 0).mean()))
                episodes += o.size
                environment_steps += int(d.sum())
                training_seconds += time.monotonic() - start
            if step not in {0, 16, 64, 128, 256, 512, 1024, 1536, 2048, 4096, 8192, end}:
                continue
            o, d = evaluate(actor, DEV, 64, 937711, return_steps=True)
            m = metrics(o)
            selection_episodes += o.size
            selection_steps += d
            score = (max(0, 0.99 - m["success"]) * 20 + m["joint_rmse"], step)
            if best is None or score < best:
                best = score
                save_actor(dest / "selected.pt", actor)
            row = dict(
                step=step,
                episodes=episodes,
                environment_steps=environment_steps,
                selection_episodes=selection_episodes,
                selection_steps=selection_steps,
                training_seconds=training_seconds,
                seconds=time.monotonic() - tic,
                metrics=m,
            )
            history.append(row)
            record(dest / "progress.json", history)
            print(name, init, mode, step, round(m["success"], 4), round(m["rmse"], 4), flush=True)
        save_actor(dest / "final.pt", actor)
        confirmation = {}
        for label in ("final", "selected"):
            o, d = evaluate(
                load_policy(dest / (label + ".pt")), np.arange(960), 64, 937719, return_steps=True
            )
            array_record(dest / (label + "-grid.npz"), outcomes=o)
            confirmation[label] = dict(metrics=metrics(o), episodes=o.size, environment_steps=d)
        record(
            dest / "result.json",
            dict(
                name=name,
                init=init,
                source=str(path),
                source_hash=sha(path),
                mode=mode,
                lr=lr,
                beta=beta,
                epochs=epochs,
                seed=seed,
                selected_step=best[1],
                seconds=time.monotonic() - tic,
                history=history,
                confirmation=confirmation,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+", required=True)
    p.add_argument("--init", choices=["source", "masked"], default="masked")
    p.add_argument(
        "--mode",
        choices=[
            "rarity",
            "conditional-entropy",
            "ema-rarity",
            "ema-entropy",
            "ema-quadratic",
            "ema-tail",
        ],
        default="ema-rarity",
    )
    p.add_argument("--lr", type=float, default=0.00015)
    p.add_argument("--beta", type=float, default=0.002)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--end", type=int, default=1536)
    p.add_argument("--seed", type=int, default=937701)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                run, [(n, a.init, a.mode, a.lr, a.beta, a.epochs, a.end, a.seed) for n in a.names]
            )
        )
