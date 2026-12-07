"""Train an ordinary side-masked diffusion motor toward a prescribed outcome surface."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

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
    save_actor,
    sha,
    source,
)
from filelock import FileLock
from hindsight import Corpus
from losses import diffusion_loss
from precision import fixed_grid_interval
from replay import collect, read_plans
from targets import probability


def run(spec):
    name, target_name, seed, end, rate = spec
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dest = OUT / "native_targets" / f"s{seed}-u{end}-lr{rate:g}" / name / target_name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").is_file():
            return
        d = collect(name, 916100, 8, 4, 16, "all")
        tic = time.monotonic()
        pool = Corpus(read_plans(d / "transfer.npz"))
        target = probability(target_name, *np.array([(s.purple, s.plunger) for s in SCENES]).T)
        mass = np.stack([1 - target, target], axis=1)
        keys = pool.cell * 2 + pool.side
        counts = np.bincount(keys, minlength=1920).reshape(960, 2)
        support = (mass * (counts > 0)).sum(1)
        usable = support[pool.cell] > 0
        weights = np.zeros(len(keys))
        weights[usable] = mass[pool.cell[usable], pool.side[usable]] / (
            counts[pool.cell[usable], pool.side[usable]] * support[pool.cell[usable]]
        )
        pool.cdf = (weights / weights.sum()).cumsum()
        pool.cdf[-1] = 1
        actor = load_policy(source(name))
        opt = torch.optim.Adam(actor.parameters(), lr=rate)
        best = None
        history = []
        selection_episodes = steps = 0
        for update in range(end + 1):
            if update:
                encoded, actions, mask = pool.batch(actor, rng, 256, False)
                loss = diffusion_loss(actor, encoded, actions, mask, "mse")
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            if update not in {0, 128, 512, 1024, 2048, 4096, 8192, 16384, end}:
                continue
            o, duration = evaluate(actor, DEV, 64, 975711, return_steps=True)
            m = metrics(o, target[DEV])
            selection_episodes += o.size
            steps += duration
            score = (20 * max(0.0, 0.99 - m["success"]) + m["joint_rmse"], update)
            if best is None or score < best:
                best = score
                save_actor(dest / "selected.pt", actor)
            history.append(
                dict(
                    update=update,
                    selection_episodes=selection_episodes,
                    selection_steps=steps,
                    seconds=time.monotonic() - tic,
                    metrics=m,
                )
            )
        o, eval_steps = evaluate(
            load_policy(dest / "selected.pt"), np.arange(960), 128, 975719, return_steps=True
        )
        array_record(dest / "grid.npz", outcomes=o, target=target)
        record(
            dest / "result.json",
            dict(
                name=name,
                target=target_name,
                seed=seed,
                lr=rate,
                source_hash=sha(source(name)),
                data=str(d),
                reconstruction_episodes=len(pool.cell),
                reconstruction_steps=int(pool.duration.sum()),
                cells_with_full_target_support=int(np.isclose(support, 1).sum()),
                selected_step=best[1],
                history=history,
                measurement_episodes=o.size,
                environment_steps=eval_steps,
                seconds=time.monotonic() - tic,
                metrics=metrics(o, target),
                uncertainty=fixed_grid_interval(o, target),
            ),
        )
        print(name, target_name, best, metrics(o, target)["rmse"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "--names", nargs="+", default=["purple-side-split-w128-u240000", "plunger-ramp-w128-u60000"]
    )
    p.add_argument(
        "--targets",
        nargs="+",
        default=[
            "constant-0.1",
            "constant-0.5",
            "constant-0.9",
            "plunger-ramp",
            "asymmetric-wave",
            "single-cell-checkerboard",
        ],
    )
    p.add_argument("--seed", type=int, default=975701)
    p.add_argument("--end", type=int, default=8192)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run, [(n, t, a.seed, a.end, a.lr) for t in a.targets for n in a.names]))
