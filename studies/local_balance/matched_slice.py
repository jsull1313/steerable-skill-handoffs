"""Fresh common-random-number comparison of all 14 surfaces and 3 widths at 60k BC."""

import argparse
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait

import numpy as np
import torch
from analyze import PPO
from core import OUT, array_record, evaluate, load_policy, metrics, record, sha, source
from filelock import FileLock
from precision import fixed_grid_interval
from sweep import sources

NATIVE = "s984011-lr0.001-u1024-tie1-rb1-ce1-n32-b0.015-constant-0.5-screen"


def model_path(method, name):
    if method == "source":
        return source(name)
    if method == "native":
        return OUT / "mixture" / NATIVE / name / "final.pt"
    variant = (
        "rarity-" + PPO if method == "rarity" else "conditional-entropy-" + PPO + "-compact512"
    )
    return OUT / "online" / variant / name / "u512.pt"


def run(spec):
    method, name, seed, reps = spec
    torch.set_num_threads(1)
    path = model_path(method, name)
    dest = OUT / "matched_slice" / f"s{seed}-n{reps}" / method / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            return
        digest = sha(path)
        tic = time.monotonic()
        o, steps = evaluate(load_policy(path), np.arange(960), reps, seed, return_steps=True)
        if sha(path) != digest:
            raise RuntimeError("Model changed during confirmation")
        array_record(dest / "outcomes.npz", outcomes=o)
        m = metrics(o)
        record(
            dest / "receipt.json",
            dict(
                method=method,
                name=name,
                path=str(path),
                sha256=digest,
                metrics=m,
                uncertainty=fixed_grid_interval(o),
                episodes=o.size,
                environment_steps=steps,
                seed=seed,
                seconds=time.monotonic() - tic,
            ),
        )
        print(method, name, m["success"], m["rmse"], flush=True)


def queue(seed, reps, workers):
    names = [n for n in sources("factorial") if n.endswith("-u60000")]
    pending = [(m, n, seed, reps) for n in names for m in ("source", "rarity", "entropy", "native")]
    folder = OUT / "matched_slice" / f"s{seed}-n{reps}"
    pending = [s for s in pending if not (folder / s[0] / s[1] / "receipt.json").is_file()]
    active = set()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        while pending or active:
            room = workers - len(active)
            if room:
                ready = [s for s in pending if model_path(s[0], s[1]).is_file()][:room]
                for s in ready:
                    pending.remove(s)
                    active.add(pool.submit(run, s))
            if active:
                done, active = wait(active, timeout=15, return_when=FIRST_COMPLETED)
                for f in done:
                    f.result()
            elif pending:
                time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=997701)
    p.add_argument("--reps", type=int, default=64)
    p.add_argument("--workers", type=int, default=2)
    queue(**vars(p.parse_args()))
