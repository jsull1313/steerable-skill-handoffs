"""Fresh matched 960-start panels for stochastic methods with finite-rollout uncertainty."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from core import OUT, array_record, evaluate, load_policy, metrics, record, sha, source
from filelock import FileLock
from sweep import sources


def path_for(name, method):
    if method == "source":
        return source(name), False
    if method in ("masked", "stochastic"):
        return (
            OUT
            / "hindsight"
            / f"transfer-{method}-s916120-lr0.0003-n8-q4-r16-c916100"
            / name
            / "u2048.pt",
            method == "stochastic",
        )
    mode, step = method.rsplit("@", 1)
    variant = f"{mode}-s916010-lr8e-05-e4-b0.015"
    if mode in ("useful-variance", "waiting", "worst-side", "pooled-rarity") or mode.startswith(
        "annealed-rarity-"
    ):
        variant += f"-compact{step}"
    return OUT / "online" / variant / name / f"u{step}.pt", False


def conditional_ci(o, target=0.5):
    # Divide independent repetitions into disjoint blocks, keeping all
    # 960 fixed scenes in every block. Student-t interval across block means.
    # At 128 samples this also tests whether a small corrected RMSE is resolved.
    blocks = np.array_split(o, 8, axis=1)
    mse = np.array([metrics(b, target)["corrected_mse"] for b in blocks], float)
    success = np.array([(b >= 0).mean() for b in blocks])
    out = {}
    for tag, s in [("corrected_mse", mse), ("success", success)]:
        half = 2.364624251 * s.std(ddof=1) / np.sqrt(len(s))
        out[tag] = [float(s.mean() - half), float(s.mean() + half)]
    return out


def task(spec):
    name, method, seed, reps = spec
    torch.set_num_threads(1)
    ck, code = path_for(name, method)
    if not ck.is_file():
        return (name, method, "pending")
    dest = OUT / "confirmation" / f"s{seed}-n{reps}" / method / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            return (name, method, "existing")
        tic = time.monotonic()
        o, d = evaluate(
            load_policy(ck),
            np.arange(960),
            reps,
            seed,
            code_probability=0.5 if code else None,
            return_steps=True,
        )
        m = metrics(o)
        array_record(dest / "outcomes.npz", outcomes=o)
        record(
            dest / "receipt.json",
            dict(
                name=name,
                method=method,
                path=str(ck),
                sha256=sha(ck),
                seed=seed,
                episodes=o.size,
                environment_steps=d,
                seconds=time.monotonic() - tic,
                uncertainty=conditional_ci(o),
                metrics=m,
            ),
        )
        print(name, method, m["success"], m["rmse"], flush=True)
        return (name, method, "ok")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument(
        "--methods",
        nargs="+",
        default=[
            "source",
            "rarity@128",
            "rarity@1536",
            "conditional-entropy@1536",
            "exact@1536",
            "crossfit@1536",
            "masked",
            "stochastic",
        ],
    )
    p.add_argument("--seed", type=int, default=937601)
    p.add_argument("--reps", type=int, default=128)
    a = p.parse_args()
    specs = [
        (n, m, a.seed, a.reps) for m in a.methods for n in a.names or sources("representative")
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        states = list(pool.map(task, specs))
    print("pending", [x[:2] for x in states if x[2] == "pending"], flush=True)
