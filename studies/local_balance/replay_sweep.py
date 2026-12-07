"""Dispatch bounded local jobs for the hindsight ablations."""

import argparse
from concurrent.futures import ProcessPoolExecutor

from hindsight import tune
from sweep import sources


def task(spec):
    return str(tune(**spec))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--which", choices=["representative", "factorial"], default="representative")
    p.add_argument("--names", nargs="+")
    p.add_argument("--dataset", choices=["native", "transfer", "portable"], default="transfer")
    p.add_argument(
        "--decoder", choices=["direct", "mean", "stochastic", "masked"], default="direct"
    )
    p.add_argument("--workers", type=int, default=2)
    for key, default in dict(
        seed=916120, end=2048, draws=8, quota=4, rounds=16, collect_seed=916100, batch=256
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--subset", default="all")
    p.add_argument("--scratch", action="store_true")
    a = vars(p.parse_args())
    workers = a.pop("workers")
    names = a.pop("names") or sources(a["which"])
    a.pop("which")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(task, [dict(a, name=name) for name in names], chunksize=1))
