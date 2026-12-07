"""Compare selecting the same checkpoint bank by pooled versus conditional balance."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import PPO, REPORT, load, source_array, write_rows
from core import OUT, array_record, evaluate, load_policy, metrics, record, sha, source
from filelock import FileLock

from plunger_bc.datasets import PATTERNS

half = np.random.default_rng(1990500011).choice(480, 96, replace=False)
DEV = np.sort(np.r_[half, 959 - half])
HELD = np.setdiff1d(np.arange(960), DEV)
METHODS = [
    ("source", 0, None),
    ("Lucas", 128, "rarity-" + PPO),
    ("entropy", 128, "conditional-entropy-" + PPO + "-compact128"),
    ("Lucas", 512, "rarity-" + PPO),
]


def run_one(spec):
    pattern, width = spec
    torch.set_num_threads(1)
    dest = OUT / "selection_metric" / "s1990500031" / f"{pattern}-w{width}"
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            return load(dest / "receipt.json")
        bank = []
        for bc in (2400, 12000, 60000, 120000, 240000):
            name = f"{pattern}-w{width}-u{bc}"
            for mode, step, var in METHODS:
                if var is None:
                    ck = source(name)
                    o = source_array(name)[:, :16]
                else:
                    d = OUT / "online" / var / name
                    ck = d / f"u{step}.pt"
                    o = np.load(d / f"grid-{step}.npz")["outcomes"]
                m = metrics(o[DEV])
                bank.append(
                    dict(
                        name=name,
                        bc=bc,
                        method=mode,
                        updates=step,
                        path=str(ck),
                        success=m["success"],
                        aggregate_error=abs(m["right"] - 0.5),
                        conditional_mse=m["corrected_mse"],
                    )
                )
        eligible = [v for v in bank if v["success"] >= 0.98]
        if not eligible:
            best = max(v["success"] for v in bank)
            eligible = [v for v in bank if v["success"] == best]
        cache = {}
        rows = []
        for rule in ("aggregate_error", "conditional_mse"):
            win = min(eligible, key=lambda v: (v[rule], -v["success"], v["updates"], v["bc"]))
            key = win["path"]
            if key not in cache:
                from pathlib import Path

                path = Path(key)
                o, steps = evaluate(
                    load_policy(path), np.arange(960), 64, 1990500031, return_steps=True
                )
                cache[key] = (o, steps, sha(path))
            o, steps, digest = cache[key]
            m = metrics(o[HELD])
            array_record(
                dest / (rule + ".npz"), outcomes=o, training_starts=DEV, heldout_starts=HELD
            )
            rows.append(
                dict(
                    group=pattern,
                    width=width,
                    rule=rule,
                    selected=win["name"],
                    method=win["method"],
                    bc=win["bc"],
                    ppo_updates=win["updates"],
                    sha256=digest,
                    selection_success=win["success"],
                    evaluation_episodes=o.size,
                    simulator_steps=steps,
                    **m,
                )
            )
        record(
            dest / "receipt.json",
            dict(
                bank=bank,
                eligible=len(eligible),
                unique_evaluation_episodes=len(cache) * 960 * 64,
                results=rows,
            ),
        )
        print(pattern, width, rows[0]["rmse"], rows[1]["rmse"], flush=True)
        return load(dest / "receipt.json")


def run():
    with ProcessPoolExecutor(max_workers=3) as pool:
        result = list(pool.map(run_one, [(p, w) for p in PATTERNS for w in (32, 128, 384)]))
    write_rows(REPORT / "selection-metric.csv", [r for j in result for r in j["results"]])


if __name__ == "__main__":
    run()
