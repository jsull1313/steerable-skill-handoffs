"""Test native reward-only parameter calibration across all 42 mid-training clones."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import REPORT, load, write_rows
from core import OUT, array_record, evaluate, load_policy, metrics, record, save_actor, sha
from filelock import FileLock
from matched_slice import NATIVE
from native_calibrate import ORIGINAL, adjusted
from precision import fixed_grid_interval
from sweep import sources

CANDIDATES = [
    ORIGINAL,
    (0.6, 0.0, 1.0),
    (0.6, 0.2, 1.0),
    (0.6, 0.2, 1.1),
    (0.8, 0.2, 1.1),
    (0.8, 0.0, 1.0),
    (1.0, -0.2, 1.1),
    (1.0, 0.2, 1.0),
    (1.2, 0.0, 0.9),
]
ROOT = OUT / "native_portfolio" / "s1990100011"


def position_sample(seed, count):
    rng = np.random.default_rng(seed)
    return np.array([32 * c + j for j in range(32) for c in rng.choice(30, count, replace=False)])


def measure(actor, ids, repeats, seed):
    blocks = []
    steps = 0
    for b, start in enumerate(range(0, repeats, 64)):
        o, d = evaluate(actor, ids, min(64, repeats - start), seed + b * 7919, return_steps=True)
        blocks.append(o)
        steps += d
    return np.concatenate(blocks, 1), steps


def score_candidates(source, candidates, cols, reps, seed):
    ids = position_sample(seed + 1, cols)
    records = []
    for settings in candidates:
        actor = adjusted(source, settings)
        o, d = measure(actor, ids, reps, seed)
        m = metrics(o)
        # Equal weight on every sampled start and both sides. Signed corrected
        # squared bias remains informative near zero. Failures receive priority.
        score = m["corrected_mse"] + 2 * (1 - m["success"])
        records.append(dict(settings=settings, metrics=m, score=score, steps=d, episodes=o.size))
    return sorted(records, key=lambda x: x["score"])


def run_source(name):
    torch.set_num_threads(1)
    source = OUT / "mixture" / NATIVE / name / "final.pt"
    d = ROOT / name
    d.mkdir(parents=True, exist_ok=True)
    with FileLock(d / "writer.lock"):
        if (d / "receipt.json").exists():
            return load(d / "receipt.json")
        select = d / "selection.json"
        if not select.exists():
            coarse = score_candidates(source, CANDIDATES, 2, 32, 1990100011)
            top = list(dict.fromkeys([ORIGINAL, *[tuple(c["settings"]) for c in coarse[:3]]]))
            fine = score_candidates(source, top, 4, 64, 1990200031)
            best = fine[0]["settings"]
            save_actor(d / "selected.pt", adjusted(source, best))
            record(
                select,
                dict(
                    source_sha256=sha(source),
                    selected_sha256=sha(d / "selected.pt"),
                    coarse=coarse,
                    fine=fine,
                    settings=best,
                    episodes=sum(x["episodes"] for x in coarse + fine),
                    steps=sum(x["steps"] for x in coarse + fine),
                ),
            )
        decision = load(select)
        output = dict(
            source=name,
            source_sha256=sha(source),
            selected_sha256=sha(d / "selected.pt"),
            selection_episodes=decision["episodes"],
            settings=decision["settings"],
        )
        for label, path in [("before", source), ("after", d / "selected.pt")]:
            o, steps = measure(load_policy(path), np.arange(960), 128, 1990300039)
            array_record(d / (label + ".npz"), outcomes=o)
            ci = fixed_grid_interval(o)
            output[label] = dict(episodes=o.size, steps=steps, metrics=metrics(o), uncertainty=ci)
        record(d / "receipt.json", output)
        print(
            name,
            decision["settings"],
            output["before"]["metrics"]["rmse"],
            output["after"]["metrics"]["rmse"],
            flush=True,
        )
        return output


def run(workers):
    names = [n for n in sources("factorial") if n.endswith("-u60000")]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        result = list(pool.map(run_source, names))
    rows = []
    for j in result:
        for lab in ("before", "after"):
            a = j[lab]
            rows.append(
                dict(
                    source=j["source"],
                    version=lab,
                    selection_episodes=j["selection_episodes"],
                    settings=j["settings"],
                    episodes=a["episodes"],
                    steps=a["steps"],
                    **a["metrics"],
                )
            )
    write_rows(REPORT / "native-portfolio.csv", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=3)
    run(**vars(p.parse_args()))
