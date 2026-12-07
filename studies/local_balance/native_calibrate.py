"""Tune symmetry-preserving changes to an ordinary diffusion policy using native outcomes."""

from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

import numpy as np
import torch
from core import OUT, array_record, evaluate, load_policy, metrics, record, save_actor, sha
from filelock import FileLock
from package_policy import NAME, ORDINARY
from precision import fixed_grid_interval

BASE = OUT / "mixture" / ORDINARY / NAME / "selected.pt"
DEST = OUT / "native_calibration" / "s998901"
ORIGINAL = (1.0, 0.0, 1.0)


@torch.no_grad()
def adjusted(path, settings):
    actor = load_policy(path)
    relative_gain, suction, horizontal_gain = settings
    w = actor.head[0].weight
    cup = w[:, 0].clone()
    # Fold cup' = red_center + gain * (cup - red_center) into the input
    # layer. The matching signed cup/red offset is the derived feature 15.
    w[:, 0] *= relative_gain
    w[:, 1] += (1 - relative_gain) * cup
    w[:, 3] += 0.5 * (1 - relative_gain) * cup
    w[:, 15] *= relative_gain
    last = actor.head[4]
    last.weight[::2] *= horizontal_gain
    last.bias[::2] *= horizontal_gain
    last.bias[1::2] += suction
    return actor


def cells_for(stage):
    cols = [1, 10, 19, 28] if stage == 1 else list(range(1, 30, 2))
    regular = [32 * c + j for c in cols for j in range(32)]
    center = [32 * c + j for c in range(30) for j in (15, 16)]
    return np.array(sorted(set(regular + center)))


def run_candidate(spec):
    stage, values, base, output = spec
    torch.set_num_threads(1)
    ids = cells_for(stage)
    repeats, seed = (48, 998901) if stage == 1 else (160, 998911)
    tag = "-".join(f"{v:g}" for v in values)
    dest = output / f"stage{stage}" / tag
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            import json

            return json.loads((dest / "receipt.json").read_text())
        actor = adjusted(base, values)
        pieces = []
        steps = 0
        for start in range(0, repeats, 48):
            o, d = evaluate(
                actor, ids, min(48, repeats - start), seed + 7919 * (start // 48), return_steps=True
            )
            pieces.append(o)
            steps += d
        o = np.concatenate(pieces, 1)
        row_means = []
        row_mse = []
        for j in range(32):
            obs = o[ids % 32 == j]
            m = metrics(obs.reshape(1, -1))
            row_means.append(m["right"])
            row_mse.append(m["corrected_mse"])
        m = metrics(o)
        center = np.mean(np.array(row_mse)[[15, 16]])
        # The search emphasizes the two center rows identified on the
        # earlier scan. Final evaluation returns to equal weight on all 960 starts.
        score = float(0.5 * center + 0.5 * np.mean(row_mse) + 2 * (1 - m["success"]))
        rec = dict(
            settings=values,
            stage=stage,
            score=score,
            center_mse=center,
            global_row_mse=float(np.mean(row_mse)),
            row_right=row_means,
            metrics=m,
            episodes=o.size,
            steps=steps,
        )
        array_record(dest / "outcomes.npz", cells=ids, outcomes=o)
        record(dest / "receipt.json", rec)
        print(stage, values, round(score, 6), round(m["success"], 5), flush=True)
        return rec


def calibrate(workers, base, output):
    import json

    torch.set_num_threads(1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        candidates = list(product([0.6, 0.8, 1.0, 1.2, 1.4], [-0.2, 0.0, 0.2], [0.9, 1.0, 1.1]))
        coarse = list(pool.map(run_candidate, [(1, v, base, output) for v in candidates]))
        top = sorted(coarse, key=lambda r: r["score"])[:7]
        candidates = list(dict.fromkeys([ORIGINAL, *[tuple(c["settings"]) for c in top]]))
        precise = list(pool.map(run_candidate, [(2, v, base, output) for v in candidates]))
    chosen = min(precise, key=lambda r: r["score"])
    save_actor(output / "selected.pt", adjusted(base, chosen["settings"]))
    ck = output / "selected.pt"
    record(
        output / "selection.json",
        dict(
            original=str(base),
            source_sha256=sha(base),
            selected_sha256=sha(ck),
            selected=chosen,
            selection_episodes=sum(v["episodes"] for v in coarse + precise),
            coarse_count=len(coarse),
            finalist_count=len(precise),
        ),
    )
    actor = load_policy(ck)
    outcomes = []
    steps = 0
    for block in range(32):
        o, d = evaluate(actor, np.arange(960), 64, 1200087611 + 7919 * block, return_steps=True)
        outcomes.append(o)
        steps += d
    o = np.concatenate(outcomes, 1)
    from tail_confirmation import tail_bounds

    array_record(output / "confirmation.npz", outcomes=o)
    result = dict(
        path=str(ck),
        sha256=sha(ck),
        seed=1200087611,
        episodes=o.size,
        steps=steps,
        metrics=metrics(o),
        uncertainty=fixed_grid_interval(o),
        bounds=tail_bounds(o),
        settings=chosen["settings"],
    )
    record(output / "receipt.json", result)
    print(json.dumps(result), flush=True)


def run(workers, checkpoint=None, output=None):
    from analyze import load
    from policy import PreparedMotor

    base = BASE if checkpoint is None else checkpoint.resolve()
    digest = sha(base)
    dest = output or (DEST if base == BASE else DEST.parent / ("s998901-" + digest[:16]))
    dest.mkdir(parents=True, exist_ok=True)
    model = PreparedMotor(base)
    if model.condition or model.decoder != "stochastic":
        raise ValueError("Supply an ordinary stochastic diffusion checkpoint")
    with FileLock(dest / "calibration.lock"):
        config = dest / "config.json"
        if config.exists() and load(config)["sha256"] != digest:
            raise ValueError("Output directory belongs to a different input checkpoint")
        selection = dest / "selection.json"
        if selection.exists() and load(selection)["source_sha256"] != digest:
            raise ValueError("Stored selection belongs to a different input checkpoint")
        record(config, dict(source=str(base), sha256=digest))
        receipt = dest / "receipt.json"
        if receipt.exists():
            if sha(dest / "selected.pt") != load(receipt)["sha256"]:
                raise ValueError("Stored calibrated weights differ from evaluation")
            print(str(dest / "selected.pt"), flush=True)
            return
        calibrate(workers, base, dest)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    run(**vars(p.parse_args()))
