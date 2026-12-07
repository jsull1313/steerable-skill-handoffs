"""Replayable closed-loop rollouts from uniform test starts and fitted maps at a saved checkpoint."""

import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from plunger_bc.batched import MirroredBatch, verify_native
from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import load, put, rollout, scores, summarize
from studies.atlas_bc.study import BUDGET, EXPERTS, REPEATS, ROOT, atlas, folder, panels
from studies.atlas_bc.surfaces import plot


def collect(dest, model, sha, name, starts, repeats, seed):
    path = dest / f"{name}.zip"
    receipt = path.with_suffix(".json")
    if receipt.exists():
        info = read(receipt)
        assert info["weights"] == sha and info["sha256"] == digest(path)
        with ZipFile(path) as archive:
            np.testing.assert_array_equal(load(archive, "starts"), starts)
            outcomes = load(archive, "outcomes")
            assert outcomes.shape == (len(starts), repeats)
            return outcomes
    outcomes = np.empty((len(starts), repeats), dtype=np.int8)
    lengths = np.empty_like(outcomes, dtype=np.uint16)

    def write(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1) as archive:
            put(archive, "starts", starts)
            for first in range(0, outcomes.size, 512):
                rows = np.arange(first, min(first + 512, outcomes.size))
                xy = starts[rows // repeats]
                o, d, actions, final = rollout(
                    model, xy, first, batch_factory=MirroredBatch, noise_seed=seed
                )
                assert np.isfinite(actions).all() and len(actions) == d.sum()
                if first == 0 or rows[-1] == outcomes.size - 1:
                    verify_native(xy[0], actions[: d[0]], final[0], o[0])
                outcomes.flat[rows], lengths.flat[rows] = o, d
                put(archive, f"actions/{first:06d}", actions)
                put(archive, f"terminal/{first:06d}", final)
            put(archive, "outcomes", outcomes)
            put(archive, "durations", lengths)

    atomic(path, write)
    with ZipFile(path) as archive:
        np.testing.assert_array_equal(load(archive, "outcomes"), outcomes)
    record(
        receipt,
        dict(
            weights=sha,
            sha256=digest(path),
            starts=len(starts),
            repeats=repeats,
            noise_seed=seed,
            transitions=int(lengths.sum()),
            **scores(outcomes.ravel()),
        ),
    )
    return outcomes


def evaluate(expert, width, step, *, weights=None, dest=None, variant=None):
    if weights is None:
        weights = folder(expert, width) / f"u{step}.pt"
    sha = digest(weights)
    assert sha == read(weights.with_suffix(".json"))["sha256"]
    model = load_policy(weights)
    if dest is None:
        dest = ROOT / "evaluation" / folder(expert, width).name / f"u{step}"
    scatter, repeat = panels()
    o = collect(dest, model, sha, "surface", scatter, 1, 871333).ravel()
    details = plot(dest, expert, width, step, scatter, o, variant=variant)
    repeated = collect(dest, model, sha, "repeated", repeat, REPEATS, 871334)
    metrics = summarize(repeated, repeat, atlas.right_probability(expert, *repeat.T))
    metrics["J4"] = 0.5 * (metrics["B_available_4"] + metrics["C_available_4"])
    record(
        dest / "results.json",
        dict(
            expert=expert,
            width=width,
            updates=step,
            weights=sha,
            **({"variant": variant} if variant else {}),
            surface=scores(o),
            fits=details,
            repeated=metrics,
        ),
    )
    print(dest, metrics, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    index, width = map(int, sys.argv[1:3])
    evaluate(EXPERTS[index], width, int(sys.argv[3]) if len(sys.argv) > 3 else BUDGET[width])
