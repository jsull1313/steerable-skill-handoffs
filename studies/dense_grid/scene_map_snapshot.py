"""Freeze the published trial receipts and reduce them to lossless per-scene outcome counts."""

import argparse
import hashlib
import json
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verified_counts(run, receipt_path, target, x, y, repeats):
    receipt = read_json(receipt_path)
    archive = receipt_path.with_suffix(".npz")
    weights = run / "fits" / receipt_path.parent.name / receipt_path.name
    if read_json(weights)["sha256"] != receipt["weights"] or digest(archive) != receipt["data"]:
        raise ValueError(f"Checkpoint or outcome checksum mismatch at {archive}")
    with np.load(archive) as data:
        for key, expected in (("target_right", target), ("purple", x), ("plunger", y)):
            np.testing.assert_array_equal(data[key], expected)
        outcomes = data["outcomes"]
    if outcomes.shape != (len(x), len(y), repeats) or outcomes.size != receipt["trials"]:
        raise ValueError(f"Unexpected number of trials at {archive}")
    right = np.count_nonzero(outcomes == 1, axis=-1)
    left = np.count_nonzero(outcomes == 0, axis=-1)
    failed = np.count_nonzero(outcomes == -1, axis=-1)
    if not np.all(right + left + failed == repeats):
        raise ValueError(f"Invalid outcome code at {archive}")
    for key, counts in (("right", right), ("left", left), ("failed", failed)):
        if int(counts.sum()) != receipt[key]:
            raise ValueError(f"Outcome counts disagree at {archive}")
    return right, left + right


def pack_one(args):
    run, dest, design, selected, name, receipts = args
    x, y = np.array(design["purple"]), np.array(design["plunger"])
    shape = (len(design["widths"]), len(design["updates"]), len(x), len(y))
    right = np.full(shape, 255, dtype=np.uint8)
    good = np.full_like(right, 255)
    target = selected.reshape(len(x), len(y)) / design["selected"]
    for i, w in enumerate(design["widths"]):
        for j, u in enumerate(design["updates"]):
            key = f"evaluation/{name}-w{w}/u{u}.json"
            if key in receipts:
                right[i, j], good[i, j] = verified_counts(
                    run, run / key, target, x, y, design["rollouts"]
                )
    out = dest / "packed" / (name + ".npz")
    np.savez_compressed(out, right=right, good=good)
    print(name, flush=True)
    return name, digest(out)


def freeze(run, dest, workers):
    dest.mkdir(parents=True, exist_ok=False)
    (dest / "packed").mkdir()
    cutoff = time.time()
    design = read_json(run / "design.json")
    q = np.load(run / "right_counts.npy")
    if hashlib.sha256(q.tobytes()).hexdigest() != design["quotas_sha256"]:
        raise ValueError("Expert view fingerprint does not match the design")
    receipts = {
        str(p.relative_to(run))
        for p in (run / "evaluation").glob("*/u*.json")
        if p.stat().st_mtime <= cutoff and read_json(p)["at"] <= cutoff
    }
    tasks = [(run, dest, design, q[i], p, receipts) for i, p in enumerate(design["patterns"])]
    with ProcessPoolExecutor(workers) as pool:
        hashes = dict(pool.map(pack_one, tasks))
    for file in ("design.json", "right_counts.npy"):
        shutil.copyfile(run / file, dest / file)
    (dest / "snapshot.json").write_text(
        json.dumps(
            dict(source=run.name, cutoff=cutoff, receipts=sorted(receipts), packed_sha256=hashes),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("run", type=Path)
    a.add_argument("destination", type=Path)
    a.add_argument("--workers", type=int, default=4)
    args = a.parse_args()
    freeze(args.run.resolve(), args.destination.resolve(), args.workers)
