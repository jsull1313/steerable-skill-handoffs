"""Evaluate each checkpoint on one policy rollout per held-out continuous start."""

import csv
import hashlib
import io
import os
import sys
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch
from batched import Batch
from experiment import FITS, ROOT, STEPS, atomic, digest, folder, read, record

from plunger_bc.environment import PlungerEnv, Scene
from plunger_bc.evaluation import episode_seed
from plunger_bc.policy import load_policy

START_SEED = 99126061
NOISE_SEED = 99126062
N_STARTS = 65_536
BATCH_SIZE = 512


def uniform_starts():
    rng = np.random.default_rng(START_SEED)
    u, v = rng.random((N_STARTS, 2)).T
    # One half of the unit interval maps to each equal-length feasible band.
    purple = np.where(u < 0.5, -0.95 + 1.26 * u, 0.32 + 1.26 * (u - 0.5))
    return np.column_stack((purple, -0.93 + 1.86 * v))


def check_starts(coords):
    keys = np.dtype((np.void, 2 * np.dtype("float64").itemsize))

    def as_pairs(a):
        return np.ascontiguousarray(a).view(keys).ravel()

    pairs = as_pairs(coords)
    if len(np.unique(pairs)) != len(coords):
        raise ValueError("Duplicate evaluation start")
    for rate in (50, 90):
        bank = np.load(ROOT / "cache" / str(rate) / "scene.npy", mmap_mode="r")
        if np.isin(pairs, as_pairs(bank)).any():
            raise ValueError(f"Evaluation overlaps the {rate}% training bank")


@torch.inference_mode()
def rollout(model, coords, first):
    scenes = [Scene(float(x), float(y)) for x, y in coords]
    env = Batch(scenes, 1)
    reset = env.raw() / np.float32(2)
    size = len(scenes)
    horizon = PlungerEnv.max_steps
    chunks = horizon // model.chunk
    noise = torch.stack(
        [
            torch.randn(
                (chunks, model.denoise + 1, model.dim),
                generator=torch.Generator().manual_seed(episode_seed(NOISE_SEED, i, 0)),
            )
            for i in range(first, first + size)
        ]
    )
    actions = np.zeros((size, horizon, 2), dtype="float32")
    command = np.zeros((size, 2), dtype="float32")
    for t in range(chunks):
        active = np.flatnonzero(~env.done)
        if not len(active):
            break
        encoded = model.encode(env.features()[active], reset[active])
        draws = noise[active, t]
        x = draws[:, 0]
        for k in reversed(range(model.denoise)):
            level = torch.full((len(active),), k, dtype=torch.long)
            x = model.reverse_mean(encoded, x, level) + model.std[k] * draws[:, model.denoise - k]
        chunk = x.clamp(-1, 1).reshape(-1, model.chunk, 2).numpy()
        for j in range(model.chunk):
            command[active] = chunk[:, j]
            actions[active, model.chunk * t + j] = chunk[:, j]
            env.step(command)

    if not env.done.all():
        raise RuntimeError("Unfinished rollout")
    durations = env.steps.astype("uint16")
    executed = np.arange(horizon)[None, :] < durations[:, None]
    return env.outcome, durations, actions[executed], env.features()


def put(archive, name, array):
    with archive.open(name + ".npy", "w", force_zip64=True) as f:
        np.save(f, array, allow_pickle=False)


def load(archive, name):
    return np.load(io.BytesIO(archive.read(name + ".npy")), allow_pickle=False)


def eval_paths(task, step):
    dest = ROOT / "evaluation" / folder(task).name
    return dest / f"u{step}.zip", dest / f"u{step}.json"


def scores(outcomes):
    left = int((outcomes == 0).sum())
    right = int((outcomes == 1).sum())
    failed = int((outcomes == -1).sum())
    trials = len(outcomes)
    if left + right + failed != trials:
        raise ValueError("Invalid rollout outcome")
    return dict(
        trials=trials,
        left=left,
        right=right,
        failed=failed,
        success=(left + right) / trials,
        right_given_success=right / (left + right) if left + right else None,
    )


def evaluate(task, step):
    rate, n, width = FITS[task]
    weights = folder(task) / f"u{step}.pt"
    weight_hash = read(weights.with_suffix(".json"))["sha256"]
    if digest(weights) != weight_hash:
        raise ValueError("Checkpoint checksum mismatch")
    path, receipt = eval_paths(task, step)
    if receipt.exists() and path.exists():
        prior = read(receipt)
        if (
            prior["weights"] == weight_hash
            and prior["start_seed"] == START_SEED
            and prior["noise_seed"] == NOISE_SEED
            and prior["starts"] == N_STARTS
            and digest(path) == prior["sha256"]
        ):
            return

    coords = uniform_starts()
    check_starts(coords)
    model = load_policy(weights, "cpu")
    outcomes = np.empty(N_STARTS, dtype="int8")
    lengths = np.empty(N_STARTS, dtype="uint16")

    def collect(f):
        with ZipFile(f, "w", compression=ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
            put(archive, "scene", coords)
            for i in range(0, N_STARTS, BATCH_SIZE):
                end = min(i + BATCH_SIZE, N_STARTS)
                o, d, actions, final = rollout(model, coords[i:end], i)
                if int(d.sum()) != len(actions) or not np.isfinite(actions).all():
                    raise ValueError("Invalid trajectory data")
                outcomes[i:end], lengths[i:end] = o, d
                put(archive, f"actions/{i:05d}", actions)
                put(archive, f"final_obs/{i:05d}", final)
            put(archive, "outcomes", outcomes)
            put(archive, "durations", lengths)

    atomic(path, collect)
    metrics = scores(outcomes)
    record(
        receipt,
        dict(
            rate=rate,
            episodes=n,
            width=width,
            updates=step,
            start_seed=START_SEED,
            noise_seed=NOISE_SEED,
            starts=N_STARTS,
            starts_sha256=hashlib.sha256(coords.tobytes()).hexdigest(),
            transitions=int(lengths.sum()),
            weights=weight_hash,
            sha256=digest(path),
            **metrics,
        ),
    )
    print(folder(task).name, step, metrics, flush=True)


def report():
    rows = []
    coords = uniform_starts()
    check_starts(coords)
    shape = (len(FITS), len(STEPS), N_STARTS)
    all_outcomes = np.empty(shape, dtype="int8")
    all_durations = np.empty(shape, dtype="uint16")
    for task, _ in enumerate(FITS):
        for milestone, step in enumerate(STEPS):
            path, receipt = eval_paths(task, step)
            row = read(receipt)
            if (
                digest(path) != row["sha256"]
                or digest(folder(task) / f"u{step}.pt") != row["weights"]
            ):
                raise ValueError(f"Artifact checksum mismatch for {path}")
            with ZipFile(path) as archive:
                np.testing.assert_array_equal(load(archive, "scene"), coords)
                outcomes = load(archive, "outcomes")
                durations = load(archive, "durations")
            if outcomes.shape != durations.shape or outcomes.shape != (N_STARTS,):
                raise ValueError(f"Unexpected rollout counts for {path}")
            if row["transitions"] != int(durations.sum()) or any(
                row[key] != val for key, val in scores(outcomes).items()
            ):
                raise ValueError(f"Summary mismatch for {path}")
            rows.append(row)
            all_outcomes[task, milestone] = outcomes
            all_durations[task, milestone] = durations

    dest = ROOT / "results"
    sample_file = dest / "continuous-rollout-outcomes.npz"
    atomic(
        sample_file,
        lambda f: np.savez_compressed(
            f,
            starts=coords,
            outcomes=all_outcomes,
            durations=all_durations,
            right_percent=[fit[0] for fit in FITS],
            demonstrations=[fit[1] for fit in FITS],
            width=[fit[2] for fit in FITS],
            updates=STEPS,
        ),
    )
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(dest / "checkpoint-scores.csv", lambda f: f.write(buffer.getvalue().encode()))
    record(
        dest / "complete.json",
        dict(
            fits=len(FITS),
            checkpoints=len(rows),
            trials=sum(r["trials"] for r in rows),
            transitions=sum(r["transitions"] for r in rows),
            scores_sha256=digest(dest / "checkpoint-scores.csv"),
            outcomes_sha256=digest(sample_file),
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    if sys.argv[1] == "eval":
        evaluate(int(sys.argv[2]), int(sys.argv[3]))
    elif sys.argv[1] == "report":
        report()
    else:
        raise ValueError(sys.argv)
