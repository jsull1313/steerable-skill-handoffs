"""Closed-loop continuous-layout evaluation and replayable trajectory archives."""

import io

import numpy as np
import torch

from plunger_bc.batched import MirroredBatch
from plunger_bc.environment import PlungerEnv
from plunger_bc.evaluation import episode_seed


@torch.inference_mode()
def rollout(
    model,
    coords,
    first,
    *,
    batch_factory=MirroredBatch,
    noise_seed=99126062,
    on_denoise=None,
    on_action=None,
    initial_condition=None,
    episode_ids=None,
):
    """Execute native A or a suffix from a restored batch and its original reset condition."""
    env = batch_factory(coords)
    reset = env.raw() / np.float32(2) if initial_condition is None else initial_condition
    initial_steps = env.steps.copy()
    size = len(coords)
    horizon = PlungerEnv.max_steps
    chunks = horizon // model.chunk
    noise = torch.stack(
        [
            torch.randn(
                (chunks, model.denoise + 1, model.dim),
                generator=torch.Generator().manual_seed(episode_seed(noise_seed, i, 0)),
            )
            for i in (range(first, first + size) if episode_ids is None else episode_ids)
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
            mean = model.reverse_mean(encoded, x, level)
            nxt = mean + model.std[k] * draws[:, model.denoise - k]
            if on_denoise is not None:
                on_denoise(active, encoded, x, level, nxt, mean)
            x = nxt
        chunk = x.clamp(-1, 1).reshape(-1, model.chunk, 2).numpy()
        for j in range(model.chunk):
            command[active] = chunk[:, j]
            actions[active, model.chunk * t + j] = chunk[:, j]
            if on_action is not None:
                on_action(model.chunk * t + j, env)
            env.step(command)

    if not env.done.all():
        raise RuntimeError("Unfinished rollout")
    durations = (env.steps - initial_steps).astype("uint16")
    executed = np.arange(horizon)[None, :] < durations[:, None]
    return env.outcome, durations, actions[executed], env.features()


def put(archive, name, array):
    with archive.open(name + ".npy", "w", force_zip64=True) as f:
        np.save(f, array, allow_pickle=False)


def load(archive, name):
    return np.load(io.BytesIO(archive.read(name + ".npy")), allow_pickle=False)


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


def availability(count, tries, k):
    # Probability of drawing at least one hit when sampling k distinct recorded trials.
    miss = np.ones(len(count))
    for i in range(k):
        miss *= np.maximum(tries - count - i, 0) / (tries - i)
    return 1 - miss


def summarize(o, coords, target):
    left, right = (o == 0).sum(1), (o == 1).sum(1)
    good = right + left
    valid = good > 1
    q = right[valid] / good[valid]
    variance = q * (1 - q) / (good[valid] - 1)
    out = dict(
        starts=len(coords),
        trials=int(o.size),
        valid=int(valid.sum()),
        success=float(good.sum() / o.size),
        right_given_success=float(right.sum() / good.sum()) if good.sum() else None,
    )
    for name, law in (("fair", np.full(len(coords), 0.5)), ("expert", target)):
        mse = float(np.mean((q - law[valid]) ** 2 - variance)) if valid.any() else None
        out[name + "_mse"] = mse
        out[name + "_rms_pp"] = 100 * max(0, mse) ** 0.5 if mse is not None else None
    for k in (1, 2, 4, 8):
        if o.shape[1] < k:
            continue
        bl = availability(left, o.shape[1], k)
        br = availability(right, o.shape[1], k)
        out[f"B_available_{k}"] = float(np.where(coords[:, 0] > 0, bl, br).mean())
        out[f"C_available_{k}"] = float(np.where(coords[:, 0] > 0, br, bl).mean())
    return out
