"""Native plunger rollouts, behavior snapshots, and within-start evaluation."""

import hashlib
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from plunger_bc.benchmark import atomic_save
from plunger_bc.datasets import scene_ids
from plunger_bc.policy import load_policy as load_policy

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/local_balance"
sys.path.insert(0, str(ROOT / "studies/dense_grid"))
from batched import Batch  # noqa: E402  (shared benchmark simulator)

SCENES = scene_ids()
DEV = np.sort(np.random.default_rng(916001).choice(960, 96, replace=False))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def record(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        json.dump(obj, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


def array_record(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("wb", dir=path.parent, delete=False) as f:
        np.savez_compressed(f, **arrays)
    os.replace(f.name, path)


def source(name):
    family = "splits" if name.startswith(("even-n", "right90-n")) else "patterns"
    return ROOT / "artifacts/checkpoints" / family / (name + ".pt")


def save_actor(path, actor, **extra):
    atomic_save(dict(actor_config=actor.cfg, actor=actor.state_dict(), **extra), path)


@torch.no_grad()
def rollout(
    actor,
    scenes,
    repeats,
    generator,
    *,
    ppo_skip=None,
    histories=False,
    codes=None,
    noise=None,
    decoder="stochastic",
    stride=4,
    noise_temperature=1.0,
):
    """Use the unmodified motor network, with optional persistent code channels.

    Outcomes are -1 failure, 0 left, 1 right. Training references and scored
    episodes execute independent motor noise from identical starts.
    """
    env = Batch(scenes, repeats)
    n = len(env.x)
    starts = env.raw() / np.float32(2)
    tape = (
        {k: [] for k in ("episode", "encoded", "x", "t", "next", "mean")}
        if ppo_skip is not None
        else {}
    )
    history = []
    if stride not in (1, 2, 4):
        raise ValueError("Supported execution strides are 1, 2 and 4")
    for tick in range(200 // stride):
        active = np.flatnonzero(~env.done)
        if not len(active):
            break
        obs = env.features()[active]
        mirrored = decoder in ("mirror", "mirror-compact", "mirror-minimal")
        if mirrored:
            from frames import action_frame, canonical

            masking = "minimal" if decoder == "mirror-minimal" else decoder == "mirror-compact"
            enc = canonical(actor, obs, starts[active], codes[active], masking)
        else:
            enc = actor.encode(obs, starts[active])
        if codes is not None and not mirrored:
            enc[:, -1] = torch.as_tensor(codes[active], dtype=enc.dtype)
        if decoder != "stochastic":
            if tape:
                raise ValueError("PPO requires stochastic reverse transitions")
            draws = None
        elif noise is None:
            draws = torch.randn((len(active), actor.denoise + 1, actor.dim), generator=generator)
        else:
            draws = noise[active, tick]
        if draws is not None and noise_temperature != 1.0:
            draws = draws * noise_temperature
        x = enc.new_zeros((len(active), actor.dim)) if draws is None else draws[:, 0]
        if tape:
            keep = active % repeats >= ppo_skip
        for k in reversed(range(actor.denoise)):
            step = torch.full((len(active),), k, dtype=torch.long)
            if decoder == "direct" or mirrored:
                x = actor.clean(enc, x, step)
                break
            mean = actor.reverse_mean(enc, x, step)
            nxt = mean if draws is None else mean + actor.std[k] * draws[:, actor.denoise - k]
            if tape and keep.any():
                for key, value in zip(
                    tape, (torch.from_numpy(active), enc, x, step, nxt, mean), strict=True
                ):
                    tape[key].append(value[keep])
            x = nxt
        chunk = x.clamp(-1, 1).reshape(-1, 4, 2).numpy()
        if mirrored:
            chunk = action_frame(chunk, codes[active])
        before = env.steps[active].copy()
        actions = np.zeros((n, 2), np.float32)
        for j in range(stride):
            actions[active] = chunk[:, j]
            env.step(actions)
        if histories:
            history.append((active, enc.numpy(), chunk, env.steps[active] - before))
    if not env.done.all():
        raise RuntimeError("Unfinished native episodes")
    return (
        env.outcome.reshape(-1, repeats),
        env.steps.reshape(-1, repeats),
        {k: torch.cat(v) for k, v in tape.items()},
        history,
    )


def metrics(o, target=0.5):
    good = (o >= 0).sum(1)
    right = (o == 1).sum(1)
    valid = good >= 2
    q = right[valid] / good[valid]
    d = np.broadcast_to(target, good.shape)[valid]
    corrected = (q - d) ** 2 - q * (1 - q) / (good[valid] - 1)

    def scalar(v):
        return float(v) if np.isfinite(v) else None

    r = o.shape[1]
    left = good - right
    joint = (
        (right / r - np.broadcast_to(target, good.shape)) ** 2
        + (left / r - (1 - np.broadcast_to(target, good.shape))) ** 2
        + ((r - good) / r) ** 2
    ) / 2
    noise = sum((k / r) * (1 - k / r) for k in (right, left, r - good)) / (2 * (r - 1))
    return dict(
        success=float((o >= 0).mean()),
        min_success=float(good.min() / r),
        right=scalar(right.sum() / good.sum()) if good.sum() else None,
        corrected_mse=scalar(corrected.mean()) if len(q) else None,
        rmse=scalar(np.sqrt(max(0.0, corrected.mean()))) if len(q) else None,
        joint_rmse=float(np.sqrt(max(0.0, (joint - noise).mean()))),
        observed_p90_error=scalar(np.quantile(abs(q - d), 0.90)) if len(q) else None,
        valid=int(valid.sum()),
        both=int(((right > 0) & (left > 0)).sum()),
        cells=len(o),
        repeats=r,
    )


def evaluate(
    actor,
    ids,
    reps,
    seed,
    *,
    code_probability=None,
    scenes=None,
    return_steps=False,
    noise_temperature=1.0,
):
    """Fixed full noise per episode for paired evaluations across checkpoints."""
    scenes = SCENES if scenes is None else scenes
    parts = []
    env_steps = 0
    size = max(1, 192 // reps)
    # Per-scene RNGs make outcomes invariant to panel membership and grouping.
    for i in range(0, len(ids), size):
        chunk = ids[i : i + size]
        draws = []
        codes = []
        for cell in chunk:
            rng = torch.Generator().manual_seed(int(seed) + 1000003 * int(cell))
            draws.append(torch.randn((reps, 50, actor.denoise + 1, actor.dim), generator=rng))
            if code_probability is not None:
                prob = np.broadcast_to(code_probability, (len(scenes),))[cell]
                codes.extend(np.where(torch.rand(reps, generator=rng).numpy() < prob, 1.0, -1.0))
        o, d, *_ = rollout(
            actor,
            [scenes[j] for j in chunk],
            reps,
            None,
            noise=torch.cat(draws),
            noise_temperature=noise_temperature,
            codes=np.asarray(codes) if codes else None,
        )
        parts.append(o)
        env_steps += int(d.sum())
    outcome = np.concatenate(parts)
    return (outcome, env_steps) if return_steps else outcome
