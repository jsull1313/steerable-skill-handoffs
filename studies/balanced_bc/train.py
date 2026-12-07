"""Matched ordinary and event-sampled diffusion BC on the original 50/50 dense grid."""

import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np
import torch
from design import DYNAMIC, SCENES, atomic, record
from learning import open_data, sample

from plunger_bc.policy import DiffusionPolicy

STEPS = (
    2500,
    5000,
    10000,
    20000,
    35000,
    50000,
    75000,
    100000,
    125000,
    150000,
    175000,
    200000,
    225000,
    250000,
)
HALF_LIFE = 1000
FOCUSED_PAIRS = 32
WIDTH = 128


def decision_index(cache):
    """Locate the deploy-time four-action chunk containing the first held horizontal move."""
    data = open_data(cache)
    ends = data["ends"]
    holds = data["templates"][:, 9] > 0.5
    n = len(ends) - 1
    assert n == len(SCENES) * 2000 and ends[-1] < np.iinfo(np.int32).max
    anchors = np.empty(n, np.int32)
    for lo in range(0, n, 8000):
        hi = min(lo + 8000, n)
        start, stop = ends[lo], ends[hi]
        dx = data["actions"][start:stop, 0]
        move = holds[data["template_id"][start:stop]] & (abs(dx) > 1e-6)
        first = np.minimum.reduceat(
            np.where(move, np.arange(start, stop), stop), ends[lo:hi] - start
        )
        assert np.all(first < ends[lo + 1 : hi + 1])
        direction = dx[first - start] > 0
        assert np.array_equal(direction, np.arange(lo, hi) % 2000 >= 1000)
        anchors[lo:hi] = ends[lo:hi] + 4 * ((first - ends[lo:hi]) // 4)
    np.save(cache / "event-anchors.npy", anchors)


def apply_focus(batch, data, event, rng):
    obs, starts, actions, mask = batch
    cell = np.repeat(rng.integers(len(SCENES), size=FOCUSED_PAIRS), 2)
    right = np.tile([0, 1], FOCUSED_PAIRS)
    episode = 2000 * cell + 1000 * right + rng.integers(500, size=len(cell))
    anchor = event[episode]
    rows = anchor[:, None] + np.arange(4)
    stop = data["ends"][episode + 1, None]
    view = slice(-len(cell), None)
    obs[view] = data["templates"][data["template_id"][anchor]]
    obs[view, DYNAMIC] = data["dynamic"][anchor]
    starts[view] = data["starts"][cell]
    actions[view] = data["actions"][np.minimum(rows, stop - 1)].reshape(-1, 8)
    mask[view] = np.repeat(rows < stop, 2, axis=1)


def fit(cache, dest, seed, method):
    torch.set_num_threads(1)
    offset = seed * 1009
    torch.manual_seed(633023 + offset)
    rng = np.random.default_rng(633024 + offset)
    focus_rng = np.random.default_rng(372119 + offset)
    corruption = torch.Generator().manual_seed(633028 + offset)
    data = open_data(cache)
    event = data.get("event-anchors")
    quotas = np.full(len(SCENES), 500, np.int64)
    model = DiffusionPolicy(hidden=WIDTH)
    ema = copy.deepcopy(model).requires_grad_(False)
    weights = list(model.parameters())
    averaged = list(ema.parameters())
    optimizer = torch.optim.Adam(weights, lr=0.0003)
    folder = dest / f"{method}-{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    state = folder / "resume.pt"
    start = 0
    seconds = 0.0
    if state.exists():
        saved = torch.load(state, weights_only=True)
        start, seconds = saved["step"], saved["seconds"]
        model.load_state_dict(saved["raw"])
        ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        rng.bit_generator.state = saved["rng"]
        focus_rng.bit_generator.state = saved["focus_rng"]
        corruption.set_state(saved["corruption"])
    tic = time.monotonic()
    beta = 2 ** (-1 / HALF_LIFE)
    for step in range(start + 1, STEPS[-1] + 1):
        batch = sample(data, quotas, rng)
        if method == "focus":
            apply_focus(batch, data, event, focus_rng)
        obs, starts, actions, mask = batch
        enc = model.encode(obs, starts)
        actions = torch.from_numpy(actions)
        mask = torch.from_numpy(mask)
        t = torch.randint(8, (len(obs),), generator=corruption)
        eps = torch.randn(actions.shape, generator=corruption)
        noisy = model.signal[t, None] * actions + model.noise[t, None] * eps
        loss = (
            ((model.clean(enc, noisy, t) - actions).square() * mask).sum(-1) / mask.sum(-1)
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(averaged, weights, (1 - beta) / (1 - beta**step))
        if step % 5000 == 0:
            print(method, seed, step, round(seconds + time.monotonic() - tic, 1), flush=True)
        if step in STEPS:
            assert np.isfinite(loss.item())
            elapsed = seconds + time.monotonic() - tic
            for name, actor in (("raw", model), ("ema", ema)):
                payload = dict(actor_config=actor.cfg, actor=actor.state_dict())
                atomic(folder / f"{name}-{step}.pt", lambda f, saved=payload: torch.save(saved, f))
            payload = dict(
                step=step,
                seconds=elapsed,
                raw=model.state_dict(),
                ema=ema.state_dict(),
                optimizer=optimizer.state_dict(),
                rng=rng.bit_generator.state,
                focus_rng=focus_rng.bit_generator.state,
                corruption=corruption.get_state(),
            )
            atomic(state, lambda f, saved=payload: torch.save(saved, f))
            record(
                folder / f"time-{step}.json",
                dict(step=step, seconds=elapsed, host=os.uname().nodename),
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("method", choices=("prepare", "ordinary", "focus"))
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    if args.method == "prepare":
        decision_index(args.cache)
    else:
        fit(args.cache, args.dest, args.seed, args.method)
