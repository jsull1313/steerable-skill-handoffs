"""Train one classic diffusion policy on native, resampled, or weighted episodes."""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
import torch
from anchors import BANK_SIZE, episode_ids, observe
from design import SCENES, atomic, digest, read, record
from learning import open_data
from train import HALF_LIFE, STEPS, WIDTH

from plunger_bc.policy import DiffusionPolicy

CONDITIONS = ((600, "native"), (600, "balanced"), (600, "weighted"),
              (900, "balanced"), (900, "weighted"))


def fit_name(nright, method, seed):
    return f"right{nright}-{method}-seed{seed}"


def draw(ncells, nright, method, ordinary, focused, bank_size=BANK_SIZE):
    p = 0.5 if method == "balanced" else nright / bank_size
    oc = ordinary.integers(ncells, size=192)
    fc = np.repeat(focused.integers(ncells, size=32), 2)
    u = focused.random(32)
    fr = np.column_stack([u < p, (1 - u) <= p]).ravel()
    right = np.r_[ordinary.random(192) < p, fr]
    r = np.r_[ordinary.random(192), focused.random(64)]
    nleft = bank_size - nright
    slots = (r * np.where(right, nright, nleft)).astype(np.int64) + right * nleft
    weights = np.ones(len(r), np.float32)
    if method == "weighted":
        weights[:] = 0.5 * bank_size / np.where(right, nright, nleft)
    return np.r_[oc, fc], slots, right, weights


def audit_draws(nright, method, bank_size=BANK_SIZE):
    ordinary = np.random.default_rng(854)
    focused = np.random.default_rng(976)
    counts = np.zeros((2, 2), np.int64)
    masses = np.zeros((2, 2))
    for _ in range(1024):
        cells, slots, right, weights = draw(len(SCENES), nright, method, ordinary, focused, bank_size)
        assert np.array_equal(cells[192::2], cells[193::2])
        assert np.array_equal(right, slots >= bank_size - nright)
        assert slots.min() >= 0 and slots.max() < bank_size
        if method == "balanced":
            assert np.all(right[192::2] != right[193::2])
        for i, ix in enumerate((slice(0, 192), slice(192, None))):
            counts[i] += np.bincount(right[ix], minlength=2)
            masses[i] += np.bincount(right[ix], weights=weights[ix], minlength=2)
    sampled = counts[:, 1] / counts.sum(1)
    weighted = masses[:, 1] / masses.sum(1)
    assert np.allclose(sampled, 0.5 if method == "balanced" else nright / bank_size, atol=.009)
    assert np.allclose(weighted, nright / bank_size if method == "native" else .5, atol=.009)
    return dict(sampled_right_ordinary_focused=sampled.tolist(),
                weighted_right_ordinary_focused=weighted.tolist())


def get_indices(root, nright, ends, bank_size=BANK_SIZE, bank_name=None):
    indices = np.empty((len(SCENES), bank_size), np.int32)
    seen = np.zeros(len(indices), bool)
    fingerprints = []
    for fold in (0, 1):
        path = root / "indices" / f"anchors-{bank_name if bank_name is not None else nright}-{fold}.npz"
        with np.load(path) as part:
            cells, anchors = part["cells"], part["anchors"]
            if (not np.array_equal(part["nright"], nright) or part["fold"] != fold or seen[cells].any()
                    or len(np.unique(cells)) != len(cells)):
                raise ValueError("Invalid selector fold")
            if anchors.shape != (len(cells), bank_size):
                raise ValueError("Anchor file has the wrong bank size")
            counts = nright if np.ndim(nright) == 0 else nright[cells, None]
            ids = episode_ids(cells[:, None], np.arange(bank_size), counts, bank_size)
            start, stop = ends[ids], ends[ids + 1]
            if not ((anchors >= start) & (anchors + 4 <= stop) & ((anchors - start) % 4 == 0)).all():
                raise ValueError("Anchor outside its episode or off execution boundary")
            indices[cells] = anchors
            seen[cells] = True
        fingerprints.append(digest(path))
    if not seen.all():
        raise ValueError("Incomplete selector folds")
    return indices, fingerprints


def batch(data, indices, nright, method, ordinary, focused):
    bank_size = indices.shape[1]
    cells, slots, _, weights = draw(len(indices), nright, method, ordinary, focused, bank_size)
    eps = episode_ids(cells, slots, nright, bank_size)
    ends = data["ends"]
    stops = ends[eps + 1]
    anchors = np.r_[ordinary.integers(ends[eps[:192]], stops[:192]),
                    indices[cells[192:], slots[192:]]]
    rows = anchors[:, None] + np.arange(4)
    action = data["actions"][np.minimum(rows, stops[:, None] - 1)].reshape(len(cells), 8)
    mask = np.repeat(rows < stops[:, None], 2, axis=1)
    return observe(data, anchors), data["starts"][cells], action, mask, weights


def fit(cache, root, task, steps=STEPS):
    arm, seed = divmod(task, 3)
    nright, method = CONDITIONS[arm]
    train_condition(cache, root, nright, method, seed, BANK_SIZE, steps)


def train_condition(cache, root, nright, method, seed, bank_size, steps=STEPS):
    name = fit_name(nright, method, seed)
    directory = root / "fits" / name
    directory.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    data = open_data(cache)
    indices, hashes = get_indices(root, nright, data["ends"], bank_size)
    config = dict(right_per_start=nright, method=method, seed=seed, width=WIDTH, updates=list(steps),
                  per_start=bank_size, anchor_hashes=hashes, source=read(root / "source-cache.json"),
                  sample_audit=audit_draws(nright, method, bank_size))
    def sample_batch(ordinary, focused):
        return batch(data, indices, nright, method, ordinary, focused)
    train_policy(directory, name, config, seed, steps, sample_batch, use_ema=True)


def train_policy(directory, name, config, seed, steps, sample_batch, use_ema):
    """Optimize and resume a seed with the specified batch sampler and deployed weights."""
    directory.mkdir(parents=True, exist_ok=True)
    manifest = directory / "manifest.json"
    if manifest.exists() and read(manifest) != config:
        raise ValueError("Configuration differs from an existing fit")
    record(manifest, config)
    print(name, config.get("sample_audit", ""), flush=True)
    offset = seed * 1009
    torch.manual_seed(633023 + offset)
    ordinary = np.random.default_rng(633024 + offset)
    focused = np.random.default_rng(372119 + offset)
    corruption = torch.Generator().manual_seed(633028 + offset)
    model = DiffusionPolicy(hidden=WIDTH)
    ema = copy.deepcopy(model).requires_grad_(False) if use_ema else None
    optimizer = torch.optim.Adam(model.parameters(), lr=.0003)
    weights = list(model.parameters())
    averaged = list(ema.parameters()) if use_ema else []
    beta = 2 ** (-1 / HALF_LIFE)
    resume = directory / "resume.pt"
    cursor, seconds = 0, 0.
    if resume.is_file():
        saved = torch.load(resume, weights_only=True)
        cursor, seconds = saved["step"], saved["seconds"]
        model.load_state_dict(saved["raw"])
        if use_ema:
            ema.load_state_dict(saved["ema"])
        optimizer.load_state_dict(saved["optimizer"])
        ordinary.bit_generator.state = saved["ordinary"]
        focused.bit_generator.state = saved["focused"]
        corruption.set_state(saved["corruption"])
    tic = time.monotonic()
    for step in range(cursor + 1, steps[-1] + 1):
        obs, starts, action, mask, weight = sample_batch(ordinary, focused)
        actions = torch.from_numpy(action)
        mask = torch.from_numpy(mask)
        t = torch.randint(8, (len(obs),), generator=corruption)
        eps = torch.randn(actions.shape, generator=corruption)
        noisy = model.signal[t, None] * actions + model.noise[t, None] * eps
        pred = model.clean(model.encode(obs, starts), noisy, t)
        per_example = ((pred - actions).square() * mask).sum(-1) / mask.sum(-1)
        loss = (torch.from_numpy(weight) * per_example).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if use_ema:
            with torch.no_grad():
                torch._foreach_lerp_(averaged, weights, (1 - beta) / (1 - beta**step))
        if step in steps:
            if not torch.isfinite(loss).item():
                raise ValueError("Nonfinite denoising loss")
            elapsed = seconds + time.monotonic() - tic
            actors = (("raw", model), ("ema", ema)) if use_ema else (("raw", model),)
            for kind, actor in actors:
                payload = dict(actor_config=actor.cfg, actor=actor.state_dict())
                atomic(directory / f"{kind}-{step}.pt", lambda f, obj=payload: torch.save(obj, f))
            payload = dict(step=step, seconds=elapsed, raw=model.state_dict(), ema=ema.state_dict() if use_ema else None,
                           optimizer=optimizer.state_dict(), ordinary=ordinary.bit_generator.state,
                           focused=focused.bit_generator.state, corruption=corruption.get_state())
            atomic(resume, lambda f, obj=payload: torch.save(obj, f))
            record(directory / f"time-{step}.json", dict(step=step, seconds=elapsed))
            print(name, step, float(loss.detach()), elapsed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("task", type=int, choices=range(3 * len(CONDITIONS)))
    args = parser.parse_args()
    fit(args.cache, args.root, args.task)
