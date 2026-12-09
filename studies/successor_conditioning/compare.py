"""Adapt five frozen clearance actors using shared measured B/C handoffs."""

import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene
from studies.handoff_steering.atlas_five import BUDGETS, POLICIES, ROOT, load_frozen
from studies.handoff_steering.learned_comparison import fit, load_data, run_panel, save_data
from studies.handoff_steering.rollouts import sample_scenes

METHODS = ("direct", "assisted", "conditional", "specialists")
CELLS = [
    (actor, n, method, repeat)
    for repeat in range(5)
    for n in (BUDGETS if repeat == 0 else (1024,))
    for actor in POLICIES
    for method in METHODS
]
DEST = Path("outputs/successor-conditioning")
LAYOUT_SEED, NOISE_SEED, LAYOUTS = 892641, 892642, 1024
UPDATES, BATCH, RATE = 650, 128, 0.0001


def cell_path(actor, n, method, repeat):
    return DEST / f"actor-{actor:02d}" / f"n{n}-{method}-r{repeat}"


def prefix(bank, n):
    chunks = bank["episode"] < n
    return {
        key: value[chunks] if key in ("episode", "x", "first") else value[:n]
        for key, value in bank.items()
    }


def rollout_cost(bank, extra=None):
    clear = bank["ending"] >= 0
    succ = bank["successor_steps"]
    np.testing.assert_array_equal(succ > 0, np.tile(clear[:, None], (1, 2)))
    assert not bank["delivered"][~clear].any()
    extra_a = len(extra["ending"]) if extra is not None else 0
    return dict(
        A=len(clear) + extra_a,
        A_labeled=len(clear),
        A_only=extra_a,
        B=int((succ[:, 0] > 0).sum()),
        C=int((succ[:, 1] > 0).sum()),
        A_steps=int(bank["a_steps"].sum()) + (int(extra["a_steps"].sum()) if extra_a else 0),
        B_steps=int(succ[:, 0].sum()),
        C_steps=int(succ[:, 1].sum()),
        positive_B=int(bank["delivered"][:, 0].sum()),
        positive_C=int(bank["delivered"][:, 1].sum()),
    )


def train_scorer(bank, extra, seed):
    classifier = None
    if extra is None:
        data, targets = bank, bank["delivered"]
    else:
        clear = bank["ending"] >= 0
        classifier = fit(bank["endpoint"][clear], bank["delivered"][clear], seed + 1)
        data = extra
        with torch.inference_mode():
            targets = classifier(torch.from_numpy(extra["endpoint"])).sigmoid().numpy()
        targets[extra["ending"] < 0] = 0
    ids = data["episode"]
    weights = torch.tensor(1 / np.bincount(ids)[ids], dtype=torch.float32)
    return fit(data["x"], targets[ids], seed, weights), classifier


class RequestPolicy:
    """Use a previously unused code coordinate in the pretrained actor's input."""

    def __init__(self, actor, task):
        self.actor, self.task, self.chunk = actor, task, actor.chunk

    def encode(self, obs, start):
        encoded = self.actor.encode(obs, start)
        encoded[:, -self.actor.n_codes + self.task] = 1
        return encoded

    def sample(self, encoded, generator):
        return self.actor.sample(encoded, generator=generator)


def training_chunks(actor, bank):
    # The original rollout logger stored reset coordinates, decision observations and
    # proposed chunks. Only the prefix through the actual termination is an action target.
    ids, x = bank["episode"], bank["x"]
    order = np.argsort(ids, kind="stable")
    ids, x = ids[order], x[order]
    counts = np.bincount(ids, minlength=len(bank["starts"]))
    np.testing.assert_array_equal(counts, (bank["a_steps"] + actor.chunk - 1) // actor.chunk)
    offsets = counts.cumsum() - counts
    with MirroredPlungerEnv(render_mode=None) as env:
        starts = []
        for i, xy in enumerate(bank["starts"]):
            first_obs, _ = env.reset(options={"scene": MirroredScene(*xy)})
            np.testing.assert_array_equal(first_obs, x[offsets[i], 2 : 2 + actor.obs_dim])
            starts.append(env.descriptor())
    encoded = actor.encode(x[:, 2 : 2 + actor.obs_dim], np.array(starts)[ids])
    steps_left = bank["a_steps"][ids] - (np.arange(len(ids)) - offsets[ids]) * actor.chunk
    mask = np.arange(actor.chunk)[None, :] < steps_left[:, None]
    action = x[:, -actor.dim :].reshape(-1, actor.chunk, 2).copy()
    # Pad with the last executed action before corrupting the clean chunk with noise.
    last = mask.sum(1) - 1
    action = np.where(mask[:, :, None], action, action[np.arange(len(ids)), last, None, :])
    return (
        encoded,
        torch.from_numpy(action.reshape(-1, actor.dim)),
        torch.tensor(mask.repeat(2, axis=1), dtype=torch.float32),
        offsets,
        counts,
    )


def adapt(base, bank, data, tasks, seed, conditional):
    actor = copy.deepcopy(base)
    pools = {task: np.flatnonzero(bank["delivered"][:, task]) for task in tasks}
    supported = [task for task in tasks if len(pools[task])]
    if not supported:
        return actor, 0
    if conditional:
        # Both requests induce the exact native denoiser on update zero.
        with torch.no_grad():
            i = actor.obs_dim + actor.start_dim
            actor.head[0].weight[:, i : i + 2].zero_()
    encoded, actions, masks, offsets, counts = data
    gen = np.random.default_rng(seed)
    torch.manual_seed(seed)
    opt = torch.optim.Adam(actor.parameters(), lr=RATE)
    actor.train()
    for _ in range(UPDATES):
        goals = gen.choice(supported, size=BATCH)
        episode = np.empty(BATCH, dtype=int)
        for goal in supported:
            pick = goals == goal
            episode[pick] = gen.choice(pools[goal], size=pick.sum())
        rows = offsets[episode] + gen.integers(counts[episode])
        batch = encoded[rows]
        if conditional:
            batch[np.arange(BATCH), actor.obs_dim + actor.start_dim + goals] = 1
        loss = actor.denoising_loss(batch, actions[rows], masks[rows]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    if not torch.isfinite(loss):
        raise ValueError("Nonfinite fine-tuning loss")
    return actor.eval(), UPDATES


def run_cell(idx, n, method, repeat, out, *, save_weights=True):
    if (out / "result.json").is_file():
        return
    base, successors, actor_hash = load_frozen(idx)
    source = ROOT / f"actor-{idx:02d}"
    assert read(source / "sources.json")["actor_sha256"] == actor_hash
    bank = prefix(load_data(source / "labeled.npz"), n)
    extra = load_data(source / "extra.npz") if method == "assisted" else None
    costs = rollout_cost(bank, extra)
    seed = 731 + 100 * repeat
    score = None
    candidates = 1
    start_time = time.monotonic()
    if method in ("direct", "assisted"):
        score, classifier = train_scorer(bank, extra, seed)
        policies = [base, base]
        candidates = 4
        models = {"steerer": score.state_dict()}
        if classifier is not None:
            models["classifier"] = classifier.state_dict()
        updates = [UPDATES] * len(models)
    else:
        data = training_chunks(base, bank)
        if method == "conditional":
            actor, steps = adapt(base, bank, data, (0, 1), seed, True)
            policies = [RequestPolicy(actor, task) for task in range(2)]
            models = {"conditional": actor.state_dict()}
            updates = [steps]
        else:
            fits = [adapt(base, bank, data, (task,), seed + task, False) for task in range(2)]
            policies, updates = zip(*fits, strict=True)
            models = {
                task: actor.state_dict() for task, actor in zip(("B", "C"), policies, strict=True)
            }
    train_seconds = time.monotonic() - start_time
    if save_weights:
        atomic(out / "models.pt", lambda stream: torch.save(models, stream))
    starts = sample_scenes(LAYOUTS, LAYOUT_SEED)
    known = set(map(tuple, bank["starts"]))
    if extra is not None:
        known.update(map(tuple, extra["starts"]))
    assert known.isdisjoint(map(tuple, starts))
    trials = []
    clock = time.monotonic()
    for task, actor in enumerate(policies):
        trials.append(
            run_panel(
                actor,
                successors,
                starts,
                NOISE_SEED,
                task=task,
                tasks=(task,),
                k=candidates,
                scorer=score,
                mode="every",
            )
        )
    arrays = dict(starts=starts)
    for key in ("delivered", "successor_steps", "ending", "motor_draws", "a_steps"):
        arrays[key] = np.column_stack(
            [
                trial[key][:, t] if key in ("delivered", "successor_steps") else trial[key]
                for t, trial in enumerate(trials)
            ]
        )
    np.testing.assert_array_equal(arrays["successor_steps"] > 0, arrays["ending"] >= 0)
    np.testing.assert_array_equal(
        arrays["motor_draws"], candidates * ((arrays["a_steps"] + 3) // 4)
    )
    assert not arrays["delivered"][arrays["ending"] < 0].any()
    save_data(out / "trials.npz", **arrays)
    record(
        out / "result.json",
        dict(
            actor=idx,
            n=n,
            method=method,
            repeat=repeat,
            seed=seed,
            actor_sha256=actor_hash,
            bank_sha256=digest(source / "labeled.npz"),
            extra_sha256=digest(source / "extra.npz") if extra is not None else None,
            cost=costs,
            updates=list(updates),
            train_seconds=train_seconds,
            evaluation_seconds=time.monotonic() - clock,
            job=os.environ.get("SLURM_JOB_ID"),
            B=float(arrays["delivered"][:, 0].mean()),
            C=float(arrays["delivered"][:, 1].mean()),
            delivery=float(arrays["delivered"].mean()),
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(CELLS)))
    torch.set_num_threads(1)
    cell = CELLS[parser.parse_args().index]
    run_cell(*cell, cell_path(*cell))
