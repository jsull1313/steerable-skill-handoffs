"""Native behavior cloning on the fifteen continuous success-only expert laws."""

import os
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.training import fit_checkpoints
from studies.atlas_bc import experts as atlas

EXPERTS = tuple(i for _, group in atlas.GROUPS for i in group)
BUDGET = {32: 50_000, 1152: 1_000_000}
ROOT = Path(os.environ.get("PLUNGER_RUN", ".")).resolve()
MASTER = Path(os.environ.get("PLUNGER_PAIRED_BANK", ROOT / "paired"))
MILLION = 1_000_000
N_SURFACE, N_REPEAT_STARTS, REPEATS = 131_072, 512, 256


def uniform(n, seed):
    rng = np.random.default_rng(seed)
    blue = rng.choice([-1, 1], n) * rng.uniform(0.32, 0.95, n)
    return np.column_stack((blue, rng.uniform(-0.93, 0.93, n)))


def panels():
    return uniform(N_SURFACE, 871331), uniform(N_REPEAT_STARTS, 871332)


def prepare():
    cache = MASTER / "cache"
    info = read(cache / "ready.json")
    assert info["bank"] == digest(MASTER / "sources.json")
    assert read(MASTER / "sources.json")["label_sha256"] == digest(MASTER / "original-right.npy")
    assert info["episodes"] == 2 * MILLION and info["right"] == MILLION
    original = np.load(MASTER / "original-right.npy")
    coords = np.load(cache / "scene.npy", mmap_mode="r")
    scene = coords[:MILLION]
    assert original.shape == (MILLION,) and original.dtype == bool
    np.testing.assert_array_equal(scene, coords[MILLION:])
    assert np.all((abs(scene[:, 0]) >= 0.32) & (abs(scene[:, 0]) <= 0.95))
    assert np.all(abs(scene[:, 1]) <= 0.93)
    all_xy = np.ascontiguousarray(np.concatenate((scene, *panels())))
    assert len(np.unique(all_xy.view("V16"))) == len(all_xy)

    # On the final action the empty claw finishes retracting. Red is already parked.
    length = np.load(cache / "duration.npy")
    obs = np.load(cache / "obs.npy", mmap_mode="r")
    stops = np.cumsum(length, dtype=np.int64)
    assert stops[-1] == len(obs) == info["transitions"]
    labels = np.r_[original, ~original]
    for first in range(0, len(stops), 16_384):
        block = slice(first, first + 16_384)
        last = obs[stops[block] - 1]
        left = last[:, 1] + last[:, 3] <= last[:, 13] + 1e-7
        right = last[:, 1] >= last[:, 14] - 1e-7
        assert (left ^ right).all() and (last[:, 9] == 0).all()
        np.testing.assert_array_equal(right, labels[block])

    report = {}
    for expert in EXPERTS:
        q = atlas.right_probability(expert, *scene.T)
        assert q.shape == original.shape and ((0 <= q) & (q <= 1)).all()
        right = np.random.default_rng([871330, expert]).random(len(scene)) < q
        ids = np.arange(len(scene)) + len(scene) * (right != original)
        np.testing.assert_array_equal(labels[ids], right)
        path = ROOT / "banks" / f"expert-{expert:02d}.npz"
        atomic(path, lambda f, ids=ids, right=right, q=q: np.savez(f, ids=ids, right=right, q=q))
        report[str(expert)] = dict(
            name=atlas.DESIGNS[expert][0],
            episodes=len(ids),
            right=int(right.sum()),
            expected_right=float(q.sum()),
            sha256=digest(path),
        )
    record(
        ROOT / "banks/ready.json",
        dict(master=info["bank"], experts=report, distinct_training_starts=MILLION),
    )
    print("Verified native outcomes, disjoint panels, and all fifteen sampled banks", flush=True)


def folder(expert, width):
    return ROOT / "fits" / f"expert-{expert:02d}-w{width}"


def train(expert, width):
    dest = folder(expert, width)
    bank = ROOT / "banks" / f"expert-{expert:02d}.npz"
    meta = read(ROOT / "banks/ready.json")
    assert meta["master"] == read(MASTER / "cache/ready.json")["bank"]
    signature = digest(bank)
    assert signature == meta["experts"][str(expert)]["sha256"]
    stop = BUDGET[width]
    steps = sorted({s for s in (1_000, 10_000, 50_000, 250_000, 500_000, stop) if s <= stop})
    resume = dest / "resume.pt"
    state = torch.load(resume, weights_only=True) if resume.exists() else None
    if state:
        assert (state["bank"], state["master"], state["actor_config"]["hidden"]) == (
            signature,
            meta["master"],
            width,
        )
        for s in steps:
            if s <= state["updates"]:
                assert digest(dest / f"u{s}.pt") == read(dest / f"u{s}.json")["sha256"]
        if state["updates"] == stop:
            return
    with np.load(bank) as selected:
        ids = selected["ids"]
    print(f"Loading native trajectories for expert {expert}, width {width}", flush=True)
    data = {
        k: np.load(MASTER / "cache" / (k + ".npy"))
        for k in ("obs", "episode_start", "actions", "duration")
    }
    print(f"Training on {len(ids):,} episodes through update {stop:,}", flush=True)

    def save(s, model, opt, rng):
        payload = dict(
            updates=s,
            actor_config=model.cfg,
            actor=model.state_dict(),
            optimizer=opt.state_dict(),
            sampler_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            bank=signature,
            master=meta["master"],
        )
        atomic(resume, lambda f: torch.save(payload, f))
        print(f"Saved restart at {s}", flush=True)

    for s, model in fit_checkpoints(
        data, ids, steps, hidden=width, denoising_seed=633028, resume=state, save_state=save
    ):
        if not all(torch.isfinite(v).all() for v in model.parameters()):
            raise ValueError(f"Nonfinite parameters in expert {expert} width {width} update {s}")
        path = dest / f"u{s}.pt"
        atomic(
            path, lambda f, m=model: torch.save(dict(actor_config=m.cfg, actor=m.state_dict()), f)
        )
        record(
            path.with_suffix(".json"),
            dict(expert=expert, width=width, updates=s, bank=signature, sha256=digest(path)),
        )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(1)
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "train":
        train(EXPERTS[int(sys.argv[2])], int(sys.argv[3]))
    else:
        raise ValueError(sys.argv[1])
