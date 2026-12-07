"""Side-blind diffusion BC on eight uniform continuous-start demonstration datasets."""

import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch

from plunger_bc.training import fit_checkpoints

ROOT = Path(os.environ.get("PLUNGER_RUN", ".")).resolve()
WIDTHS = (32, 128, 384)
BUDGETS = (480, 4800, 48000, 480000)
RATES = (50, 90)
FITS = [(rate, n, width) for rate in RATES for n in BUDGETS for width in WIDTHS]
STEPS = (1000, 5000, 10000, 20000, 50000, 100000, 150000, 200000)
STAGES = (20000, 100000, 200000)
INIT, SAMPLER, CORRUPTION = 633023, 633024, 633028


def read(path):
    return json.loads(path.read_text())


def atomic(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.partial")
    try:
        with tmp.open("wb") as f:
            writer(f)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def record(path, obj):
    atomic(path, lambda f: f.write((json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def folder(task):
    r, n, w = FITS[task]
    return ROOT / "fits" / f"right{r}-n{n}-w{w}"


def prepare(rate):
    verified = read(ROOT / "banks/verification.json")["datasets"]
    expected = {r["episodes"]: r for r in verified if round(100 * r["probability_right"]) == rate}
    path = ROOT / "banks" / expected[480000]["file"]
    assert digest(path) == expected[480000]["sha256"]
    dest = ROOT / "cache" / str(rate)
    dest.mkdir(parents=True, exist_ok=True)
    with ZipFile(path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        n, t = manifest["episodes"], manifest["transitions"]
        arrays = {}
        for name, shape, dtype in [
            ("obs", (t, 26), "float32"),
            ("actions", (t, 2), "float32"),
            ("episode_start", (n, 23), "float32"),
            ("duration", (n,), "int32"),
            ("scene", (n, 2), "float64"),
            ("right", (n,), "int8"),
        ]:
            arrays[name] = np.lib.format.open_memmap(
                dest / (name + ".npy"), "w+", dtype=dtype, shape=shape
            )
        ep = step = 0
        for row in manifest["shards"]:
            payload = archive.read(row["path"])
            assert hashlib.sha256(payload).hexdigest() == row["sha256"] and ep == row["first"]
            end = row["end"]
            nxt = step + row["transitions"]
            with np.load(io.BytesIO(payload)) as z:
                arrays["duration"][ep:end] = np.diff(z["offsets"])
                for k in ("scene", "right", "episode_start"):
                    arrays[k][ep:end] = z[k]
                for k in ("obs", "actions"):
                    arrays[k][step:nxt] = z[k]
            ep = end
            step = nxt
        assert (ep, step) == (n, t)
        for arr in arrays.values():
            arr.flush()
        for budget, r in expected.items():
            assert (
                arrays["duration"][:budget].sum() == r["transitions"]
                and arrays["right"][:budget].sum() == r["right"]
            )
    record(dest / "ready.json", dict(bank=expected[480000]["sha256"], episodes=n, transitions=t))


def train(task, stop):
    rate, n, width = FITS[task]
    src = ROOT / "cache" / str(rate)
    signature = read(src / "ready.json")["bank"]
    dest = folder(task)
    resume = dest / "resume.pt"
    state = torch.load(resume, weights_only=True) if resume.exists() else None
    if state is not None:
        assert (state["bank"], state["budget"], state["actor_config"]["hidden"]) == (
            signature,
            n,
            width,
        )
    first = 0 if state is None else state["updates"]
    for s in STEPS:
        if s <= min(first, stop):
            assert digest(dest / f"u{s}.pt") == read(dest / f"u{s}.json")["sha256"]
    if first >= stop:
        return

    def take(key, count):
        return np.array(np.load(src / (key + ".npy"), mmap_mode="r")[:count], copy=True)

    duration = take("duration", n)
    steps = int(duration.sum())
    data = dict(
        duration=duration,
        episode_start=take("episode_start", n),
        obs=take("obs", steps),
        actions=take("actions", steps),
    )

    def save(s, model, opt, rng):
        payload = dict(
            updates=s,
            actor_config=model.cfg,
            actor=model.state_dict(),
            optimizer=opt.state_dict(),
            sampler_rng=rng.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            bank=signature,
            budget=n,
        )
        atomic(resume, lambda f: torch.save(payload, f))

    milestones = [s for s in STEPS if s <= stop]
    for s, m in fit_checkpoints(
        data,
        np.arange(n),
        milestones,
        hidden=width,
        denoising_seed=CORRUPTION,
        resume=state,
        save_state=save,
    ):
        assert all(torch.isfinite(v).all() for v in m.parameters())
        weight = dest / f"u{s}.pt"
        atomic(
            weight,
            lambda f, model=m: torch.save(
                dict(actor_config=model.cfg, actor=model.state_dict()), f
            ),
        )
        record(
            dest / f"u{s}.json",
            dict(
                updates=s, width=width, episodes=n, rate=rate, bank=signature, sha256=digest(weight)
            ),
        )
        print(dest.name, s, flush=True)
    assert read(dest / f"u{stop}.json")["updates"] == stop


if __name__ == "__main__":
    import sys

    torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    if sys.argv[1] == "prepare":
        prepare(RATES[int(sys.argv[2])])
    elif sys.argv[1] == "train":
        train(int(sys.argv[2]), int(sys.argv[3]))
    else:
        raise ValueError(sys.argv)
