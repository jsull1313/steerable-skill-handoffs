"""Train and replay the two prespecified behavior-cloning designs."""

import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from filelock import FileLock

from .datasets import PATTERNS, SIZES, SPLITS, load_training_data, scene_ids, sha256, stream_cell
from .environment import PLUNGER, PURPLE, Scene
from .evaluation import evaluate_batch
from .policy import load_policy
from .training import fit_checkpoints


@dataclass(frozen=True)
class Fit:
    condition: str
    width: int
    count: int
    study: str

    @property
    def name(self):
        return (
            f"{self.condition}-n{self.count}"
            if self.study == "splits"
            else f"{self.condition}-w{self.width}"
        )


def design(study):
    if study == "splits":
        return [Fit(s, 128, n, study) for n in SIZES for s in SPLITS], (2400, 12000, 60000)
    if study == "patterns":
        return [Fit(p, w, 50, study) for p in PATTERNS for w in (32, 128, 384)], (
            2400,
            12000,
            60000,
            120000,
            240000,
        )
    raise ValueError(f"Unknown experiment {study}")


def unpack(root):
    """Verify both release assets, then unpack only the registered policy weights."""
    assets = root / "artifacts"
    expected = json.loads((root / "experiments/release-assets.json").read_text())
    for name, digest in expected.items():
        if sha256(assets / name) != digest:
            raise ValueError(f"Release asset hash mismatch: {name}")
    manifest = json.loads((root / "experiments/checkpoints.json").read_text())
    import hashlib

    with ZipFile(assets / "policy-checkpoints.zip") as bundle:
        if set(bundle.namelist()) != set(manifest):
            raise ValueError("Checkpoint index mismatch")
        for name, digest in manifest.items():
            data = bundle.read(name)
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Checkpoint hash mismatch: {name}")
            dest = assets / "checkpoints" / name
            dest.parent.mkdir(exist_ok=True, parents=True)
            with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as stream:
                stream.write(data)
            Path(stream.name).replace(dest)


def atomic_save(payload, path):
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(payload, tmp)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def train(root, study, condition, width, demos, updates, data_path, out):
    fits, standard = design(study)
    requested = sorted(set(updates or standard))
    if min(requested) < 1:
        raise ValueError("Update budgets must be positive")
    fits = [
        f
        for f in fits
        if (condition is None or f.condition == condition)
        and (width is None or width == f.width)
        and (demos is None or demos == f.count)
    ]
    if not fits:
        raise ValueError("No fit matches the condition, model width and demo count")
    data = load_training_data(data_path)
    archive_hash = sha256(data_path)
    views = root / "experiments" / study / "views.npz"
    out = out / study
    out.mkdir(parents=True, exist_ok=True)
    with np.load(views) as f:
        arrays = dict(f)
    torch.set_num_threads(2 if study == "splits" else 1)
    for fit in fits:
        ids = (
            arrays[f"{fit.condition}_{fit.count}"]
            if study == "splits"
            else arrays["episode_ids"][arrays["names"].tolist().index(fit.condition)].ravel()
        )
        prefix = fit.name
        with FileLock(out / f"{prefix}.lock"):
            milestones = [u for u in requested if not (out / f"{prefix}-u{u}.pt").exists()]
            state_file = out / f"{prefix}-resume.pt"
            signature = (study, prefix, archive_hash, sha256(views))
            previous = None
            if state_file.exists():
                previous = torch.load(
                    state_file, weights_only=True, map_location="cpu"
                )  # Local optimizer/RNG state.
                if previous["signature"] != signature:
                    raise ValueError("Resume inputs differ; choose a fresh output folder")
            if not milestones:
                continue
            if previous and min(milestones) <= previous["updates"]:
                raise ValueError(
                    "A requested earlier checkpoint is absent; use a fresh output directory"
                )

            def save_state(step, model, optimizer, rng, state_file=state_file, signature=signature):
                atomic_save(
                    dict(
                        actor_config=model.cfg,
                        actor=model.state_dict(),
                        optimizer=optimizer.state_dict(),
                        sampler_rng=rng.bit_generator.state,
                        torch_rng=torch.get_rng_state(),
                        updates=step,
                        signature=signature,
                    ),
                    state_file,
                )

            for step, model in fit_checkpoints(
                data,
                ids,
                milestones,
                hidden=fit.width,
                denoising_seed=633028 if study == "patterns" else None,
                resume=previous,
                save_state=save_state,
            ):
                dest = out / f"{prefix}-u{step}.pt"
                atomic_save(dict(actor_config=model.cfg, actor=model.state_dict()), dest)
                print(dest, flush=True)


def panel(root, study, name):
    if name == "grid":
        ids = (
            [stream_cell(i, j) for i in range(len(PURPLE)) for j in range(len(PLUNGER))]
            if study == "splits"
            else list(range(len(PURPLE) * len(PLUNGER)))
        )
        return scene_ids(), ids, 32, 633026 if study == "splits" else 884579
    if study != "splits":
        raise ValueError("The pattern study uses the grid panel")
    # Coordinates are part of the frozen evaluation design.
    file = root / "experiments/splits" / f"{name}-points.npy"
    points = np.load(file)
    return (
        [Scene(*xy) for xy in points],
        list(range(len(points))),
        64 if name == "held-out" else 32,
        633027 if name == "held-out" else 842913,
    )


def evaluate(root, study, name, checkpoints, out, limit=None):
    torch.set_num_threads(1)
    scenes, ids, repeats, seed = panel(root, study, name)
    if limit is not None and not 1 <= limit <= len(scenes):
        raise ValueError("Invalid scene limit")
    scenes, ids = scenes[:limit], ids[:limit]
    batch = 2 if repeats == 64 else 4
    for checkpoint in checkpoints:
        model = load_policy(checkpoint)
        parts = [
            evaluate_batch(model, scenes[i : i + batch], ids[i : i + batch], repeats, seed)
            for i in range(0, len(scenes), batch)
        ]
        o = np.concatenate(parts)
        values = dict(outcomes=o, noise_seed=seed, checkpoint_sha256=sha256(checkpoint))
        if name == "grid" and len(scenes) == len(PURPLE) * len(PLUNGER):
            values.update(
                outcomes=o.reshape(len(PURPLE), len(PLUNGER), repeats),
                purple=PURPLE,
                plunger=PLUNGER,
            )
        else:
            values["points"] = np.array([(s.purple, s.plunger) for s in scenes])
        directory = out / study / (name if limit is None else f"{name}-first-{limit}")
        directory.mkdir(parents=True, exist_ok=True)
        dest = directory / f"{checkpoint.stem}.npz"
        with tempfile.NamedTemporaryFile(dir=directory, suffix=".npz", delete=False) as f:
            np.savez_compressed(f, **values)
        Path(f.name).replace(dest)
        print(dest, flush=True)
