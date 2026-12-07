"""Published demonstration archives, episode indices, and reproducible expert collection."""

import hashlib
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .distributions import candidate_maps, gradual_maps
from .environment import PLUNGER, PURPLE, PlungerEnv, Scene
from .expert import expert_episode

SPLITS = ("even", "right90")
SIZES = (10, 20, 50)
STREAM_ROWS = (*range(15), *range(17, 32))
PATTERNS = (
    "purple-side-split",
    "same-side-quadrants",
    "wavy-boundary",
    "diagonal-gradient",
    "broad-checkerboard",
    "single-cell-checkerboard",
    "alternating-rows",
    "alternating-columns",
    "soft-rings",
    "balanced-shuffle",
    "plunger-ramp",
    "soft-quadrants",
    "curved-wave",
    "two-local-preferences",
)


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def scene_ids():
    return [Scene(p, c) for p in PURPLE for c in PLUNGER]


def stream_cell(row, col):
    """Stable physical-coordinate stream used for expert generation and the split grid."""
    return STREAM_ROWS[row] * len(PLUNGER) + col


def demo_rng(row, col, right, rep):
    return np.random.default_rng([723041, stream_cell(row, col), int(right), rep])


def make_views():
    """Select episodes in file order (scene, side, replicate)."""
    pool = np.arange(len(PURPLE) * len(PLUNGER) * 100, dtype=np.int32).reshape(-1, 2, 50)

    def select(right, total):
        return np.stack(
            [
                np.r_[cell[0, : total - nr], cell[1, :nr]]
                for cell, nr in zip(pool, right, strict=True)
            ]
        )

    splits = {}
    for n in SIZES:
        for split, nr in [("even", n // 2), ("right90", n - n // 10)]:
            splits[f"{split}_{n}"] = select(np.full(len(pool), nr), n).ravel()
    counts = np.stack(
        [np.rint(50 * p.T).astype(np.int16) for _, _, p in candidate_maps() + gradual_maps()]
    )
    patterns = dict(
        episode_ids=np.stack([select(c.ravel(), 50) for c in counts]),
        right_counts=counts,
        names=np.array(PATTERNS),
        purple=PURPLE,
        plunger=PLUNGER,
    )
    return splits, patterns


def load_training_data(archive):
    fields = {k: [] for k in ("obs", "actions", "episode_start", "duration")}
    with ZipFile(archive) as bundle:
        manifest = json.loads(bundle.read("manifest.json"))
        for shard in manifest["shards"]:
            payload = bundle.read(shard["path"])
            if hashlib.sha256(payload).hexdigest() != shard["sha256"]:
                raise ValueError(f"Damaged expert shard: {shard['path']}")
            with np.load(io.BytesIO(payload)) as arrays:
                for k in fields:
                    fields[k].append(arrays[k])
    return {k: np.concatenate(v) for k, v in fields.items()}


def collect_row(row):
    """Build one independent shard; a row contains 3,200 complete episodes."""
    fields = {
        k: []
        for k in (
            "obs",
            "actions",
            "episode_start",
            "final_obs",
            "duration",
            "right",
            "layout_seed",
            "replicate",
        )
    }
    with PlungerEnv() as env:
        for col, c in enumerate(PLUNGER):
            for right in (False, True):
                for rep in range(50):
                    scene = Scene(PURPLE[row], c)
                    obs, actions, start, final = expert_episode(
                        env, scene, 1 if right else -1, demo_rng(row, col, right, rep)
                    )
                    values = (
                        obs,
                        actions,
                        start,
                        final,
                        len(obs),
                        right,
                        row * len(PLUNGER) + col,
                        rep,
                    )
                    for k, v in zip(fields, values, strict=True):
                        fields[k].append(v)
    arrays = {
        k: np.concatenate(v) if k in ("obs", "actions") else np.asarray(v)
        for k, v in fields.items()
    }
    arrays["offsets"] = np.r_[0, arrays["duration"].cumsum()]
    return arrays


def collect_archive(path):
    """Write a complete training archive atomically, one purple row at a time."""
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        tmp = Path(tmp)
        rows = []
        with ZipFile(tmp / "collection.zip", "w") as bundle:
            for i in range(len(PURPLE)):
                a = collect_row(i)
                p = tmp / f"row-{i:02}.npz"
                np.savez_compressed(p, **a)
                key = f"shards/{p.name}"
                bundle.write(p, key)
                rows.append(dict(path=key, sha256=sha256(p), transitions=int(a["offsets"][-1])))
            splits, _ = make_views()
            np.savez_compressed(tmp / "views.npz", **splits)
            bundle.write(tmp / "views.npz", "views.npz")
            bundle.writestr(
                "manifest.json",
                json.dumps(
                    dict(
                        shards=rows,
                        episodes=96000,
                        transitions=sum(r["transitions"] for r in rows),
                        purple_centers=PURPLE.tolist(),
                        plunger_centers=PLUNGER.tolist(),
                        collection_stream_rows=STREAM_ROWS,
                    )
                ),
            )
        (tmp / "collection.zip").replace(path)
