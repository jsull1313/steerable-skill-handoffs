"""Paired fresh and pretrained BC on the starting policies' own successful trajectories."""

import argparse
import platform
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import load_policy
from studies.atlas_bc.fair import train_upsampling_control
from studies.atlas_bc.study import uniform
from studies.policy_adaptation import cloning, evaluation
from studies.policy_adaptation.run import DESIGNS, ROOT, SOURCES, source_hashes

UPDATES = (256, 2500, 25000)
ARMS = ("scratch_balanced", "pretrained_balanced", "pretrained_uniform")
DEFAULT_ARCHIVE = ROOT / "outputs/policy-adaptation/archived-pilot/pilot"
DEFAULT_OUT = ROOT / "outputs/initialization-pilot"


def prepare_view(root, bank, mode):
    spec = bank / "banks/self"
    meta = read(spec / "ready.json")
    view = spec / "view.npz"
    if (
        digest(view) != meta["view_sha256"]
        or digest(bank / "bank-outcomes.npz") != meta["cache_id"]
    ):
        raise ValueError("Rollout archive or training view checksum mismatch")
    target = root / "banks" / mode
    if mode == "balanced":
        atomic(target / "view.npz", lambda f: f.write(view.read_bytes()))
    else:
        with np.load(view) as data:
            ids = data["ids"]
        weights = np.full(len(ids), 1 / len(ids))
        atomic(target / "view.npz", lambda f: np.savez(f, ids=ids, episode_weight=weights))
    record(
        target / "ready.json",
        dict(cache_id=meta["cache_id"], view_sha256=digest(target / "view.npz")),
    )


def trial(root, name, seed, archive, steering, hashes):
    design = DESIGNS["pilot"]
    filename, token, _ = SOURCES[name]
    source = ROOT / "models" / filename
    if digest(source) != token:
        raise ValueError(f"Unexpected source weights for {name}")
    archived = archive / name / f"s{seed}"
    dest = root / name / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    layout_seed, noise_seed = 722000 + 2 * seed, 722001 + 2 * seed
    layouts = uniform(design.rounds * design.layouts_per_round, layout_seed).reshape(
        design.rounds, design.layouts_per_round, 2
    )
    config = dict(
        source=name,
        source_sha256=token,
        seed=seed,
        design=asdict(design),
        updates=list(UPDATES),
        seed_layout=layout_seed,
        seed_noise=noise_seed,
        code=hashes,
        torch=str(torch.__version__),
        numpy=np.__version__,
        python=platform.python_version(),
    )
    config_path = dest / "design.json"
    if config_path.exists() and config != read(config_path):
        raise ValueError(f"Design changed, please choose a new output directory: {dest}")
    record(config_path, config)
    if (archived / "result.json").exists():
        old = read(archived / "design.json")
        if (old["source_sha256"], old["design"], old["seed_noise"]) != (
            token,
            asdict(design),
            noise_seed,
        ):
            raise ValueError("Previous pilot design mismatch")
        bank = archived / "bc"
    else:
        bank = dest / "bank"
        cloning.collect(bank, load_policy(source), layouts, noise_seed)
    with np.load(bank / "bank-outcomes.npz") as data:
        np.testing.assert_array_equal(data["layouts"], layouts)
        assert data["outcomes"].size == 7680
    for mode in ("balanced", "uniform"):
        prepare_view(dest, bank, mode)
    evaluation.evaluate(dest / "evaluation/source", source, design, steering)
    for arm in ARMS:
        mode = "uniform" if arm == "pretrained_uniform" else "balanced"
        initial = None if arm == "scratch_balanced" else source
        for n in UPDATES:
            fits = train_upsampling_control(
                dest, bank / "cache", mode, seed, n, initial_policy=initial
            )
            policy = fits / f"ema-{n}.pt"
            receipt = read(policy.with_suffix(".json"))
            if digest(policy) != receipt["sha256"] or receipt.get("initial_policy_sha256") != (
                token if initial else None
            ):
                raise ValueError("Model receipt mismatch")
            metrics_dir = dest / "evaluation" / arm / str(n)
            metrics = evaluation.evaluate(metrics_dir, policy, design, steering)
            if bank == archived / "bc" and arm == "scratch_balanced" and n in (256, 25000):
                previous_path = bank / "fits" / f"self-nearest-s{seed}" / f"ema-{n}.pt"
                models = [
                    torch.load(path, weights_only=True)["actor"] for path in (previous_path, policy)
                ]
                for key in models[0]:
                    torch.testing.assert_close(models[0][key], models[1][key], rtol=0, atol=0)
                old_arm = "upsampling" if n == 25000 else "upsampling_matched_steps"
                for panel in ("outcomes.npz", "delivery.npz"):
                    with (
                        np.load(archived / "evaluation" / old_arm / panel) as a,
                        np.load(metrics_dir / panel) as b,
                    ):
                        for key in a.files:
                            np.testing.assert_array_equal(a[key], b[key])
            print(name, seed, arm, n, "J4", round(metrics["J4"] * 100, 2), flush=True)
    record(
        dest / "complete.json",
        dict(
            bank_sha256=digest(bank / "bank-outcomes.npz"),
            views={
                mode: read(dest / "banks" / mode / "ready.json")["view_sha256"]
                for mode in ("balanced", "uniform")
            },
            archive_reproduced=bank == archived / "bc",
            source=name,
            seed=seed,
            **read(bank / "collection.json"),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 8, 9])
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    steering = evaluation.steering_assets(ROOT)
    hashes = source_hashes()
    hashes[str(Path(__file__).relative_to(ROOT))] = digest(Path(__file__))
    for name in args.sources:
        for seed in args.seeds:
            folder = args.out / name / f"s{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            with FileLock(folder / "writer.lock"):
                trial(args.out, name, seed, args.archive, steering, hashes)


if __name__ == "__main__":
    main()
