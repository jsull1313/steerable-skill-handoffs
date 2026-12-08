"""Compare online Lucas adaptation with fresh diffusion BC on a frozen rollout bank."""

import argparse
import csv
import io
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import load_policy
from studies.atlas_bc.study import uniform
from studies.policy_adaptation import cloning, evaluation, lucas

ROOT = Path(__file__).resolve().parents[2]
# Archived clearance is used only to set each Lucas training floor.
SOURCES = {
    "right90": (
        "clearance-right90-plain.pt",
        "d20c990f0a0367d6f6030f927e1c6630c346b1b82efb8a4f6b739fbffd3b5dd8",
        0.9984970092773438,
    ),
    "ramp": (
        "clearance-smooth.pt",
        "de02bdabe79c0d18f19685fc22868ff4c578c05c926cb440852887fe819a74fa",
        0.999542236328125,
    ),
    "specialist": (
        "clearance-b-specialist.pt",
        "e3ffdbb37e5f900f8501254201423c809a0eaa84236d1c7bc60dd696213e348c",
        0.9855499267578125,
    ),
}


@dataclass(frozen=True)
class Design:
    rounds: int
    layouts_per_round: int
    bc_updates: int
    test_starts: int
    test_repeats: int
    chain_starts: int
    chain_repeats: int
    panel_seed_offset: int


DESIGNS = {
    "full": Design(512, 8, 200_000, 512, 256, 128, 4, 0),
    "pilot": Design(64, 8, 25_000, 128, 64, 32, 2, 100_000),
    "smoke": Design(2, 8, 128, 16, 8, 8, 1, 200_000),
}
MARGIN = 0.005
ARMS = ("source", "lucas", "upsampling", "upsampling_matched_steps")
METRICS = (
    "success",
    "fair_rms_pp",
    "valid",
    "J4",
    "B_available_4",
    "C_available_4",
    "layouts_with_both_sides",
    "delivery_B_k4",
    "delivery_C_k4",
    "delivery_k1",
    "delivery_k4",
)


def source_hashes():
    directories = ("src/plunger_bc", "studies/policy_adaptation")
    files = [p for folder in directories for p in (ROOT / folder).rglob("*.py")]
    files += [
        ROOT / "studies/atlas_bc" / name
        for name in ("fair.py", "fair_training.py", "resampling.py", "study.py")
    ]
    files += [
        ROOT / "studies/handoff_steering" / name
        for name in ("learned_comparison.py", "direct.py", "rollouts.py")
    ]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files)}


def trial(root, name, seed, design, steering, hashes):
    dest = root / name / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    filename, token, clearance = SOURCES[name]
    source = ROOT / "models" / filename
    if digest(source) != token:
        raise ValueError(f"Source checkpoint changed: {source}")
    matched = design.rounds * lucas.EPOCHS
    layout_seed, noise_seed = 722000 + 2 * seed, 722001 + 2 * seed
    floor = clearance - MARGIN
    config = dict(
        design=asdict(design),
        source=name,
        source_sha256=token,
        seed=seed,
        seed_layout=layout_seed,
        seed_noise=noise_seed,
        success_floor=floor,
        references=lucas.REFERENCES,
        scored=lucas.SCORED,
        ppo_epochs=lucas.EPOCHS,
        training_episodes=design.rounds * design.layouts_per_round * lucas.GROUP,
        matched_updates=matched,
        source_code=hashes,
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    with FileLock(dest / "writer.lock"):
        config_path = dest / "design.json"
        if config_path.exists() and config != read(config_path):
            raise ValueError(f"Settings or code changed. Use a fresh output directory: {dest}")
        record(config_path, config)
        if (dest / "result.json").exists():
            return read(dest / "result.json")
        coords = uniform(design.rounds * design.layouts_per_round, layout_seed)
        layouts = coords.reshape(design.rounds, design.layouts_per_round, 2)
        actor = load_policy(source)
        start = time.monotonic()
        log = lucas.train(dest / "lucas", actor, layouts, seed, noise_seed, floor)
        record(dest / "lucas" / "training.json", log)
        online_seconds = time.monotonic() - start
        start = time.monotonic()
        bank = cloning.collect(dest / "bc", actor, layouts, noise_seed)
        bc = cloning.train(dest / "bc", seed, matched, design.bc_updates)
        bc_seconds = time.monotonic() - start
        paths = dict(source=source, lucas=dest / "lucas/policy.pt", **bc)
        assert sum(row["left"] + row["right"] + row["failures"] for row in log) == bank["attempts"]
        result = {}
        for arm, path in paths.items():
            metrics = evaluation.evaluate(dest / "evaluation" / arm, path, design, steering)
            result[arm] = {k: metrics[k] for k in METRICS}
            result[arm]["weights"] = str(
                path.relative_to(ROOT) if arm == "source" else path.relative_to(dest)
            )
            result[arm]["updates"] = {
                "source": 0,
                "lucas": matched,
                "upsampling": design.bc_updates,
                "upsampling_matched_steps": matched,
            }[arm]
        for arm in ARMS:
            gain = result[arm]["J4"] - result["source"]["J4"]
            delta = result[arm]["success"] - result["source"]["success"]
            result[arm].update(
                delta_J4_pp=100 * gain,
                delta_clearance_pp=100 * delta,
                within_clearance_margin=bool(delta >= -MARGIN),
            )
        receipt = dict(
            source=name,
            seed=seed,
            online_training_attempts=config["training_episodes"],
            bank_attempts=bank["attempts"],
            bank_supported_strata=bank["supported_strata"],
            lucas_simulator_steps=sum(row["steps"] for row in log),
            bank_simulator_steps=bank["simulator_steps"],
            lucas_stage_seconds=online_seconds,
            bc_stage_seconds=bc_seconds,
            arms=result,
        )
        record(dest / "result.json", receipt)
        return receipt


def write_report(path, results):
    rows = [
        dict(source=r["source"], seed=r["seed"], arm=arm, **r["arms"][arm])
        for r in results
        for arm in ARMS
    ]
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic(path / "scores.csv", lambda f: f.write(stream.getvalue().encode()))
    comparisons = []
    for name in sorted({r["source"] for r in results}):
        selected = [r for r in results if r["source"] == name]
        for first, second in (
            ("lucas", "upsampling"),
            ("lucas", "upsampling_matched_steps"),
            ("lucas", "source"),
            ("upsampling", "source"),
        ):
            deltas = []
            for r in selected:
                folder = path / name / f"s{r['seed']}" / "evaluation"
                with (
                    np.load(folder / first / "outcomes.npz") as a,
                    np.load(folder / second / "outcomes.npz") as b,
                ):
                    np.testing.assert_array_equal(a["starts"], b["starts"])
                    deltas.append(
                        np.column_stack(
                            (
                                a["J4"] - b["J4"],
                                (a["outcomes"] >= 0).mean(1) - (b["outcomes"] >= 0).mean(1),
                            )
                        )
                    )
            delta = np.asarray(deltas)
            rng = np.random.default_rng(772991)
            # Both training seeds and held-out layouts are crossed and paired across arms.
            sample = []
            for _ in range(2000):
                seeds = rng.integers(len(delta), size=len(delta))
                layouts = rng.integers(delta.shape[1], size=delta.shape[1])
                sample.append(delta[np.ix_(seeds, layouts)].mean(axis=(0, 1)))
            comparisons.append(
                dict(
                    source=name,
                    contrast=first + " minus " + second,
                    seeds=[r["seed"] for r in selected],
                    J4_difference_pp_by_seed=(100 * delta[:, :, 0].mean(1)).tolist(),
                    J4_difference_pp=100 * delta[:, :, 0].mean(),
                    clearance_difference_pp=100 * delta[:, :, 1].mean(),
                    clearance_bootstrap_95_pp=(
                        100 * np.quantile(np.array(sample)[:, 1], [0.025, 0.975])
                    ).tolist(),
                    bootstrap_95_pp=(
                        100 * np.quantile(np.array(sample)[:, 0], [0.025, 0.975])
                    ).tolist(),
                )
            )
    record(path / "comparisons.json", comparisons)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=DESIGNS, default="full")
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument(
        "--seeds", nargs="+", type=int, help="defaults: full 0 1 2, pilot 7, smoke 0"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/policy-adaptation")
    args = parser.parse_args()
    design = DESIGNS[args.profile]
    seeds = args.seeds or {"full": [0, 1, 2], "pilot": [7], "smoke": [0]}[args.profile]
    if (
        min(seeds) < 0
        or len(set(seeds)) != len(seeds)
        or len(set(args.sources)) != len(args.sources)
    ):
        parser.error("Specify distinct nonnegative seeds and distinct source names")
    torch.set_num_threads(1)
    folder = args.out.resolve() / args.profile
    steering = evaluation.steering_assets(ROOT)
    hashes = source_hashes()
    folder.mkdir(parents=True, exist_ok=True)
    with FileLock(folder / "manifest.lock"):
        manifest = dict(
            design=asdict(design),
            source_code=hashes,
            torch=str(torch.__version__),
            numpy=np.__version__,
            python=platform.python_version(),
        )
        if (folder / "manifest.json").exists() and manifest != read(folder / "manifest.json"):
            raise ValueError(f"Run design or implementation changed. Choose a new --out: {folder}")
        record(folder / "manifest.json", manifest)
    for name in args.sources:
        for seed in seeds:
            trial(folder, name, seed, design, steering, hashes)
    with FileLock(folder / "report.lock"):
        results = [read(p) for p in sorted(folder.glob("*/s*/result.json"))]
        write_report(folder, results)
    print(folder / "scores.csv", flush=True)


if __name__ == "__main__":
    main()
