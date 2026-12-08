"""Add random-history branching arms to a completed policy-adaptation trial."""

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import load_policy
from studies.atlas_bc.study import uniform
from studies.branch_adaptation import branching
from studies.policy_adaptation import evaluation, lucas
from studies.policy_adaptation.run import DESIGNS, MARGIN, ROOT, SOURCES, source_hashes

ARMS = ("branch_completions", "branch_steps")


def trial(previous, dest, name, seed, design, steering):
    previous = previous / name / f"s{seed}"
    dest = dest / name / f"s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    config = read(previous / "design.json")
    filename, checksum, clearance = SOURCES[name]
    path = ROOT / "models" / filename
    if (config["source"], config["seed"], config["design"], config["source_sha256"]) != (
        name,
        seed,
        asdict(design),
        digest(path),
    ) or digest(path) != checksum:
        raise ValueError("Archived trial does not match the requested source, seed or design")
    floor = config["success_floor"]
    assert floor == clearance - MARGIN
    baseline = read(previous / "result.json")
    previous_log = read(previous / "lucas/training.json")
    steps = np.cumsum([row["steps"] for row in previous_log])
    assert len(steps) == design.rounds and steps[-1] == baseline["lucas_simulator_steps"]
    layouts = uniform(design.rounds * design.layouts_per_round, config["seed_layout"]).reshape(
        design.rounds, design.layouts_per_round, 2
    )
    with np.load(previous / "bc/bank-outcomes.npz") as bank:
        np.testing.assert_array_equal(layouts, bank["layouts"])
    codes = source_hashes()
    for code in Path(__file__).parent.glob("*.py"):
        codes[str(code.relative_to(ROOT))] = digest(code)
    receipt = dict(
        design=asdict(design),
        source_sha256=checksum,
        seed=seed,
        seed_noise=config["seed_noise"],
        seed_layout=config["seed_layout"],
        success_floor=floor,
        source_code=codes,
        previous_design_sha256=digest(previous / "design.json"),
        previous_log_sha256=digest(previous / "lucas/training.json"),
        torch=str(torch.__version__),
        numpy=np.__version__,
    )
    if (dest / "design.json").exists() and read(dest / "design.json") != receipt:
        raise ValueError(f"Settings changed. Use a fresh output directory: {dest}")
    record(dest / "design.json", receipt)

    # Verify the original evaluator still gives the archived source outcomes, start for start.
    evaluation.evaluate(dest / "evaluation/source", path, design, steering)
    for filename in ("delivery.npz", "outcomes.npz"):
        with (
            np.load(previous / "evaluation/source" / filename) as old,
            np.load(dest / "evaluation/source" / filename) as new,
        ):
            for key in old.files:
                np.testing.assert_array_equal(old[key], new[key])
    for arm in ARMS:
        folder = dest / arm
        policy = folder / "policy.pt"
        if not (folder / "training.json").exists():
            actor, log = branching.train(
                load_policy(path),
                layouts,
                seed,
                config["seed_noise"],
                floor,
                steps if arm == "branch_steps" else None,
            )
            payload = dict(actor_config=actor.cfg, actor=actor.state_dict())
            atomic(policy, lambda f, payload=payload: torch.save(payload, f))
            record(folder / "training.json", log)
        else:
            log = read(folder / "training.json")
        completions = sum(r["full_episodes"] + r["continuations"] for r in log)
        sim_steps = sum(r["root_steps"] + r["suffix_steps"] for r in log)
        if arm == "branch_completions":
            assert completions == baseline["online_training_attempts"]
        metrics = evaluation.evaluate(dest / "evaluation" / arm, policy, design, steering)
        info = dict(
            source=name,
            seed=seed,
            arm=arm,
            completions=completions,
            simulator_steps=sim_steps,
            lucas_steps=int(steps[-1]),
            optimizer_updates=lucas.EPOCHS * len(log),
            histories=sum(r["histories"] for r in log),
            both_sides=sum(r["both_sides"] for r in log),
            mixed_outcomes=sum(r["mixed_outcomes"] for r in log),
            **metrics,
        )
        record(folder / "result.json", info)
        print(
            name,
            arm,
            "J4",
            round(100 * info["J4"], 2),
            "steps",
            sim_steps,
            "completions",
            completions,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous", type=Path, required=True, help="completed profile directory")
    parser.add_argument("--profile", choices=DESIGNS, default="pilot")
    parser.add_argument("--sources", nargs="+", choices=SOURCES, default=list(SOURCES))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/branch-adaptation")
    args = parser.parse_args()
    torch.set_num_threads(1)
    dest = args.out.resolve() / args.profile
    steering = evaluation.steering_assets(ROOT)
    for name in args.sources:
        directory = dest / name / f"s{args.seed}"
        directory.mkdir(parents=True, exist_ok=True)
        with FileLock(directory / "writer.lock"):
            trial(args.previous, dest, name, args.seed, DESIGNS[args.profile], steering)


if __name__ == "__main__":
    main()
