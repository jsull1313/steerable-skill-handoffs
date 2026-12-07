"""Run from the repository root or supply --root to locate the experiment data."""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(prog="plunger-bc", description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("demo", help="Render two successful expert rollouts")
    p.add_argument("--output", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument(
        "--mirrored", action="store_true", help="Show mirrored Task A expert rollouts"
    )
    source.add_argument(
        "--checkpoint",
        type=Path,
        help="Illustrate two stochastic placements from a benchmark policy",
    )
    p = sub.add_parser(
        "mirrored-starts", help="Render four starting scenes in the mirrored environment"
    )
    p.add_argument("--output", type=Path, default=Path("outputs/mirrored-starts.png"))
    sub.add_parser("unpack", help="Verify the two release downloads and extract the policy weights")
    p = sub.add_parser("collect", help="Generate all 96,000 expert demonstrations")
    p.add_argument("--output", type=Path, default=Path("outputs/expert-trajectories.zip"))
    p = sub.add_parser("views", help="Regenerate exact episode selections for both experiments")
    p.add_argument("--output", type=Path, default=Path("outputs/views"))
    p = sub.add_parser("figures", help="Render figures using published per-rollout outcomes")
    p.add_argument("study", choices=["splits", "patterns", "all"])
    p.add_argument("--output", type=Path, default=Path("outputs/figures"))
    p = sub.add_parser(
        "train", help="Train selected fits from scratch or continue local optimizer states"
    )
    p.add_argument("study", choices=["splits", "patterns"])
    p.add_argument("--condition", help="even, right90 or a pattern ID from the experiment index")
    p.add_argument("--width", type=int, choices=[32, 128, 384])
    p.add_argument("--demos", type=int, choices=[10, 20, 50])
    p.add_argument("--updates", nargs="+", type=int, help="Save at these optimizer updates")
    p.add_argument("--data", type=Path)
    p.add_argument("--output", type=Path, default=Path("outputs/checkpoints"))
    p = sub.add_parser("evaluate", help="Generate fresh closed-loop policy outcomes")
    p.add_argument("study", choices=["splits", "patterns"])
    p.add_argument("--panel", choices=["grid", "held-out", "midpoints"], default="grid")
    p.add_argument("--checkpoint", type=Path, help="One weight file; defaults to the entire study")
    p.add_argument("--limit", type=int, help="Evaluate only the first N scenes for a quick replay")
    p.add_argument("--output", type=Path, default=Path("outputs/evaluation"))
    sub.add_parser("verify", help="Check saved outcomes, episode selections, and reported metrics")
    args = parser.parse_args()
    root = args.root.resolve()
    match args.command:
        case "demo":
            from .demo import make_gif, policy_gif

            default = "mirrored-placements.gif" if args.mirrored else "expert-placements.gif"
            path = args.output or Path("outputs") / default
            if args.checkpoint:
                policy_gif(path, args.checkpoint)
            else:
                make_gif(path, mirrored=args.mirrored)
        case "mirrored-starts":
            from .plots.mirrored_starts import plot

            plot(args.output)
        case "unpack":
            from .benchmark import unpack

            unpack(root)
        case "collect":
            from .datasets import collect_archive

            collect_archive(args.output)
        case "views":
            import numpy as np

            from .datasets import make_views

            args.output.mkdir(parents=True, exist_ok=True)
            for name, arrays in zip(("splits", "patterns"), make_views(), strict=True):
                np.savez_compressed(args.output / f"{name}.npz", **arrays)
        case "figures":
            from .plots import patterns, splits

            if args.study == "all":
                from .plots.grid import plot

                plot(args.output / "environment" / "starting-grid.png")
            for name, module in [("splits", splits), ("patterns", patterns)]:
                if args.study in ["all", name]:
                    module.generate(root / "experiments" / name, args.output / name)
        case "train":
            from .benchmark import train

            train(
                root,
                args.study,
                args.condition,
                args.width,
                args.demos,
                args.updates,
                args.data or root / "artifacts/expert-trajectories.zip",
                args.output,
            )
        case "evaluate":
            import json

            from .benchmark import evaluate

            directory = root / "artifacts/checkpoints"
            files = (
                [args.checkpoint]
                if args.checkpoint
                else [
                    directory / p
                    for p in json.loads((root / "experiments/checkpoints.json").read_text())
                    if p.startswith(args.study + "/")
                ]
            )
            if not files or any(not p.is_file() for p in files):
                parser.error(
                    "Download and unpack the checkpoint release or specify an existing --checkpoint"
                )
            evaluate(root, args.study, args.panel, files, args.output, args.limit)
        case "verify":
            from .analysis import verify

            verify(root)
