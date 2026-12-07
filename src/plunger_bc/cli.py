"""Render the continuous mirrored tabletop and expert trajectories."""

import argparse
from pathlib import Path

from .demo import make_gif, policy_gif
from .plots.mirrored_starts import plot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="Render two trajectories from the same reset")
    demo.add_argument("--output", type=Path, default=Path("outputs/expert.gif"))
    demo.add_argument("--checkpoint", type=Path)
    starts = commands.add_parser("mirrored-starts", help="Show example starting layouts")
    starts.add_argument("--output", type=Path, default=Path("outputs/mirrored-starts.png"))
    args = parser.parse_args()
    if args.command == "mirrored-starts":
        plot(args.output)
    elif args.checkpoint:
        policy_gif(args.output, args.checkpoint)
    else:
        make_gif(args.output)


if __name__ == "__main__":
    main()
