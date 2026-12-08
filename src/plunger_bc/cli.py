"""Play the four-way claw or render tabletop trajectories."""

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
    play = commands.add_parser("four-way-play", help="Play a radial disk handoff")
    play.add_argument("--seed", type=int, help="Seed the starting layout")
    cross = commands.add_parser(
        "four-way-demo", help="Render up to six red placements from one reset"
    )
    cross.add_argument("--output", type=Path, default=Path("outputs/four-way.gif"))
    for command in (play, cross):
        command.add_argument(
            "--hallways", type=int, default=4, help="Number of hallways (at least 3)"
        )
    args = parser.parse_args()
    if getattr(args, "hallways", 4) < 3:
        parser.error("--hallways must be at least 3")
    if args.command == "four-way-play":
        from .four_way_play import play_four_way

        play_four_way(args.seed, args.hallways)
    elif args.command == "four-way-demo":
        from .four_way_rendering import make_four_way_gif

        make_four_way_gif(args.output, args.hallways)
    elif args.command == "mirrored-starts":
        plot(args.output)
    elif args.checkpoint:
        policy_gif(args.output, args.checkpoint)
    else:
        make_gif(args.output)


if __name__ == "__main__":
    main()
