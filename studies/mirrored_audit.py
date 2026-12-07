"""Check archived red-block geometry against the proposed stationary yellow cube."""

import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def overlaps(frames):
    # Archived rectangles store left, bottom, width and height in table-width units.
    red_x, red_y, red_w, red_h = frames[:, 1:5].T
    blue_x, cube_y, cube_w, cube_h = frames[:, 5:9].T
    yellow_x = 1 - blue_x - cube_w
    eps = 1e-7  # Ignore touching edges and float32 roundoff.
    return (
        (red_x < yellow_x + cube_w - eps)
        & (yellow_x < red_x + red_w - eps)
        & (red_y < cube_y + cube_h - eps)
        & (cube_y < red_y + red_h - eps)
    )


def audit(path):
    episodes = encountered = at_release = 0
    with ZipFile(path) as archive:
        for name in archive.namelist():
            if not name.startswith("shards/") or not name.endswith(".npz"):
                continue
            with np.load(io.BytesIO(archive.read(name))) as data:
                final = overlaps(data["final_obs"])
                earlier = np.logical_or.reduceat(overlaps(data["obs"]), data["offsets"][:-1])
                at_release += int(final.sum())
                encountered += int((earlier | final).sum())
                episodes += len(final)
        expected = json.loads(archive.read("manifest.json"))["episodes"]
        if episodes != expected:
            raise ValueError(f"Expected {expected} episodes, found {episodes}")
    return {
        "episodes": episodes,
        "overlap_in_recorded_frames": encountered,
        "overlap_at_release": at_release,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    print(json.dumps(audit(args.archive), indent=2))
