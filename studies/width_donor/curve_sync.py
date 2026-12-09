"""Mirror the OSCAR measurements and locally publish the growing checkpoint curves."""

import argparse
import csv
import os
import subprocess
import tempfile
import time
from pathlib import Path

from plunger_bc.files import atomic, digest, read
from studies.width_donor.curve_report import LABELS, plot_curves, save_table


def sync(dest, remote, patterns):
    ssh = "ssh -o BatchMode=yes -o ConnectTimeout=15 -o LogLevel=ERROR -o StrictHostKeyChecking=yes -o HostKeyAlias=ssh.ccv.brown.edu"
    args = ["rsync", "-rt", "--timeout=120", "-e", ssh, "--include=/*-w*/"]
    args += ["--include=" + p for p in patterns]
    subprocess.run(
        [*args, "--exclude=*", f"jsulli41@sshcampus.ccv.brown.edu:{remote}/", str(dest) + "/"],
        check=True,
        timeout=900,
    )


def mirror(dest, design):
    sync(
        dest,
        design["remote"],
        ["*/eval-*.json", "*/fit.json", "*/curve.json", "*/bank.json", "/results.md"],
    )
    if (dest / "results.md").exists():
        sync(
            dest,
            design["remote"],
            [
                "/*.png",
                "/scores.csv",
                "/checkpoints.csv",
                "/comparisons.json",
                "*/eval-*-outcomes.npz",
                "*/ema-30000.pt",
                "*/surface-fits-*.json",
            ],
        )
        with (dest / "scores.csv").open() as f:
            assert len(list(csv.DictReader(f))) == len(design["sources"]) * len(
                design["evaluation_updates"]
            )
        for item in design["sources"]:
            folder = dest / item["name"]
            fit = read(folder / "fit.json")
            assert digest(folder / "ema-30000.pt") == fit["adapted_sha256"]
            for step in design["evaluation_updates"]:
                assert (
                    digest(folder / f"eval-{step}-outcomes.npz")
                    == read(folder / f"eval-{step}.json")["results_sha256"]
                )
        return True
    return False


def progress(dest, design, done):
    runs = {}
    points = []
    for item in design["sources"]:
        rows = []
        for step in design["evaluation_updates"]:
            path = dest / item["name"] / f"eval-{step}.json"
            if path.exists():
                m = read(path)
                rows.append(
                    dict(
                        family=item["family"],
                        width=item["width"],
                        updates=step,
                        local_rms_pp=m["fair_rms_pp"],
                        clearance_pct=100 * m["success"],
                        right_among_clears_pct=100 * m["right_given_success"],
                    )
                )
        if rows:
            runs[item["name"]] = rows
            points.extend(rows)
    steps = design["evaluation_updates"]
    total = len(design["sources"])
    last = sum(rows[-1]["updates"] == steps[-1] for rows in runs.values())
    count = len(points)
    if points:
        with tempfile.TemporaryDirectory(dir=dest) as tmp:
            tmp = Path(tmp)
            save_table(tmp / "observed-scores.csv", points)
            os.replace(tmp / "observed-scores.csv", dest / "observed-scores.csv")
            if count > len(runs):
                title = (
                    "Local direction over training"
                    if done
                    else "Local direction over training · in progress"
                )
                plot_curves(
                    tmp,
                    design,
                    runs,
                    "local_rms_pp",
                    title,
                    "RMS distance from 50% right (percentage points)",
                )
                os.replace(tmp / "local_rms_pp-curves.png", dest / "observed-curves.png")
    lines = [
        "# Donor-diverse MLP sweep",
        "",
        f"{last} of {total} policies have a 30,000-update evaluation. {count} of {total * len(steps)} scheduled checkpoints have measured rollout scores.",
        "",
    ]
    if done:
        lines.extend(["[Full results, maps, checkpoints and learning curves](results.md)", ""])
    if (dest / "observed-curves.png").is_file():
        lines.extend(["![Observed checkpoint curves](observed-curves.png)", ""])
    lines.extend(["| Family | Baselines scored | Final checkpoints scored |", "|---|---:|---:|"])
    for fam in design["families"]:
        rows = [r for r in runs.values() if r[0]["family"] == fam]
        lines.append(
            f"| {LABELS[fam]} | {len(rows)} | {sum(r[-1]['updates'] == steps[-1] for r in rows)} |"
        )
    if points:
        lines.extend(["", "[Measured checkpoint scores](observed-scores.csv)"])
    message = "\n".join(lines) + "\n"
    atomic(dest / "progress.md", lambda f: f.write(message.encode()))
    print(f"{count} scores, {last} endpoints, final report mirrored={done}", flush=True)


def main(dest):
    design = read(dest / "design.json")
    while True:
        try:
            done = mirror(dest, design)
            progress(dest, design, done)
            if done:
                return
        except (subprocess.SubprocessError, OSError) as e:
            print(e, flush=True)
        time.sleep(45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
