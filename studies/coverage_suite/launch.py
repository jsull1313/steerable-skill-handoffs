"""Print the OSCAR job plan; submitting it requires the explicit --submit flag."""

import argparse
import fcntl
import json
import subprocess
from pathlib import Path

from suite import FOCUS, matrix, worklist


def stages(rows):
    focused = [r for r in rows if r["recipe"] == FOCUS]
    splice = sum(int(r["left_only"]) + int(r["right_only"]) > 0 for r in focused)
    ema_controls = sum(not r["prior_weights"] for r in focused)
    return [
        ("anchors", 2 * len(worklist(rows, "anchors")), 10, 2, 16, ()),
        ("base", len(worklist(rows, "base")), 23, 1, 14, ()),
        ("enhanced", len(worklist(rows, "enhanced")), 15, 1, 14, ("anchors",)),
        ("eval", 8 * len(worklist(rows, "eval")), 64, 1, 3, ("base", "enhanced")),
        ("report", 1, 1, 1, 3, ("eval",)),
        ("splice-gen", splice, 11, 1, 14, ("anchors",)),
        ("splice-fit", splice, 11, 1, 14, ("splice-gen",)),
        ("splice-eval", 8 * (splice + ema_controls), 64, 1, 3, ("enhanced", "splice-fit")),
        ("splice-report", 1, 1, 1, 3, ("splice-eval",)),
    ]


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--submit", action="store_true")
    args = cli.parse_args()
    root = Path(__file__).resolve().parent
    jobs = stages(matrix(root))
    for name, size, cap, cores, mem, deps in jobs:
        print(
            f"{name:<9} {size:3} tasks, up to {cap}, {cores} CPU/task, {mem} GB/task, after {', '.join(deps) or 'start'}"
        )
    if not args.submit:
        return
    # Serialize explicit launches and preserve job IDs if a partial submission is retried.
    with (root / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        (root / "logs").mkdir(exist_ok=True)
        path = root / "jobs.json"
        ids = json.loads(path.read_text()) if path.exists() else {}
        for name, size, cap, cores, mem, deps in jobs:
            if name in ids:
                continue
            cmd = [
                "sbatch",
                "--parsable",
                "-p",
                "batch",
                "-N1",
                "-n1",
                f"-c{cores}",
                f"--mem={mem}G",
                "-t",
                "02:00:00",
                "-J",
                f"bc18-{name}",
                "-o",
                f"logs/{name}-%A_%a.log",
            ]
            if size > 1:
                cmd.append(f"--array=0-{size - 1}%{cap}")
            if deps:
                cmd.append("--dependency=afterok:" + ":".join(ids[d] for d in deps))
            job = (
                subprocess.check_output([*cmd, "job.sh", name], cwd=root, text=True)
                .strip()
                .split(";")[0]
            )
            if not job.isdigit():
                raise RuntimeError(f"Unexpected scheduler receipt {job!r}")
            ids[name] = job
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ids, indent=2) + "\n")
            tmp.replace(path)
            print(name, job, flush=True)


if __name__ == "__main__":
    main()
