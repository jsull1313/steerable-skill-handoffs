"""Submit once per stage, recording Slurm receipts so interrupted launches can resume."""

import fcntl
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path.cwd()


def launch():
    path = ROOT / "jobs.json"
    ids = json.loads(path.read_text()) if path.exists() else {}

    def submit(key, kind, array, hours, mem, deps=(), correlated=False, args=()):
        if key in ids:
            return
        cmd = [
            "sbatch",
            "--parsable",
            "-p",
            "batch",
            "-N1",
            "-n1",
            "-c1",
            f"--mem={mem}G",
            f"--time={hours}:00:00",
            "-J",
            f"cu-{key}",
            "-o",
            f"logs/{key}-%A_%a.log",
            "--kill-on-invalid-dep=yes",
        ]
        if array:
            cmd.append("--array=" + array)
        if deps:
            cmd.append(
                "--dependency="
                + ("aftercorr:" if correlated else "afterok:")
                + ":".join(ids[d] for d in deps)
            )
        job = (
            subprocess.check_output([*cmd, "driver/job.sh", kind, *map(str, args)], text=True)
            .strip()
            .split(";")[0]
        )
        if not job.isdigit():
            raise RuntimeError(job)
        ids[key] = job
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(ids, indent=2) + "\n")
        tmp.replace(path)
        print(key, job, flush=True)

    submit("prepare", "prepare", "0-1", 1, 6)
    prior = "prepare"
    evaluation = []
    for stop, checks in [
        (20000, [1000, 5000, 10000, 20000]),
        (100000, [50000, 100000]),
        (200000, [150000, 200000]),
    ]:
        key = f"train{stop}"
        submit(key, "train", "0-23", 4, 7, [prior], prior != "prepare", [stop])
        prior = key
        if "--train-only" not in sys.argv:
            for step in checks:
                ev = f"eval{step}"
                submit(ev, "eval", "0-23", 3, 3, [key], True, [step])
                evaluation.append(ev)
    if evaluation:
        submit("report", "report", None, 1, 3, evaluation)


if __name__ == "__main__":
    with open(ROOT / "launch.lock", "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launch()
