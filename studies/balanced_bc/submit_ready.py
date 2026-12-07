"""Submit ready screening checkpoints once, without occupying nodes while fitting."""

import fcntl
import json
import subprocess
from pathlib import Path

steps = [
    2500,
    5000,
    10000,
    20000,
    35000,
    50000,
    75000,
    100000,
    125000,
    150000,
    175000,
    200000,
    225000,
    250000,
]
with Path("screen-jobs.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    path = Path("screen-jobs.json")
    jobs = json.loads(path.read_text()) if path.exists() else {}
    new = []
    for i, step in enumerate(steps):
        for seed in range(3):
            task = str(i * 3 + seed)
            if task in jobs:
                continue
            if all(
                Path(f"fits/{method}-{seed}/time-{step}.json").is_file()
                for method in ("ordinary", "focus")
            ):
                new.append(task)
    if new:
        job = subprocess.check_output(
            [
                "sbatch",
                "--parsable",
                "--array=" + ",".join(new),
                "-p",
                "batch",
                "-N1",
                "-n1",
                "-c1",
                "--mem=3G",
                "-t",
                "01:00:00",
                "-J",
                "bc-focus-screen",
                "-o",
                "logs/screen-%A_%a.log",
                "evaluate.sh",
                "screen",
            ],
            text=True,
        ).strip()
        jobs.update({task: job for task in new})
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(jobs, indent=2))
        tmp.replace(path)
        print("submitted", job, new)
    print("screen tasks dispatched", len(jobs), "of 42")
