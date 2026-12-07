"""Submit bank-specific dependencies exactly once; retain Slurm receipts after every submission."""

import argparse
import fcntl
import json
import subprocess
from pathlib import Path

from suite import matrix


def launch(root):
    banks = list(dict.fromkeys(row["bank"] for row in matrix(root)))
    assert len(banks) == 18
    (root / "logs").mkdir(exist_ok=True)
    path = root / "jobs.json"
    with (root / "submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ids = json.loads(path.read_text()) if path.exists() else {}

        def submit(stage, bank, tasks, mem, limit, deps):
            key = f"{bank}/{stage}" if bank else stage
            if key in ids:
                return ids[key]
            command = [
                "sbatch",
                "--parsable",
                "-p",
                "batch",
                "-N1",
                "-n1",
                "-c1",
                f"--mem={mem}G",
                "-t",
                limit,
                "-J",
                f"spec-{stage}",
                "-o",
                f"logs/{bank or 'all'}-{stage}-%A_%a.log",
            ]
            if tasks > 1:
                command.append(f"--array=0-{tasks - 1}")
            if deps:
                command.append("--dependency=afterok:" + ":".join(deps))
            job = (
                subprocess.check_output([*command, "job.sh", stage, bank], cwd=root, text=True)
                .strip()
                .split(";")[0]
            )
            if not job.isdigit():
                raise ValueError(job)
            ids[key] = job
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(ids, indent=2) + "\n")
            tmp.replace(path)
            print(key, job, flush=True)
            return job

        evals = []
        for bank in banks:
            teachers = submit("teachers", bank, 2, 12, "02:00:00", [])
            synthetic = submit("generate", bank, 8, 4, "03:00:00", [teachers])
            student = submit("student", bank, 1, 16, "03:00:00", [synthetic])
            evals.append(submit("eval", bank, 8, 3, "01:00:00", [student]))
        submit("report", "", 1, 4, "00:30:00", evals)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--submit", action="store_true", required=True)
    cli.parse_args()
    launch(Path.cwd())
