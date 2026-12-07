"""Submit one setup job and pair each final evaluation with its corresponding fit."""

import fcntl
import json
import subprocess
import sys
from pathlib import Path


def launch(fair=False):
    ledger = Path("jobs.json")
    ids = json.loads(ledger.read_text()) if ledger.exists() else {}
    (Path("logs")).mkdir(exist_ok=True)
    script = "source/studies/atlas_bc/job.sh"

    def submit(key, kind, hours, memory, dependency=None, width=None, array=False):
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
            "--requeue",
            f"--time={hours}:00:00",
            f"--mem={memory}G",
            "-J",
            f"{'fair' if fair else 'abc'}-{key}",
            "-o",
            f"logs/{key}-%A_%a.log",
            "--kill-on-invalid-dep=yes",
        ]
        if dependency:
            op, parent = dependency
            cmd.append(f"--dependency={op}:{ids[parent]}")
        if width or array:
            cmd.append("--array=0-14")
        jid = (
            subprocess.check_output(
                [*cmd, script, kind, *([str(width)] if width else [])], text=True
            )
            .strip()
            .split(";")[0]
        )
        if not jid.isdigit():
            raise RuntimeError(jid)
        ids[key] = jid
        tmp = ledger.with_suffix(".tmp")
        tmp.write_text(json.dumps(ids, indent=2) + "\n")
        tmp.replace(ledger)
        print(key, jid, flush=True)

    if fair:
        submit("weights", "fair-prepare", 3, 5, array=True)
        submit("fits", "fair-train", 8, 13, ("aftercorr", "weights"), array=True)
        submit("paired", "fair-eval", 8, 5, ("aftercorr", "fits"), array=True)
        submit("report", "fair-report", 1, 2, ("afterok", "paired"))
        return

    submit("banks", "prepare", 2, 16)
    for width, hours in [(32, 6), (1152, 40)]:
        train = f"train{width}"
        submit(train, "train", hours, 18, ("afterok", "banks"), width)
        submit(f"eval{width}", "evaluate", 10, 5, ("aftercorr", train), width)


if __name__ == "__main__":
    with Path("launch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        launch(fair=sys.argv[1:] == ["--fair"])
