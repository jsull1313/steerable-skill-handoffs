"""Idempotently submit stages from a JSON specification on stdin, in dependency order."""

import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path.cwd()
(root / "logs").mkdir(exist_ok=True)
with (root / "submit.lock").open("a") as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    out = root / "jobs.json"
    rows = json.loads(out.read_text()) if out.exists() else {}
    for name, args, parents, mem in json.load(sys.stdin):
        spec = [args, parents, mem]
        if name in rows:
            if rows[name]["spec"] != spec:
                raise ValueError(f"Changed job specification {name}")
            continue
        cmd = [
            "sbatch",
            "--parsable",
            "-p",
            "batch",
            "-c",
            "1",
            "--mem",
            f"{mem}G",
            "--time",
            "03:00:00",
            "--job-name",
            os.environ.get("HANDOFF_JOB_PREFIX", "hc-") + name,
            "--output",
            str(root / "logs/%x-%j.log"),
        ]
        pending = []
        for parent in parents:
            jid = rows[parent]["id"]
            state = subprocess.check_output(
                ["sacct", "-X", "-nP", "-j", jid, "-o", "State"], text=True
            ).splitlines()
            if state and state[0].strip() == "COMPLETED":
                continue
            if state and state[0].strip() in ("FAILED", "TIMEOUT", "OUT_OF_MEMORY", "CANCELLED"):
                raise RuntimeError(f"Parent {parent} {jid} ended with {state}")
            pending.append(jid)
        if pending:
            cmd += ["--dependency", "afterok:" + ":".join(pending)]
        job = (
            subprocess.check_output(
                [*cmd, os.environ.get("HANDOFF_WORKER", "source/studies/commute/job.sh"), *args],
                text=True,
            )
            .strip()
            .split(";")[0]
        )
        assert job.isdigit()
        rows[name] = {"id": job, "spec": spec}
        temp = out.with_suffix(".tmp")
        temp.write_text(json.dumps(rows, indent=2) + "\n")
        os.replace(temp, out)
        print(name, job, flush=True)
