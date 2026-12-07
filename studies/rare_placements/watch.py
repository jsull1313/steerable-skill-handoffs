"""Restart failed array elements after their lane drains and launch the verified report."""

import fcntl
import json
import os
import subprocess
from pathlib import Path

root = Path(os.environ["RARE_RUN"])
os.chdir(root)
ledger = Path("jobs/watch.json")


def run(*args):
    return subprocess.check_output(args, text=True).strip()


def submit(opts):
    return run("sbatch", "--parsable", "--export=ALL", "-N1", "-n1", *opts).split(";")[0]


def save(state):
    tmp = ledger.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(ledger)


def main():
    if Path("results/complete.json").exists():
        return
    with open("jobs/watch.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        state = (
            json.loads(ledger.read_text())
            if ledger.exists()
            else {k: [Path(f"jobs/{k}.id").read_text().strip()] for k in ("cpu", "gpu")}
        )
        existing = state.get("watch")
        pending = (
            subprocess.run(
                ["squeue", "-h", "-j", existing, "-o", "%i"], capture_output=True, text=True
            ).stdout.strip()
            if existing
            else ""
        )
        if not pending or existing == os.environ.get("SLURM_JOB_ID"):
            state["watch"] = submit(
                [
                    "-p",
                    "batch",
                    "-c1",
                    "--mem=1G",
                    "-t",
                    "00:05:00",
                    "--begin=now+2hours",
                    "-J",
                    "rare-watch",
                    "-o",
                    "logs/%x-%j.log",
                    "--wrap",
                    f"cd {root} && python3 code/watch.py",
                ]
            )
            save(state)
        for lane in ("cpu", "gpu"):
            jid = state[lane][-1]
            # Wait for the lane to drain; replacement arrays retain the original resource cap.
            if subprocess.run(
                ["squeue", "-h", "-j", jid, "-o", "%i"], text=True, capture_output=True
            ).stdout.strip():
                continue
            bad = []
            for row in run(
                "sacct", "-X", "-n", "-P", "-j", jid, "-o", "JobID%64,State"
            ).splitlines():
                task, status = row.split("|")
                if (
                    task.startswith(jid + "_")
                    and task.split("_")[-1].isdigit()
                    and status.split()[0]
                    in (
                        "FAILED",
                        "TIMEOUT",
                        "PREEMPTED",
                        "CANCELLED",
                        "OUT_OF_MEMORY",
                        "NODE_FAIL",
                        "BOOT_FAIL",
                        "DEADLINE",
                    )
                ):
                    bad.append(task.split("_")[-1])
            if bad and len(state[lane]) < 3:
                opts = (
                    ["-p", "gpu", "--gres=gpu:1", "-c2", "--mem=8G"]
                    if lane == "gpu"
                    else ["-p", "batch", "-c6", "--mem=10G"]
                )
                state[lane].append(
                    submit(
                        [
                            *opts,
                            "-t",
                            "1-12:00:00",
                            "--requeue",
                            "--array=" + ",".join(bad) + ("%2" if lane == "gpu" else "%10"),
                            "-J",
                            "rare-" + lane,
                            "-o",
                            "logs/%x-%A_%a.log",
                            "code/job.sh",
                            lane,
                        ]
                    )
                )
                save(state)
        done = sum(1 for _ in Path("counts").glob("*/*/complete.json"))
        print(done, "/ 450 complete")
        reports = state.get("report", [])
        if done == 450 and len(reports) < 3:
            if (
                reports
                and subprocess.run(
                    ["squeue", "-h", "-j", reports[-1], "-o", "%i"], capture_output=True, text=True
                ).stdout.strip()
            ):
                return
            if Path("results/complete.json").exists():
                return
            state["report"] = reports + [
                submit(
                    [
                        "-p",
                        "batch",
                        "-c2",
                        "--mem=8G",
                        "-t",
                        "01:00:00",
                        "-J",
                        "rare-report",
                        "-o",
                        "logs/%x-%j.log",
                        "code/report.sh",
                    ]
                )
            ]
            save(state)


if __name__ == "__main__":
    main()
