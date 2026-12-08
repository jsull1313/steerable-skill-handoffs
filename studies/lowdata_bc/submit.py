"""Submit the six paired worker arrays from a prepared and uniquely named OSCAR run."""

import fcntl
import os
import subprocess
from pathlib import Path

from plunger_bc.files import digest, read, record
from studies.lowdata_bc.design import (
    ARCHITECTURES,
    BANKS,
    BUDGETS,
    EXPERTS,
    METHODS,
    REPEAT_STARTS,
    REPEATS,
    SIZES,
    SURFACE_STARTS,
    WIDTHS,
    checkpoints,
)


def submit(root):
    prepare = int((root / "banks.jobid").read_text().strip())
    receipt = root / "launch.json"
    manifest = digest(root / "source.sha256")
    if receipt.exists():
        launch = read(receipt)
        if (launch["prepare"], launch["source_manifest_sha256"]) != (prepare, manifest):
            raise ValueError("Existing receipt belongs to a different submission")
    else:
        launch = dict(
            directory=str(root),
            prepare=prepare,
            source_manifest_sha256=manifest,
            source_laws=EXPERTS,
            budgets=BUDGETS,
            methods=METHODS,
            widths=WIDTHS,
            bank_replicates=3,
            batch_size=256,
            ema_half_life=1000,
            checkpoints={str(n): checkpoints(n) for n in BUDGETS},
            architecture_sizes=SIZES,
            distinct_surface_starts=SURFACE_STARTS,
            repeated_starts=REPEAT_STARTS,
            repeats=REPEATS,
            arrays={},
        )
        record(receipt, launch)
    for arch in ARCHITECTURES:
        for size in SIZES:
            label = f"{arch}-{size}"
            if label in launch["arrays"]:
                continue
            args = [
                "sbatch",
                "--parsable",
                "-p",
                "batch",
                "-c",
                "1",
                "--mem=4G",
                "-t",
                "48:00:00",
                f"--array=0-{len(BANKS) - 1}%10",
                f"--dependency=aftercorr:{prepare}",
                f"--job-name=claw-{label}",
                "-o",
                "logs/" + label + "-%A_%a.log",
                "source/studies/lowdata_bc/job.sh",
                "fit",
                arch,
                size,
            ]
            job = subprocess.check_output(args, cwd=root, text=True).strip().split(";")[0]
            launch["arrays"][label] = int(job)
            record(receipt, launch)
            print(label, job, flush=True)


if __name__ == "__main__":
    root = Path(os.environ["PLUNGER_RUN"]).resolve()
    with (root / ".submission.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        submit(root)
