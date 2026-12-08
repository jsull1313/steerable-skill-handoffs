"""Gather per-checkpoint scores and check expected artifacts after the arrays finish."""

import csv
import io
import os
from pathlib import Path

from plunger_bc.files import atomic, read, record
from studies.lowdata_bc.design import (
    ARCHITECTURES,
    BANKS,
    METHODS,
    REPEAT_STARTS,
    REPEATS,
    SIZES,
    SURFACE_STARTS,
    bank_folder,
    checkpoints,
)


def report(root):
    missing = []
    rows = []
    for index, (expert, n, rep) in enumerate(BANKS):
        bank = bank_folder(index)
        for arch in ARCHITECTURES:
            for size in SIZES:
                done = bank / f"complete-{arch}-{size}.json"
                if not done.exists():
                    missing.append(str(done.relative_to(root)))
                    continue
                for method, label in zip(METHODS, read(done)["methods"], strict=True):
                    fit = bank / "fits" / label / f"{arch}-{size}"
                    for step in checkpoints(n):
                        folder = fit / f"u{step}"
                        required = [
                            folder / name
                            for name in (
                                "metrics.json",
                                "surfaces.npz",
                                "outcomes.npz",
                                "rollouts-and-surfaces.png",
                            )
                        ]
                        required.append(fit / f"ema-{step}.pt")
                        absent = [str(p.relative_to(root)) for p in required if not p.is_file()]
                        if absent:
                            missing.extend(absent)
                            continue
                        m = read(required[0])
                        assert (
                            m["expert"],
                            m["originals"],
                            m["replicate"],
                            m["architecture"],
                            m["method"],
                            m["updates"],
                        ) == (expert, n, rep, arch, method, step)
                        assert m["total_trials"] == SURFACE_STARTS + REPEATS * REPEAT_STARTS
                        rows.append(
                            dict(
                                expert=expert,
                                demonstrations=n,
                                replicate=rep,
                                method=label,
                                architecture=arch,
                                size=size,
                                parameters=m["parameters"],
                                updates=step,
                                rollouts=m["total_trials"],
                                surface_layouts=m["surface_trials"],
                                clearance=m["repeated"]["success"],
                                right_given_clear=m["repeated"]["right_given_success"],
                                target=m["target"],
                                target_rms_pp=m["target_rms_pp"],
                                expert_rms_pp=m["repeated"]["expert_rms_pp"],
                                fair_rms_pp=m["repeated"]["fair_rms_pp"],
                                J4=m["repeated"]["J4"],
                                effective_episodes=m["effective_episodes"],
                                path=str(folder.relative_to(root)),
                            )
                        )
    if rows:
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
        atomic(root / "checkpoint-scores.csv", lambda f: f.write(buf.getvalue().encode()))
    expected = (
        sum(len(checkpoints(n)) for _, n, _ in BANKS)
        * len(METHODS)
        * len(ARCHITECTURES)
        * len(SIZES)
    )
    record(
        root / "completion.json",
        dict(
            complete=len(rows) == expected and not missing,
            expected=expected,
            evaluated=len(rows),
            rollouts=sum(r["rollouts"] for r in rows),
            missing=missing,
        ),
    )
    if missing or len(rows) != expected:
        raise RuntimeError("Incomplete suite. See completion.json")


if __name__ == "__main__":
    report(Path(os.environ["PLUNGER_RUN"]).resolve())
