"""Fit a source checkpoint locally and print a deployable policy path and certificate."""

import argparse
import json

import mixture_motor
import reward_search
import self_pipeline
import torch
import waypoint
from core import OUT, sha, source
from policy import PreparedMotor


def fit(name, method, seed, collection_seed, shared_base=None):
    if shared_base is not None and (method != "shared-readout" or shared_base not in (1, 2, 4, 8)):
        raise ValueError("A shared base of 1, 2, 4 or 8 requires the shared-readout method")
    if not source(name).is_file():
        raise FileNotFoundError(source(name))
    if method in ("calibrated", "readout", "shared-readout"):
        readout = method != "calibrated"
        donor = "even-n50-u60000" if method == "shared-readout" else None
        base = (shared_base or 4) if donor else 8
        waypoint.run(
            (
                name,
                seed,
                collection_seed,
                2,
                0.003,
                4096,
                base,
                "mirror-compact",
                False,
                1,
                True,
                True,
                "mixed",
                True,
            ),
            readout="irls" if readout else "none",
            calibration_source=donor,
        )
        variant = f"mirror-compact-s{seed}-c{collection_seed}-n2-lr0.003-u4096-b{base}-stride1-continuous-fast-mixed-stress"
        if readout:
            variant += "-irls"
        if donor:
            variant += "-shared-" + donor
        directory = OUT / "waypoint" / variant / name
        history = json.loads((directory / "result.json").read_text())["history"]
        valid = [h for h in history if "grid" in h]
        top = max(
            valid,
            key=lambda h: (
                h["grid"]["correct_pairs"] + h["continuous_dev"]["correct_pairs"],
                -h["step"],
            ),
        )
        certificate = dict(grid=top["grid"], development=top["continuous_dev"])
        updates = top.get("gradient_updates", top["step"])
        if readout:
            certificate["readout_fits"] = top["readout_fits"]
        path = directory / "best.pt"
    elif method in ("self-only", "self-robust", "self-dense"):
        directory = self_pipeline.fit(name, seed, collection_seed)
        result = json.loads((directory / "result.json").read_text())
        certificate = dict(grid=result["final"])
        updates = result["total_gradient_updates"]
        if method in ("self-robust", "self-dense"):
            variant = directory.parent.name
            reward_seed = 996339 + seed - 927511
            reward_search.run((name, reward_seed, 12, 25, variant), continuous=True)
            directory = (
                OUT / "reward_search" / f"s{reward_seed}-g12-k25-{variant}-continuous" / name
            )
            if method == "self-dense":
                dense_seed = {927511: 1990400051, 927512: 1990400053, 927513: 1990400057}.get(
                    seed, 1990400051 + seed - 927511
                )
                parent = directory.parent.name
                reward_search.run(
                    (name, dense_seed, 12, 25, variant), continuous=True, dense_parent=parent
                )
                directory = (
                    OUT
                    / "reward_search"
                    / f"s{dense_seed}-g12-k25-{variant}-continuous-dense"
                    / name
                )
            result = json.loads((directory / "result.json").read_text())
            certificate = dict(grid=result["final"], development=result["development"])
        path = directory / "best.pt"
    else:
        mixture_motor.run(
            (name, seed, 0.001, 8192, True, True, True, 32, "constant-0.5", 0.015, False, "none"),
            collection_seed=collection_seed,
            self_teacher=method == "ordinary-self",
        )
        variant = f"s{seed}-lr0.001-u8192-tie1-rb1-ce1-n32-b0.015-constant-0.5"
        if collection_seed != 927501:
            variant += f"-c{collection_seed}"
        if method == "ordinary-self":
            variant += "-self-teacher"
        directory = OUT / "mixture" / variant / name
        result = json.loads((directory / "result.json").read_text())
        certificate = dict(grid_estimate=result["confirmation"]["selected"])
        updates = result["selected_step"]
        path = directory / "selected.pt"
    # Validate the serialized actor configuration and weights before reporting it.
    PreparedMotor(path)
    return dict(
        path=str(path),
        sha256=sha(path),
        study_record=str(directory / "result.json"),
        selected_updates=updates,
        certificate=certificate,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source")
    p.add_argument(
        "--method",
        choices=[
            "calibrated",
            "readout",
            "shared-readout",
            "self-only",
            "self-robust",
            "self-dense",
            "ordinary",
            "ordinary-self",
        ],
        default="readout",
    )
    p.add_argument("--shared-base", type=int, choices=(1, 2, 4, 8))
    p.add_argument("--seed", type=int)
    p.add_argument("--collection-seed", type=int, default=927501)
    a = p.parse_args()
    torch.set_num_threads(1)
    seed = (
        a.seed
        if a.seed is not None
        else {
            "calibrated": 953011,
            "readout": 953011,
            "shared-readout": 953011,
            "self-only": 927511,
            "self-robust": 927511,
            "self-dense": 927511,
            "ordinary": 984011,
            "ordinary-self": 984011,
        }[a.method]
    )
    print(json.dumps(fit(a.source, a.method, seed, a.collection_seed, a.shared_base), indent=2))
