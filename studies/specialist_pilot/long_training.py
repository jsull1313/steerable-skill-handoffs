"""Continue the 90/10 specialists to 200k and distill their rollouts into 200k students."""

import argparse
import os
import shutil

import numpy as np
import torch
from design import atomic, digest, read, record
from pilot import ROOT as PILOT
from pilot import run_fit
from rollouts import evaluate, generate
from summarize import metrics
from teacher_noise import SEEDS, evaluation_panels, name_for

ROOT = PILOT.with_name("specialist-pilot-90-local-200k")
STEPS = (50000, 100000, 150000, 200000)


def prepare():
    design = read(PILOT / "design.json")
    resume_sha = {}
    for side in ("left", "right"):
        old = PILOT / "fits" / side
        cfg = read(old / "manifest.json")
        assert cfg["design"] == design and cfg["bank"] == "expert" and cfg["seed"] == 0
        saved = torch.load(old / "resume.pt", weights_only=True)
        assert saved["step"] == cfg["updates"] == 32000
        resume_sha[side] = digest(old / "resume.pt")
    design.update(
        teacher_updates=STEPS[-1],
        student_updates=STEPS[-1],
        student_seeds=list(SEEDS),
        parent_teacher_step=32000,
        parent_resume_sha256=resume_sha,
        expert_sha256=digest(PILOT / "expert.npz"),
        student_bank="teacher rollouts only",
        evaluation_checkpoints=[50000, 200000],
        standard_teacher_noise=True,
    )
    path = ROOT / "design.json"
    if path.exists() and read(path) != design:
        raise ValueError("Existing long-run design differs from the requested run")
    record(path, design)
    expert = ROOT / "expert.npz"
    if not expert.exists():
        expert.symlink_to(os.path.relpath(PILOT / "expert.npz", ROOT))
    assert digest(expert) == design["expert_sha256"]
    for side in ("left", "right"):
        dest = ROOT / "fits" / side / "resume.pt"
        if not dest.exists():
            with (PILOT / "fits" / side / "resume.pt").open("rb") as source:
                atomic(dest, lambda f: shutil.copyfileobj(source, f))
            assert digest(dest) == resume_sha[side]


def load_scores(root, tag, panel, n):
    with np.load(root / f"eval-{tag}-{panel}.npz") as f:
        v = f["outcomes"]
    assert v.shape == (64, n) and np.isin(v, [-1, 0, 1]).all()
    return metrics((v == 0).sum(1), (v == 1).sum(1), n, 0.5)


def summarize():
    results = {"students": {}, "teachers": {}, "generation": read(ROOT / "generation.json")}
    for panel, _, _ in evaluation_panels():
        results["teachers"][panel] = {
            side: load_scores(ROOT, f"{side}-200000", panel, 128) for side in ("left", "right")
        }
        students = {}
        for teacher_steps, student_steps, root in [
            (32000, 50000, PILOT),
            (200000, 50000, ROOT),
            (200000, 200000, ROOT),
        ]:
            rows = []
            for seed in SEEDS:
                tag = (
                    name_for("original", seed)
                    if root == PILOT
                    else f"student_s{seed}-{student_steps}"
                )
                rows.append(dict(seed=seed, **load_scores(root, tag, panel, 1024)))
            stage = f"{teacher_steps // 1000}k_teachers_{student_steps // 1000}k_student"
            students[stage] = {
                "seeds": rows,
                "mean": {
                    key: float(np.mean([row[key] for row in rows]))
                    for key in ("rms_pp", "success_pct", "right_given_success_pct")
                },
            }
        results["students"][panel] = students
    record(ROOT / "results.json", results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "stage", choices=["prepare", "left", "right", "generate", "student", "evaluate", "report"]
    )
    p.add_argument("--seed", type=int, choices=SEEDS, default=0)
    p.add_argument("--name", choices=["left", "right", "student"], default="student")
    p.add_argument("--step", type=int, choices=[50000, 200000], default=200000)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.stage == "prepare":
        prepare()
    elif args.stage in ("left", "right"):
        run_fit(args.stage, root=ROOT, steps=STEPS)
    elif args.stage == "generate":
        generate(root=ROOT, teacher_checkpoint=STEPS[-1])
    elif args.stage == "student":
        run_fit(f"student_s{args.seed}", bank="synthetic", seed=args.seed, root=ROOT, steps=STEPS)
    elif args.stage == "evaluate":
        name = f"student_s{args.seed}" if args.name == "student" else args.name
        evaluate(name, args.step, scene_panels=evaluation_panels(), root=ROOT)
    else:
        summarize()
