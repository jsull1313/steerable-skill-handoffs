"""Shared bank receipts, baseline fits, evaluation and fixed OSCAR run locations."""

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from plunger_bc.policy import load_policy as load_policy
from studies.atlas_bc import verified_trial as trial
from studies.atlas_bc.fair_training import fit_weighted_bank, learned_sampler
from studies.policy_adaptation import evaluation

ROOT = Path(os.environ["PLUNGER_RUN"]).resolve()
SOURCE = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT.parent / "atlas-learned-focus-20261207-Te5ORm/learned-focus"
TEACHER = SOURCE / "models/clearance-right90-plain.pt"


def focus_view(folder, cache, groups):
    data = trial.bank(cache)
    folds = trial.independent_groups(data["episode_start"], groups)
    anchors, gains = trial.learned_anchors(
        data["obs"], data["actions"], data["ends"], data["side"], folds
    )
    focus = cache / "learned-focus.npz"
    trial.write_npz(focus, anchors=anchors, gain_bits=gains, chunk=4)
    np.save(cache / "lineage.npy", groups)
    key = digest(focus)
    record(cache / "ready.json", {"bank": key, "focus_sha256": key})
    make_view(folder, cache, data, groups)


def make_view(folder, cache, data, groups):
    w, info = trial.weights(data, groups, 60931)
    dest = folder / "banks/self"
    trial.write_npz(dest / "view.npz", ids=np.arange(len(w)), episode_weight=w)
    record(
        dest / "ready.json",
        dict(view_sha256=digest(dest / "view.npz"), cache_id=read(cache / "ready.json")["bank"]),
    )
    record(folder / "weights.json", info)


def prepare():
    trial.CASES = ((17, 1000),)
    trial.prepare(0)
    folder = ROOT / "learned-focus/e17"
    cache = folder / "augmented"
    make_view(folder, cache, trial.bank(cache), np.load(cache / "lineage.npy"))


def paths(case, seed):
    if case == "10k":
        return ARCHIVE / "e17/splice-adaptive", ARCHIVE / "e17/augmented", "expert-17"
    if case == "1k":
        folder = ROOT / "learned-focus/e17"
    else:
        folder = ROOT / f"native/s{seed}"
    return folder, folder / "augmented", "self"


def score(out, path):
    design = SimpleNamespace(
        test_starts=128, test_repeats=64, chain_starts=32, chain_repeats=2, panel_seed_offset=350000
    )
    return evaluation.evaluate(out, path, design, evaluation.steering_assets(SOURCE))


def run_fit(case, seed, width, mode):
    spec, cache, name = paths(case, seed)
    dest = ROOT / "baseline" / case / f"s{seed}-w{width}-{mode}"
    dest.mkdir(parents=True, exist_ok=True)
    link = dest / "banks"
    if not link.exists():
        link.symlink_to(spec / "banks", target_is_directory=True)
    warm = TEACHER if mode == "warm" else None
    if case == "10k" and seed == 0 and width == 128:
        archived = spec / "fits/expert-17-nearest-s0/ema-200000.pt"
        if digest(archived) != read(archived.with_suffix(".json"))["sha256"]:
            raise ValueError("Archived checkpoint hash differs")
        score(dest / "eval-200000", archived)
        record(dest / "checkpoint.json", {"path": str(archived), "sha256": digest(archived)})
        return
    stops = [256, 2500, 25000] if case == "adapt" else [25000, 200000]
    for step in stops:
        fits = fit_weighted_bank(dest, cache, name, seed, step, learned_sampler, warm, hidden=width)
        path = fits / f"ema-{step}.pt"
        score(dest / f"eval-{step}", path)
        record(dest / f"checkpoint-{step}.json", {"path": str(path), "sha256": digest(path)})
    record(dest / "checkpoint.json", {"path": str(path), "sha256": digest(path)})


def initial(case, seed, early=False):
    mode = "scratch"
    dest = ROOT / "baseline" / case / f"s{seed}-w128-{mode}"
    meta = read(dest / ("checkpoint-256.json" if early else "checkpoint.json"))
    path = Path(meta["path"])
    if digest(path) != meta["sha256"]:
        raise ValueError("Seed checkpoint hash mismatch")
    return path


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "prepare":
        prepare()
    elif sys.argv[1] == "fit":
        run_fit(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
