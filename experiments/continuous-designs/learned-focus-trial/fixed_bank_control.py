"""Fit the learned-focus policy to the previous 99%-right bank with unchanged episode weights."""
import os
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from studies.atlas_bc import verified_trial as trial
from studies.atlas_bc.fair_training import train
from studies.atlas_bc.learned_decisions import independent_groups, learned_anchors

if __name__ == "__main__":
    torch.set_num_threads(1)
    prior = Path(os.environ["PRIOR_RUN"]) / "e17"
    spec = trial.ROOT / "learned-focus/e17/old-bank-learned"
    cache = spec / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    for name in ("side", "obs", "actions", "scene", "episode_start", "duration", "lineage"):
        link = cache / f"{name}.npy"
        if not link.exists():
            link.symlink_to(prior / "augmented" / link.name)
    data = trial.bank(cache)
    groups = independent_groups(data["episode_start"], np.load(cache / "lineage.npy"))
    anchors, gains = learned_anchors(data["obs"], data["actions"], data["ends"], data["side"], groups)
    index = cache / "learned-focus.npz"
    trial.write_npz(index, anchors=anchors, gain_bits=gains, chunk=4)
    focus_hash = digest(index)
    bank = read(prior / "augmented/ready.json")["bank"] + ":learned:" + focus_hash
    record(cache / "ready.json", dict(bank=bank, focus_sha256=focus_hash))
    previous_view = prior / "splice-adaptive/banks/expert-17/view.npz"
    view = spec / "banks/expert-17/view.npz"
    view.parent.mkdir(parents=True, exist_ok=True)
    if not view.exists():
        view.symlink_to(previous_view)
    token = digest(view)
    assert token == read(previous_view.with_name("ready.json"))["view_sha256"]
    record(view.with_name("ready.json"), dict(view_sha256=token, cache_id=bank))
    train(spec, cache, "expert-17", 0, 200000, time_sampling="learned")
    trial.evaluate(1, "old-bank-learned")
