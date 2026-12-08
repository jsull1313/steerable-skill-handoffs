"""Shared run locations, held-out layouts and seed-specific actor receipts."""

import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from plunger_bc.files import digest, read
from studies.commute.base import ROOT as PRIOR
from studies.commute.base import SOURCE
from studies.policy_adaptation import evaluation

OUT = Path(os.environ["CLAW_ROUND"]).resolve()


def checkpoint(case, seed, step=None):
    suffix = f"-{step}" if step else ""
    meta = read(PRIOR / f"baseline/{case}/s{seed}-w128-scratch/checkpoint{suffix}.json")
    path = Path(meta["path"])
    if digest(path) != meta["sha256"]:
        raise ValueError("Checkpoint hash differs from original receipt")
    return path


def score(folder, actor):
    design = SimpleNamespace(
        test_starts=128, test_repeats=64, chain_starts=64, chain_repeats=2, panel_seed_offset=464000
    )
    return evaluation.evaluate(folder, actor, design, evaluation.steering_assets(SOURCE))


def critic(seed):
    from torch import nn

    folder = PRIOR / "branches" / f"s{seed}"
    path = folder / "critic-128/chunk.pt"
    if read(folder / "train/receipt.json")["policy"] != digest(checkpoint("adapt", seed, 2500)):
        raise ValueError("Critic continuation actor mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    mean, scale = payload["mean"], payload["scale"]
    net = nn.Sequential(
        nn.Linear(len(mean), 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3)
    )
    net.load_state_dict(payload["model"])
    net.eval()

    @torch.no_grad()
    def probabilities(hist, chunks):
        n, k = chunks.shape[:2]
        features = np.column_stack((np.repeat(hist, k, axis=0), chunks.reshape(n * k, -1))).astype(
            np.float32
        )
        return net((torch.from_numpy(features) - mean) / scale).softmax(-1).numpy().reshape(n, k, 3)

    return probabilities, digest(path)
