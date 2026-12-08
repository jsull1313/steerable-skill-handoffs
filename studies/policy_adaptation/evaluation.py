"""Held-out Skill A availability and executed delivery with one frozen steerer."""

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import availability, rollout, summarize
from plunger_bc.successors import DeliveryPolicy
from studies.atlas_bc.study import uniform
from studies.handoff_steering.direct import ChunkScorer
from studies.handoff_steering.learned_comparison import HASHES, TASKS, run_panel

TEST_LAYOUT_SEED, TEST_NOISE_SEED = 662791, 662792
CHAIN_LAYOUT_SEED, CHAIN_NOISE_SEED = 662793, 662794


def steering_assets(repo):
    files = [
        repo / "studies/policy_adaptation/frozen-steerer.pt",
        *(repo / "studies/successors/skills" / f"skill-{t}.zip" for t in TASKS),
    ]
    hashes = [digest(p) for p in files]
    if hashes != ["2491a827d0d2d431daf63d30a90b82be67b809642c4b6254e3e1e0a81f1333b5", *HASHES[1:]]:
        raise ValueError("Unexpected steerer or successor weights")
    state = torch.load(files[0], weights_only=True)
    scorer = ChunkScorer(torch.zeros(2, len(state["center"])))
    scorer.load_state_dict(state)
    successors = [DeliveryPolicy(p) for p in files[1:]]
    return scorer.eval(), successors


def evaluate(dest, path, design, steering):
    token = digest(path)
    if (dest / "metrics.json").exists():
        info = read(dest / "metrics.json")
        if info["policy_sha256"] != token:
            raise ValueError("Evaluation already exists for different weights")
        return info
    actor = load_policy(path)
    starts = uniform(design.test_starts, TEST_LAYOUT_SEED + design.panel_seed_offset)
    repeats = design.test_repeats
    o = np.empty((len(starts), repeats), np.int8)
    for first in range(0, o.size, 256):
        rows = np.arange(first, min(first + 256, o.size))
        o.flat[rows] = rollout(
            actor,
            starts[rows // repeats],
            first,
            noise_seed=TEST_NOISE_SEED + design.panel_seed_offset,
        )[0]
    result = summarize(o, starts, np.full(len(starts), 0.5))
    for key in ("expert_rms_pp", "expert_mse"):
        del result[key]
    result["J4"] = (result["B_available_4"] + result["C_available_4"]) / 2
    counts = [(o == j).sum(1) for j in (0, 1)]
    j4 = (availability(counts[0], repeats, 4) + availability(counts[1], repeats, 4)) / 2
    result["layouts_with_both_sides"] = int(((counts[0] > 0) & (counts[1] > 0)).sum())
    result["policy_sha256"] = token
    atomic(
        dest / "outcomes.npz", lambda f: np.savez_compressed(f, starts=starts, outcomes=o, J4=j4)
    )
    scorer, successors = steering
    coords = np.repeat(
        uniform(design.chain_starts, CHAIN_LAYOUT_SEED + design.panel_seed_offset),
        design.chain_repeats,
        axis=0,
    )
    chains = {}
    for k in (1, 4):
        for col, task in enumerate(TASKS):
            data = run_panel(
                actor,
                successors,
                coords,
                CHAIN_NOISE_SEED + design.panel_seed_offset,
                task=col,
                k=k,
                mode="once",
                scorer=scorer,
                tasks=(col,),
            )
            hit = data["delivered"][:, col]
            key = f"delivery_{task}_k{k}"
            result[key] = float(hit.mean())
            chains[key] = hit.reshape(design.chain_starts, design.chain_repeats)
        result[f"delivery_k{k}"] = (result[f"delivery_B_k{k}"] + result[f"delivery_C_k{k}"]) / 2
    atomic(dest / "delivery.npz", lambda f: np.savez_compressed(f, starts=coords, **chains))
    record(dest / "metrics.json", result)
    return result
