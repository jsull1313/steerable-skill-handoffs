"""Evaluate the pretrained actor once per layout and branch into both successors."""

import argparse

import torch

from studies.handoff_steering.atlas_five import POLICIES, load_frozen
from studies.handoff_steering.learned_comparison import run_panel, save_data
from studies.handoff_steering.rollouts import sample_scenes
from studies.successor_conditioning.compare import DEST, LAYOUT_SEED, LAYOUTS, NOISE_SEED


def run(index):
    idx = tuple(POLICIES)[index]
    actor, successors, _ = load_frozen(idx)
    starts = sample_scenes(LAYOUTS, LAYOUT_SEED)
    data = run_panel(actor, successors, starts, NOISE_SEED)
    save_data(DEST / f"actor-{idx:02d}" / "native.npz", **data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=range(len(POLICIES)))
    torch.set_num_threads(1)
    run(parser.parse_args().index)
