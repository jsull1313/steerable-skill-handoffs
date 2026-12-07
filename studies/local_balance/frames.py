"""Canonical rightward frame for the horizontally reflection-symmetric native task."""

import numpy as np
import torch

from plunger_bc.environment import PlungerEnv


def canonical(actor, obs, starts, codes, compact=False):
    """Change coordinates to put the commanded placement on the positive side."""
    enc = actor.encode(obs, starts)
    mirror = torch.as_tensor(codes, device=enc.device).reshape(-1) < 0
    # Observation x coordinates use table-width units; the raw start is divided by two.
    for shift, width in [(0, 1.0), (actor.obs_dim, PlungerEnv.width / 2)]:
        # x of cup is a center; box x is its left edge.
        for x, w in [(0, None), (1, 3), (5, 7)]:
            reflected = width - enc[:, shift + x]
            if w is not None:
                reflected = reflected - enc[:, shift + w]
            enc[:, shift + x] = torch.where(mirror, reflected, enc[:, shift + x])
        a, b = enc[:, shift + 13].clone(), enc[:, shift + 14].clone()
        enc[:, shift + 13] = torch.where(mirror, width - b, a)
        enc[:, shift + 14] = torch.where(mirror, width - a, b)
    for col in (15, 16):
        enc[:, col] = torch.where(mirror, -enc[:, col], enc[:, col])
    if compact == "minimal":
        enc[:, 5] = 0.75
        enc[:, actor.obs_dim] = 0.4
        enc[:, actor.obs_dim + 5] = 0.6
    elif compact:
        # This ablation assumes that a short placement can fit throughout
        # the two purple bands. It must be tested at their inner edges.
        enc[:, 5] = 0.75
        enc[:, actor.obs_dim : actor.obs_dim + actor.start_dim] = 0
        enc[:, 17] = 1
    return enc


def action_frame(chunks, codes):
    """Reflection is its own inverse. Preserve suction and reverse horizontal motion."""
    if torch.is_tensor(chunks):
        value = chunks.clone().reshape(-1, 4, 2)
        value[:, :, 0] *= torch.as_tensor(codes, dtype=chunks.dtype).reshape(-1, 1)
    else:
        value = chunks.copy().reshape(-1, 4, 2)
        value[:, :, 0] *= np.asarray(codes, dtype=chunks.dtype).reshape(-1, 1)
    return value.reshape(chunks.shape)
