"""Proper losses for the same conditional mean of a bounded motor action."""

import numpy as np
import torch
from torch.nn import functional as F


def clean_logits(actor, encoded, noisy, step):
    angle = step.to(encoded.dtype) * (np.pi / max(1, actor.denoise - 1))
    return actor.head(torch.cat((encoded, noisy, angle.sin()[:, None], angle.cos()[:, None]), 1))


def normalized_cross_entropy(logits, target):
    # tanh(z)=2*sigmoid(2z)-1. As a function of z, the gradient is
    # tanh(z)-target, including at an incorrectly saturated motor output.
    return F.binary_cross_entropy_with_logits(2 * logits, (target + 1) / 2, reduction="none")


def direct_loss(actor, encoded, target, stride, kind):
    step = torch.full((len(encoded),), actor.denoise - 1, dtype=torch.long)
    logits = clean_logits(actor, encoded, encoded.new_zeros(len(encoded), actor.dim), step)[
        :, : 2 * stride
    ]
    target = target[:, : 2 * stride]
    if kind == "logistic":
        return normalized_cross_entropy(logits, target).mean()
    squared = (logits.tanh() - target).square().mean()
    if kind == "mixed":
        return squared + 0.15 * normalized_cross_entropy(logits, target).mean()
    return squared


def diffusion_loss(actor, encoded, action, mask, kind):
    if kind == "mse":
        return actor.denoising_loss(encoded, action, mask).mean()
    t = torch.randint(actor.denoise, (len(encoded),))
    noisy = actor.signal[t, None] * action + actor.noise[t, None] * torch.randn_like(action)
    loss = normalized_cross_entropy(clean_logits(actor, encoded, noisy, t), action)
    return ((loss * mask).sum(1) / mask.sum(1)).mean()
