"""Same-scene reward and PPO routines copied from steerable_skills.diffusion_interface.rarity."""

from math import comb

import numpy as np
import torch


def episode_rewards(outcomes, refs, mode, eta, right_weight=0.5, ways=2):
    """Rows are layouts. Columns are independent episodes, failure=-1, left=0, right=1."""
    ref = outcomes[:, :refs]
    scored = outcomes[:, refs:]
    if mode in ("conditional-entropy", "useful-variance"):
        # H(q) with q_j = p_j / a, a = success probability. Its derivative
        # with respect to successful outcome mass p_j is (-log q_j - H)/a.
        # Estimate from independent same-layout rollouts; add one pseudocount
        # to each category (including failure) to keep rare estimates finite.
        counts = np.stack([(ref == j).sum(axis=1) for j in range(ways)], axis=1)
        success_mass = counts.sum(axis=1, keepdims=True) + ways
        q = (counts + 1) / success_mass
        surprise = -np.log(q)
        entropy = (q * surprise).sum(axis=1, keepdims=True)
        success_rate = success_mass / (refs + ways + 1)
        if mode == "conditional-entropy":
            credit = (surprise - entropy) / success_rate
        else:
            qr = q[:, 1:2]
            credit = (1 - 2 * qr) * (np.array([[0.0, 1.0]]) - qr) / success_rate
        reward = np.take_along_axis(credit, scored.clip(min=0), axis=1) + eta
        return np.where(scored >= 0, reward, 0.0)
    if mode == "shuffle":
        ref = np.roll(ref, 1, axis=0)
    r = np.zeros(scored.shape)
    weights = [1 - right_weight, right_weight] if ways == 2 else np.full(ways, 1 / ways)
    if mode == "worst-side":
        counts = np.stack([(ref == j).sum(1) for j in range(ways)], axis=1)
        rare = counts == counts.min(1, keepdims=True)
        credit = rare / rare.sum(1, keepdims=True)
        bonus = np.take_along_axis(credit, scored.clip(min=0), axis=1)
        return np.where(scored >= 0, eta + bonus, 0.0)
    for side, weight in enumerate(weights):
        counts = (ref == side).sum(1, keepdims=True)
        if mode in ("rarity", "shuffle"):
            bonus = weight * (refs + ways + 1) / (counts + 1)
        elif mode == "waiting":
            # Gradient of -0.5 * E_target[1 / p_side], with joint outcome
            # mass estimated using the same independent references as rarity.
            bonus = 0.5 * weight * ((refs + ways + 1) / (counts + 1)) ** 2
        elif mode == "exact":
            bonus = (refs + 1) * weight * (counts == 0)
        elif mode == "right":
            bonus = float(side)
        elif mode == "native":
            bonus = 1.0
        else:
            raise ValueError(mode)
        r += (scored == side) * (eta + bonus)
    return r


def leave_one_out(rewards):
    return rewards - (rewards.sum(axis=1, keepdims=True) - rewards) / (rewards.shape[1] - 1)


def optimize(
    actor,
    prior,
    optimizer,
    batch,
    advantage,
    episodes,
    beta,
    epochs,
    generator,
    *,
    transition_advantage=None,
    noise_temperature=1.0,
):
    """Per-transition clipped PPO. Fixed episode count and common scale per full batch."""
    enc, x, step, nxt, old = (batch[k] for k in ("encoded", "x", "t", "next", "mean"))
    std = actor.std[step, None] * noise_temperature
    with torch.no_grad():
        anchor = prior.reverse_mean(enc, x, step)
        old_lp = -0.5 * ((nxt - old) / std).square().sum(-1)
        # Forward BLAS changes kernels with batch size. The previous guard
        # used an absolute tolerance for width 128. Check the error in units
        # of the actual reverse Gaussian's noise at each step, for all widths.
        delta = (actor.reverse_mean(enc, x, step) - old).abs()
        error = delta.max().item()
        scaled = (delta / std).max().item()
        if not np.isfinite(scaled) or scaled > 0.005:
            raise RuntimeError(f"Sampling/replay mismatch: {error} ({scaled} reverse std)")
    clipped, kl_values, grads = [], [], []
    for _ in range(epochs):
        order = torch.randperm(len(x), generator=generator)
        optimizer.zero_grad(set_to_none=True)
        for ix in order.split(768):
            mean = actor.reverse_mean(enc[ix], x[ix], step[ix])
            lp = -0.5 * ((nxt[ix] - mean) / std[ix]).square().sum(-1)
            ratio = (lp - old_lp[ix]).exp()
            adv = (
                advantage[batch["episode"][ix]]
                if transition_advantage is None
                else transition_advantage[ix]
            )
            surrogate = torch.minimum(ratio * adv, ratio.clamp(0.8, 1.2) * adv)
            kl = 0.5 * ((mean - anchor[ix]) / std[ix]).square().sum(-1)
            loss = (beta * kl - surrogate).sum() / (episodes * actor.denoise)
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite PPO loss")
            loss.backward()
            clipped.append(int(((ratio.detach() - 1).abs() > 0.2).sum()))
            kl_values.append(float(kl.detach().sum()))
        grads.append(
            float(torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0, error_if_nonfinite=True))
        )
        optimizer.step()
    return {
        "old_mean_error": error,
        "clip_fraction": sum(clipped) / (epochs * len(x)),
        "mean_kl": sum(kl_values) / (epochs * len(x)),
        "gradient_norm": float(np.mean(grads)),
    }


def reference_bonus(pool, count, refs, mode):
    """Expected bonus over all size-refs subsets, given count hits in pool."""
    if mode == "exact":
        return (refs + 1) * comb(pool - count, refs) / comb(pool, refs)
    if mode != "rarity":
        raise ValueError(mode)
    probability_sum = sum(
        comb(count, j) * comb(pool - count, refs - j) / (j + 1) for j in range(refs + 1)
    )
    return (refs + 3) * probability_sum / comb(pool, refs)


def crossfit_advantages(outcomes, refs, mode, eta, right_weight):
    """Average all legal reference splits. Baseline excludes the scored sample.

    For i's baseline, every other episode can be the baseline's scored sample;
    its comparison group excludes both that episode and i. This prevents
    score leakage through other episodes' reference counts.
    """
    pool = outcomes.shape[1] - 1
    if pool <= refs:
        raise ValueError("Need two held-out draws and a complete reference group")
    lookup = np.array([reference_bonus(pool, k, refs, mode) for k in range(pool + 1)])
    baseline_lookup = np.array([reference_bonus(pool - 1, k, refs, mode) for k in range(pool)])
    reward = np.zeros(outcomes.shape)
    baseline = np.zeros(outcomes.shape)
    for side, weight in enumerate((1 - right_weight, right_weight)):
        hit = outcomes == side
        count = hit.sum(1, keepdims=True) - hit
        reward += hit * (eta + weight * lookup[count])
        baseline += count / pool * (eta + weight * baseline_lookup[np.maximum(count - 1, 0)])
    return reward, reward - baseline
