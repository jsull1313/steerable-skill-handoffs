"""Fit a clone's final motor outputs with its existing hidden features frozen."""

import numpy as np
import torch


@torch.no_grad()
def fit_readout(actor, encoded, target, mode, *, outputs=2):
    # Use exactly the deterministic single-action decoder's hidden representation.
    n = len(encoded)
    end = torch.full((n, 1), np.pi, dtype=encoded.dtype)
    inputs = torch.cat((encoded, encoded.new_zeros(n, actor.dim), end.sin(), end.cos()), 1)
    hidden = actor.head[:4](inputs).double()
    mean = hidden.mean(0)
    scale = hidden.std(0, unbiased=False).clamp_min(0.001)
    x = torch.cat(((hidden - mean) / scale, torch.ones(n, 1, dtype=torch.float64)), 1)
    y = target[:, :outputs].double()
    old = actor.head[4]
    ref = torch.cat(
        (
            (old.weight[:outputs].double() * scale).T,
            (old.bias[:outputs].double() + old.weight[:outputs].double() @ mean)[None],
        ),
        0,
    )
    # Penalize the change in standardized coordinates. The intercept is free.
    ridge = 0.0003 * n * torch.eye(x.shape[1], dtype=x.dtype)
    ridge[-1, -1] = 1e-8
    z = y.clamp(-0.995, 0.995).atanh()
    w = torch.linalg.solve(x.T @ x + ridge, x.T @ z + ridge @ ref)
    if mode == "irls":
        # Two damped Newton refits of bounded-action logistic likelihood.
        # A short backtracking search prevents a saturated target from overshooting.
        def objective(weights, side):
            logits = x @ weights
            d = weights - ref[:, side]
            return (torch.logaddexp(logits, -logits) - y[:, side] * logits).sum() + 0.5 * (
                d @ ridge @ d
            )

        for side in range(outputs):
            v = w[:, side]
            for _ in range(2):
                pred = (x @ v).tanh()
                delta = v - ref[:, side]
                grad = x.T @ (pred - y[:, side]) + ridge @ delta
                hessian = x.T @ ((1 - pred.square()).clamp_min(1e-7)[:, None] * x) + ridge
                dv = torch.linalg.solve(hessian, grad)

                value = objective(v, side)
                for step in (1.0, 0.5, 0.25, 0.125):
                    proposal = v - step * dv
                    if objective(proposal, side) <= value:
                        v = proposal
                        break
            w[:, side] = v
    final = (w[:-1] / scale[:, None]).T
    old.weight[:outputs].copy_(final)
    old.bias[:outputs].copy_(w[-1] - final @ mean)
