"""Target-aware reset coin for a learned two-direction motor."""

import numpy as np

from plunger_bc.datasets import PATTERNS
from plunger_bc.distributions import candidate_maps, gradual_maps
from plunger_bc.environment import PLUNGER, PURPLE


def grids():
    patterns = candidate_maps() + gradual_maps()
    return {name: p.T.ravel() for name, (_, _, p) in zip(PATTERNS, patterns, strict=True)}


def design(purple, plunger):
    x, y = np.broadcast_arrays(np.asarray(purple) / 0.95, np.asarray(plunger) / 0.93)
    return np.column_stack(
        (
            np.ones(x.size),
            x.ravel(),
            y.ravel(),
            (x * y).ravel(),
            np.sin(np.pi * x).ravel(),
            np.sin(np.pi * y).ravel(),
        )
    )


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -40, 40)))


def probability(name, purple, plunger, grid=None):
    """Recorded grid surfaces use nearest cell on continuous starts."""
    x, y = np.broadcast_arrays(np.asarray(purple), np.asarray(plunger))
    if name.startswith("constant-"):
        value = float(name.split("-", 1)[1])
        if not 0 <= value <= 1:
            raise ValueError("Probability must lie in [0,1]")
        return np.full(x.shape, value)
    if name == "asymmetric-wave":
        return sigmoid(design(x, y) @ np.array([1.2, 0.45, -1.1, 0.85, -0.7, 1.65])).reshape(
            x.shape
        )
    if name == "continuous-ramp":
        return 0.5 + 0.30 * y / 0.93
    flat = grids()[name] if grid is None else np.asarray(grid).reshape(960)
    col = np.abs(x[..., None] - PURPLE).argmin(axis=-1)
    row = np.abs(y[..., None] - PLUNGER).argmin(axis=-1)
    return flat[32 * col + row]


def fit_gate(features, successes, count):
    """Penalized binomial maximum likelihood; intercept is unpenalized."""
    coef = np.zeros(features.shape[1])
    penalty = np.eye(len(coef)) * 0.1
    penalty[0, 0] = 0
    for _ in range(50):
        p = sigmoid(features @ coef)
        grad = features.T @ (count * p - successes) + penalty @ coef
        hess = (features.T * (count * p * (1 - p))) @ features + penalty
        delta = np.linalg.solve(hess, grad)
        coef -= delta
        if np.max(np.abs(delta)) < 1e-8:
            break
    return coef
