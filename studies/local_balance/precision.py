"""Fixed-grid uncertainty with independent Bernoulli draws within each initial state."""

import numpy as np


def fixed_grid_interval(outcomes, target=0.5):
    """Large-grid 95% interval for conditional MSE, conditioning on success counts.

    For g successful repeats, the corrected squared error is the order-two
    U-statistic with kernel (R1-t)(R2-t). Estimate its exact variance using
    unbiased falling-factorial estimates of the first four Bernoulli moments.
    Variance across the fixed grid sums across independently sampled cells.
    """
    g = (outcomes >= 0).sum(1)
    r = (outcomes == 1).sum(1)
    valid = g >= 4
    t = np.broadcast_to(target, g.shape)[valid]
    r = r[valid].astype(float)
    g = g[valid].astype(float)
    if not len(g):
        return dict(valid=0)
    m = [np.ones_like(g)]
    for k in range(4):
        m.append(m[-1] * (r - k) / (g - k))
    estimate = float(np.mean(m[2] - 2 * t * m[1] + t * t))
    bv = -m[4] + (1 + 2 * t) * m[3] - (2 * t + t * t) * m[2] + t * t * m[1]
    vv = m[2] - 2 * m[3] + m[4]
    variance = float(np.sum(4 * bv / g + 2 * vv / (g * (g - 1))) / len(g) ** 2)
    se = np.sqrt(max(0.0, variance))
    lo, hi = estimate - 1.959964 * se, estimate + 1.959964 * se
    return dict(
        valid=len(g),
        estimate=estimate,
        se=float(se),
        mse_interval=[float(lo), float(hi)],
        rmse_interval=[float(np.sqrt(max(0.0, lo))), float(np.sqrt(max(0.0, hi)))],
    )


def aggregate_samples(arrays):
    return fixed_grid_interval(np.concatenate(arrays, axis=1))
