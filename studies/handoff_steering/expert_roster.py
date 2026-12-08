"""Exact right-clearance laws used by the artificial expert rollout experiment."""

from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle

from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED

EIGHT_DEST = Path("experiments/handoff-steering/expert-eight")
TITLES = {
    "fair": "50/50 everywhere",
    "right90": "90% right everywhere",
    "claw": "Claw-dependent",
    "checker32": "Fine checkerboard (32 × 32)",
    "yellow": "Always toward yellow",
    "yellow90": "90% toward yellow",
    "noise-fine-a": "Fine speckles A",
    "noise-broad-b": "Broad hills B",
}
NOISE_SEED = 6044017
SELECTED_NOISE = {
    "noise-fine-a": ("noise-fine", NOISE_SEED),
    "noise-broad-b": ("noise-broad", NOISE_SEED + 1),
}
NOISE_SCALES = {
    "noise-fine": 0.016,
    "noise-small": 0.045,
    "noise-medium": 0.115,
    "noise-broad": 0.27,
}
NOISE_GRID_STEP = 0.005


def uniform_four_rollout_scores(policies, probability, bands):
    """Integrate ideal four-trajectory availability over uniformly sampled reset bands."""

    # The speckled laws interpolate a 0.005 mesh bilinearly. Three Gauss points
    # integrate the fourth-power terms exactly within each interpolation cell.
    def axis(lo, hi):
        edges = np.linspace(lo, hi, round((hi - lo) / NOISE_GRID_STEP) + 1)
        nodes, weights = np.polynomial.legendre.leggauss(3)
        x = (edges[1:] + edges[:-1])[:, None] / 2 + np.diff(edges)[:, None] * nodes / 2
        return x.ravel(), np.tile(weights / (2 * (len(edges) - 1)), len(edges) - 1)

    claw, wy = axis(-0.93, 0.93)
    scores = dict.fromkeys(policies, 0.0)
    for limits in bands:
        blue, wx = axis(*limits)
        for policy in policies:
            q = probability(policy, blue, claw[:, None])
            scores[policy] += (wy @ (1 - 0.5 * (q**4 + (1 - q) ** 4)) @ wx) / len(bands)
    return scores


@lru_cache(maxsize=8)
def noise_grid(policy, seed):
    """Gaussian-filter one seeded noise image; match the probability histogram over valid starts."""
    sigma = NOISE_SCALES[policy]
    size = 768
    white = np.random.default_rng(seed).standard_normal((size, size))
    fy = np.fft.fftfreq(size, NOISE_GRID_STEP)[:, None]
    fx = np.fft.rfftfreq(size, NOISE_GRID_STEP)[None, :]
    kernel = np.exp(-2 * np.pi**2 * sigma**2 * (fx**2 + fy**2))
    field = np.fft.irfft2(np.fft.rfft2(white) * kernel, s=white.shape, axes=(0, 1))
    # Crop the same two physical rectangles, well inside the padded FFT domain.
    center = size // 2
    rows = field[center - 186 : center + 187]
    bands = np.stack((rows[:, center - 190 : center - 63], rows[:, center + 64 : center + 191]))
    quantiles = np.linspace(0, 1, 2049)
    normal = NormalDist(0.5, 0.2)
    low, high = normal.cdf(0), normal.cdf(1)
    target = np.array([normal.inv_cdf(low + q * (high - low)) for q in quantiles])
    target[[0, -1]] = (0, 1)
    grid = np.interp(bands, np.quantile(bands, quantiles), target)
    grid.setflags(write=False)
    return grid


def noise_probability(policy, blue, claw, seed):
    grid = noise_grid(policy, seed)
    band = (blue > 0).astype(int)
    x = np.clip((blue - np.where(band, 0.32, -0.95)) / NOISE_GRID_STEP, 0, grid.shape[2] - 1)
    y = np.clip((claw + 0.93) / NOISE_GRID_STEP, 0, grid.shape[1] - 1)
    i = np.minimum(x.astype(int), grid.shape[2] - 2)
    j = np.minimum(y.astype(int), grid.shape[1] - 2)
    dx, dy = x - i, y - j
    lower = (1 - dx) * grid[band, j, i] + dx * grid[band, j, i + 1]
    upper = (1 - dx) * grid[band, j + 1, i] + dx * grid[band, j + 1, i + 1]
    return (1 - dy) * lower + dy * upper


def right_probability(policy, blue, claw):
    blue, claw = np.broadcast_arrays(np.asarray(blue, dtype=float), np.asarray(claw, dtype=float))
    if not np.all((abs(blue) >= 0.32) & (abs(blue) <= 0.95) & (abs(claw) <= 0.93)):
        raise ValueError("Starting coordinates must lie in the feasible blue and claw bands")
    if policy == "fair":
        return np.full(blue.shape, 0.5)
    if policy == "right90":
        return np.full(blue.shape, 0.9)
    if policy == "claw":
        return 0.5 + 0.5 * np.sin(np.pi * claw / 1.86)
    if policy == "yellow":
        return (blue < 0).astype(float)
    if policy == "yellow90":
        return np.where(blue < 0, 0.9, 0.1)
    if policy in SELECTED_NOISE:
        scale, fixed_seed = SELECTED_NOISE[policy]
        return noise_probability(scale, blue, claw, fixed_seed)
    # searchsorted puts an internal grid line in the cell above or to the right.
    if policy != "checker32":
        raise ValueError(f"Unknown starting policy: {policy}")
    cells = 32
    positive = blue > 0
    x = np.where(
        positive,
        np.searchsorted(np.linspace(0.32, 0.95, cells + 1)[1:-1], blue, side="right"),
        np.searchsorted(np.linspace(-0.95, -0.32, cells + 1)[1:-1], blue, side="right"),
    )
    y = np.searchsorted(np.linspace(-0.93, 0.93, cells + 1)[1:-1], claw, side="right")
    return ((x + y) % 2).astype(float)


def draw(titles=TITLES, dest=EIGHT_DEST):
    dest.mkdir(parents=True, exist_ok=True)
    fig = plt.figure(figsize=(11, 6.9), facecolor="white")
    fig.text(
        0.052,
        0.95,
        f"{len(titles)} starting policies for Skill A",
        size=20,
        weight="bold",
        color=INK,
    )
    fig.text(
        0.053,
        0.902,
        "Prescribed probability of parking red on the right at each starting layout",
        size=11,
        color=MUTED,
    )
    for i, (key, title) in enumerate(titles.items()):
        left = 0.055 + (i % 4) * 0.239
        bottom = 0.517 if i < 4 else 0.167
        ax = fig.add_axes([left, bottom, 0.205, 0.278], facecolor=GAP)
        for low, high in ((-0.95, -0.32), (0.32, 0.95)):
            t = (np.arange(256) + 0.5) / 256
            b, c = np.meshgrid(low + t * (high - low), -0.93 + 1.86 * t)
            ax.imshow(
                right_probability(key, b, c),
                extent=(low, high, -0.93, 0.93),
                origin="lower",
                aspect="auto",
                interpolation="nearest",
                vmin=0,
                vmax=1,
                cmap=DIRECTION,
            )
        ax.set(xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), xticks=[], yticks=[])
        ax.spines[:].set(color="#a7afb2", linewidth=0.55)
        ax.set_title(title, size=11, pad=7, color=INK, weight="bold")
    bar = fig.colorbar(
        ScalarMappable(Normalize(0, 1), DIRECTION),
        cax=fig.add_axes([0.055, 0.079, 0.206, 0.021]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    bar.ax.set_xticklabels(["All left", "50/50", "All right"])
    bar.ax.get_xticklabels()[0].set_ha("left")
    bar.ax.get_xticklabels()[-1].set_ha("right")
    bar.ax.tick_params(length=0, labelsize=8.5, pad=4, colors=MUTED)
    bar.outline.set(color="#a7afb2", linewidth=0.5)
    fig.add_artist(Rectangle((0.293, 0.079), 0.017, 0.024, transform=fig.transFigure, color=GAP))
    fig.text(0.318, 0.091, "Excluded starts", va="center", size=9, color=MUTED)
    fig.text(
        0.973,
        0.091,
        "Blue-block start (horizontal)   ·   Claw start (vertical, left at bottom)",
        ha="right",
        va="center",
        size=9.2,
        color=MUTED,
    )
    fig.savefig(dest / "starting-policies.png", dpi=190)
    plt.close(fig)


if __name__ == "__main__":
    draw()
