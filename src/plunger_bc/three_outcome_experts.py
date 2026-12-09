"""Start-conditioned laws for choosing the delivery disk that red will block."""

import numpy as np

TITLES = {
    "uniform": "Uniform",
    "blue-bias": "90% blue",
    "nearest": "Nearest disk",
    "soft-nearest": "Soft nearest",
    "spare-nearest": "Keep nearest open",
    "diagonal-wave": "Diagonal wave",
    "single-pocket": "One blue pocket",
    "fragmented-pockets": "Four blue pockets",
}


def disk_probabilities(name, start, disks):
    """Return blue, yellow, purple probabilities given their actual xy centers."""
    x, y = start
    if name == "uniform":
        return np.full(3, 1 / 3)
    if name == "blue-bias":
        return np.array([0.9, 0.05, 0.05])
    if name in ("nearest", "soft-nearest", "spare-nearest"):
        distance2 = np.sum((disks - start) ** 2, axis=1)
        gap = distance2 - distance2.min()
        if name == "soft-nearest":
            weights = np.exp(-3 * gap)
            return weights / weights.sum()
        nearest = (gap <= 1e-12).astype(float)
        nearest /= nearest.sum()
        # On ties, choose the disk to spare uniformly among nearest disks.
        return nearest if name == "nearest" else (1 - nearest) / 2
    if name == "diagonal-wave":
        phase = np.pi * (x + y) - 2 * np.pi * np.arange(3) / 3
        return (1 + 0.9 * np.cos(phase)) / 3
    if name in ("single-pocket", "fragmented-pockets"):
        half = np.sqrt(1 / 8)
        if name == "single-pocket":
            inside = max(abs(x), abs(y)) <= half
        else:
            inside = max(abs(abs(x) - 0.5), abs(abs(y) - 0.5)) <= half / 2
        return np.array([1.0, 0.0, 0.0]) if inside else np.full(3, 1 / 3)
    raise ValueError(f"Unknown three-outcome expert {name}")


def plot_catalog(path):
    """Plot the exact generating laws on a dense grid, before trajectory sampling."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    from .four_way import FourWayPlungerEnv, FourWayScene
    from .four_way_rendering import disk_color

    with FourWayPlungerEnv(hallways=3) as env:
        env.reset(options={"scene": FourWayScene(0.74, (0, 0))})
        names = list(env.task_box.values())[1:]
        disks = np.array([env.boxes[name] for name in names])
    axis = np.linspace(-1, 1, 101)
    fig = plt.figure(figsize=(12.5, 10.4), layout="constrained")
    halves = fig.subfigures(1, 2, wspace=0.04)
    for group, half in enumerate(halves):
        panels = half.subplots(4, 3, sharex=True, sharey=True)
        for row, (key, title) in enumerate(list(TITLES.items())[4 * group : 4 * group + 4]):
            probs = np.array(
                [[disk_probabilities(key, np.array([x, y]), disks) for x in axis] for y in axis]
            )
            for k, ax in enumerate(panels[row]):
                cmap = LinearSegmentedColormap.from_list(
                    names[k], ["white", disk_color(names[k], k + 1)], N=1024
                )
                ax.pcolormesh(
                    axis, axis, probs[:, :, k], shading="nearest", vmin=0, vmax=1, cmap=cmap
                )
                ax.set(
                    aspect="equal", xlim=(-1, 1), ylim=(-1, 1), xticks=[-1, 0, 1], yticks=[-1, 0, 1]
                )
                ax.tick_params(labelsize=8, length=2)
                if row == 0:
                    ax.set_title(names[k].capitalize())
                if k == 0:
                    ax.set_ylabel(title, fontsize=10, weight="bold")
    fig.suptitle("Where does Skill A park red?\n", fontsize=19)
    fig.supxlabel(
        "Starting cursor (x, y)   ·   White = 0%   ·   Solid disk color = 100%", fontsize=11
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
