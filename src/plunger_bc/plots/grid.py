"""The scene grid in normalized coordinates."""

import matplotlib.pyplot as plt
import numpy as np

from ..environment import PLUNGER, PURPLE, PlungerEnv, Scene

EXAMPLE = (0.50, -0.45)


def plot(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with PlungerEnv() as env:
        env.reset(options={"scene": Scene(*EXAMPLE)})
        frame = env.render()
    edge = np.min(np.abs(PURPLE))
    ink, purple, pink, band = "#263943", "#752e91", "#b44a60", "#ffe5bf"
    fig = plt.figure(figsize=(12, 5.35), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.13, h_pad=0.10, wspace=0.10)
    left, right = fig.subfigures(1, 2, width_ratios=(1.28, 1))
    world, ruler = left.subplots(2, 1, gridspec_kw={"height_ratios": (1.15, 1)})
    world.set_title("One starting scene", loc="left", fontsize=14, weight="bold")
    world.imshow(frame, extent=(-1, 1, 0, 2 * frame.shape[0] / frame.shape[1]))
    world.axis("off")
    ruler.set_title("Allowed centers on the stage", loc="left", fontsize=14, weight="bold")
    ruler.fill_between([-edge, edge], -0.22, 0.22, color=band)
    for y, xs, color, marker in ((0, PURPLE, purple, "s"), (1, PLUNGER, pink, "o")):
        ruler.hlines(y, -1, 1, color="#c9c9c9", lw=1, zorder=0)
        ruler.scatter(xs, np.full(xs.size, y), c=color, marker=marker, s=18, zorder=2)
        ruler.scatter(EXAMPLE[y], y, facecolors="none", edgecolors=ink, s=94, lw=1.25, zorder=3)
    ruler.text(0, 0, "excluded", ha="center", va="center", fontsize=9, color="#77491f")
    ruler.set(
        xlim=(-1, 1),
        ylim=(-0.45, 1.4),
        yticks=[0, 1],
        yticklabels=["Purple", "Plunger"],
        xticks=[-1, -0.5, 0, 0.5, 1],
        xlabel="Horizontal position on the stage",
    )
    ruler.spines[["top", "left", "right"]].set_visible(False)
    ruler.tick_params(axis="y", length=0)

    grid = right.subplots()
    grid.set_title(
        f"All {len(PURPLE) * len(PLUNGER):,} starting scenes",
        loc="left",
        fontsize=14,
        weight="bold",
        pad=12,
    )
    grid.axvspan(-edge, edge, color=band)
    xx, yy = np.meshgrid(PURPLE, PLUNGER)
    grid.scatter(xx, yy, s=8, color=purple, linewidths=0)
    grid.scatter(*EXAMPLE, s=100, facecolors="none", edgecolors=ink, lw=1.4)
    grid.text(0, 0, "Exclusion\nzone", ha="center", va="center", fontsize=10, color="#77491f")
    grid.set(
        xlim=(-1, 1),
        ylim=(-1, 1),
        aspect="equal",
        xlabel="Purple center",
        ylabel="Plunger center",
        yticks=[-0.93, -0.45, 0, 0.45, 0.93],
    )
    grid.set_xticks([-max(PURPLE), -edge, edge, max(PURPLE)])
    grid.spines[:].set_color("#849098")
    grid.tick_params(length=3, color="#849098")
    fig.savefig(path, dpi=170)
    plt.close(fig)
