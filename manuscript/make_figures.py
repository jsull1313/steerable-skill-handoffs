"""Render the manuscript's analytical examples and physical handoffs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from plunger_bc import MirroredPlungerEnv, MirroredScene
from plunger_bc.expert import expert_episode

OUT = Path(__file__).resolve().parent / "figures"
BLUE, INK, RED = "#215d91", "#263747", "#aa422c"
CMAP = LinearSegmentedColormap.from_list("direction", [BLUE, "#faf7e8", RED])
plt.rcParams.update({"font.size": 10, "axes.labelcolor": INK, "text.color": INK})


def finish(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / name, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def heatmaps():
    rows, cols = np.indices((32, 30))
    checker = (rows + cols) % 2
    fields = [
        ("Always left", np.zeros_like(rows)),
        ("Always right", np.ones_like(rows)),
        ("90% right at every start", np.full(rows.shape, 0.9)),
        ("Follows the plunger", np.where(rows < 16, 0.1, 0.9)),
        ("One direction per cell", checker),
        ("Fair coin at every start", np.full(rows.shape, 0.5)),
    ]
    assert checker.mean() == 0.5 and np.mean(1 - (checker**4 + (1 - checker) ** 4) / 2) == 0.5
    fig, axes = plt.subplots(
        2, 3, figsize=(10.2, 5.6), sharex=True, sharey=True, layout="constrained"
    )
    for ax, (title, values) in zip(axes.flat, fields, strict=True):
        ax.set_facecolor("#d9dcdd")
        for start, end, left, right in [(0, 15, -0.9725, -0.2975), (15, 30, 0.2975, 0.9725)]:
            im = ax.imshow(
                values[:, start:end],
                origin="lower",
                aspect="auto",
                extent=(left, right, -0.96, 0.96),
                interpolation="nearest",
                cmap=CMAP,
                vmin=0,
                vmax=1,
            )
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks([-0.95, -0.32, 0.32, 0.95])
        ax.set_yticks([-0.93, 0, 0.93])
    fig.supxlabel("Blue cube start   (yellow starts at its reflection)")
    fig.supylabel("Horizontal plunger start")
    fig.colorbar(
        im,
        ax=axes,
        location="right",
        shrink=0.75,
        aspect=25,
        pad=0.02,
        label="Probability of a right completion from this start",
        ticks=[0, 0.1, 0.5, 0.9, 1],
    )
    finish(fig, "conditional-policies.png")


def sampling():
    n = np.arange(1, 17)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), sharey=True, layout="constrained")
    for ax, title, weight in zip(
        axes,
        ["Blue requested, blue starts right", "Blue or yellow requested equally often"],
        [0, 0.5],
        strict=True,
    ):
        for name, p, color, marker in [
            ("Always right", 1.0, INK, "s"),
            ("90% right", 0.9, RED, "^"),
            ("50% right", 0.5, BLUE, "o"),
        ]:
            availability = 1 - weight * (1 - p) ** n - (1 - weight) * p**n
            ax.plot(
                n,
                availability,
                label=name,
                color=color,
                marker=marker,
                markevery=[0, 3, 7, 15],
                markersize=4,
            )
        ax.set_title(title, fontsize=10)
        ax.set_xticks([1, 4, 8, 12, 16])
        ax.set_ylim(-0.04, 1.05)
        ax.grid(axis="y", alpha=0.2)
        ax.set_xlabel("Candidate Task A rollouts from this start")
    axes[0].set_ylabel("Chance of a compatible handoff")
    axes[0].legend(loc="center right", frameon=False)
    finish(fig, "handoff-availability.png")


def move_cup(env, dest):
    for _ in range(env.max_steps):
        delta = dest - env.state.plunger_x
        if abs(delta) < 1e-8:
            return True
        _, _, _, _, info = env.step([np.clip(delta / env.max_dx, -1, 1), 0])
        if info["movement_event"] == "transport_blocked":
            return False
    raise RuntimeError("Cup never reached its destination")


def pump(env, sign):
    for cmd in (sign, 0, 0, 0):
        env.step([0, cmd])


def handoffs():
    scene = MirroredScene(blue=0.59, plunger=-0.63)
    fig = plt.figure(figsize=(13, 2.65), layout="constrained")
    grid = fig.add_gridspec(2, 4)
    initial = fig.add_subplot(grid[:, 0])
    with MirroredPlungerEnv() as env:
        env.reset(options={"scene": scene})
        initial.imshow(env.render())
    initial.set_title("Shared start", loc="left")
    initial.axis("off")
    axes = np.array([[fig.add_subplot(grid[i, j]) for j in (1, 2, 3)] for i in (0, 1)])
    for row, side in enumerate([-1, 1]):
        for col, task in enumerate(["B", "C"], start=1):
            with MirroredPlungerEnv() as env:
                expert_episode(env, scene, side, np.random.default_rng(146))
                if col == 1:
                    axes[row, 0].imshow(env.render())
                    direction = "left" if side < 0 else "right"
                    axes[row, 0].set_title(f"A clears {direction}", loc="left")
                env.begin_handoff(task)
                x, _, width, _ = env.box(env.active_box)
                assert move_cup(env, x + width / 2)
                pump(env, 1)
                assert env.state.holding == env.active_box
                clear = move_cup(env, sum(env.target) / 2)
                assert clear == ((task == "B") == (side < 0))
                if clear:
                    pump(env, -1)
                assert env.success() == clear
                ax = axes[row, col]
                ax.imshow(env.render())
                status = "delivered" if clear else "blocked"
                ax.set_title(f"{task} · {env.active_box} {status}", loc="left")
    for ax in axes.flat:
        ax.axis("off")
    finish(fig, "handoffs.png")


if __name__ == "__main__":
    heatmaps()
    sampling()
    handoffs()
