"""Conditional Skill A outcome probabilities over the initial cursor plane."""

from pathlib import Path

import numpy as np

from .four_way import FourWayPlungerEnv, FourWayScene
from .four_way_expert import parking_action
from .three_outcome_experts import TITLES, disk_probabilities


def sampled_policy(factory, trials):
    """Adapt any action policy for Monte Carlo evaluation.

    factory(initial_observation, rng) returns a fresh controller for one run.
    The controller receives each current observation and returns [vx, vy, grab].
    Give each controller its own recurrent state and use rng for stochastic draws.
    """
    if trials < 1:
        raise ValueError("trials must be positive")

    def branches(env, initial, rng):
        for _ in range(trials):
            yield 1 / trials, factory(initial.copy(), rng)

    return branches


def evaluate(branches, *, hallways=3, resolution=21, distance=0.74, rotation=0, seed=0):
    """Replay weighted policy branches at each grid point, holding the disk layout fixed.

    Output probabilities have axes [cursor y, cursor x, delivery disk or failure].
    For arbitrary stochastic controllers, pass sampled_policy(factory, trials).
    """
    if resolution < 2:
        raise ValueError("resolution must be at least 2")
    axis = np.linspace(-1, 1, resolution)
    rng = np.random.default_rng(seed)
    with FourWayPlungerEnv(hallways=hallways) as env:
        disks = list(env.task_box.values())[1:]
        probs = np.zeros((resolution, resolution, hallways + 1))
        for j, y in enumerate(axis):
            for i, x in enumerate(axis):
                scene = FourWayScene(distance, (x, y), rotation)
                initial, _ = env.reset(options={"scene": scene})
                disk_by_arm = {
                    env.directions[np.argmax(env.geometry.axes @ env.boxes[name])]: k
                    for k, name in enumerate(disks)
                }
                for weight, action in branches(env, initial, rng):
                    if not np.isfinite(weight) or weight < 0:
                        raise ValueError("Invalid branch probability")
                    if weight == 0:
                        continue
                    obs, _ = env.reset(options={"scene": scene})
                    while True:
                        obs, _, done, trunc, info = env.step(action(obs))
                        if done or trunc:
                            k = (
                                disk_by_arm[info["clear_direction"]]
                                if info["success"]
                                else hallways
                            )
                            probs[j, i, k] += weight
                            break
                if not np.isclose(probs[j, i].sum(), 1, atol=1e-10, rtol=0):
                    raise ValueError("Branch probabilities must sum to one at every start")
    return axis, disks, probs


def example_policy(name):
    """Exact episode mixtures of deterministic controllers, including an idle failure."""
    if name not in TITLES and name != "directional":
        raise ValueError(f"Unknown example policy {name}")

    def branches(env, initial, rng):
        g = env.geometry
        start = initial[:2]
        distance = np.linalg.norm(env.boxes["blue"])
        if name == "uniform":
            weights = np.full(g.n, 1 / g.n)
            fail = 0
        elif name in TITLES:
            if g.n != 3:
                raise ValueError(f"{name} requires three hallways")
            centers = np.array([env.boxes[color] for color in ("blue", "yellow", "purple")])
            by_disk = disk_probabilities(name, start.astype(float), centers)
            weights = np.empty(3)
            weights[np.argmax(centers @ g.axes.T, axis=1)] = by_disk
            fail = 0
        else:
            weights = np.exp(3 * (g.axes @ start))
            weights /= weights.sum()
            fail = 0.4 * float(start.astype(float) @ start.astype(float)) / 2
        for axis, weight in zip(g.axes, weights, strict=True):
            park = axis * ((g.apothem + distance - g.radius) / 2)
            yield (1 - fail) * weight, lambda obs, park=park: parking_action(env, park)
        if fail:
            yield fail, lambda obs: (0, 0, 0)

    return branches


def plot_surfaces(axis, disks, probabilities, title, path):
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.ticker import PercentFormatter

    from .four_way_rendering import disk_color

    labels = [name.capitalize() + " hallway" for name in disks] + ["Failure"]
    colors = [disk_color(name, i) for i, name in enumerate(disks, start=1)] + ["#444444"]
    cols = min(4, len(labels))
    rows = (len(labels) + cols - 1) // cols
    fig = plt.figure(figsize=(3.2 * cols, 3.85 * rows + 0.45), layout="constrained")
    fig.suptitle(title, fontsize=16)
    for k, (label, color) in enumerate(zip(labels, colors, strict=True)):
        ax = fig.add_subplot(rows, cols, k + 1)
        cmap = LinearSegmentedColormap.from_list(label, ["#ffffff", color], N=1024)
        mesh = ax.pcolormesh(
            axis, axis, probabilities[:, :, k], shading="nearest", cmap=cmap, vmin=0, vmax=1
        )
        ax.set(
            xlim=(axis[0], axis[-1]),
            ylim=(axis[0], axis[-1]),
            aspect="equal",
            xlabel="Starting cursor x",
            title=label,
            xticks=[-1, 0, 1],
            yticks=[-1, 0, 1],
        )
        if k % cols == 0:
            ax.set_ylabel("Starting cursor y")
        fig.colorbar(
            mesh,
            ax=ax,
            orientation="horizontal",
            shrink=0.83,
            aspect=26,
            ticks=[0, 0.5, 1],
            format=PercentFormatter(1, decimals=0),
        )
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def make_surfaces(output, hallways, resolution):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for name, title in (
        ("uniform", "Uniform hallway choice"),
        ("directional", "Start-dependent hallway choice and failure"),
    ):
        axis, disks, probs = evaluate(
            example_policy(name), hallways=hallways, resolution=resolution
        )
        np.savez_compressed(
            output / f"{name}.npz",
            cursor_x=axis,
            cursor_y=axis,
            outcomes=[*disks, "failure"],
            probabilities=probs,
            distance=0.74,
            rotation=0,
        )
        plot_surfaces(axis, disks, probs, title, output / f"{name}.png")
