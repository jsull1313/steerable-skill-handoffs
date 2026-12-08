"""Build the working paper's claw figures. Run from the repo root with python -m manuscript.claw_figures."""

import copy
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import PercentFormatter

from plunger_bc import MirroredPlungerEnv, MirroredScene
from plunger_bc.files import digest as sha256
from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED
from plunger_bc.policy import load_policy
from plunger_bc.successors import DeliveryPolicy
from studies.handoff_steering.rollouts import sample_chunk

FIGURES = Path(__file__).resolve().parent / "figures"
FITS = Path(__file__).resolve().parent / "data"
LAYOUTS = [MirroredScene(-0.60, -0.45), MirroredScene(-0.60, 0.45), MirroredScene(0.32, 0.45)]
plt.rcParams.update({"font.size": 9, "text.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})


def photograph(env):
    return Image.fromarray(env.render()).resize((640, 176), Image.Resampling.LANCZOS)


def run_a(env, actor, seed):
    obs, _ = env.reset(options={"scene": LAYOUTS[0]})
    start = env.descriptor()[: actor.start_dim]
    noise = torch.Generator().manual_seed(seed)
    frames = [photograph(env)]
    picked = carried = None
    while not env.info()["episode_done"]:
        for action in sample_chunk(actor, obs, start, noise):
            obs, _, _, _, info = env.step(action)
            frames.append(photograph(env))
            if info["event"] == "picked_up":
                picked = env.steps
            if env.state.holding == "red" and env.state.phase == "idle":
                carried = env.steps
            if info["episode_done"]:
                break
    assert env.success() and picked is not None and carried is not None
    return frames, picked, carried


def run_successor(parent, task, actor):
    with copy.deepcopy(parent) as env:
        obs, _ = env.begin_handoff(task)
        assert env.state == parent.state
        frames = [photograph(env)]
        first_contact = None
        while not env.info()["episode_done"]:
            obs, _, _, _, info = env.step(actor.act(obs))
            frames.append(photograph(env))
            if info["movement_event"] == "transport_blocked" and first_contact is None:
                first_contact = env.steps
        if env.success():
            return frames, env.steps, "delivered"
        assert first_contact is not None and info["horizon_reached"]
        return frames, first_contact, "blocked"


def rollout_figure(rows, grip, carry):
    fig, axes = plt.subplots(3, 3, figsize=(7.45, 2.82))
    fig.subplots_adjust(left=0.005, right=0.995, bottom=0.01, top=0.915, wspace=0.065, hspace=0.53)

    def show(ax, frame, label):
        ax.imshow(frame)
        ax.set_title(label, loc="left", fontsize=9, pad=3)
        ax.axis("off")

    left = rows["left"][0]
    for ax, tick, label in zip(
        axes[0], (0, grip, carry), ("Shared start", "A grips red", "A carries red"), strict=True
    ):
        show(ax, left[tick], label)
    for axes_row, (side, (upstream, branches)) in zip(axes[1:], rows.items(), strict=True):
        show(axes_row[0], upstream[-1], f"A finishes {side}")
        for ax, task, cube in zip(axes_row[1:], ("B", "C"), ("blue", "yellow"), strict=True):
            frames, tick, status = branches[task]
            show(ax, frames[tick], f"{task} · {cube} {status}")
    fig.savefig(FIGURES / "claw-rollouts.pdf", dpi=300, bbox_inches="tight", pad_inches=0.015)
    plt.close(fig)


def rollout_movie(rows):
    # Advance all four branches on the same decision clock. Hold terminal frames.
    last = max(
        len(upstream) + len(frames) - 2
        for upstream, branches in rows.values()
        for frames, _, _ in branches.values()
    )
    # Only blocked episodes are still running after decision 84. Thin that interval.
    ticks = [*range(0, 85, 2), *range(90, last, 12), last]
    label_font = ImageFont.load_default(size=19)
    movie = []
    for tick in ticks:
        sheet = Image.new("RGB", (982, 358), "white")
        draw = ImageDraw.Draw(sheet)
        for r, (side, (upstream, branches)) in enumerate(rows.items()):
            for c, (task, (frames, event, status)) in enumerate(branches.items()):
                local = tick - (len(upstream) - 1)
                cube = "blue" if task == "B" else "yellow"
                if local < 0:
                    frame = upstream[tick]
                    detail = f"A step {tick}"
                else:
                    i = min(local, len(frames) - 1)
                    frame = frames[i]
                    detail = f"{task} step {i}"
                    if i >= event:
                        expired = status == "blocked" and i == len(frames) - 1
                        detail += " / " + ("timed out" if expired else status)
                x, y = 7 + c * 490, 3 + r * 179
                draw.text(
                    (x, y), f"A {side} then {task} ({cube})     {detail}", font=label_font, fill=INK
                )
                sheet.paste(frame.resize((478, 132), Image.Resampling.LANCZOS), (x, y + 31))
        movie.append(sheet)
    movie[0].save(
        FIGURES / "claw-rollouts.gif",
        save_all=True,
        append_images=movie[1:],
        loop=0,
        duration=[850] + [95] * (len(movie) - 2) + [1600],
        disposal=2,
    )


@torch.inference_mode()
def handoffs():
    checkpoint = Path("models/clearance-smooth.pt")
    assert sha256(checkpoint) == "de02bdabe79c0d18f19685fc22868ff4c578c05c926cb440852887fe819a74fa"
    actor = load_policy(checkpoint)
    successors = {
        t: DeliveryPolicy(Path(f"studies/successors/skills/skill-{t}.zip")) for t in ("B", "C")
    }
    rows = {}
    with MirroredPlungerEnv() as env:
        for seed, side in ((0, "left"), (2, "right")):
            frames, grip, carry = run_a(env, actor, seed)
            assert env.red_clear_side() == side
            if side == "left":
                left_grip, left_carry = grip, carry
            branches = {
                task: run_successor(env, task, policy) for task, policy in successors.items()
            }
            assert (branches["B"][2], branches["C"][2]) == (
                ("blocked", "delivered") if side == "left" else ("delivered", "blocked")
            )
            rows[side] = frames, branches
    rollout_figure(rows, left_grip, left_carry)
    rollout_movie(rows)


def start_axes(ax):
    ax.axvspan(-0.32, 0.32, color=GAP, lw=0, zorder=0)
    ax.set(
        xlim=(-0.95, 0.95),
        ylim=(-0.93, 0.93),
        xticks=[-0.95, -0.32, 0.32, 0.95],
        yticks=[-0.93, 0, 0.93],
        xlabel="Initial blue position, $b$",
    )
    ax.tick_params(colors=MUTED, length=2, labelsize=8, pad=3)
    ax.spines[:].set(color="#818995", linewidth=0.65)


def scene_map():
    fig = plt.figure(figsize=(7.3, 2.95))
    ax = fig.add_axes([0.53, 0.21, 0.385, 0.70], facecolor="#faf9f5")
    start_axes(ax)
    ax.yaxis.tick_right()
    ax.yaxis.set_label_position("right")
    ax.set_ylabel("Initial claw position, $c$")
    ax.set_title("Continuous starting states", fontsize=10, loc="left", pad=5)
    ax.text(0, -0.45, "Excluded", color=MUTED, rotation=90, ha="center", va="center", fontsize=8)
    # Order the two equal-height points so that their connectors remain distinct.
    with MirroredPlungerEnv() as env:
        for idx, bottom in [(1, 0.69), (2, 0.39), (0, 0.09)]:
            scene = LAYOUTS[idx]
            snap = fig.add_axes([0.006, bottom, 0.363, 0.235])
            env.reset(options={"scene": scene})
            snap.imshow(env.render())
            snap.axis("off")
            snap.set_title(
                f"$b={scene.blue:+.2f},\\ c={scene.plunger:+.2f}$", fontsize=9, loc="left", pad=2
            )
            xy = (scene.blue, scene.plunger)
            connector = ConnectionPatch(
                xyA=(1.01, 0.5),
                coordsA=snap.transAxes,
                xyB=xy,
                coordsB=ax.transData,
                color="#576777",
                linewidth=0.85,
            )
            fig.add_artist(connector)
            ax.plot(*xy, "o", ms=5.5, color=INK, zorder=6)
    fig.savefig(FIGURES / "claw-start-space.pdf", dpi=300, bbox_inches="tight", pad_inches=0.035)
    plt.close(fig)


def policy_surfaces():
    fig, axes = plt.subplots(1, 2, figsize=(7.3, 3.2))
    fig.subplots_adjust(left=0.108, right=0.975, bottom=0.30, top=0.89, wspace=0.25)
    with np.load(FITS / "start-surface-grids.npz") as grid:
        for ax, metric, title, cmap, minimum, ticks in zip(
            axes,
            ("direction", "clearance"),
            ("Right among successful clears", "Success on all attempts"),
            (DIRECTION, "YlGn"),
            (0, 0.99),
            ((0, 0.5, 1), (0.99, 0.995, 1)),
            strict=True,
        ):
            start_axes(ax)
            field = grid["ramp_" + metric]
            assert field.min() >= minimum and field.max() <= 1
            for b, values in zip(grid["blue"], field, strict=True):
                im = ax.pcolormesh(
                    b,
                    grid["claw"],
                    values,
                    shading="gouraud",
                    cmap=cmap,
                    norm=Normalize(minimum, 1),
                    rasterized=True,
                )
            for layout in LAYOUTS:
                ax.plot(layout.blue, layout.plunger, "o", ms=4.8, mfc="white", mec=INK, mew=1.1)
            ax.set_title(title, fontsize=10.5, pad=6)
            pos = ax.get_position()
            bar = fig.colorbar(
                im,
                cax=fig.add_axes((pos.x0 + 0.025, 0.09, pos.width - 0.05, 0.034)),
                orientation="horizontal",
                ticks=ticks,
            )
            bar.ax.xaxis.set_major_formatter(
                PercentFormatter(1, decimals=1 if metric == "clearance" else 0)
            )
            bar.ax.tick_params(labelsize=8, length=2, pad=2)
            bar.outline.set_linewidth(0.5)
    axes[0].set_ylabel("Initial claw position, $c$")
    fig.savefig(
        FIGURES / "claw-policy-surfaces.pdf", dpi=300, bbox_inches="tight", pad_inches=0.035
    )
    plt.close(fig)


if __name__ == "__main__":
    torch.set_num_threads(1)
    FIGURES.mkdir(exist_ok=True)
    handoffs()
    scene_map()
    policy_surfaces()
