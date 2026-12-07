"""Render the sparse BC expert banks and every measured policy checkpoint on the overnight grid."""

import argparse
import os
import subprocess
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from plunger_bc.plots.patterns import DIRECTION, GAP, MUTED, SUCCESS, UNDEFINED
from studies.dense_grid.scene_map_snapshot import digest, read_json, verified_counts
from studies.dense_grid.scene_maps import (
    EDGE,
    PAIR_GAP,
    PANEL_H,
    PANEL_W,
    ROW_H,
    STRIDE,
    label,
    legend,
    panel,
)
from studies.imbalanced_bc.masked_distributions import TITLES, colors

TARGET_X, BANK_X, FIRST_MODEL_X = 0.80, 2.68, 5.34
TOP = 2.27


def bank_legend(ax, left, *, top=0):
    label(ax, left, top + 0.31, "Retained demonstrations (B4)", 12, bold=True)
    start, end = left + 0.55, left + 2.18
    rgb = colors(np.linspace(0, 1, 201)[None, :], np.geomspace(1, 1000, 151)[:, None])
    ax.imshow(
        rgb,
        origin="lower",
        interpolation="none",
        aspect="auto",
        extent=(start, end, top + 1.12, top + 0.49),
    )
    for yy, tick in ((0.49, "1,000"), (0.70, "100"), (0.91, "10"), (1.12, "1")):
        label(ax, start - 0.06, top + yy, tick, 8.5, align="right", color=MUTED)
    for fraction, tick, align in [
        (0, "Left", "left"),
        (0.5, "50/50", "center"),
        (1, "Right", "right"),
    ]:
        label(ax, start + (end - start) * fraction, top + 1.27, tick, 8.5, align=align, color=MUTED)


def make_figure(run, design, banks, name, number, *, compact=False):
    meta = design["banks"][name]
    widths, steps = design["widths"], design["steps"]
    if compact:
        # Spread seven columns over the original checkpoint indices, including both endpoints.
        indices = np.rint(np.linspace(0, len(steps) - 1, 7)).astype(int)
        steps = [steps[i] for i in np.unique(indices)]
    grid_top = 3.10 if compact else TOP
    repeats = design["rollouts"]
    x, y = banks["purple"], banks["plunger"]
    names = banks["names"].tolist()
    i, parent_i = names.index(name), names.index(meta["parent"] + "-full")
    left, right = banks["left"][i], banks["right"][i]
    total = left + right
    if int(total.sum()) != meta["episodes"] or int((total == 0).sum()) != meta["empty_starts"]:
        raise ValueError(f"Expert counts disagree for {name}")
    target = banks["right"][parent_i] / (banks["left"][parent_i] + banks["right"][parent_i])
    empirical = np.divide(right, total, out=np.full(total.shape, np.nan), where=total > 0)
    bank_rgb = colors(np.nan_to_num(empirical), total)

    w = FIRST_MODEL_X + (len(steps) - 1) * STRIDE + PANEL_W + 0.43
    h = grid_top + len(widths) * ROW_H + 0.45
    fig = plt.figure(figsize=(w, h), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, w), ylim=(h, 0))
    ax.set_autoscale_on(False)
    ax.axis("off")
    title = TITLES[meta["parent"]][0]
    label(ax, 0.48, 0.37, f"{title}  ·  Mask {meta['mask']}", 22, bold=True)
    label(ax, 0.49, 0.80, banks["mask_title"][i], 14)
    label(
        ax,
        8.65 if compact else 0.49,
        0.80 if compact else 1.13,
        f"{meta['episodes']:,} retained demonstrations   ·   "
        f"{meta['empty_starts']:,} empty starts out of {len(x) * len(y):,}",
        10.5,
        color=MUTED,
    )
    legend_top = 0.91 if compact else 0
    bank_legend(ax, 0.49 if compact else 9.60, top=legend_top)
    legend(
        ax,
        4.0 if compact else 14.0,
        "Right share among successes"
        if compact
        else "Right share in the full expert and successful policy placements",
        DIRECTION,
        [(0, "All left"), (0.5, "50/50"), (1, "All right")],
        top=legend_top,
    )
    legend(
        ax,
        8.65 if compact else 21.2,
        "Placement success across all rollouts",
        SUCCESS,
        [(0, "0%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")],
        top=legend_top,
    )
    key_x = 13.0 if compact else 27
    for j, (color, title) in enumerate(
        [
            (GAP, "Infeasible start"),
            ("black", "Zero retained demonstrations"),
            (UNDEFINED, "Zero successful rollouts (direction undefined)"),
        ]
    ):
        yy = legend_top + 0.36 + j * 0.29
        ax.add_patch(
            Rectangle(
                (key_x, yy - 0.077), 0.18, 0.154, facecolor=color, edgecolor=EDGE, linewidth=0.5
            )
        )
        label(ax, key_x + 0.28, yy, title, 10)
    label(
        ax, w - 0.45, 0.39, f"{number} / {len(design['banks'])}", 10.5, align="right", color=MUTED
    )
    label(
        ax,
        FIRST_MODEL_X,
        grid_top - 0.59,
        "Policy checkpoints · optimizer updates",
        11.5,
        bold=True,
    )
    for left_x, heading in [(TARGET_X, "Full expert"), (BANK_X, "Retained demos")]:
        label(ax, left_x + PANEL_W / 2, grid_top - 0.24, heading, 12, bold=True, align="center")
    for j, step in enumerate(steps):
        label(
            ax,
            FIRST_MODEL_X + j * STRIDE + PANEL_W / 2,
            grid_top - 0.24,
            f"{step:,}",
            12,
            bold=True,
            align="center",
        )

    for row, width in enumerate(widths):
        top = grid_top + row * ROW_H
        below = top + PANEL_H + PAIR_GAP
        ref_top = top + 0.60 * PANEL_H
        last = row == len(widths) - 1
        label(
            ax,
            (TARGET_X + BANK_X + PANEL_W) / 2,
            ref_top - 0.25,
            f"Width {width}",
            13,
            bold=True,
            align="center",
        )
        panel(ax, TARGET_X, ref_top, target, x, y, DIRECTION, xticks=last, yticks=True)
        panel(ax, BANK_X, ref_top, bank_rgb, x, y, None, xticks=last)
        for yy, heading in [(top, "Direction"), (below, "Success")]:
            label(ax, FIRST_MODEL_X - 0.10, yy + PANEL_H / 2, heading, 9, bold=True, align="right")
        for j, step in enumerate(steps):
            receipt = run / "evaluation" / f"{name}-w{width}" / f"u{step}.json"
            r, good = verified_counts(run, receipt, empirical, x, y, repeats)
            direction = np.divide(r, good, out=np.full(good.shape, np.nan), where=good > 0)
            xx = FIRST_MODEL_X + j * STRIDE
            panel(ax, xx, top, direction, x, y, DIRECTION)
            panel(ax, xx, below, good / repeats, x, y, SUCCESS, xticks=last)
        if not last:
            yy = (below + PANEL_H + grid_top + (row + 1) * ROW_H) / 2
            ax.plot([0.36, w - 0.33], [yy, yy], color="#ccd2d7", linewidth=0.65)
    label(
        ax,
        0.17,
        grid_top + len(widths) * ROW_H / 2,
        "Initial plunger position",
        10.5,
        align="center",
        rotation=90,
    )
    label(ax, w / 2, h - 0.23, "Initial purple-box position", 11, align="center")
    label(
        ax,
        0.47,
        h - 0.24,
        "Ordinary behavior cloning  ·  One training seed per model",
        10,
        color=MUTED,
    )
    label(
        ax,
        w - 0.42,
        h - 0.24,
        f"{repeats} rollouts per start per checkpoint",
        10,
        align="right",
        color=MUTED,
    )
    return fig


def render(run, dest, *, compact=False):
    design = read_json(run / "design.json")
    source = run / "expert-counts.npz"
    if digest(source) != design["counts_sha256"]:
        raise ValueError("Expert-count archive differs from the training design")
    with np.load(source) as f:
        banks = dict(f)
    names = [f"{p}-{m}" for p in design["parents"] for m in design["masks"]]
    assert set(names) == set(design["banks"])
    dest.mkdir(exist_ok=True, parents=True)
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "image.composite_image": False}
    )
    with tempfile.TemporaryDirectory(dir=dest) as work:
        tmp = Path(work)
        pdf_path = tmp / "scene-maps.pdf"
        with PdfPages(
            pdf_path,
            metadata={
                "Title": "Sparse behavior cloning | Expert distributions and policy checkpoints"
            },
        ) as pdf:
            for page, name in enumerate(names, 1):
                fig = make_figure(run, design, banks, name, page, compact=compact)
                pdf.savefig(fig)
                plt.close(fig)
                print(f"{page:02}  {name}", flush=True)
        subprocess.run(
            ["pdftoppm", "-png", "-r", "160", str(pdf_path), str(tmp / "page")], check=True
        )
        pages = sorted(tmp.glob("page-*.png"), key=lambda f: int(f.stem.split("-")[-1]))
        for png, name in zip(pages, names, strict=True):
            os.replace(png, dest / f"{name}.png")
        os.replace(pdf_path, dest / pdf_path.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument(
        "--compact", action="store_true", help="Show seven checkpoints spanning training."
    )
    args = parser.parse_args()
    render(args.run, args.destination, compact=args.compact)
