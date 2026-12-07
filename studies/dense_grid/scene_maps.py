"""Render one wide, zoomable direction-and-success figure per dense-grid distribution."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle

from plunger_bc.plots.patterns import DIRECTION, GAP, INK, MUTED, SUCCESS, UNDEFINED

if __package__:
    from .scene_map_snapshot import digest, read_json, verified_counts
else:
    from scene_map_snapshot import digest, read_json, verified_counts


EDGE = "#85909a"
PENDING = "#000000"
PANEL_W, PANEL_H, STRIDE = 1.55, 1.035, 1.68
EXPERT_X, FIRST_X = 0.74, 3.35
TOP, PAIR_GAP, ROW_GAP = 2.10, 0.105, 0.39
ROW_H = 2 * PANEL_H + PAIR_GAP + ROW_GAP
EXTRA_TITLES = {
    "constant-50": "Uniform 50/50 split",
    "constant-90": "Uniform 90% right",
    "constant-99": "Uniform 99% right",
    "constant-999": "Uniform 99.9% right",
    "left-pocket": "Left pocket",
    "scattered-left": "Scattered left",
}


def label(ax, x, y, text, size=10, *, bold=False, align="left", color=INK, **kwargs):
    return ax.text(
        x,
        y,
        text,
        fontsize=size,
        color=color,
        ha=align,
        va="center",
        fontweight="bold" if bold else "normal",
        **kwargs,
    )


def panel(ax, left, top, field, purple, plunger, cmap, *, xticks=False, yticks=False):
    background = PENDING if field is None else GAP
    ax.add_patch(
        Rectangle((left, top), PANEL_W, PANEL_H, facecolor=background, edgecolor="none", zorder=0)
    )
    dx = (purple[1] - purple[0]) / 2
    span = purple[-1] - purple[0] + 2 * dx

    def xpos(v):
        return left + (v - purple[0] + dx) / span * PANEL_W

    if field is not None:
        for band in (np.flatnonzero(purple < 0), np.flatnonzero(purple > 0)):
            # Ascending plunger values run from bottom to top of each scene map.
            ax.imshow(
                # Replicate color samples so PDF readers preserve sharp one-scene stripes.
                np.repeat(np.repeat(field[band, ::-1].swapaxes(0, 1), 3, axis=0), 3, axis=1),
                cmap=cmap,
                vmin=0,
                vmax=1,
                aspect="auto",
                interpolation="none",
                origin="upper",
                zorder=1,
                extent=(
                    xpos(purple[band[0]] - dx),
                    xpos(purple[band[-1]] + dx),
                    top + PANEL_H,
                    top,
                ),
            )
    ax.add_patch(
        Rectangle(
            (left, top),
            PANEL_W,
            PANEL_H,
            facecolor="none",
            edgecolor=EDGE,
            linewidth=0.45,
            zorder=2,
        )
    )
    if xticks:
        for v, t, align in (
            (purple[0], "−0.95", "left"),
            (0, "0", "center"),
            (purple[-1], "0.95", "right"),
        ):
            label(ax, xpos(v), top + PANEL_H + 0.095, t, 7.3, align=align, color=MUTED)
    if yticks:
        dy = (plunger[1] - plunger[0]) / 2
        for v, t in ((plunger[-1], "0.93"), (0, "0"), (plunger[0], "−0.93")):
            y = top + (plunger[-1] + dy - v) / (plunger[-1] - plunger[0] + 2 * dy) * PANEL_H
            label(ax, left - 0.075, y, t, 7.5, align="right", color=MUTED)


def legend(ax, left, title, cmap, ticks, *, top=0):
    width = 3.70
    label(ax, left, top + 0.37, title, 12, bold=True)
    ax.imshow(
        np.linspace(0, 1, 256)[None, :],
        cmap=cmap,
        aspect="auto",
        interpolation="none",
        extent=(left, left + width, top + 0.71, top + 0.56),
        origin="upper",
        vmin=0,
        vmax=1,
    )
    ax.add_patch(
        Rectangle((left, top + 0.56), width, 0.15, facecolor="none", edgecolor=EDGE, linewidth=0.45)
    )
    for f, t in ticks:
        label(
            ax,
            left + width * f,
            top + 0.84,
            t,
            8.5,
            align={0: "left", 1: "right"}.get(f, "center"),
            color=MUTED,
        )


def draw_page(
    run,
    design,
    receipt_set,
    title,
    pattern,
    target,
    timestamp,
    number,
    packed=None,
    *,
    direction_scale=None,
):
    cmap, ticks, title_direction = (
        DIRECTION,
        [(0, "100% left"), (0.5, "50 / 50"), (1, "100% right")],
        "Direction among successful placements",
    )

    def scale(field):
        return field

    if direction_scale is not None:
        scale, cmap, ticks, title_direction = direction_scale
    widths, steps = design["widths"], design["updates"]
    x, y = np.array(design["purple"]), np.array(design["plunger"])
    w = FIRST_X + (len(steps) - 1) * STRIDE + PANEL_W + 0.95
    h = TOP + len(widths) * ROW_H + 0.43
    fig = plt.figure(figsize=(w, h), facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.set_autoscale_on(False)
    ax.axis("off")
    label(ax, 0.43, 0.37, title, 23, bold=True)
    label(
        ax,
        0.44,
        0.78,
        f"Direction and success across {len(x) * len(y):,} starting scenes",
        12,
        color=MUTED,
    )
    legend(
        ax,
        7.1,
        title_direction,
        cmap,
        ticks,
    )
    legend(
        ax,
        12.2,
        "Placement success across all rollouts",
        SUCCESS,
        [(0, "0%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")],
    )
    for j, (color, text) in enumerate(
        (
            (GAP, "Excluded purple starting positions"),
            (UNDEFINED, "Direction undefined (zero successes)"),
            (PENDING, "TBD · evaluation pending"),
        )
    ):
        yy = 0.33 + 0.245 * j
        ax.add_patch(
            Rectangle(
                (17.22, yy - 0.075), 0.17, 0.15, facecolor=color, edgecolor=EDGE, linewidth=0.45
            )
        )
        label(ax, 17.48, yy, text, 10)
    label(
        ax, w - 0.47, 0.34, f"{number} / {len(design['patterns'])}", 11, align="right", color=MUTED
    )
    label(ax, w - 0.47, 0.69, timestamp, 11, align="right", color=MUTED)
    label(
        ax,
        EXPERT_X + PANEL_W / 2,
        TOP - 0.26,
        "Expert demonstrations",
        12,
        bold=True,
        align="center",
    )
    label(ax, FIRST_X, TOP - 0.60, "Optimizer updates", 11, bold=True, color=MUTED)
    for j, u in enumerate(steps):
        label(
            ax,
            FIRST_X + j * STRIDE + PANEL_W / 2,
            TOP - 0.26,
            f"{u:,}",
            12,
            bold=True,
            align="center",
        )
    evaluated = 0
    for row, width in enumerate(widths):
        upper = TOP + row * ROW_H
        lower = upper + PANEL_H + PAIR_GAP
        expert_y = upper + 0.60 * PANEL_H
        label(
            ax,
            EXPERT_X + PANEL_W / 2,
            expert_y - 0.20,
            f"Width {width:,}",
            12,
            bold=True,
            align="center",
        )
        panel(
            ax,
            EXPERT_X,
            expert_y,
            scale(target),
            x,
            y,
            cmap,
            xticks=row == len(widths) - 1,
            yticks=True,
        )
        for top, text in ((upper, "Direction"), (lower, "Success")):
            label(ax, FIRST_X - 0.11, top + PANEL_H / 2, text, 9, bold=True, align="right")
        label(
            ax,
            w - 0.46,
            upper + PANEL_H + 0.045,
            f"{width:,}",
            9,
            bold=True,
            align="center",
            color=MUTED,
        )
        for j, u in enumerate(steps):
            key = f"evaluation/{pattern}-w{width}/u{u}.json"
            if key in receipt_set:
                if packed is None:
                    right, good = verified_counts(run, run / key, target, x, y, design["rollouts"])
                else:
                    right, good = packed[0][row, j], packed[1][row, j]
                    if np.any(right > good) or np.any(good > design["rollouts"]):
                        raise ValueError(f"Invalid packed counts for {key}")
                direction = np.divide(
                    right, good, out=np.full(target.shape, np.nan), where=good > 0
                )
                success = good / design["rollouts"]
                evaluated += 1
            else:
                if packed is not None and not (
                    np.all(packed[0][row, j] == 255) and np.all(packed[1][row, j] == 255)
                ):
                    raise ValueError(f"Receipt missing for populated panel {key}")
                direction = success = None
            left = FIRST_X + j * STRIDE
            panel(ax, left, upper, scale(direction) if direction is not None else None, x, y, cmap)
            panel(ax, left, lower, success, x, y, SUCCESS, xticks=row == len(widths) - 1)
        if row < len(widths) - 1:
            ax.plot(
                [0.35, w - 0.35], [lower + PANEL_H + 0.5 * ROW_GAP] * 2, color="#cdd2d8", lw=0.65
            )
    label(
        ax,
        0.19,
        TOP + len(widths) * ROW_H / 2,
        "Initial plunger position",
        11,
        align="center",
        rotation=90,
    )
    label(ax, w / 2, h - 0.24, "Initial purple box position", 11, align="center")
    label(
        ax,
        0.44,
        h - 0.25,
        f"{design['selected']:,} expert demonstrations per scene",
        10,
        color=MUTED,
    )
    label(
        ax,
        w - 0.45,
        h - 0.25,
        f"{design['rollouts']} policy rollouts per scene per checkpoint",
        10,
        align="right",
        color=MUTED,
    )
    total = len(widths) * len(steps)
    label(
        ax,
        w - 0.47,
        1.00,
        f"{evaluated} of {total} evaluations available",
        11,
        align="right",
        color=MUTED,
    )
    return fig, evaluated


def render(run, dest):
    design = read_json(run / "design.json")
    snapshot = read_json(run / "snapshot.json")
    receipt_set = set(snapshot["receipts"])
    x, y = design["purple"], design["plunger"]
    names = design["patterns"]
    keys = {
        f"evaluation/{p}-w{w}/u{u}.json"
        for p in names
        for w in design["widths"]
        for u in design["updates"]
    }
    if not receipt_set <= keys or len(receipt_set) != len(snapshot["receipts"]):
        raise ValueError("Snapshot contains unknown or duplicate evaluations")
    q = np.load(run / "right_counts.npy")
    if hashlib.sha256(q.tobytes()).hexdigest() != design["quotas_sha256"]:
        raise ValueError("Expert distribution fingerprint mismatch")
    targets = q.reshape(len(names), len(x), len(y)) / design["selected"]
    orig = Path(__file__).resolve().parents[2] / "experiments/patterns/design.json"
    titles = {p["id"]: p["title"] for p in read_json(orig)["patterns"]} | EXTRA_TITLES
    stamp = datetime.fromtimestamp(snapshot["cutoff"], ZoneInfo("America/New_York")).strftime(
        "%b %d, %Y  ·  %I:%M %p %Z"
    )
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "pdf.fonttype": 42, "image.composite_image": False}
    )
    dest.mkdir(parents=True, exist_ok=True)
    render_pdf = shutil.which("pdftoppm")
    if not render_pdf:
        raise RuntimeError("pdftoppm is required to export the per-distribution PNGs")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        tmp = Path(tmp)
        counts = {}
        with PdfPages(
            tmp / "scene-maps.pdf",
            metadata={"Title": "Dense-grid behavior cloning · 20 expert distributions"},
        ) as pdf:
            for i, name in enumerate(names):
                packed = None
                if "packed_sha256" in snapshot:
                    path = run / "packed" / (name + ".npz")
                    if digest(path) != snapshot["packed_sha256"][name]:
                        raise ValueError(f"Damaged counts for {name}")
                    with np.load(path) as data:
                        packed = (data["right"], data["good"])
                fig, n = draw_page(
                    run, design, receipt_set, titles[name], name, targets[i], stamp, i + 1, packed
                )
                pdf.savefig(fig)
                plt.close(fig)
                counts[name] = n
                print(f"{name}: {n} / {len(design['widths']) * len(design['updates'])}", flush=True)
        if sum(counts.values()) != len(receipt_set):
            raise ValueError("Snapshot coverage mismatch")
        subprocess.run(
            [render_pdf, "-png", "-r", "144", str(tmp / "scene-maps.pdf"), str(tmp / "page")],
            check=True,
        )
        files = sorted(tmp.glob("page-*.png"), key=lambda p: int(p.stem.split("-")[-1]))
        if len(files) != len(names):
            raise RuntimeError("PDF page count mismatch")
        for file, name in zip(files, names, strict=True):
            file.rename(tmp / (name + ".png"))
        (tmp / "coverage.json").write_text(
            json.dumps(
                {
                    "cutoff": snapshot["cutoff"],
                    "evaluated": len(receipt_set),
                    "total": len(keys),
                    "per_distribution": counts,
                },
                indent=2,
            )
            + "\n"
        )
        for p in tmp.iterdir():
            os.replace(p, dest / p.name)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("run", type=Path)
    a.add_argument("destination", type=Path)
    args = a.parse_args()
    render(args.run, args.destination)
