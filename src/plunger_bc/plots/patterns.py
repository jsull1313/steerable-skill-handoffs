"""Plot the two per-scene placement measures from every saved capacity checkpoint."""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

WIDTHS = (32, 128, 384)
UPDATES = (2400, 12000, 60000, 120000, 240000)
INK = "#202934"
MUTED = "#495767"
GAP = "#cbd0d6"
UNDEFINED = "#202b35"
DIRECTION = LinearSegmentedColormap.from_list("right", ["#285b97", "#f7f5ed", "#b33c39"])
DIRECTION.set_bad(UNDEFINED)
SUCCESS = LinearSegmentedColormap.from_list(
    "success",
    [(0, "#56162d"), (0.5, "#ac3434"), (0.75, "#e98950"), (0.875, "#ffc18a"), (1, "#fffaf0")],
)


def maps(run, pattern, width, updates, target, x, y, summary):
    with np.load(run / "outcomes/grid" / f"{pattern}-w{width}-u{updates}.npz") as f:
        assert np.array_equal(f["target_right"], target)
        assert np.array_equal(f["purple"], x) and np.array_equal(f["plunger"], y)
        outcomes = f["outcomes"]
    assert outcomes.shape == (len(x), len(y), 32) and np.isin(outcomes, [-1, 0, 1]).all()
    n_success = (outcomes >= 0).sum(axis=2)
    n_right = (outcomes == 1).sum(axis=2)
    success = n_success / outcomes.shape[2]
    direction = np.divide(
        n_right, n_success, where=n_success > 0, out=np.full(target.shape, np.nan)
    )
    assert np.isclose(success.mean(), float(summary["success"]))
    assert np.isclose(n_right.sum() / n_success.sum(), float(summary["right_given_success"]))
    return direction, success


def panel(fig, rect, field, x, y, cmap, xticks=False, yticks=False):
    ax = fig.add_axes(rect, facecolor=GAP)
    dx, dy = (x[1] - x[0]) / 2, (y[1] - y[0]) / 2
    for ix in (np.flatnonzero(x < 0), np.flatnonzero(x > 0)):
        ax.imshow(
            field[ix].T,
            origin="lower",
            interpolation="nearest",
            aspect="auto",
            cmap=cmap,
            vmin=0,
            vmax=1,
            extent=(x[ix[0]] - dx, x[ix[-1]] + dx, y[0] - dy, y[-1] + dy),
        )
    ax.set_xticks([x[0], 0, x[-1]], ["−0.95", "0", "0.95"])
    ax.get_xticklabels()[0].set_ha("left")
    ax.get_xticklabels()[-1].set_ha("right")
    ax.set_yticks([y[0], 0, y[-1]], ["−0.93", "0", "0.93"])
    ax.set(xlim=(x[0] - dx, x[-1] + dx), ylim=(y[0] - dy, y[-1] + dy))
    ax.tick_params(
        bottom=xticks,
        labelbottom=xticks,
        left=yticks,
        labelleft=yticks,
        length=2.1,
        pad=3,
        labelsize=8,
    )
    plt.setp(ax.spines.values(), color="#848a91", linewidth=0.55)


def header(fig, title, page, pages):
    fig.text(0.033, 0.973, title, fontsize=24, weight="bold", va="top")
    fig.text(0.974, 0.963, f"{page} / {pages}", color=MUTED, fontsize=11, ha="right")
    fig.text(
        0.034,
        0.936,
        "Placement direction and success across 960 starting scenes",
        fontsize=13,
        color=MUTED,
        va="top",
    )
    for left, title, cmap, ticks, labels in [
        (
            0.035,
            "Direction among successful placements",
            DIRECTION,
            [0, 0.5, 1],
            ["100% left", "50 / 50", "100% right"],
        ),
        (
            0.408,
            "Placement success across all rollouts",
            SUCCESS,
            [0, 0.5, 0.75, 1],
            ["0%", "50%", "75%", "100%"],
        ),
    ]:
        fig.text(left, 0.896, title, fontsize=10.5, weight="bold")
        cb = fig.colorbar(
            ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
            cax=fig.add_axes([left, 0.875, 0.275, 0.010]),
            orientation="horizontal",
            ticks=ticks,
        )
        cb.ax.set_xticklabels(labels)
        cb.ax.tick_params(length=0, labelsize=8.5, pad=3)
        cb.outline.set_linewidth(0.5)
    for level, color, label in [
        (0.899, GAP, "Excluded starting positions"),
        (0.874, UNDEFINED, "Direction undefined (0 successes)"),
    ]:
        fig.add_artist(
            Rectangle(
                (0.741, level - 0.006),
                0.014,
                0.012,
                transform=fig.transFigure,
                facecolor=color,
                edgecolor="#848a91",
                linewidth=0.5,
            )
        )
        fig.text(0.765, level, label, fontsize=10, va="center")


def figure(run, pattern, title, page, pages, target, x, y, records):
    fig = plt.figure(figsize=(15.2, 12.4), facecolor="white")
    header(fig, title, page, pages)
    col0, width, stride = 0.263, 0.132, 0.145
    expert_x = 0.064
    fig.text(
        expert_x + width / 2,
        0.805,
        "Expert demonstrations",
        fontsize=12,
        weight="bold",
        ha="center",
    )
    fig.text(
        col0 + (4 * stride + width) / 2,
        0.826,
        "Optimizer updates",
        fontsize=10,
        color=MUTED,
        ha="center",
    )
    for col, updates in enumerate(UPDATES):
        fig.text(
            col0 + col * stride + width / 2,
            0.805,
            f"{updates:,}",
            ha="center",
            fontsize=13,
            weight="bold",
        )
    top, height, inner, group_gap = 0.792, 0.106, 0.009, 0.03
    for row, (hidden, size) in enumerate(zip(WIDTHS, ["Small", "Medium", "Large"], strict=True)):
        row_top = top - row * (2 * height + inner + group_gap)
        higher = row_top - height
        lower = higher - inner - height
        middle = (row_top + lower) / 2
        panel(
            fig,
            (expert_x, middle - height * 0.67, width, height),
            target,
            x,
            y,
            DIRECTION,
            xticks=row == 2,
            yticks=True,
        )
        fig.text(
            expert_x + width / 2,
            middle + height * 0.62,
            f"{size} model  ·  width {hidden}",
            ha="center",
            va="bottom",
            fontsize=11,
            weight="bold",
        )
        for bottom, label in [(higher, "Direction"), (lower, "Success")]:
            fig.text(
                col0 - 0.009,
                bottom + height / 2,
                label,
                ha="right",
                va="center",
                fontsize=9.5,
                weight="bold",
            )
        for col, updates in enumerate(UPDATES):
            direction, success = maps(
                run, pattern, hidden, updates, target, x, y, records[pattern, hidden, updates]
            )
            left = col0 + col * stride
            panel(fig, (left, higher, width, height), direction, x, y, DIRECTION)
            panel(fig, (left, lower, width, height), success, x, y, SUCCESS, xticks=row == 2)
        if row < 2:
            sep = lower - group_gap / 2
            fig.add_artist(
                Line2D(
                    [0.032, 0.974],
                    [sep, sep],
                    transform=fig.transFigure,
                    color="#cdd2d8",
                    linewidth=0.7,
                )
            )
    fig.text(
        0.016, 0.445, "Initial plunger position", rotation=90, ha="center", va="center", fontsize=11
    )
    fig.text(0.52, 0.033, "Initial purple box position", fontsize=11, ha="center", va="center")
    fig.text(0.033, 0.010, "50 expert demonstrations per scene", fontsize=9, color=MUTED)
    fig.text(
        0.974,
        0.010,
        "32 policy rollouts per scene at each checkpoint",
        fontsize=9,
        color=MUTED,
        ha="right",
    )
    return fig


def generate(run, destination):
    """Build all 14 paired maps and a browsable PDF from the measured episodes."""
    destination.mkdir(exist_ok=True, parents=True)
    designs = json.loads((run / "design.json").read_text())["patterns"]
    with np.load(run / "views.npz") as f:
        x, y = f["purple"], f["plunger"]
        names = f["names"].tolist()
        targets = f["right_counts"] / 50
    if [d["id"] for d in designs] != names:
        raise ValueError("Pattern metadata and demonstration views disagree")
    with (run / "grid.csv").open() as f:
        records = {(r["pattern"], int(r["width"]), int(r["updates"])): r for r in csv.DictReader(f)}
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "pdf.fonttype": 42,
        }
    )
    with PdfPages(
        destination / "scene-maps.pdf",
        metadata={"Title": "Placement direction and success across 14 expert distributions"},
    ) as pdf:
        for i, design in enumerate(designs):
            name = design["id"]
            fig = figure(run, name, design["title"], i + 1, len(names), targets[i], x, y, records)
            fig.savefig(destination / f"{name}.png", dpi=180)
            pdf.savefig(fig, dpi=160)
            plt.close(fig)
    overview(designs, targets, x, y, destination)
    for metric in ("direction", "success"):
        wavy_single(run, records, targets[names.index("wavy-boundary")], x, y, metric, destination)
    summary(designs, records, destination)


def overview(designs, targets, x, y, destination):
    fig = plt.figure(figsize=(12.5, 6.8))
    for i, (design, target) in enumerate(zip(designs, targets, strict=True)):
        left = 0.045 + (i % 5) * 0.195
        bottom = 0.68 - (i // 5) * 0.288
        panel(fig, (left, bottom, 0.162, 0.185), target, x, y, DIRECTION)
        fig.text(left, bottom + 0.196, design["title"], fontsize=10, weight="bold")
    fig.suptitle("Expert probability of a right placement across starting scenes", fontsize=17)
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION),
        cax=fig.add_axes([0.44, 0.045, 0.25, 0.015]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    cb.ax.set_xticklabels(["Always left", "50 / 50", "Always right"])
    fig.text(0.04, 0.035, "Horizontal: purple box   ·   Vertical: plunger", color=MUTED)
    fig.savefig(destination / "expert-distributions.png", dpi=160)
    plt.close(fig)


def wavy_single(run, records, target, x, y, metric, destination):
    pattern = "wavy-boundary"
    fig = plt.figure(figsize=(14, 7.4))
    fig.suptitle(
        "Wavy boundary · "
        + ("direction among successes" if metric == "direction" else "placement success"),
        fontsize=18,
    )
    for i, hidden in enumerate(WIDTHS):
        bottom = 0.66 - i * 0.256
        fig.text(0.008, bottom + 0.115, f"Width {hidden}", fontsize=10)
        for j, u in enumerate((0, *UPDATES)):
            if not u and metric == "success":
                continue
            field = target
            if u:
                direction, success = maps(
                    run, pattern, hidden, u, target, x, y, records[pattern, hidden, u]
                )
                field = direction if metric == "direction" else success
            left = 0.08 + j * 0.154
            panel(
                fig,
                (left, bottom, 0.142, 0.205),
                field,
                x,
                y,
                DIRECTION if metric == "direction" else SUCCESS,
                xticks=i == 2,
                yticks=j == 1,
            )
            if i == 0:
                fig.text(
                    left + 0.071,
                    0.89,
                    f"{u:,} steps" if u else "Expert",
                    ha="center",
                    weight="bold",
                )
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION if metric == "direction" else SUCCESS),
        cax=fig.add_axes([0.41, 0.055, 0.28, 0.015]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    cb.ax.set_xticklabels(
        ["All left", "50 / 50", "All right"] if metric == "direction" else ["0%", "50%", "100%"]
    )
    fig.savefig(destination / f"wavy-{metric}.png", dpi=160)
    plt.close(fig)


def summary(designs, records, destination):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 7), layout="constrained", sharey=True)
    for ax, key, title, cap in zip(
        axes,
        ("noise_corrected_scene_rmse", "success"),
        ("Scene-level probability error", "Placement success"),
        (0.5, 1.0),
        strict=True,
    ):
        a = np.array(
            [[float(records[d["id"], w, UPDATES[-1]][key]) for w in WIDTHS] for d in designs]
        )
        ax.imshow(a, vmin=0, vmax=cap, cmap="Blues", aspect="auto")
        for (i, j), v in np.ndenumerate(a):
            ax.text(
                j,
                i,
                f"{v:.1%}",
                ha="center",
                va="center",
                color="white" if v > 0.58 * cap else INK,
                fontsize=9,
            )
        ax.set_xticks(range(3), WIDTHS)
        ax.set_yticks(range(len(designs)), [d["title"] for d in designs])
        ax.set_xlabel("Hidden width")
        ax.set_title(title)
    fig.suptitle("Diffusion policy capacity at 240,000 updates")
    fig.savefig(destination / "final-capacity.png", dpi=160)
    plt.close(fig)
