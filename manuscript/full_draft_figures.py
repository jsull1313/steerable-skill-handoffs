"""Build the three empirical figures and the adaptation table for the full paper.

From the paper checkout run python -m manuscript.full_draft_figures [SWEEP_DIRECTORY].
"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from manuscript.labeled_bc_figure import collect_with_clearance
from plunger_bc.files import digest, read
from plunger_bc.plots.colors import DIRECTION, GAP
from plunger_bc.rollout_evaluation import availability, summarize
from studies.atlas_bc.experts import BANDS
from studies.handoff_steering.atlas_five_report import four_rollout_oracles
from studies.lowdata_bc.design import METHODS
from studies.width_donor.curve_report import LABELS
from studies.width_donor.report import fit_fields

ROOT = Path(__file__).resolve().parent
FIG = ROOT / "figures" / "full-draft"
DATA = ROOT / "data"
EXAMPLES = ("constant-99", "wavy-boundary")
PHASES = (0, 30000)
INK = "#20323a"
MUTED = "#4e6268"


def map_panel(ax, surface):
    for image, (lo, hi) in zip(surface, BANDS, strict=True):
        ax.imshow(
            image,
            extent=(lo, hi, -0.93, 0.93),
            cmap=DIRECTION,
            vmin=0,
            vmax=1,
            origin="lower",
            aspect="auto",
            interpolation="nearest",
        )
    ax.set(xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), xticks=[], yticks=[], facecolor=GAP)
    for spine in ax.spines.values():
        spine.set_color("#9aa6a8")
        spine.set_linewidth(0.45)


def color_key(fig, pos):
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION),
        cax=fig.add_axes(pos),
        orientation="horizontal",
    )
    bar.set_ticks([0, 0.5, 1], labels=["0% right", "50 / 50", "100% right"])
    bar.ax.tick_params(labelsize=8, width=0.5, length=2)
    bar.outline.set_linewidth(0.4)


def comparison():
    path = (
        ROOT.parent
        / "experiments/handoff-steering/successor-conditioning/dense-budgets/mean-delivery.csv"
    )
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    references = four_rollout_oracles()
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
    fig.subplots_adjust(left=0.086, right=0.962, top=0.86, bottom=0.31, wspace=0.16)
    for idx, (ax, name) in enumerate(zip(axes, ("Fair", "90% right"), strict=True), 1):
        subset = [r for r in rows if int(r["actor"]) == idx]
        for method, label, color in (
            ("direct", "Direct steerer", "#14786e"),
            ("conditional", "Shared goal-conditioned actor", "#6152a2"),
        ):
            series = sorted(
                (r for r in subset if r["method"] == method), key=lambda r: int(r["labeled_A"])
            )
            budgets = [int(r["labeled_A"]) for r in series]
            assert budgets == list(range(1, 257))
            ax.plot(
                budgets,
                [float(r["mean_delivery_pct"]) for r in series],
                lw=1.0,
                color=color,
                label=label,
            )
        (native,) = {float(r["unsteered_delivery_pct"]) for r in subset}
        actor_j4 = 100 * references[idx][0]
        ax.axhline(native, color="#555b5c", linestyle=":", lw=1.2, label="Unsteered delivery")
        ax.axhline(actor_j4, color="#273a45", linestyle="--", lw=1.05, label=r"Frozen actor $J_4$")
        ax.set_title(f"{name}   ·   actor $J_4$ = {actor_j4:.2f}%", fontsize=10)
        ax.set(
            xlim=(1, 256),
            ylim=(0, 101),
            xticks=[1, 64, 128, 192, 256],
            yticks=[0, 25, 50, 75, 100],
            xlabel="Labeled A rollouts",
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.15)
    axes[0].set_ylabel("Requested deliveries (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.51, 0.01),
        frameon=False,
        ncol=2,
        fontsize=8.5,
        columnspacing=1.8,
    )
    fig.savefig(FIG / "steering-and-conditioning.pdf")
    plt.close(fig)


def clones():
    maps, j4, clearance = collect_with_clearance()
    fig, axes = plt.subplots(5, 5, figsize=(7.1, 5.5))
    fig.subplots_adjust(left=0.183, right=0.986, top=0.91, bottom=0.16, wspace=0.15, hspace=0.65)
    for ax, label in zip(
        axes[0],
        ("Source expert", "Vanilla BC", "Global", "Starting-state", "Donor-diverse"),
        strict=True,
    ):
        ax.set_title(label, fontsize=9, weight="bold")
    for i, label in enumerate(
        ("Fair", "90% right", "90% B-\ncompatible", "B specialist", "Claw ramp"), 1
    ):
        for col, method in enumerate(("source", *METHODS)):
            ax = axes[i - 1, col]
            map_panel(ax, maps[i, method])
            ax.set_xlabel(
                f"{100 * np.mean(j4[i, method]):.1f} / {100 * np.mean(clearance[i, method]):.1f}",
                fontsize=8,
                labelpad=2,
            )
            if col == 0:
                ax.text(
                    -0.12, 0.5, label, ha="right", va="center", transform=ax.transAxes, fontsize=9
                )
    color_key(fig, [0.22, 0.058, 0.25, 0.015])
    fig.text(0.55, 0.063, r"Below each map:  $J_4$ / clearance (%)", va="center", fontsize=8.5)
    fig.savefig(FIG / "cloning-50.pdf")
    plt.close(fig)


def read_phase(sweep, source, step):
    folder = sweep / source["name"]
    ev = read(folder / f"eval-{step}.json")
    fit = read(folder / "fit.json")
    assert fit["source_sha256"] == source["sha256"]
    assert ev["checkpoint_sha256"] == (
        source["sha256"] if step == 0 else fit["checkpoints"][str(step)]
    )
    assert (ev["repeated_starts"], ev["rollouts_per_repeated_start"]) == (256, 128)
    return ev


def archive_panel(folder, ev, step):
    path = folder / f"eval-{step}-outcomes.npz"
    assert digest(path) == ev["results_sha256"]
    with np.load(path) as raw:
        xy, panel_xy = raw["xy"], raw["repeated_xy"]
        o = raw["repeated_outcomes"]
        assert np.isin(o, (-1, 0, 1)).all() and o.shape == (256, 128) and xy.shape == (24576, 2)
        scores = summarize(o, panel_xy, np.full(len(o), 0.5))
        for k in ("fair_rms_pp", "success", "B_available_4", "C_available_4"):
            np.testing.assert_allclose(scores[k], ev[k])
        left = availability((o == 0).sum(1), 128, 4)
        right = availability((o == 1).sum(1), 128, 4)
        either = availability((o >= 0).sum(1), 128, 4)
        metrics = np.array(
            [
                100 * (o >= 0).mean(),
                50 * (left + right).mean(),
                100 * (left + right - either).mean(),
                ev["fair_rms_pp"],
            ]
        )
        fields, _ = fit_fields(xy, raw["outcomes"])
    return xy, panel_xy, fields["direction"], metrics, 50 * (left + right)


def adaptation(sweep):
    design = read(sweep / "design.json")
    bootstrap = np.random.default_rng(65122).integers(256, size=(4000, 256))
    fig = plt.figure(figsize=(7.1, 4.2))
    grid = fig.add_gridspec(
        2,
        3,
        left=0.048,
        right=0.995,
        top=0.82,
        bottom=0.25,
        width_ratios=(1, 1, 1.47),
        hspace=0.65,
        wspace=0.18,
    )
    for row, family in enumerate(EXAMPLES):
        source = next(s for s in design["sources"] if s["family"] == family and s["width"] == 32)
        pair = [
            archive_panel(sweep / source["name"], read_phase(sweep, source, s), s) for s in PHASES
        ]
        for before, after in zip(pair[0][:2], pair[1][:2], strict=True):
            np.testing.assert_array_equal(before, after)
        for col, group in enumerate(pair):
            ax = fig.add_subplot(grid[row, col])
            map_panel(ax, group[2])
            if row == 0:
                ax.set_title(("Starting actor", "After 30,000 updates")[col], fontsize=10, y=1.51)
            if col == 0:
                ax.text(
                    0,
                    1.09,
                    ("99%-right source", "Wavy-boundary source")[row],
                    transform=ax.transAxes,
                    weight="bold",
                    fontsize=9.5,
                    ha="left",
                )
        ax = fig.add_subplot(grid[row, 2])
        ax.axis("off")
        for x, h in zip((0.01, 0.75, 0.995), ("Measured outcome", "Start", "Final"), strict=True):
            ax.text(
                x,
                1.09,
                h,
                ha="left" if x == 0.01 else "right",
                fontsize=8.5,
                weight="bold",
                transform=ax.transAxes,
            )
        for i, name in enumerate(
            (
                "Clearance (%)",
                r"Requested side $J_4$ (%)",
                r"Both sides $C_4$ (%)",
                "Local RMS (pp)",
            )
        ):
            y = 0.80 - i * 0.236
            ax.text(0.01, y, name, transform=ax.transAxes, fontsize=8.2)
            for x, group in zip((0.75, 0.995), pair, strict=True):
                ax.text(
                    x,
                    y,
                    f"{group[3][i]:.2f}" if i == 0 else f"{group[3][i]:.1f}",
                    transform=ax.transAxes,
                    fontsize=8.4,
                    ha="right",
                )
        change = pair[1][4] - pair[0][4]
        print(
            family,
            "before/after",
            *[v[3].round(3) for v in pair],
            "paired J4",
            change.mean(),
            np.quantile(change[bootstrap].mean(1), [0.025, 0.975]),
        )
    color_key(fig, [0.085, 0.142, 0.32, 0.024])
    fig.text(0.49, 0.148, "Rightward share among successful clearances", fontsize=8.4)
    fig.text(
        0.048,
        0.044,
        "Horizontal: reference block’s initial position     Vertical: claw’s initial position     Gray: excluded resets",
        fontsize=8.1,
        color=MUTED,
    )
    fig.savefig(FIG / "adapted-distributions.pdf")
    plt.close(fig)
    # Include rectangular comparisons only: each width column covers every family.
    widths = (32, 128, 384)
    cells = []
    snapshot = []
    for family in design["families"]:
        line = [LABELS[family].replace("%", r"\%").replace(" target", "")]
        for width in (*widths, 3456) if family in EXAMPLES else widths:
            source = next(
                s for s in design["sources"] if (s["family"], s["width"]) == (family, width)
            )
            scores = []
            for step in PHASES:
                ev = read_phase(sweep, source, step)
                j4 = 50 * (ev["B_available_4"] + ev["C_available_4"])
                scores.append(j4)
                snapshot.append(
                    (
                        family,
                        width,
                        step,
                        ev["checkpoint_sha256"],
                        ev["results_sha256"],
                        j4,
                        100 * ev["success"],
                        ev["fair_rms_pp"],
                    )
                )
            if width in widths:
                line.append(f"{scores[0]:.1f}/{scores[1]:.1f}")
        cells.append(" & ".join(line))
    headers = ["Source family", *(f"{w:,}" for w in widths)]
    body = (
        r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r" * len(widths) + r"@{}}" + "\n"
    )
    body += r"\toprule " + " & ".join(headers) + r" \\ \midrule" + "\n"
    body += (r" \\" + "\n").join(cells) + r" \\ \bottomrule" + "\n" + r"\end{tabular*}" + "\n"
    (ROOT / "tables" / "adaptation-widths.tex").write_text(body)
    with (DATA / "full-draft-adaptation.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            (
                "family",
                "width",
                "updates",
                "checkpoint_sha256",
                "outcomes_sha256",
                "J4_pct",
                "clearance_pct",
                "local_rms_pp",
            )
        )
        writer.writerows(snapshot)
    print("Complete widths", widths)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "sweep", nargs="?", type=Path, default=ROOT.parent / "outputs/width-donor-curves-20261208"
    )
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "pdf.fonttype": 42,
            "font.size": 8.5,
            "axes.labelcolor": INK,
            "text.color": INK,
            "axes.titlecolor": INK,
            "axes.linewidth": 0.65,
        }
    )
    comparison()
    clones()
    adaptation(args.sweep)
