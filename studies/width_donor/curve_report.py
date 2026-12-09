"""Build a family-by-width learning curve report from the measured rollout archives."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D

from plunger_bc.files import digest, read, record
from plunger_bc.plots.colors import DIRECTION, GAP
from plunger_bc.rollout_evaluation import summarize
from studies.width_donor.report import BANDS, figure, fit_fields, interval, values

COLORS = ("#176e94", "#df742e", "#168575", "#8c4c9e", "#a53640")
LABELS = {
    "constant-99": "99% right target",
    "left-pocket": "Left pocket",
    "diagonal-gradient": "Diagonal gradient",
    "wavy-boundary": "Wavy boundary",
    "same-side-quadrants": "Same-side quadrants",
    "broad-checkerboard": "Broad checkerboard",
    "alternating-columns": "Alternating columns",
    "balanced-shuffle": "Balanced shuffle",
}


def save_table(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def plot_curves(dest, design, runs, key, title, ylabel):
    widths = design["widths"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 7.25), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.07, right=0.986, bottom=0.135, top=0.78, hspace=0.39, wspace=0.14)
    fig.text(0.036, 0.93, title, fontsize=21, weight="bold", color="#20313b")
    fig.text(
        0.037,
        0.87,
        "Each line follows one source policy. Dots show evaluated checkpoints. The dotted line marks the previous 10k stopping point.",
        fontsize=11,
        color="#405765",
    )
    lo = min(min(r[key] for r in rows) for rows in runs.values())
    for family, ax in zip(design["families"], axes.flat, strict=True):
        ax.set_title(LABELS[family], fontsize=12.5, weight="bold", loc="left")
        ax.axvline(10000, color="#97a0a6", linewidth=1, linestyle=":")
        for width, color in zip(widths, COLORS, strict=True):
            rows = runs.get(f"{family}-w{width}", [])
            ax.plot(
                [r["updates"] for r in rows],
                [r[key] for r in rows],
                lw=1.6,
                marker="o",
                ms=3.5,
                color=color,
                alpha=0.88,
            )
        ax.set_xscale("symlog", linthresh=1000, linscale=0.82)
        ax.set_xticks([0, 500, 2500, 10000, 30000], ["0", "0.5k", "2.5k", "10k", "30k"])
        ax.set_xlim(-120, 36000)
        ax.set_ylim((-0.8, 51.5) if key == "local_rms_pp" else (max(0, np.floor(lo) - 0.5), 100.4))
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.supylabel(ylabel, x=0.012, fontsize=11)
    fig.text(0.07, 0.049, "Donor-diverse BC updates (log scale above 1k)", fontsize=10)
    handles = [
        Line2D([0], [0], color=c, marker="o", markersize=4, label=f"{w:,}")
        for w, c in zip(widths, COLORS, strict=True)
    ]
    fig.legend(
        handles=handles,
        title="MLP width",
        ncol=5,
        loc="lower right",
        bbox_to_anchor=(0.982, 0.009),
        frameon=False,
        fontsize=9,
        title_fontsize=9,
    )
    fig.savefig(dest / f"{key}-curves.png", dpi=150)
    plt.close(fig)


def plot_trajectory(dest, source, rows, surfaces):
    fig, axes = plt.subplots(1, len(rows), figsize=(14.8, 3.9), squeeze=False)
    fig.subplots_adjust(left=0.034, right=0.983, top=0.75, bottom=0.32, wspace=0.14)
    fig.text(
        0.034,
        0.898,
        f"{LABELS[source['family']]}  ·  width {source['width']:,}",
        fontsize=20,
        weight="bold",
        color="#20313b",
    )
    for ax, row, bands in zip(axes.flat, rows, surfaces, strict=True):
        for band, (lo, hi) in zip(bands, BANDS, strict=True):
            im = ax.imshow(
                band,
                extent=(lo, hi, -0.93, 0.93),
                origin="lower",
                aspect="auto",
                interpolation="bilinear",
                cmap=DIRECTION,
                vmin=0,
                vmax=1,
            )
        ax.set(xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), xticks=[], yticks=[], facecolor=GAP)
        for s in ax.spines.values():
            s.set_color("#adb4b8")
        step = row["updates"]
        ax.set_title(f"{step:,} updates" if step else "Starting policy", fontsize=10.5)
        ax.text(
            0.5,
            -0.155,
            f"{row['local_rms_pp']:.1f} pp RMS",
            transform=ax.transAxes,
            ha="center",
            fontsize=9,
        )
    bar = fig.colorbar(im, cax=fig.add_axes([0.052, 0.122, 0.295, 0.027]), orientation="horizontal")
    bar.set_ticks([0, 0.5, 1], labels=["0% right", "50/50", "100% right"])
    bar.ax.tick_params(labelsize=9)
    fig.text(
        0.405,
        0.130,
        "Right placements among clears, estimated from 24,576 continuous starts per panel.",
        fontsize=10,
    )
    fig.text(
        0.405,
        0.063,
        "Purple-box start runs horizontally and plunger start runs vertically. Gray marks impossible starts.",
        fontsize=9,
        color="#405765",
    )
    fig.savefig(dest / (source["name"] + "-trajectory.png"), dpi=150)
    plt.close(fig)


def main(dest):
    design = read(dest / "design.json")
    steps = design["evaluation_updates"]
    ix = np.random.default_rng(65122).integers(256, size=(4000, 256))
    runs = {}
    summary = []
    checkpoint_rows = []
    all_rows = []
    ref = None
    for family in design["families"]:
        fields = {}
        for src in [s for s in design["sources"] if s["family"] == family]:
            name, width = src["name"], src["width"]
            folder = dest / name
            curve = read(folder / "curve.json")
            assert curve["source"] == src and sorted(map(int, curve["metrics"])) == steps
            fit = read(folder / "fit.json")
            bank = read(folder / "bank.json")
            assert fit["source_sha256"] == src["sha256"] and bank["sha256"] == fit["bank_sha256"]
            rms, runs[name] = {}, []
            surfaces = []
            for step in steps:
                m = curve["metrics"][str(step)]
                computed_hash = fit["checkpoints"][str(step)] if step else src["sha256"]
                assert computed_hash == m["checkpoint_sha256"]
                weight_path = f"{design['remote']}/{name}/ema-{step}.pt" if step else src["path"]
                local_weight = folder / f"ema-{step}.pt"
                if local_weight.is_file():
                    assert digest(local_weight) == computed_hash
                checkpoint_rows.append(
                    dict(
                        family=family,
                        width=width,
                        updates=step,
                        oscar_path=weight_path,
                        sha256=computed_hash,
                    )
                )
                raw = folder / f"eval-{step}-outcomes.npz"
                assert digest(raw) == m["results_sha256"]
                with np.load(raw) as z:
                    xy, o, pxy, panel = (
                        z[k] for k in ("xy", "outcomes", "repeated_xy", "repeated_outcomes")
                    )
                assert (
                    panel.shape == (256, 128)
                    and o.shape == (24576,)
                    and np.isin(panel, [-1, 0, 1]).all()
                )
                if ref is None:
                    ref = xy, pxy
                else:
                    np.testing.assert_array_equal(xy, ref[0])
                    np.testing.assert_array_equal(pxy, ref[1])
                metrics = summarize(panel, pxy, np.full(len(pxy), 0.5))
                for k in ("right_given_success", "fair_rms_pp", "success", "valid"):
                    np.testing.assert_allclose(metrics[k], m[k])
                row = dict(
                    family=family,
                    width=width,
                    updates=step,
                    local_rms_pp=m["fair_rms_pp"],
                    clearance_pct=100 * m["success"],
                    right_among_clears_pct=100 * m["right_given_success"],
                    eligible_layouts=m["valid"],
                )
                runs[name].append(row)
                all_rows.append(row)
                rms[step] = values(panel)[0]
                grids, fits = fit_fields(xy, o)
                record(folder / f"surface-fits-{step}.json", fits)
                surfaces.append(grids["direction"])
                if step in (0, steps[-1]):
                    fields[family, width, ("before" if step == 0 else "after")] = {
                        **grids,
                        "metrics": metrics,
                    }
            plot_trajectory(dest, src, runs[name], surfaces)
            vals = {r["updates"]: r for r in runs[name]}
            final = vals[steps[-1]]
            delta = final["local_rms_pp"] - vals[10000]["local_rms_pp"]
            summary.append(
                dict(
                    family=family,
                    width=width,
                    rms_0=vals[0]["local_rms_pp"],
                    rms_10k=vals[10000]["local_rms_pp"],
                    rms_30k=final["local_rms_pp"],
                    late_change_pp=delta,
                    late_ci95=interval(rms[10000], rms[steps[-1]], ix, rms=True),
                    total_ci95=interval(rms[0], rms[steps[-1]], ix, rms=True),
                    final_clearance_pct=final["clearance_pct"],
                    final_right_pct=final["right_among_clears_pct"],
                    verified_joins=bank["joins"],
                )
            )
        figure(
            dest,
            [family],
            fields,
            "direction",
            family + "-direction.png",
            family_title=LABELS[family],
            after_updates="30k",
        )
        figure(
            dest,
            [family],
            fields,
            "clearance",
            family + "-clearance.png",
            family_title=LABELS[family] + " clearance",
            after_updates="30k",
        )
    save_table(dest / "scores.csv", all_rows)
    save_table(dest / "checkpoints.csv", checkpoint_rows)
    record(dest / "comparisons.json", summary)
    plot_curves(
        dest,
        design,
        runs,
        "local_rms_pp",
        "How local direction changed during training",
        "RMS distance from 50% right (percentage points)",
    )
    plot_curves(
        dest,
        design,
        runs,
        "clearance_pct",
        "Clearance during donor-diverse BC",
        "Successful placements (%)",
    )
    lines = [
        "# Donor-diverse BC across 40 new MLP policies",
        "",
        "Each of eight source families has five widths. Each model trained once for 30,000 updates from its one-million-update source checkpoint, using its own successful rollouts and simulator-verified donor endings. The same training recipe and held-out continuous starts were used throughout.",
        "",
        "![Local balance over training](local_rms_pp-curves.png)",
        "",
        "![Clearance over training](clearance_pct-curves.png)",
        "",
        "[All 280 scores](scores.csv) · [Checkpoint locations and SHA-256 hashes on OSCAR](checkpoints.csv) · [Paired layout comparisons](comparisons.json) · [Experiment design](design.json)",
        "",
        "Each checkpoint has 24,576 fresh continuous starts for spatial maps and an independent panel of 256 starts with 128 trials per start. RMS measures the noise-corrected distance from a 50% right share among successful placements, averaged in squared units across starts. The 95% intervals resample paired layouts 4,000 times, conditional on one training seed. The maps use fitted Gaussian or constant surfaces selected on held-out rollouts, separately in each feasible band.",
        "",
        "## Results by family",
        "",
        "| Family | Local RMS at 0 / 10k / 30k (pp, median over widths) | Clearance at 30k (range) | Continuous maps |",
        "|---|---:|---:|---|",
    ]
    for family in design["families"]:
        rows = [r for r in summary if r["family"] == family]
        triple = " / ".join(
            f"{np.median([r[k] for r in rows]):.1f}" for k in ("rms_0", "rms_10k", "rms_30k")
        )
        cs = [r["final_clearance_pct"] for r in rows]
        lines.append(
            f"| {LABELS[family]} | {triple} | {min(cs):.2f}%–{max(cs):.2f}% | [Direction]({family}-direction.png) · [Clearance]({family}-clearance.png) |"
        )
    lines += [
        "",
        "## Continuous maps at all seven checkpoints",
        "",
        "| Family | " + " | ".join(f"Width {w:,}" for w in design["widths"]) + " |",
        "|---|" + "---:|" * len(design["widths"]),
    ]
    for family in design["families"]:
        links = [f"[View]({family}-w{w}-trajectory.png)" for w in design["widths"]]
        lines.append(f"| {LABELS[family]} | " + " | ".join(links) + " |")
    lines += [
        "",
        "The checkpoint index contains the original source path and six EMA weights per model. Each model folder contains the raw rollout outcomes by checkpoint. The same layouts and diffusion noise were shared across checkpoints, families and widths.",
        "",
    ]
    (dest / "results.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    main(parser.parse_args().output)
