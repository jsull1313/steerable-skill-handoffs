"""Fit continuous before/after surfaces and report paired layout-level estimates."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from plunger_bc.files import digest, read, record
from plunger_bc.plots.colors import DIRECTION, GAP, SUCCESS
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import summarize
from studies.atlas_bc.surfaces import NX, NY, fit_band
from studies.atlas_bc.verified_trial import write_npz

BANDS = ((-0.95, -0.32), (0.32, 0.95))
WIDTHS = (32, 128, 384, 1152, 3456)
PHASES = ("before", "after")
FAMILIES = ("constant-90", "soft-rings")


def fit_fields(xy, outcomes):
    validation = np.zeros(len(xy), bool)
    validation[np.random.default_rng(871335).permutation(len(xy))[: len(xy) // 5]] = True
    grids = {}
    fits = {}
    for key, eligible, y in [
        ("direction", outcomes >= 0, outcomes == 1),
        ("clearance", np.ones(len(outcomes), bool), outcomes >= 0),
    ]:
        images = []
        info = []
        for lo, hi in BANDS:
            keep = eligible & (xy[:, 0] >= lo) & (xy[:, 0] <= hi)
            field, fit = fit_band(xy[keep], y[keep], validation[keep], (lo, hi))
            images.append(field.astype(np.float32))
            info.append(fit)
        grids[key] = np.stack(images)
        fits[key] = info
    return grids, fits


def values(panel):
    right = (panel == 1).sum(1)
    good = (panel >= 0).sum(1)
    eligible = good > 1
    q = right[eligible] / good[eligible]
    mse = np.full(len(panel), np.nan)
    mse[eligible] = (q - 0.5) ** 2 - q * (1 - q) / (good[eligible] - 1)
    return mse, good / panel.shape[1]


def ring_regions(xy, outcomes):
    x, y = xy.T
    radius = np.hypot((np.abs(x) - 0.635) / 0.315, y / 0.93)
    target = 0.5 + np.sign(x) * 0.4 * np.cos(2 * np.pi * radius)
    rates = {}
    for name, mask in (("low", target <= 0.2), ("high", target >= 0.8)):
        eligible = outcomes[mask & (outcomes >= 0)]
        rates[name] = {"clears": len(eligible), "right_rate": float((eligible == 1).mean())}
    return rates


def interval(before, after, ix, rms=False):
    def mean(a):
        m = np.nanmean(a[ix], axis=1)
        return 100 * (np.sqrt(np.maximum(m, 0)) if rms else m)

    return np.quantile(mean(after) - mean(before), [0.025, 0.975]).tolist()


def figure(dest, families, data, field, path, *, family_title=None, after_updates="10k"):
    is_direction = field == "direction"
    nc = 5
    nr = 2 * len(families)
    fig, axes = plt.subplots(nr, nc, figsize=(14.4, 2.66 * nr + 1.9))
    top = 0.77 if nr == 2 else 0.85
    bottom = 0.205 if nr == 2 else 0.135
    fig.subplots_adjust(
        left=0.109,
        right=0.981,
        top=top,
        bottom=bottom,
        hspace=0.54 if nr == 2 else 0.57,
        wspace=0.13,
    )
    title = family_title or (
        ("90%-right sources" if families == ["constant-90"] else "Soft-rings sources")
        if is_direction
        else "Clearance before and after donor-diverse BC"
    )
    fig.text(0.042, 0.930 if nr == 2 else 0.957, title, fontsize=22, weight="bold", color="#20313b")
    subtitle = (
        "Probability of a rightward placement among successful clears at each starting position."
        if is_direction
        else "Probability of a successful placement at each starting position. All attempts are included."
    )
    fig.text(0.043, 0.858 if nr == 2 else 0.909, subtitle, fontsize=11.6, color="#405765")
    cmap = DIRECTION if is_direction else SUCCESS
    for fidx, family in enumerate(families):
        for sidx, phase in enumerate(PHASES):
            i = fidx * 2 + sidx
            pos = axes[i, 0].get_position()
            label = "Starting\npolicy" if phase == "before" else f"After\n{after_updates} updates"
            if nr == 4:
                label = (
                    ("90% right" if family == "constant-90" else "Soft rings")
                    + "\n"
                    + ("Before" if phase == "before" else "After")
                )
            fig.text(
                0.020,
                (pos.y0 + pos.y1) / 2,
                label,
                fontsize=11.6,
                weight="bold",
                color="#20313b",
                va="center",
            )
            for j, w in enumerate(WIDTHS):
                ax = axes[i, j]
                row = data[(family, w, phase)]
                for band, (lo, hi) in enumerate(BANDS):
                    ax.imshow(
                        row[field][band],
                        extent=(lo, hi, -0.93, 0.93),
                        origin="lower",
                        aspect="auto",
                        cmap=cmap,
                        vmin=0,
                        vmax=1,
                        interpolation="bilinear",
                    )
                if i == 0:
                    ax.set_title(
                        f"Width {w:,}", fontsize=12.5, weight="bold", color="#20313b", pad=6
                    )
                ax.set(xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), xticks=[], yticks=[], facecolor=GAP)
                for spine in ax.spines.values():
                    spine.set_color("#9cabaf")
                    spine.set_linewidth(0.55)
                m = row["metrics"]
                caption = (
                    f"{m['right_given_success']:.1%} right  ·  {m['fair_rms_pp']:.1f} pp RMS"
                    if is_direction
                    else f"{m['success']:.2%} clear"
                )
                ax.text(
                    0.5,
                    -0.175,
                    caption,
                    transform=ax.transAxes,
                    ha="center",
                    fontsize=9.5,
                    color="#20313b",
                )
    bar_y = 0.113 if nr == 2 else 0.073
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
        cax=fig.add_axes([0.067, bar_y, 0.333, 0.020 if nr == 2 else 0.013]),
        orientation="horizontal",
    )
    cb.set_ticks(
        [0, 0.25, 0.5, 0.75, 1],
        labels=["0% right", "25%", "50/50", "75%", "100% right"]
        if is_direction
        else ["0% clear", "25%", "50%", "75%", "100% clear"],
    )
    cb.outline.set_linewidth(0.45)
    cb.ax.tick_params(labelsize=9, length=2)
    fig.text(
        0.46,
        bar_y + 0.006,
        "Purple-box start runs horizontally (−0.95 to +0.95). Plunger start runs vertically (−0.93 to +0.93).",
        fontsize=9.2,
        color="#405765",
    )
    fig.text(
        0.46,
        bar_y - 0.036 if nr == 2 else bar_y - 0.023,
        "Gray marks impossible purple-box starts. Each surface uses 24,576 fresh continuous layouts.",
        fontsize=9.2,
        color="#405765",
    )
    if is_direction:
        fig.text(
            0.045,
            0.029,
            "Captions use the independent repeated panel. RMS is the noise-corrected distance from 50% right across starting layouts.",
            fontsize=9.3,
            color="#405765",
        )
    fig.savefig(dest / path, dpi=165, facecolor="white")
    plt.close(fig)


def write_summary(dest, rows):
    lines = [
        "# Donor-diverse BC on the MLP width sweep",
        "",
        "Starting from each checkpoint, we fine-tuned the same network for 10,000 updates of donor-diverse BC on its own successful rollouts and simulator-verified alternate endings.",
        "",
        "![Constant-90% before and after](constant-90-before-after.png)",
        "",
        "![Soft rings before and after](soft-rings-before-after.png)",
        "",
        "Each row links to the adapted checkpoint. Rates and RMS use 256 independent continuous layouts with 128 rollouts per layout. Direction is conditional on clearance. RMS measures the per-layout distance from 50% right, with a correction for finite rollout counts.",
        "",
        "| Source and width | Right, before → after | Local RMS, before → after (pp) | RMS change, paired 95% interval (pp) | Clearance, before → after | Verified joins | Distinct donors |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        b, a = row["before"], row["after"]
        low, high = row["rms_change_ci95_pp"]
        family = "90% right" if row["family"] == "constant-90" else "Soft rings"
        lines.append(
            f"| [{family}, width {row['width']:,}]({row['name']}/ema-10000.pt) "
            f"| {b['right_given_success']:.2%} → {a['right_given_success']:.2%} "
            f"| {b['fair_rms_pp']:.2f} → {a['fair_rms_pp']:.2f} "
            f"| {low:+.2f} to {high:+.2f} | {b['success']:.2%} → {a['success']:.2%} "
            f"| {row['verified_joins']:,} | {row['distinct_donors']:,} |"
        )
    lines += [
        "",
        "## Placement direction inside the original rings",
        "",
        "The original soft-rings formula identifies layouts with a target of at most 20% right or at least 80% right. The table gives the observed right share among successful clears within each region, pooled over fresh continuous starts. These rates come directly from rollout outcomes.",
        "",
        "| Width | Low-right region, before → after | High-right region, before → after |",
        "|---:|---:|---:|",
    ]
    for row in rows:
        if row["family"] == "soft-rings":
            b, a = (row[p]["ring_regions"] for p in PHASES)
            lines.append(
                f"| {row['width']:,} | {b['low']['right_rate']:.1%} → {a['low']['right_rate']:.1%} "
                f"| {b['high']['right_rate']:.1%} → {a['high']['right_rate']:.1%} |"
            )
    lines.extend(
        [
            "",
            "## Training and evaluation",
            "",
            "The 90%-right sources were the previously selected checkpoints closest to the 90% target at each width on the historical grid. The soft-rings sources were the final one-million-update checkpoints. Each source made 4,096 rollout attempts from continuous starts in the original purple-box plunger environment. Successful trajectories supplied the training bank. The method ranked alternate suffixes using donor diversity, replayed them from the recipient start and retained at most one verified alternate ending per recipient. Disjoint donor-search groups kept shared start and donor ancestry within decision-focus folds.",
            "",
            "Training used equal total sampling mass for left and right, adaptive episode weights calibrated on 65,536 unlabeled start descriptors, and learned decision-focused chunk sampling with importance correction. Each model used Adam at 0.0003, batch size 256 and EMA with a 1,000-update half-life. The endpoint was fixed in advance at 10,000 updates.",
            "",
            "Each directional heatmap uses one new unsteered rollout at each of 24,576 continuous starts. A held-out Brier score selected a Gaussian smoothing width or a constant fit separately in each feasible band. The clearance heatmaps use all attempts. The independent repeated-layout panel shares starts and diffusion noise between each source and its adapted checkpoint. Paired intervals resample layouts 4,000 times and describe one adaptation fit per source.",
            "",
            "[Clearance maps](clearance-before-after.png) · [Fitted fields](continuous-surfaces.npz) · [Smoothing diagnostics](surface-fits.json) · [Full scores](results.json) · [Source checkpoint paths and experiment design](design.json) · [Frozen training code](source.tar.gz) · [Analysis and plotting code](report.py)",
            "",
            "Each model folder contains the original and adapted evaluation rollouts, the final actor, the training bank, the splice ledger and the fit receipts. In the outcome arrays, −1 means failure, 0 means left and 1 means right.",
        ]
    )
    (dest / "results.md").write_text("\n".join(lines) + "\n")


def main(dest):
    design = read(dest / "design.json")
    data = {}
    rows = []
    details = {}
    ref = None
    meshes = {}
    ix = np.random.default_rng(65122).integers(256, size=(4000, 256))
    for item in design["sources"]:
        folder = dest / item["name"]
        fit = read(folder / "fit.json")
        bank = read(folder / "bank.json")
        assert fit["bank_sha256"] == bank["sha256"] and fit["source_sha256"] == item["sha256"]
        final = folder / "ema-10000.pt"
        assert digest(final) == fit["adapted_sha256"]
        model = load_policy(final)
        assert model.cfg["hidden"] == item["width"]
        row = dict(
            name=item["name"],
            width=item["width"],
            family=item["family"],
            source_updates=item["base_updates"],
            source_sha256=item["sha256"],
            adapted_sha256=fit["adapted_sha256"],
            adapted_path=str(final),
            source_left=bank["source_left"],
            source_right=bank["source_right"],
            verified_joins=bank["joins"],
            distinct_donors=bank["distinct_donors"],
        )
        mses = []
        cs = []
        for phase in PHASES:
            reported = read(folder / (phase + ".json"))
            assert reported["checkpoint_sha256"] == (
                item["sha256"] if phase == "before" else fit["adapted_sha256"]
            )
            raw = folder / f"{phase}-outcomes.npz"
            assert digest(raw) == reported["results_sha256"]
            with np.load(raw) as z:
                xy, o, panel_xy, panel = (
                    z[k] for k in ("xy", "outcomes", "repeated_xy", "repeated_outcomes")
                )
            assert o.shape == (24576,) and panel.shape == (256, 128)
            if ref is None:
                ref = xy, panel_xy
            else:
                np.testing.assert_array_equal(xy, ref[0])
                np.testing.assert_array_equal(panel_xy, ref[1])
            metrics = summarize(panel, panel_xy, np.full(len(panel), 0.5))
            for k in ("success", "right_given_success", "fair_rms_pp"):
                np.testing.assert_allclose(metrics[k], reported[k])
            grids, info = fit_fields(xy, o)
            details[item["name"] + "_" + phase] = info
            data[(item["family"], item["width"], phase)] = {**grids, "metrics": metrics}
            for k, v in grids.items():
                meshes[f"{item['name']}_{phase}_{k}"] = v
            row[phase] = {
                k: metrics[k] for k in ("success", "right_given_success", "fair_rms_pp", "valid")
            }
            if item["family"] == "soft-rings":
                row[phase]["ring_regions"] = ring_regions(xy, o)
            mse, c = values(panel)
            mses.append(mse)
            cs.append(c)
        row["rms_change_pp"] = row["after"]["fair_rms_pp"] - row["before"]["fair_rms_pp"]
        row["clearance_change_pp"] = 100 * (row["after"]["success"] - row["before"]["success"])
        row["rms_change_ci95_pp"] = interval(*mses, ix, rms=True)
        row["clearance_change_ci95_pp"] = interval(*cs, ix)
        rows.append(row)
    write_npz(
        dest / "continuous-surfaces.npz",
        purple=np.stack([lo + (np.arange(NX) + 0.5) * (hi - lo) / NX for lo, hi in BANDS]),
        plunger=-0.93 + (np.arange(NY) + 0.5) * 1.86 / NY,
        **meshes,
    )
    record(dest / "surface-fits.json", details)
    record(
        dest / "results.json",
        dict(
            design_sha256=digest(dest / "design.json"),
            models=rows,
            interval="95% paired layout bootstrap conditional on these fits, 4000 draws. RMS and clearance changes in percentage points are after minus before.",
        ),
    )
    for family in FAMILIES:
        figure(dest, [family], data, "direction", family + "-before-after.png")
    figure(dest, list(FAMILIES), data, "clearance", "clearance-before-after.png")
    write_summary(dest, rows)
    for r in rows:
        print(
            r["name"],
            r["before"],
            r["after"],
            r["rms_change_ci95_pp"],
            r["clearance_change_ci95_pp"],
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    main(ap.parse_args().output)
