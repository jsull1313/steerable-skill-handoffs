"""Verify all nine original-grid evaluations and render their per-scene results."""

import csv
import hashlib

import matplotlib.pyplot as plt
import numpy as np
from design import digest, read, record
from evaluate import DEST, N
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from report import color_scale
from small_grid import SEED, STEPS, TILE, WIDTH

from plunger_bc.environment import PLUNGER, PURPLE
from plunger_bc.plots.patterns import MUTED, SUCCESS, panel


def collect():
    design = read(DEST / "design.json")
    quotas = np.load(DEST / "right_counts.npy")
    assert hashlib.sha256(quotas.tobytes()).hexdigest() == design["quotas_sha256"]
    expected = {}
    for shard in range(8):
        receipt = read(DEST / "receipts" / f"shard-{shard}.json")
        starts = range(shard * TILE, len(PURPLE) * len(PLUNGER), 8 * TILE)
        names = {
            f"counts/{pattern}-w{WIDTH}/u{step}/s{start:04d}.npz"
            for pattern in N
            for step in STEPS
            for start in starts
        }
        assert set(receipt) == names and not (expected.keys() & names)
        expected.update(receipt)
    assert len(expected) == 1080
    assert {str(path.relative_to(DEST)) for path in (DEST / "counts").rglob("*.npz")} == set(
        expected
    )

    data = np.empty((len(N), len(STEPS), len(PURPLE), len(PLUNGER), 3), dtype=np.uint32)
    targets = []
    for i, (pattern, n) in enumerate(N.items()):
        target = np.unique(quotas[design["patterns"].index(pattern)]) / design["selected"]
        assert target.size == 1
        targets.append(float(target[0]))
        for j, step in enumerate(STEPS):
            key = f"{pattern}-w{WIDTH}/u{step}"
            ck = read(DEST / "fits" / f"{key}.json")
            assert (ck["pattern"], ck["width"], ck["updates"]) == (pattern, WIDTH, step)
            cells = data[i, j].reshape(-1, 3)
            for start in range(0, len(cells), TILE):
                name = f"counts/{key}/s{start:04d}.npz"
                assert digest(DEST / name) == expected[name]
                with np.load(DEST / name) as z:
                    a = z["counts"]
                    assert z["sha"].item() == ck["sha256"]
                    assert (int(z["seed"]), int(z["start"])) == (SEED, start)
                    assert a.shape == (TILE, 3) and a.dtype == np.uint32 and np.all(a.sum(1) == n)
                    cells[start : start + TILE] = a
    assert int(data.sum()) == 61_931_520
    return data, targets


def proportion(a, b):
    return np.divide(a, b, out=np.full(b.shape, np.nan), where=b > 0)


def colorbar(fig, x, w, palette, ticks, title):
    ax = fig.add_axes([x, 0.129, w, 0.018])
    cb = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=palette),
        cax=ax,
        orientation="horizontal",
        ticks=[t for t, _ in ticks],
    )
    cb.ax.set_xticklabels([label for _, label in ticks])
    cb.ax.tick_params(labelsize=9, length=3)
    cb.outline.set_linewidth(0.5)
    fig.text(x, 0.161, title, size=10, weight="bold")


def figure(a, target, n):
    fig = plt.figure(figsize=(12.5, 7.8))
    fig.text(0.035, 0.937, f"{100 * target:g}% right demonstrations", size=24, weight="bold")
    fig.text(
        0.036,
        0.886,
        f"Width {WIDTH}   ·   960 starting scenes   ·   {n:,} new rollouts per scene at each checkpoint",
        size=13,
        color=MUTED,
    )
    transform, cmap, ticks, _ = color_scale()
    for j, title in enumerate(
        ("Expert demonstrations", "10,000 updates", "100,000 updates", "1,000,000 updates")
    ):
        x = 0.16 + j * 0.211
        fig.text(x + 0.088, 0.808, title, size=11, weight="bold", ha="center")
        if j == 0:
            direction = np.full((len(PURPLE), len(PLUNGER)), target)
            success = np.ones_like(direction)
            captions = ("Training quota", "Successful demonstrations")
        else:
            left, right, fail = np.moveaxis(a[j - 1], -1, 0)
            good = right + left
            direction = proportion(right, good)
            success = good / n
            captions = (
                f"{100 * right.sum() / good.sum():.3f}% right, pooled",
                f"{100 * good.sum() / (good.sum() + fail.sum()):.2f}% successful",
            )
        for k, (bottom, field, palette) in enumerate(
            ((0.54, transform(direction), cmap), (0.258, success, SUCCESS))
        ):
            panel(
                fig,
                [x, bottom, 0.177, 0.215],
                field,
                PURPLE,
                PLUNGER,
                palette,
                xticks=k == 1,
                yticks=j == 0,
            )
            fig.text(x + 0.088, bottom + 0.231, captions[k], size=9.3, ha="center", color=MUTED)
    fig.text(0.034, 0.65, "Right among\nsuccesses", size=12, weight="bold", va="center")
    fig.text(0.034, 0.363, "Placement\nsuccess", size=12, weight="bold", va="center")
    fig.text(
        0.107,
        0.502,
        "Plunger starting position",
        size=9,
        ha="center",
        rotation=90,
        va="center",
        color=MUTED,
    )
    fig.text(0.563, 0.203, "Purple-box starting position", ha="center", size=10)
    colorbar(fig, 0.07, 0.45, cmap, ticks, "Right among successes · nonlinear scale")
    colorbar(
        fig,
        0.62,
        0.32,
        SUCCESS,
        [(0, "0%"), (0.5, "50%"), (0.75, "75%"), (1, "100%")],
        "Placement success · linear scale",
    )
    fig.text(
        0.035,
        0.055,
        "Gray marks excluded purple positions. Dark slate marks scenes with zero successes. At 100% right, every observed success went right.",
        size=9,
        color=MUTED,
    )
    return fig


def main():
    data, targets = collect()
    out = DEST / "results"
    out.mkdir(exist_ok=True)
    packed = out / "scene-counts.npz"
    np.savez_compressed(
        packed,
        counts=data,
        outcomes=["left", "right", "failed"],
        patterns=list(N),
        target_right=targets,
        attempts_per_scene=list(N.values()),
        updates=STEPS,
        width=WIDTH,
        purple=PURPLE,
        plunger=PLUNGER,
    )
    pdf_file = out / "right-biased-policies.pdf"
    files = [pdf_file, packed]
    plt.rcParams.update({"pdf.fonttype": 42, "image.composite_image": False})
    with PdfPages(pdf_file) as pdf:
        for a, target, (pattern, n) in zip(data, targets, N.items(), strict=True):
            fig = figure(a, target, n)
            path = out / f"{pattern}.png"
            fig.savefig(path, dpi=175)
            pdf.savefig(fig)
            plt.close(fig)
            files.append(path)
    summary = out / "checkpoints.csv"
    with summary.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "pattern",
                "width",
                "updates",
                "attempts_per_scene",
                "left",
                "right",
                "failed",
                "pooled_right_given_success",
                "success",
                "min_scene_right_given_success",
                "median_scene_right_given_success",
                "scenes_with_left",
                "scenes_with_zero_success",
            ]
        )
        for i, (pattern, n) in enumerate(N.items()):
            for step, a in zip(STEPS, data[i], strict=True):
                left, right, fail = a.sum(axis=(0, 1)).tolist()
                good = a[..., 0] + a[..., 1]
                per_scene = proportion(a[..., 1], good)
                writer.writerow(
                    [
                        pattern,
                        WIDTH,
                        step,
                        n,
                        left,
                        right,
                        fail,
                        right / (left + right),
                        (left + right) / (left + right + fail),
                        np.nanmin(per_scene),
                        np.nanmedian(per_scene),
                        int((a[..., 0] > 0).sum()),
                        int((good == 0).sum()),
                    ]
                )
    files.append(summary)
    record(
        out / "complete.json",
        dict(
            scenes=len(PURPLE) * len(PLUNGER),
            checkpoints=9,
            attempts=int(data.sum()),
            files={path.name: digest(path) for path in files},
        ),
    )


if __name__ == "__main__":
    main()
