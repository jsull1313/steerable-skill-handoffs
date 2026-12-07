"""Verify high-precision outcome counts, plot shared nonlinear right-share maps."""

import csv

import matplotlib.pyplot as plt
import numpy as np
from design import ROOT, SCENES, STEPS, WIDTHS, digest, read, record
from evaluate import DEST, SEED, TILE, N
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from scene_maps import UNDEFINED, draw_page, label


def transform(p):
    # Reserve a fifth of the ramp for 0–50%, then expand diminishing left frequencies.
    p = np.asarray(p)
    tail = np.log((0.5 + 0.0001) / (1 - p + 0.0001)) / np.log((0.5 + 0.0001) / 0.0001)
    return np.where(p <= 0.5, 0.36 * p, 0.18 + 0.82 * tail)


def color_scale():
    anchors = [
        (0, "#24518b"),
        (0.30, "#77adc4"),
        (0.5, "#f5f1df"),
        (0.9, "#f3c872"),
        (0.99, "#e7833c"),
        (0.999, "#ba4039"),
        (1, "#600e34"),
    ]
    cmap = LinearSegmentedColormap.from_list(
        "right_share", [(float(transform(p)), color) for p, color in anchors], N=2048
    )
    cmap.set_bad(UNDEFINED)
    ticks = [
        (float(transform(p)), t)
        for p, t in [
            (0, "0%"),
            (0.5, "50%"),
            (0.9, "90%"),
            (0.99, "99%"),
            (0.999, "99.9%"),
            (1, "100%"),
        ]
    ]
    return transform, cmap, ticks, "Right among successful placements · nonlinear scale"


def load_counts(p, w, u):
    d = DEST / "counts" / f"{p}-w{w}" / f"u{u}"
    receipt = read(d / "complete.json")
    expected = [f"s{i:04}.npz" for i in range(0, len(SCENES), TILE)]
    assert set(expected) == set(receipt["files"]) and (
        receipt["pattern"],
        receipt["width"],
        receipt["updates"],
        receipt["attempts"],
    ) == (p, w, u, N[p])
    sha = read(ROOT / "fits" / f"{p}-w{w}" / f"u{u}.json")["sha256"]
    parts = []
    for i, name in enumerate(expected):
        file = d / name
        assert digest(file) == receipt["files"][name]
        with np.load(file) as z:
            a = z["counts"]
            assert a.shape == (TILE, 3) and a.dtype == np.uint32 and np.all(a.sum(1) == N[p])
            assert int(z["start"]) == i * TILE and int(z["seed"]) == SEED and z["sha"].item() == sha
            parts.append(a)
    return np.concatenate(parts)


def main():
    figdir = DEST / "results"
    figdir.mkdir(exist_ok=True)
    design = read(ROOT / "design.json")
    full_names = design["patterns"]
    quotas = np.load(ROOT / "right_counts.npy")
    design["patterns"] = list(N)
    rows = []
    filenames = []
    scale = color_scale()
    plt.rcParams.update({"pdf.fonttype": 42, "image.composite_image": False})
    pdf_path = figdir / "rare-placement-maps.pdf"
    with PdfPages(pdf_path) as pdf:
        for i, (p, n) in enumerate(N.items()):
            right = np.zeros(
                (len(WIDTHS), len(STEPS), len(design["purple"]), len(design["plunger"])),
                dtype=np.uint16,
            )
            good = np.zeros_like(right)
            keys = set()
            for wi, w in enumerate(WIDTHS):
                for ui, u in enumerate(STEPS):
                    a = load_counts(p, w, u)
                    r = a[:, 1].reshape(right.shape[2:])
                    g = (a[:, 0] + a[:, 1]).reshape(r.shape)
                    right[wi, ui] = r
                    good[wi, ui] = g
                    keys.add(f"evaluation/{p}-w{w}/u{u}.json")
                    rows.append(
                        (p, w, u, n, int(a[:, 0].sum()), int(a[:, 1].sum()), int(a[:, 2].sum()))
                    )
            packed = figdir / f"{p}-counts.npz"
            np.savez_compressed(
                packed,
                right=right,
                successful=good,
                attempts=n,
                widths=WIDTHS,
                updates=STEPS,
                purple=design["purple"],
                plunger=design["plunger"],
            )
            design["rollouts"] = n
            target = quotas[full_names.index(p)].reshape(right.shape[2:]) / design["selected"]
            fig, panels = draw_page(
                DEST,
                design,
                keys,
                f"{100 * target[0, 0]:g}% right demonstrations",
                p,
                target,
                f"{n:,} fresh draws per starting scene",
                i + 1,
                (right, good),
                direction_scale=scale,
            )
            assert panels == 150
            label(
                fig.axes[0],
                21.4,
                0.37,
                "100% = no left placement observed among successes",
                11,
                bold=True,
            )
            label(
                fig.axes[0],
                21.4,
                0.74,
                f"With {n:,} successes and zero left, the one-sided 95% upper bound on left is {100 * (-np.expm1(np.log(0.05) / n)):.3f}%.",
                10,
            )
            pdf.savefig(fig)
            png = figdir / f"{p}.png"
            fig.savefig(png, dpi=144)
            plt.close(fig)
            filenames.extend([packed, png])
    summary = figdir / "checkpoints.csv"
    with summary.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["pattern", "width", "updates", "rollouts_per_scene", "left", "right", "failed"]
        )
        writer.writerows(rows)
    total = sum(sum(row[-3:]) for row in rows)
    assert len(rows) == 450 and total == sum(N.values()) * 150 * len(SCENES)
    record(
        figdir / "complete.json",
        dict(
            checkpoints=len(rows),
            rollouts=total,
            files={f.name: digest(f) for f in [*filenames, pdf_path, summary]},
        ),
    )


if __name__ == "__main__":
    main()
