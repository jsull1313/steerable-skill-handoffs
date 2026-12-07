"""Generate exact expert episode quotas and heatmaps for the proposed coverage experiments."""

import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.patches import Rectangle

from plunger_bc.distributions import candidate_maps
from plunger_bc.plots.patterns import DIRECTION, GAP, INK, MUTED, UNDEFINED

ROOT = Path(__file__).resolve().parents[2]
DEST = ROOT / "figures" / "steerability" / "coverage-design"
GRID = json.loads((ROOT / "outputs/dense-grid/final-snapshot/design.json").read_text())
X, Y = np.asarray(GRID["purple"]), np.asarray(GRID["plunger"])
SHAPE = (len(X), len(Y))
TOTAL = 1000


@dataclass
class Pattern:
    title: str
    caption: str
    right: np.ndarray
    left: np.ndarray

    def share(self):
        n = self.right + self.left
        return np.divide(self.right, n, out=np.full(SHAPE, np.nan), where=n > 0)


def make_design():
    patterns = {}
    fair = np.full(SHAPE, 500, np.int16)

    def add(key, title, caption, right, empty=None):
        retained_right = np.asarray(right, dtype=np.int16).copy()
        retained_left = TOTAL - retained_right
        if empty is not None:
            retained_right[empty] = retained_left[empty] = 0
        patterns[key] = Pattern(title, caption, retained_right, retained_left)

    # Stable ranks let the same cells carry the same relative bias across all three banks.
    rng = np.random.default_rng(20261206)
    ranks = rng.permutation(fair.size).reshape(SHAPE)
    half = fair.size // 2

    def ranked(low):
        return np.r_[low, TOTAL - low[::-1]][ranks]

    moderate = ranked(np.rint(np.linspace(250, 500, half)).astype(int))
    tail = 192
    low = np.r_[np.ones(tail, int), np.rint(np.linspace(2, 500, half - tail)).astype(int)]
    strong = ranked(low)
    noisy = strong.copy()
    noisy[strong == 1] = 0
    noisy[strong == 999] = TOTAL
    add("moderate", "Moderate variation", "25–75% right at each start", moderate)
    add("strong", "Extreme variation", "0.1–99.9% right, with both sides at every start", strong)
    add(
        "noisy-gaps",
        "Extreme variation with missing sides",
        "Only 384 starts change, each by one demonstration",
        noisy,
    )

    # Four equally represented directions/locations. Each geometry alters 18 cells per side.
    square = np.zeros(SHAPE, int)
    horizontal = np.zeros_like(square)
    vertical = np.zeros_like(square)
    for cx, cy, sign in [(13, 15, -1), (16, 48, 1), (43, 15, 1), (46, 48, -1)]:
        square[cx - 1 : cx + 2, cy - 1 : cy + 2] = sign
    for cx, cy in [(6, 9), (17, 19), (24, 25), (8, 38), (18, 52), (25, 57)]:
        for x, sign in [(cx, -1 if cy < 32 else 1), (cx + 30, 1 if cy < 32 else -1)]:
            horizontal[x - 1 : x + 2, cy] = sign
            vertical[x, cy - 1 : cy + 2] = sign

    isolated = np.zeros_like(square)
    # Keep the withheld overlays disjoint from the one-sided strips in the crossed conditions.
    for band in (0, 1):
        eligible = [
            (x, y)
            for x in range(30 * band + 2, 30 * band + 28)
            for y in range(2, 62)
            if horizontal[x, y] == 0 and square[x, y] == 0
        ]
        chosen = []
        for idx in rng.permutation(len(eligible)):
            x, y = eligible[idx]
            if all(max(abs(x - u), abs(y - v)) >= 5 for u, v in chosen):
                chosen.append((x, y))
                if len(chosen) == 18:
                    break
        assert len(chosen) == 18
        for i, (x, y) in enumerate(chosen):
            isolated[x, y] = 1 if i % 2 else -1
    for key, title, caption, mask in [
        ("single-side", "Isolated one-sided starts", "36 single cells, spaced apart", isolated),
        (
            "horizontal-three",
            "Horizontal runs of three",
            "12 runs along the purple-box axis",
            horizontal,
        ),
        ("vertical-three", "Vertical runs of three", "12 runs along the plunger axis", vertical),
        (
            "square-three",
            "3 × 3 patches",
            "Four patches, with both directions in each feasible band",
            square,
        ),
    ]:
        assert np.count_nonzero(mask == -1) == np.count_nonzero(mask == 1) == 18
        add(key, title, caption, fair + 500 * mask)
    assert not np.any((horizontal != 0) & (square != 0))

    regions = fair.copy()
    regions[6:24, 16:48] = 0
    regions[36:54, 16:48] = TOTAL
    add(
        "without-islands",
        "Regions without islands",
        "Two 18 × 32 regions each demonstrate only one side",
        regions,
    )
    islands = [(x, y) for x, y in [(10, 23), (20, 26), (12, 39), (18, 42)]]
    islands += [(x + 30, y) for x, y in islands]
    with_islands = regions.copy()
    for x, y in islands:
        with_islands[x, y] = 10 if regions[x, y] == 0 else 990
    add(
        "with-islands",
        "The same regions with islands",
        "Four island starts per region, with 10 rare demos each",
        with_islands,
    )

    col, row = np.indices(SHAPE)
    archive_random = candidate_maps(X, Y, tile=(6, 8))[-1][2].T.astype(int)
    add(
        "one-side-random",
        "Random assignment",
        "A fixed shuffle of 1,920 left and 1,920 right cells",
        TOTAL * archive_random,
    )
    add(
        "one-side-fine",
        "Single-cell checkerboard",
        "One step along either axis flips the available side",
        TOTAL * ((col + row) % 2),
    )
    add(
        "one-side-coarse",
        "8 × 8 checkerboard",
        "Tiles restart in each band and clip at its edge",
        TOTAL * ((col % 30 // 8 + row // 8) % 2),
    )
    add(
        "one-side-split",
        "Split at the plunger midpoint",
        "Starts touch across the boundary at plunger position 0",
        TOTAL * (row >= 32),
    )

    for key, title, caption, bg, mask in [
        (
            "empty-isolated",
            "Isolated empty starts",
            "36 empty cells on an otherwise 50/50 grid",
            fair,
            isolated,
        ),
        (
            "empty-square",
            "Empty 3 × 3 patches",
            "Four empty patches on an otherwise 50/50 grid",
            fair,
            square,
        ),
        (
            "strips-empty-isolated",
            "One-sided runs and isolated empty starts",
            "The same 36 empty cells, plus 12 one-sided runs",
            patterns["horizontal-three"].right,
            isolated,
        ),
        (
            "strips-empty-square",
            "One-sided runs and empty patches",
            "The same four empty patches, plus 12 one-sided runs",
            patterns["horizontal-three"].right,
            square,
        ),
    ]:
        add(key, title, caption, bg, mask != 0)
    return patterns, islands


def header(title, description):
    fig = plt.figure(figsize=(10.6, 8.7), facecolor="white")
    fig.text(0.076, 0.958, title, fontsize=23, weight="bold", color=INK, va="top")
    fig.text(0.078, 0.906, description, fontsize=11.2, color=MUTED, va="top")
    cb = fig.colorbar(
        ScalarMappable(cmap=DIRECTION, norm=plt.Normalize(0, 1)),
        cax=fig.add_axes([0.082, 0.835, 0.402, 0.013]),
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    cb.ax.set_xticklabels(["100% left", "50/50", "100% right"])
    cb.ax.tick_params(length=0, pad=3, labelsize=9, colors=MUTED)
    cb.outline.set_visible(False)
    for x, color, label in [
        (0.558, GAP, "Infeasible position"),
        (0.775, UNDEFINED, "No demonstrations"),
    ]:
        fig.add_artist(Rectangle((x, 0.831), 0.018, 0.018, transform=fig.transFigure, color=color))
        fig.text(x + 0.024, 0.84, label, fontsize=9.5, color=MUTED, va="center")
    fig.text(
        0.018,
        0.46,
        "Initial plunger position",
        rotation=90,
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )
    fig.text(
        0.519,
        0.064,
        "Initial purple-box position",
        ha="center",
        va="center",
        fontsize=10,
        color=MUTED,
    )
    return fig


def panel(fig, i, field, title, caption, marked=(), zoom=None):
    x0 = (0.081, 0.551)[i % 2]
    y0 = (0.513, 0.139)[i // 2]
    height = 0.218
    fig.text(x0, y0 + height + 0.047, title, fontsize=13.2, color=INK, weight="bold", va="bottom")
    fig.text(x0, y0 + height + 0.019, caption, fontsize=9.3, color=MUTED, va="bottom")
    ax = fig.add_axes([x0, y0, 0.399, height], facecolor=GAP)
    dx, dy = (X[1] - X[0]) / 2, (Y[1] - Y[0]) / 2
    for inds in [np.flatnonzero(X < 0), np.flatnonzero(X > 0)]:
        ax.imshow(
            field[inds].T,
            extent=(X[inds[0]] - dx, X[inds[-1]] + dx, Y[0] - dy, Y[-1] + dy),
            origin="lower",
            aspect="auto",
            cmap=DIRECTION,
            vmin=0,
            vmax=1,
            interpolation="nearest",
        )
    if marked:
        px, py = np.array(marked).T
        ax.scatter(
            X[px],
            Y[py],
            s=25 if zoom is None else 59,
            marker="o",
            facecolors="none",
            edgecolors="white",
            linewidths=1.7,
        )
        ax.scatter(
            X[px],
            Y[py],
            s=33 if zoom is None else 77,
            marker="o",
            facecolors="none",
            edgecolors=INK,
            linewidths=0.75,
        )
    if zoom:
        start, stop = zoom
        ax.set(xlim=(X[start] - dx, X[stop] + dx), ylim=(Y[16] - dy, Y[47] + dy))
        ax.set_xticks(X[[start, stop]], [f"{v:.2f}" for v in X[[start, stop]]])
        ax.set_yticks(Y[[16, 47]], [f"{v:.2f}" for v in Y[[16, 47]]])
    else:
        ax.set_xlim(X[0] - dx, X[-1] + dx)
        ax.set_xticks([X[0], 0, X[-1]], ["−0.95", "0", "+0.95"])
        ax.set_yticks([Y[0], 0, Y[-1]], ["−0.93", "0", "+0.93"])
    ax.tick_params(axis="both", labelsize=8, length=2, pad=3, colors=MUTED)
    for spine in ax.spines.values():
        spine.set_color("#858e95")
        spine.set_linewidth(0.55)


def render(patterns, islands, dest):
    pages = [
        (
            "uneven",
            "Uneven demonstration frequencies",
            "The same randomized ordering of starts is used in all three training distributions.",
            ["moderate", "strong", "noisy-gaps", "changed-support"],
            "The 384 altered starts are split equally between left-only and right-only.",
        ),
        (
            "local-gaps",
            "Gaps in one placement direction",
            "Each pattern has 18 left-only and 18 right-only starts. The other 3,804 starts are 50/50.",
            ["single-side", "horizontal-three", "vertical-three", "square-three"],
            "The horizontal and vertical runs share their 12 center cells.",
        ),
        (
            "islands",
            "Rare demonstrations inside one-sided regions",
            "The two training banks differ at eight starts. Rings identify the islands in the second bank.",
            ["without-islands", "with-islands", "left-zoom", "right-zoom"],
            "Each island replaces 10 of 1,000 majority-side demos. All starts outside the two regions stay 50/50.",
        ),
        (
            "one-sided",
            "One demonstrated outcome at every start",
            "Each pattern has 1,920 left-only starts and 1,920 right-only starts.",
            ["one-side-random", "one-side-fine", "one-side-coarse", "one-side-split"],
            "The midpoint split uses the plunger axis so feasible starts on opposite sides meet at the boundary.",
        ),
        (
            "empty-starts",
            "Starting states with no demonstrations",
            "Each map withholds 36 starts. Every other feasible start retains 1,000 demonstrations.",
            ["empty-isolated", "empty-square", "strips-empty-isolated", "strips-empty-square"],
            "Columns reuse the same withheld starts. The lower row adds one-sided runs at separate locations.",
        ),
    ]
    with PdfPages(
        dest / "expert-start-heatmaps.pdf",
        metadata={"Title": "Proposed expert starting-state distributions"},
    ) as pdf:
        for slug, title, desc, keys, footer in pages:
            fig = header(title, desc)
            for i, key in enumerate(keys):
                if key == "changed-support":
                    r = patterns["noisy-gaps"].right
                    field = np.where(r == 0, 0.0, np.where(r == 1000, 1.0, 0.5))
                    panel(
                        fig,
                        i,
                        field,
                        "Where the last example disappears",
                        "Support mask only · neutral cells still demonstrate both sides",
                    )
                elif key in ("left-zoom", "right-zoom"):
                    left = key == "left-zoom"
                    panel(
                        fig,
                        i,
                        patterns["with-islands"].share(),
                        "Left-only region, enlarged" if left else "Right-only region, enlarged",
                        "Ringed starts have 1% right demonstrations"
                        if left
                        else "Ringed starts have 1% left demonstrations",
                        islands,
                        (6, 23) if left else (36, 53),
                    )
                else:
                    p = patterns[key]
                    panel(
                        fig,
                        i,
                        p.share(),
                        p.title,
                        p.caption,
                        islands if key == "with-islands" else (),
                    )
            fig.text(0.082, 0.019, footer, color=MUTED, fontsize=9)
            fig.savefig(dest / f"{slug}.png", dpi=180)
            pdf.savefig(fig, dpi=200)
            plt.close(fig)


def main():
    patterns, islands = make_design()
    DEST.mkdir(parents=True, exist_ok=True)
    summary = {}
    for key, p in patterns.items():
        total = p.right + p.left
        assert (
            p.right.shape == p.left.shape == SHAPE and (p.right >= 0).all() and (p.left >= 0).all()
        )
        assert np.isin(total, [0, TOTAL]).all() and p.right.sum() == p.left.sum()
        observed = total > 0
        summary[key] = dict(
            title=p.title,
            design=p.caption,
            right_demos=int(p.right.sum()),
            left_demos=int(p.left.sum()),
            both=int(((p.right > 0) & (p.left > 0)).sum()),
            left_only=int(((p.right == 0) & observed).sum()),
            right_only=int(((p.left == 0) & observed).sum()),
            empty=int((~observed).sum()),
        )
    np.savez_compressed(
        DEST / "expert-counts.npz",
        names=np.array(list(patterns)),
        purple=X,
        plunger=Y,
        axis_order=np.array(["pattern", "purple", "plunger"]),
        right=np.stack([p.right for p in patterns.values()]),
        left=np.stack([p.left for p in patterns.values()]),
    )
    (DEST / "pattern-summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    render(patterns, islands, DEST)


if __name__ == "__main__":
    main()
