"""Generate the success-only expert atlas. Run with the repository Python."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED
from studies.handoff_steering.expert_roster import NOISE_SCALES, NOISE_SEED, noise_probability

HERE = Path("experiments/continuous-designs")
BANDS = ((-0.95, -0.32), (0.32, 0.95))
GROUPS = (
    ("Constant rightward probability", (1, 2, 17)),
    ("Task and coordinate preferences", (3, 4, 5, 13)),
    ("Locally missing directions", (10, 11, 12, 16)),
    ("Smooth noise across spatial scales", (18, 19, 20, 21)),
)
NOISE_FIELDS = {
    18: (
        "Fine speckles A",
        "noise-fine",
        NOISE_SEED,
        "Tests small, irregular changes across nearby starts.",
    ),
    19: (
        "Small patches B",
        "noise-small",
        NOISE_SEED + 1,
        "The finest of the three maps built from noise realization B.",
    ),
    20: (
        "Medium hills B",
        "noise-medium",
        NOISE_SEED + 1,
        "Intermediate smoothing on the same underlying noise as #19.",
    ),
    21: (
        "Broad hills B",
        "noise-broad",
        NOISE_SEED + 1,
        "The broadest preferences on the same underlying noise as #19 and #20.",
    ),
}
# IDs refer to the original atlas and remain stable when the roster changes.
DESIGNS = {
    1: (
        "Fair expert",
        r"$q=0.5$ everywhere.",
        "Measures the clone's error on the target distribution itself.",
    ),
    2: ("90% right", r"$q=0.9$ everywhere.", "The rare direction still appears at every layout."),
    17: (
        "99% right",
        r"$q=0.99$ everywhere.",
        "Only one in 100 demonstrations is left on average.",
    ),
    3: (
        "90% B-compatible",
        r"$q=0.9$ when blue is left, and elsewhere $q=0.1$.",
        "Same local odds as #2 with perfectly balanced pooled left/right counts.",
    ),
    4: (
        "B specialist",
        r"$q=1$ when blue is left, and elsewhere $q=0$.",
        "Removes the alternative route at every individual start.",
    ),
    5: ("Claw ramp", r"$q=0.5+0.4\sin(\pi v/2)$.", "A smooth bias driven by claw position alone."),
    10: (
        "Right-only pocket",
        r"Inside $P$, $q=1$, and elsewhere $q=0.5$.",
        "The left motion is absent from a single region covering one eighth of starts.",
    ),
    11: (
        "Fragmented pockets",
        r"$q=1$ in the center quarter of each left-band tile ($4\times4$ grid), and elsewhere $q=0.5$.",
        "Same affected area as #10, split among smaller pockets.",
    ),
    12: (
        "Opposed pockets",
        r"In $H$, $q=1$ in the left band and $q=0$ in the right. Elsewhere $q=0.5$.",
        "Same one-sided area as #10, but opposite missing directions cancel globally.",
    ),
    13: (
        "One diagonal wave",
        r"$q=0.5+0.4\sin(\pi(u+v))$.",
        "Adds joint dependence on both positions while keeping both routes available.",
    ),
    16: (
        "Fine checkerboard",
        r"Split each band into $16\times16$ equal cells. Set $q=(i+j)\ \mathrm{mod}\ 2$.",
        "Tests whether apparent fairness comes from smoothing over fine cells.",
    ),
}
for idx, (name, scale, seed, purpose) in NOISE_FIELDS.items():
    DESIGNS[idx] = (
        name,
        f"Gaussian smoothing width {NOISE_SCALES[scale]:.3f}, seed {seed}.",
        purpose,
    )


def right_probability(candidate, blue, claw):
    """Return P(right | layout) on the valid reset bands, all with P(clear | layout) equal to one."""
    blue, claw = np.broadcast_arrays(blue, claw)
    if candidate in NOISE_FIELDS:
        _, scale, seed, _ = NOISE_FIELDS[candidate]
        return noise_probability(scale, blue, claw, seed)
    u = (np.abs(blue) - 0.635) / 0.315
    v = claw / 0.93
    if candidate in (1, 2, 17):
        return np.full(blue.shape, {1: 0.5, 2: 0.9, 17: 0.99}[candidate])
    if candidate == 3:
        return np.where(blue < 0, 0.9, 0.1)
    if candidate == 4:
        return (blue < 0).astype(float)
    if candidate == 5:
        return 0.5 + 0.4 * np.sin(np.pi * v / 2)
    if candidate == 10:
        pocket = (blue < 0) & (np.abs(u) < 0.5) & (np.abs(v) < 0.5)
        return np.where(pocket, 1.0, 0.5)
    if candidate == 11:
        tile_u, tile_v = (2 * (u + 1)) % 1, (2 * (v + 1)) % 1
        pocket = (blue < 0) & (np.abs(tile_u - 0.5) < 0.25) & (np.abs(tile_v - 0.5) < 0.25)
        return np.where(pocket, 1.0, 0.5)
    if candidate == 12:
        pocket = (np.abs(u) < 0.25) & (np.abs(v) < 0.5)
        return np.where(pocket, blue < 0, 0.5)
    if candidate == 13:
        return 0.5 + 0.4 * np.sin(np.pi * (u + v))
    if candidate == 16:
        i = np.clip(np.floor(16 * (u + 1) / 2), 0, 15)
        j = np.clip(np.floor(16 * (v + 1) / 2), 0, 15)
        return (i + j) % 2
    raise ValueError(f"Unknown expert {candidate}")


def atlas():
    fig = plt.figure(figsize=(10.6, 10.5))
    fig.text(0.07, 0.948, "Fifteen successful claw experts", fontsize=23, weight="bold")
    fig.text(
        0.07, 0.913, "Uniform starts on both valid bands. Every trajectory clears red.", fontsize=12
    )
    lefts = (0.07, 0.307, 0.544, 0.781)
    tops = (0.850, 0.656, 0.462, 0.268)
    centers = (np.arange(400) + 0.5) / 400
    c = 0.93 * (2 * centers[:, None] - 1)
    scores = {}
    for row, (top, (group, ids)) in enumerate(zip(tops, GROUPS, strict=True)):
        fig.text(0.07, top + 0.013, group, fontsize=12.3, weight="bold", color=MUTED)
        for col, idx in enumerate(ids):
            ax = fig.add_axes([lefts[col], top - 0.133, 0.196, 0.103], facecolor=GAP)
            ax.set_title(f"{idx:02d}  {DESIGNS[idx][0]}", loc="left", fontsize=10.4, pad=5)
            bands = []
            for low, high in BANDS:
                q = right_probability(idx, low + (high - low) * centers, c)
                bands.append(q)
                ax.imshow(
                    q,
                    extent=(low, high, -0.93, 0.93),
                    origin="lower",
                    aspect="auto",
                    interpolation="nearest",
                    cmap=DIRECTION,
                    vmin=0,
                    vmax=1,
                )
            ax.set(
                xlim=(-0.95, 0.95),
                ylim=(-0.93, 0.93),
                xticks=[-0.95, -0.32, 0.32, 0.95] if row == len(GROUPS) - 1 else [],
                yticks=[-0.93, 0, 0.93] if col == 0 else [],
            )
            ax.tick_params(labelsize=8, colors=MUTED, length=2, pad=2)
            ax.spines[:].set(color=MUTED, linewidth=0.6)
            q = np.stack(bands)
            scores[idx] = (q.mean(), 1 - 0.5 * np.mean(q**4 + (1 - q) ** 4))
    fig.text(0.009, 0.495, "Initial claw position", rotation=90, va="center", fontsize=10)
    fig.text(0.525, 0.097, "Initial blue-block position", ha="center", fontsize=10)
    fig.text(0.07, 0.046, "Probability of clearing right", fontsize=10.2, weight="bold")
    ax = fig.add_axes([0.287, 0.046, 0.37, 0.012])
    bar = fig.colorbar(
        ScalarMappable(norm=Normalize(0, 1), cmap=DIRECTION),
        cax=ax,
        orientation="horizontal",
        ticks=[0, 0.5, 1],
    )
    bar.ax.set_xticklabels(["0% (left)", "50/50", "100% (right)"])
    bar.ax.tick_params(labelsize=8.5, length=2, pad=3)
    bar.outline.set_linewidth(0.5)
    fig.add_artist(
        Rectangle((0.716, 0.044), 0.019, 0.017, facecolor=GAP, transform=fig.transFigure)
    )
    fig.text(0.744, 0.046, "Excluded starts", fontsize=10)
    return fig, scores


def definitions(scores):
    fig = plt.figure(figsize=(10.6, 10.5))
    fig.text(0.055, 0.950, "Expert laws and comparisons", fontsize=23, weight="bold")
    fig.text(
        0.055,
        0.914,
        "Draw blue uniformly on [−0.95, −0.32] ∪ [0.32, 0.95] and claw independently on [−0.93, 0.93].",
        fontsize=10.5,
    )
    fig.text(
        0.055,
        0.888,
        r"For a layout $(b,c)$, use $u=(|b|-0.635)/0.315$ and $v=c/0.93$. Execute one successful right clear with probability $q$, left otherwise.",
        fontsize=10.2,
    )
    fig.text(
        0.055,
        0.860,
        r"$P$ covers $|u|<1/2$, $|v|<1/2$ in the left band. $H$ covers $|u|<1/4$, $|v|<1/2$ in both bands. Cell indices start at $u=v=-1$.",
        fontsize=10.2,
    )
    for x, label in [
        (0.055, "Expert"),
        (0.29, "Rightward probability and purpose"),
        (0.874, "Pooled right"),
        (0.957, r"$J_4$"),
    ]:
        fig.text(x, 0.818, label, fontsize=9.6, weight="bold", ha="right" if x > 0.8 else "left")
    for i, (idx, (pooled, j4)) in enumerate(scores.items()):
        name, rule, purpose = DESIGNS[idx]
        y = 0.780 - i * 0.048
        if idx in {ids[0] for _, ids in GROUPS}:
            fig.add_artist(
                Line2D(
                    [0.055, 0.957],
                    [y + 0.023] * 2,
                    transform=fig.transFigure,
                    color="#a5aeb6",
                    linewidth=0.7,
                )
            )
        fig.text(0.055, y, f"{idx:02d}   {name}", fontsize=9.6, weight="bold")
        fig.text(0.29, y + 0.002, rule, fontsize=8.8)
        fig.text(0.29, y - 0.015, purpose, fontsize=8.6, color=MUTED)
        pooled_label = f"{100 * pooled:.3f}".rstrip("0").rstrip(".") + "%"
        fig.text(0.874, y, pooled_label, ha="right", fontsize=9.5)
        fig.text(0.957, y, f"{j4:.2%}", ha="right", fontsize=9.5)
    fig.text(
        0.055,
        0.046,
        r"$J_4$ is the expert's four-candidate availability for equally likely B/C requests. Both columns average over uniform valid starts.",
        fontsize=9.3,
    )
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"pdf.fonttype": 42, "text.color": INK, "axes.titlecolor": INK})
    chart, values = atlas()
    key = definitions(values)
    HERE.mkdir(parents=True, exist_ok=True)
    with PdfPages(HERE / "successful-experts.pdf") as pdf:
        pdf.savefig(chart, dpi=240)
        pdf.savefig(key)
    chart.savefig(HERE / "successful-experts.png", dpi=150)
    plt.close("all")
