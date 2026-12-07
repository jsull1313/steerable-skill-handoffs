"""Summarize placement reliability for the OSCAR constant-50 behavior clones."""

import csv
import hashlib
import io
import json
import tarfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from constant_splits import COLORS, DEST, STYLES
from matplotlib.ticker import NullFormatter

OUT = DEST / "success-50"


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def statistics(o):
    trials = o.shape[-1]
    o = o.reshape(-1, trials)
    counts = (o >= 0).sum(axis=1)
    tail = max(1, int(np.ceil(len(counts) * 0.05)))
    worst = np.sort(counts)[:tail]
    right = (o == 1).sum(axis=1)
    ok = counts >= 2
    q = right[ok] / counts[ok]
    mse = np.mean((q - 0.5) ** 2 - q * (1 - q) / (counts[ok] - 1))
    return dict(
        states=len(counts),
        rolls_per_state=trials,
        successful=int(counts.sum()),
        failed=int(o.size - counts.sum()),
        success=counts.mean() / trials,
        bottom5_n=tail,
        bottom5_mean_success=worst.mean() / trials,
        worst_success=counts.min() / trials,
        worst_success_count=int(counts.min()),
        states_at_minimum=int((counts == counts.min()).sum()),
        zero_success_states=int((counts == 0).sum()),
        below_half_success_states=int((counts < trials / 2).sum()),
        right_given_success=right.sum() / counts.sum(),
        eligible_balance_states=int(ok.sum()),
        raw_balance_rms=np.sqrt(np.mean((q - 0.5) ** 2)),
        corrected_balance_rms=np.sqrt(max(0.0, mse)),
    )


def plot(rows):
    fig, axes = plt.subplots(2, 1, figsize=(11.6, 7.6), sharex=True)
    fig.subplots_adjust(left=0.11, right=0.98, top=0.81, bottom=0.15, hspace=0.24)
    fig.suptitle(
        "Placement success for the 50/50 behavior clones",
        x=0.035,
        y=0.984,
        ha="left",
        size=21,
        weight="bold",
    )
    fig.text(
        0.036,
        0.928,
        "OSCAR sweep  ·  3,840 starts per checkpoint  ·  32 rollouts per start",
        size=12,
        color="#465764",
    )
    for ax, (key, title, ticks) in zip(
        axes,
        [
            ("success", "All starts", [80, 90, 95, 98, 99, 99.5, 99.9, 99.97]),
            (
                "bottom5_mean_success",
                "192 lowest-scoring starts at each checkpoint",
                [20, 50, 75, 90, 95, 98, 99, 99.5],
            ),
        ],
        strict=True,
    ):
        for index, w in enumerate(sorted({r["width"] for r in rows})):
            series = [r for r in rows if r["width"] == w]
            ax.plot(
                [r["updates"] for r in series],
                [100 * (1 - r[key]) for r in series],
                color=COLORS[index],
                ls=STYLES[index],
                lw=1.55,
                marker=".",
                ms=4,
                label=f"Width {w:,}",
            )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.invert_yaxis()
        ax.set_ylabel("Success (%)")
        ax.set_yticks([100 - t for t in ticks], [str(t) for t in ticks])
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_title(title, loc="left", size=12, weight="bold")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.2)
    axes[-1].set_xticks(
        [1000, 5000, 10000, 50000, 100000, 250000, 500000, 1000000],
        ["1k", "5k", "10k", "50k", "100k", "250k", "500k", "1M"],
    )
    axes[-1].set_xlabel("Optimizer updates")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="upper left", bbox_to_anchor=(0.027, 0.911), ncol=5, frameon=False
    )
    fig.text(
        0.037,
        0.027,
        "Higher is better. Vertical spacing is logarithmic in the failure rate to show differences near 100%.\nThe lower panel sorts the observed results separately at each checkpoint. Finite sampling makes this tail look worse than its underlying reliability.",
        size=9,
        color="#465764",
    )
    fig.savefig(OUT / "placement-success.png", dpi=160)
    plt.close(fig)


def run():
    with tarfile.open(DEST / "oscar-rollouts.tar.gz", "r|gz") as t:
        raw = {
            m.name: t.extractfile(m).read()
            for m in t
            if m.isfile() and ("constant-50" in m.name or m.name == "design.json")
        }
    d = json.loads(raw["design.json"])
    rows = []
    for w in d["widths"]:
        for s in d["updates"]:
            key = f"evaluation/constant-50-w{w}/u{s}"
            j = json.loads(raw[key + ".json"])
            blob = raw[key + ".npz"]
            assert hashlib.sha256(blob).hexdigest() == j["data"]
            with np.load(io.BytesIO(blob)) as f:
                o = f["outcomes"]
                assert o.shape == (len(d["purple"]), len(d["plunger"]), d["rollouts"])
                assert (f["target_right"] == 0.5).all() and np.isin(o, [-1, 0, 1]).all()
            z = statistics(o)
            assert (
                z["failed"] == j["failed"]
                and z["success"] == j["success"]
                and z["corrected_balance_rms"] == j["noise_corrected_scene_rmse"]
            )
            rows.append(dict(width=w, updates=s, **z))
    write_rows(OUT / "all-checkpoints.csv", rows)
    plot(rows)
    if (OUT / "fresh-w384-u1000000.npz").is_file():
        checks = []
        for w, s in [(128, 250000), (384, 950000), (384, 1000000)]:
            with np.load(OUT / f"fresh-w{w}-u{s}.npz") as f:
                o = f["outcomes"]
                assert (
                    str(f["checkpoint_sha256"])
                    == json.loads(raw[f"evaluation/constant-50-w{w}/u{s}.json"])["weights"]
                )
                ids = f["ids"]
            with np.load(io.BytesIO(raw[f"evaluation/constant-50-w{w}/u{s}.npz"])) as f:
                original = f["outcomes"].reshape(-1, 32)[ids]
            for source, arr in [("original", original), ("fresh", o)]:
                checks.append(
                    dict(
                        width=w,
                        updates=s,
                        panel="full-grid" if w == 128 else "same-32-selected-at-950k",
                        source=source,
                        **statistics(arr),
                    )
                )
        write_rows(OUT / "independent-confirmation.csv", checks)


if __name__ == "__main__":
    run()
