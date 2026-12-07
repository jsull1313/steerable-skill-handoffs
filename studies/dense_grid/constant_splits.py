"""Summarize finished OSCAR checkpoints for the two constant demonstration splits."""

import csv
import hashlib
import io
import json
import tarfile
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter
from scene_maps import EXTRA_TITLES, draw_page

from plunger_bc.evaluation import scene_metrics

DEST = Path(__file__).resolve().parents[2] / "outputs/dense-grid/constant-splits"
TARGETS = {"constant-50": 0.5, "constant-90": 0.9}
COLORS = ["#235986", "#c06327", "#268273", "#88569e", "#606570"]
STYLES = ["-", "--", "-.", ":", "-"]


def chart(rows):
    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6), sharex=True)
    fig.subplots_adjust(left=0.095, right=0.975, top=0.79, bottom=0.17, hspace=0.22, wspace=0.20)
    fig.suptitle(
        "How closely did the clone reproduce the expert split?",
        x=0.034,
        y=0.98,
        ha="left",
        fontsize=21,
        fontweight="bold",
    )
    fig.text(
        0.036,
        0.913,
        "OSCAR behavior cloning  ·  3,840 starting states  ·  32 rollouts per state and checkpoint",
        color="#405362",
        fontsize=11,
    )
    for j, (name, target) in enumerate(TARGETS.items()):
        axes[0, j].set_title(
            f"{target:.0%} right at every expert start", fontsize=13, weight="bold", pad=10
        )
        axes[0, j].axhline(100 * target, color="#303437", lw=1, alpha=0.65)
        for i, w in enumerate(sorted({r["width"] for r in rows})):
            rr = [r for r in rows if r["distribution"] == name and r["width"] == w]
            x = [r["updates"] for r in rr]
            for ax, key in zip(
                axes[:, j], ("right_given_success", "noise_corrected_scene_rmse"), strict=True
            ):
                ax.plot(
                    x,
                    [100 * r[key] for r in rr],
                    color=COLORS[i],
                    ls=STYLES[i],
                    lw=1.4,
                    marker=".",
                    ms=3.4,
                    label=f"Width {w:,}",
                )
        for ax in axes[:, j]:
            ax.grid(axis="y", alpha=0.18)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xscale("log")
            ax.set_xlim(920, 1.08e6)
            ax.set_xticks(
                [1e3, 5e3, 1e4, 5e4, 1e5, 5e5, 1e6],
                ["1k", "5k", "10k", "50k", "100k", "500k", "1M"],
            )
            ax.xaxis.set_minor_formatter(NullFormatter())
        axes[1, j].set_ylim(bottom=0)
        axes[1, j].set_xlabel("Optimizer updates")
    axes[0, 0].set_ylabel("Right among successes (%)")
    axes[1, 0].set_ylabel("Per-start RMS error\n(percentage points)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.044), ncol=5, frameon=False
    )
    fig.text(
        0.036,
        0.017,
        "Horizontal rules mark the expert right share. RMS error weights eligible starts equally and corrects for finite rollout noise. Each width has one training run per target.",
        fontsize=9,
        color="#405362",
    )
    fig.savefig(DEST / "learning-curves.png", dpi=165)
    plt.close(fig)


def run():
    with tarfile.open(DEST / "oscar-rollouts.tar.gz", "r|gz") as t:
        files = {m.name: t.extractfile(m).read() for m in t if m.isfile()}
    d = json.loads(files["design.json"])
    quotas = np.load(io.BytesIO(files["right_counts.npy"]))
    assert hashlib.sha256(quotas.tobytes()).hexdigest() == d["quotas_sha256"]
    rows = []
    for name, t in TARGETS.items():
        target = (
            quotas[d["patterns"].index(name)].reshape(len(d["purple"]), len(d["plunger"]))
            / d["selected"]
        )
        assert np.all(target == t)
        shape = (len(d["widths"]), len(d["updates"]), *target.shape)
        packed_right = np.empty(shape, dtype=np.uint8)
        packed_good = np.empty_like(packed_right)
        keys = set()
        for i, w in enumerate(d["widths"]):
            fit = f"{name}-w{w}"
            done = json.loads(files[f"evaluation/{fit}/complete.json"])
            trained = json.loads(files[f"fits/{fit}/complete.json"])
            assert done["count"] == len(d["updates"]) and trained["updates"] == d["updates"][-1]
            assert done["signature"] == trained["signature"]
            for j, s in enumerate(d["updates"]):
                key = f"evaluation/{fit}/u{s}"
                keys.add(key + ".json")
                receipt = json.loads(files[key + ".json"])
                weights = json.loads(files[f"fits/{fit}/u{s}.json"])
                raw = files[key + ".npz"]
                assert receipt["data"] == hashlib.sha256(raw).hexdigest()
                assert (
                    weights["sha256"] == receipt["weights"]
                    and weights["signature"] == done["signature"]
                )
                assert (receipt["pattern"], receipt["width"], receipt["updates"]) == (name, w, s)
                with np.load(io.BytesIO(raw)) as a:
                    o = a["outcomes"]
                    np.testing.assert_array_equal(a["target_right"], target)
                    np.testing.assert_array_equal(a["purple"], d["purple"])
                    np.testing.assert_array_equal(a["plunger"], d["plunger"])
                assert (
                    o.shape == (*target.shape, d["rollouts"])
                    and o.size == receipt["trials"]
                    and np.isin(o, [-1, 0, 1]).all()
                )
                counts = {
                    k: int((o == code).sum())
                    for k, code in [("left", 0), ("right", 1), ("failed", -1)]
                }
                m = scene_metrics(o, target)
                assert all(receipt[k] == v for k, v in {**m, **counts}.items())
                good = (o >= 0).sum(-1)
                right = (o == 1).sum(-1)
                packed_good[i, j], packed_right[i, j] = good, right
                ok = good >= 2
                q = right[ok] / good[ok]
                var = q * (1 - q)
                signed_mse = ((q - t) ** 2 - var / (good[ok] - 1)).mean()
                rows.append(
                    dict(
                        distribution=name,
                        width=w,
                        updates=s,
                        target_right=t,
                        trials=o.size,
                        **counts,
                        **m,
                        mean_scene_right=q.mean(),
                        signed_corrected_scene_mse=signed_mse,
                        mean_empirical_useful_variance=var.mean(),
                        mean_corrected_useful_variance=(var * good[ok] / (good[ok] - 1)).mean(),
                        outcome_sha256=receipt["data"],
                        checkpoint_sha256=receipt["weights"],
                    )
                )
        time = max(json.loads(files[k])["at"] for k in keys)
        timestamp = datetime.fromtimestamp(time, ZoneInfo("America/New_York")).strftime(
            "Last evaluation  ·  %b %d, %I:%M %p %Z"
        )
        fig, count = draw_page(
            DEST,
            d,
            keys,
            EXTRA_TITLES[name],
            name,
            target,
            timestamp,
            d["patterns"].index(name) + 1,
            (packed_right, packed_good),
        )
        assert count == shape[0] * shape[1]
        fig.savefig(DEST / (name + ".png"), dpi=144)
        plt.close(fig)
    with (DEST / "checkpoints.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    chart(rows)
    print(f"{len(rows)} verified checkpoints; {sum(r['trials'] for r in rows):,} rollouts")


if __name__ == "__main__":
    run()
