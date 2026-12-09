"""Summarize paired held-out clearance measurements from radial BC checkpoints."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from plunger_bc.radial_collection import DEFAULT_EXPERTS

LABELS = {
    "uniform": "Uniform",
    "nearest": "Nearest",
    "keep-nearest-open": "Keep nearest open",
    "pooled": "Pooled",
}
COLORS = ("#177595", "#28834d", "#a9541f", "#7e52a0")


def report(root):
    series = {name: [] for name in LABELS}
    reference = None
    for file in root.glob("*.json"):
        data = json.loads(file.read_text())
        expert = (
            file.stem.rsplit("-", 1)[0] if file.stem.rsplit("-", 1)[-1].isdigit() else file.stem
        )
        with np.load(file.with_suffix(".npz")) as bank:
            if reference is None:
                reference = bank["starts"]
            np.testing.assert_array_equal(reference, bank["starts"])
            outcomes = bank["outcomes"]
            assert outcomes.shape == (data["starts"], data["repeats"])
            assert (outcomes >= 0).sum() == data["successful"]
            rates = (outcomes >= 0).mean(axis=1)
        series[expert].append(
            (
                data["updates"],
                rates.mean(),
                rates.std(ddof=1) / np.sqrt(len(rates)),
                data["successful"],
                outcomes.size,
            )
        )
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    with (root / "clearance.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(
            ["expert", "updates", "clearance_rate", "se_across_starts", "successes", "attempts"]
        )
        for expert, color in zip((*DEFAULT_EXPERTS, "pooled"), COLORS, strict=True):
            rows = sorted(series[expert])
            for row in rows:
                writer.writerow([expert, *row])
            steps, rates, se, _, _ = np.array(rows).T
            ax.errorbar(
                steps / 1000,
                rates,
                yerr=se,
                fmt="o-",
                capsize=2,
                lw=2,
                ms=4,
                label=LABELS[expert],
                color=color,
            )
    ax.set(
        xlabel="Training updates (thousands)",
        ylabel="Target clearance",
        ylim=(0, 1.02),
        xticks=steps / 1000,
        title="Held-out clearance during diffusion behavior cloning",
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(axis="y", alpha=0.25)
    ax.legend(ncols=2, loc="lower right")
    fig.savefig(root / "clearance.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root)
