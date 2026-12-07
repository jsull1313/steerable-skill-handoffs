"""Plot common-budget same-start development trajectories, including success."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze import OUT, PPO, REPORT, load

METHODS = [
    ("rarity", "Lucas rarity", "#344b78"),
    ("conditional-entropy", "Outcome entropy", "#c2544c"),
    ("crossfit", "Cross-fit rarity", "#418f83"),
    ("exact", "Eight-draw coverage", "#b98536"),
    ("useful-variance", "Useful variance", "#8960a3"),
]
MODELS = [
    ("purple-side-split-w128-u240000", "Purple-side split"),
    ("wavy-boundary-w384-u240000", "Wavy boundary"),
    ("plunger-ramp-w128-u60000", "Plunger ramp"),
    ("right90-n50-u60000", "90% right demos"),
]
STEPS = [0, 16, 64, 128, 256, 512, 1024, 1536]


def run():
    fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.9), sharex=True, sharey="row")
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.20, top=0.82, hspace=0.18, wspace=0.09)
    fig.suptitle(
        "Learning speed under five outcome rewards and estimators",
        y=0.973,
        x=0.04,
        ha="left",
        fontsize=17,
        fontweight="bold",
    )
    fig.text(
        0.04,
        0.9,
        "Each point uses the same 96 development starts and 16 native trials per start. Full-grid confirmation appears in the report.",
        color="#455363",
    )
    for i, (name, title) in enumerate(MODELS):
        for method, label, color in METHODS:
            variant = method + "-" + PPO + ("-compact1536" if method == "useful-variance" else "")
            d = OUT / "online" / variant / name
            hs = [load(d / f"eval-{k}.json") for k in STEPS if (d / f"eval-{k}.json").is_file()]
            x = [STEPS.index(h["step"]) for h in hs]
            axes[0, i].plot(
                x,
                [h["rmse"] for h in hs],
                marker="o",
                ms=2.7,
                lw=1.6,
                color=color,
                label=label,
                alpha=0.9,
            )
            axes[1, i].plot(
                x, [h["success"] for h in hs], marker="o", ms=2.7, lw=1.6, color=color, alpha=0.9
            )
        axes[0, i].set_title(title, fontsize=10, fontweight="bold")
        axes[0, i].axhline(0.02, color="#333333", lw=0.7, ls=":")
        axes[1, i].axhline(0.99, color="#333333", lw=0.7, ls=":")
        axes[0, i].set_ylim(-0.008, 0.52)
        axes[1, i].set_ylim(0.91, 1.005)
        for ax in axes[:, i]:
            ax.grid(axis="y", alpha=0.15)
            ax.spines[["top", "right"]].set_visible(False)
            ax.tick_params(labelsize=8)
        axes[1, i].set_xticks(
            [0, 2, 4, 6, 7], ["0", "7.7k", "30.7k", "122.9k", "184.3k"], rotation=35, ha="right"
        )
    axes[0, 0].set_ylabel("Within-start RMS bias")
    axes[1, 0].set_ylabel("Native success")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncols=5,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.51, 0.01),
    )
    fig.text(0.5, 0.113, "Native training episodes at measured budgets", ha="center", fontsize=9)
    fig.savefig(REPORT / "ppo-learning-curves.png", dpi=155, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    run()
