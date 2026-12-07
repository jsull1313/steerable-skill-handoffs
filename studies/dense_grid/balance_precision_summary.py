"""Fixed-grid Monte Carlo uncertainty and scene maps for high-repeat evaluation."""

import numpy as np
from balance_precision import BLOCK_SIZE, BLOCKS, RUN
from design import X, Y, record
from success_confirm import DEST


def squared_imbalance(right, total):
    # Under a binomial law, R * (n - R) / (n * (n - 1)) estimates p * (1 - p).
    left = total - right
    return 0.25 - right * left / (total * (total - 1))


def statistics(outcomes):
    right = (outcomes == 1).sum(axis=1).astype(float)
    total = (outcomes >= 0).sum(axis=1).astype(float)
    assert np.all(total >= 4)
    left = total - right
    count_states = len(total)
    probabilities = right / total
    theta = squared_imbalance(right, total).mean()
    # Exact conditional sampling variance of the unbiased quadratic estimate at a start:
    # 4 (p - 1/2)^2 q / n + 2 q^2 / [n (n - 1)], with q = p (1 - p).
    # Use unbiased factorial-moment estimates of q and q^2 for this variance.
    q = right * left / (total * (total - 1))
    q2 = q * (right - 1) * (left - 1) / ((total - 2) * (total - 3))
    variance = (q - 4 * q2) / total + 2 * q2 / (total * (total - 1))
    se = np.sqrt(variance.sum()) / count_states
    bounds = theta + np.array([-1, 1]) * 1.95996398454 * se
    a, b = np.array_split(outcomes, 2, axis=1)
    qa = (a == 1).sum(axis=1) / (a >= 0).sum(axis=1)
    qb = (b == 1).sum(axis=1) / (b >= 0).sum(axis=1)
    return dict(
        starts=count_states,
        rollouts_per_start=outcomes.shape[1],
        trials=outcomes.size,
        right=int(right.sum()),
        left=int(left.sum()),
        failed=int(outcomes.size - total.sum()),
        placement_success_pct=100 * total.sum() / outcomes.size,
        right_given_success_pct=100 * right.sum() / total.sum(),
        raw_rms_pp=100 * np.sqrt(np.mean((probabilities - 0.5) ** 2)),
        estimated_rms_pp=100 * np.sqrt(max(0.0, theta)),
        rms_ci95_pp=(100 * np.sqrt(np.maximum(0.0, bounds))).tolist(),
        split_half_cross_product_rms_pp=100 * np.sqrt(max(0.0, np.mean((qa - 0.5) * (qb - 0.5)))),
    )


def block_interval(outcomes):
    # Delete a 64-rollout block at every start together, keeping the grid fixed.
    blocks = outcomes.reshape(-1, BLOCKS, BLOCK_SIZE)
    right = (blocks == 1).sum(axis=-1)
    total = (blocks >= 0).sum(axis=-1)
    leave_one_out = squared_imbalance(
        right.sum(axis=1, keepdims=True) - right, total.sum(axis=1, keepdims=True) - total
    ).mean(axis=0)
    se = np.sqrt((BLOCKS - 1) * np.var(leave_one_out))
    theta = squared_imbalance(right.sum(axis=1), total.sum(axis=1)).mean()
    return (100 * np.sqrt(np.maximum(0, theta + np.array([-1, 1]) * 1.96 * se))).tolist()


def plot(panels):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    fig, axes = plt.subplots(1, 2, figsize=(9.3, 4.5), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.98, top=0.79, bottom=0.31, wspace=0.1)
    fig.suptitle(
        "How much does rollout noise obscure the starting-state pattern?",
        x=0.035,
        y=0.965,
        ha="left",
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.036,
        0.875,
        "Width 128  ·  250,000 updates  ·  3,840 starts  ·  one tile per start",
        fontsize=10,
    )
    cmap = LinearSegmentedColormap.from_list("direction", ["#28639c", "#faf7ef", "#ae393a"])
    norm = Normalize(40, 60)
    for ax, (outcomes, title) in zip(axes, panels, strict=True):
        p = (100 * (outcomes == 1).sum(axis=1) / (outcomes >= 0).sum(axis=1)).reshape(
            len(X), len(Y)
        )
        for xs, part in zip(np.split(X, 2), np.split(p, 2), strict=True):
            dx, dy = (xs[1] - xs[0]) / 2, (Y[1] - Y[0]) / 2
            im = ax.imshow(
                part.T,
                origin="lower",
                interpolation="nearest",
                aspect="auto",
                extent=[xs[0] - dx, xs[-1] + dx, Y[0] - dy, Y[-1] + dy],
                norm=norm,
                cmap=cmap,
            )
        ax.set_facecolor("#cdd2d8")
        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Initial purple box position")
        ax.set_xticks([-0.95, -0.32, 0.32, 0.95])
    axes[0].set_ylabel("Initial plunger position")
    axes[0].set_yticks([-0.93, 0, 0.93])
    fig.colorbar(
        im,
        cax=fig.add_axes([0.28, 0.12, 0.44, 0.031]),
        orientation="horizontal",
        ticks=[40, 45, 50, 55, 60],
        extend="both",
    )
    fig.text(0.5, 0.017, "Successful placements going right (%)", ha="center", fontsize=10)
    fig.savefig(RUN / "start-balance.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


def run():
    with (
        np.load(RUN / "outcomes.npz") as current,
        np.load(DEST / "fresh-w128-u250000.npz") as previous,
    ):
        np.testing.assert_array_equal(current["ids"], previous["ids"])
        np.testing.assert_array_equal(current["ids"], np.arange(len(X) * len(Y)))
        assert str(previous["checkpoint_sha256"]) == str(current["checkpoint_sha256"])
        old, new = previous["outcomes"], current["outcomes"]
    pooled = np.concatenate((old, new), axis=1)
    summaries = {
        label: statistics(o) for label, o in (("previous", old), ("fresh", new), ("pooled", pooled))
    }
    summaries["fresh"]["delete_one_block_ci95_pp"] = block_interval(new)
    record(RUN / "results.json", summaries)
    plot(
        [
            (old, "Earlier evaluation · 256 rollouts per start"),
            (new, "Independent evaluation · 2,048 rollouts per start"),
        ]
    )


if __name__ == "__main__":
    run()
