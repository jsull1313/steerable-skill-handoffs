"""Operational same-start steering metrics measured from native episodes."""

import numpy as np
from analyze import BEST, REPORT, write_rows
from core import OUT
from sweep import sources


def from_outcomes(o, enumerated=False):
    n = o.shape[1]
    count = np.column_stack(((o == 0).sum(1), (o == 1).sum(1)))
    good = count.sum(1)
    valid = good >= 2
    if enumerated:
        q = count[valid, 1] / good[valid]
        useful = 4 * q * (1 - q)
    else:
        useful = 4 * count[valid, 0] * count[valid, 1] / (good[valid] * (good[valid] - 1))
    nohit = np.ones(count.shape)
    waiting = np.zeros(len(o))
    coverage = {}
    for k in range(1, 17):
        waiting += nohit.mean(1)
        if enumerated:
            nohit *= 1 - count / n
        else:
            if n < k:
                raise ValueError("Need independent trials at least as long as the branch budget")
            # Average over independent-trial subsets. Failures consume one try.
            nohit *= np.maximum(0, n - count - k + 1) / (n - k + 1)
        coverage[k] = 1 - nohit.mean(1)
    return dict(
        cells=len(o),
        success=(o >= 0).mean(),
        normalized_conditional_variance=useful.mean(),
        requested_side_in_2=coverage[2].mean(),
        requested_side_in_8=coverage[8].mean(),
        requested_side_in_16=coverage[16].mean(),
        coverage8_cell_p10=np.quantile(coverage[8], 0.1),
        waiting_capped_at_16=waiting.mean(),
    )


def run():
    rows = []
    for name in sources("representative"):
        for method in (
            "source",
            "rarity@512",
            "waiting@512",
            "worst-side@512",
            "rarity@1536",
            "conditional-entropy@1536",
            "useful-variance@1536",
            "exact@1536",
            "crossfit@1536",
            "rarity@8192",
            "masked",
            "stochastic",
        ):
            path = OUT / "confirmation" / "s937601-n128" / method / name / "outcomes.npz"
            if path.exists():
                o = np.load(path)["outcomes"]
                rows.append(dict(source=name, method=method, **from_outcomes(o)))
        f = OUT / "waypoint" / (BEST + "-irls") / name / "best-branches.npz"
        if f.exists():
            rows.append(
                dict(
                    source=name,
                    method="readout-coin",
                    **from_outcomes(np.load(f)["outcomes"], True),
                )
            )
    write_rows(REPORT / "operational-outcomes.csv", rows)


if __name__ == "__main__":
    run()
