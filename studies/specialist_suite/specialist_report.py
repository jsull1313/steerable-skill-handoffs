"""Collect final common-noise panels and render the seventh row with its realized support."""

import csv
from functools import partial

import numpy as np
from design import X, Y, record
from evaluate import SHARDS, panel
from heatmaps import render
from heatmaps_success import figure
from pilot import npz
from suite import STEPS, matrix
from summarize import metrics


def report(root):
    banks = list(dict.fromkeys(r["bank"] for r in matrix(root)))
    results = root / "results"
    rows, grid, coverage = [], [], []
    for bank in banks:
        with np.load(root / "coverage" / f"{bank}.npz") as f:
            coverage.append(f["sizes"].reshape(len(X), len(Y), 2))
        for name in ("grid", "heldout"):
            blocks = []
            for shard in range(SHARDS):
                ids, scenes, n, _ = panel(name, shard)
                with np.load(root / "eval" / bank / f"{name}-{STEPS[-1]}-{shard}.npz") as f:
                    np.testing.assert_array_equal(f["ids"], ids)
                    np.testing.assert_array_equal(
                        f["points"], [[s.purple, s.plunger] for s in scenes]
                    )
                    outcome = f["outcomes"]
                    assert (
                        int(f["step"]) == STEPS[-1]
                        and outcome.shape == (len(ids), n)
                        and np.isin(outcome, [-1, 0, 1]).all()
                    )
                    blocks.append(np.stack(((outcome == 0).sum(1), (outcome == 1).sum(1)), axis=-1))
            outcomes = np.concatenate(blocks)
            summary = metrics(*outcomes.T, n, 0.5)
            rows.append(
                dict(bank=bank, panel=name, starts=len(outcomes), seed=0, weights="ema", **summary)
            )
            if name == "grid":
                grid.append(outcomes.reshape(len(X), len(Y), 2).astype(np.uint16))
    with (results / "specialist-final.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    npz(results / "specialist-grid.npz", banks=banks, rollout=grid, sizes=coverage)
    extra = dict(zip(banks, zip(grid, coverage, strict=True), strict=True))
    render(results, root / "figures", draw_page=partial(figure, specialists=extra))
    record(
        results / "complete.json",
        dict(banks=len(banks), rows_per_figure=7, final_step=STEPS[-1], panels=len(rows)),
    )
