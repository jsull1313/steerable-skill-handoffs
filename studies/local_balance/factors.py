"""Describe the orthogonal factorial contributions on this fixed set of 210 clones."""

import csv
from itertools import combinations

import numpy as np
from analyze import REPORT, write_rows


def decompose(arr):
    mean = arr.mean()
    effects = {(): np.asarray(mean).reshape(1, 1, 1)}
    variance = ((arr - mean) ** 2).mean()
    for order in range(1, 4):
        for axes in combinations(range(3), order):
            other = tuple(i for i in range(3) if i not in axes)
            effect = arr.mean(axis=other, keepdims=True) if other else arr.copy()
            for prior, term in effects.items():
                if set(prior) < set(axes):
                    effect = effect - term
            effects[axes] = effect
    ratios = {key: float((v * v).mean() / variance) for key, v in effects.items() if key}
    np.testing.assert_allclose(sum(ratios.values()), 1.0, atol=1e-10)
    return ratios


def ranks(a):
    unique, inv, freq = np.unique(a, return_inverse=True, return_counts=True)
    return (np.cumsum(freq) - (freq + 1) / 2)[inv]


def run():
    with (REPORT / "factorial.csv").open() as f:
        rows = list(csv.DictReader(f))
    out = []
    corr = []
    factors = ["expert surface", "model width", "BC budget"]
    for var in [
        "bc_corrected_mse",
        "lucas128_corrected_mse",
        "entropy128_corrected_mse",
        "lucas512_corrected_mse",
        "final1_step",
    ]:
        if any(r.get(var) in (None, "") for r in rows):
            continue
        a = np.array([float(r[var]) for r in rows])
        if var.endswith("_step"):
            a = np.log2(1 + a)
        for axes, value in decompose(a.reshape(14, 3, 5)).items():
            out.append(
                dict(
                    response=var,
                    factor=" × ".join(factors[i] for i in axes),
                    variance_fraction=value,
                )
            )
        for metric in ["bc_corrected_mse", "bc_both", "bc_success"]:
            x = np.array([float(r[metric]) for r in rows])
            corr.append(
                dict(
                    response=var,
                    baseline=metric,
                    spearman=float(np.corrcoef(ranks(x), ranks(a))[0, 1]),
                )
            )
    write_rows(REPORT / "factor-decomposition.csv", out)
    write_rows(REPORT / "initial-associations.csv", corr)


if __name__ == "__main__":
    run()
