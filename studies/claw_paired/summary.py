"""Summarize the paired frozen evaluations, keeping layout and fit variation visible."""

import sys

import numpy as np

from plunger_bc.files import read, record
from studies.claw_round.common import OUT


def layout_difference(rows):
    # Layout-only uncertainty, conditional on the observed fits. Replicates of each
    # shared layout stay together across methods, tasks, bank draws and training seeds.
    d = np.stack(rows).mean(0)
    rng = np.random.default_rng(711231)
    bootstrap = d[rng.integers(len(d), size=(3000, len(d)))].mean(1)
    return dict(
        delta=float(d.mean()),
        layout_interval=np.quantile(bootstrap, [0.025, 0.975]).tolist(),
        by_fit=[float(np.mean(x)) for x in rows],
    )


def replication():
    result = {}
    for case in ("e04", "e17"):
        rows, per_pair = [], []
        shared = None
        for b in range(3):
            for s in (20, 21, 22):
                base = OUT / f"replication/{case}/b{b}/s{s}"
                info = read(base / "pair.json")
                with (
                    np.load(base / "original/outcomes.npz") as a,
                    np.load(base / "diverse/outcomes.npz") as v,
                ):
                    np.testing.assert_array_equal(a["starts"], v["starts"])
                    if shared is None:
                        shared = a["starts"]
                    np.testing.assert_array_equal(shared, a["starts"])
                    diff = v["J4"] - a["J4"]
                np.testing.assert_allclose(diff.mean(), info["delta_J4"])
                rows.append(diff)
                per_pair.append(
                    dict(
                        bank=b,
                        seed=s,
                        **{
                            arm: {k: info["metrics"][arm][k] for k in ("J4", "success")}
                            for arm in ("original", "diverse")
                        },
                    )
                )
        result[case] = dict(J4=layout_difference(rows), pairs=per_pair)
    return result


def steering():
    result = {}
    for actor in ("continue", "expert04"):
        endpoints = {}
        for budget in (25, 100):
            rates, diffs = [], {}
            for seed in range(3):
                base = OUT / f"steering/{actor}/s{seed}/p{budget}"
                spec = read(base / "locked.json")
                summary = read(base / "result.json")["results"]
                by_method = {}
                shared = None
                for method in summary:
                    tasks = []
                    for task in "BC":
                        with np.load(base / "test" / f"{method}-{task}.npz") as f:
                            if shared is None:
                                shared = f["starts"]
                            np.testing.assert_array_equal(shared, f["starts"])
                            tasks.append(f["delivered"].reshape(128, 4).mean(1))
                    by_method[method] = np.mean(tasks, axis=0)
                for control in (
                    "ordinary",
                    "matched_fixed_or_pickup",
                    "matched_yoked",
                    "yoked_four",
                    "pickup_four",
                ):
                    diffs.setdefault(control, []).append(by_method["adaptive"] - by_method[control])
                rates.append(
                    dict(
                        seed=seed,
                        control=spec["matched_control"]["name"],
                        target=spec["adaptive_target"],
                        metrics=summary,
                    )
                )
                endpoints[budget, seed] = by_method["adaptive"]
            result[f"{actor}_p{budget}"] = dict(
                adaptive_minus_control={name: layout_difference(d) for name, d in diffs.items()},
                fits=rates,
            )
        result[f"{actor}_adaptive_quarter_minus_full"] = layout_difference(
            [endpoints[25, s] - endpoints[100, s] for s in range(3)]
        )
    return result


if __name__ == "__main__":
    name = sys.argv[1]
    record(OUT / name / "summary.json", {"replication": replication, "steering": steering}[name]())
