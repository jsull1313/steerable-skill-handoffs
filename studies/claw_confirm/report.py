"""Verify all four experiment panels and aggregate their prespecified metrics."""

import numpy as np

from plunger_bc.files import read, record
from studies.claw_confirm.protocol import ACTOR_SEEDS, BANK_SEEDS, OUT, RULES
from studies.claw_confirm.splice import root


def averages(rows, fields):
    return {key: float(np.mean([r[key] for r in rows])) for key in fields}


def main():
    selected = read(OUT / "selection.json")
    winner = selected["rule"]
    results = dict(selection=selected, splice={}, reuse={}, timing={}, critic={})
    fields = ("J4", "success", "B_available_4", "C_available_4")
    for case in ("e04", "e17", "e11"):
        for rule in (winner,) if case == "e11" else RULES:
            for kind in ("full",) if case == "e11" else ("full", "matched"):
                homes = [
                    root(case, b) / rule / kind / f"s{s}" for b in BANK_SEEDS for s in ACTOR_SEEDS
                ]
                for step in (25000, 200000):
                    rows = [read(h / f"val-{step}/metrics.json") for h in homes]
                    results["splice"][f"{case}/{rule}/{kind}/val-{step}"] = averages(rows, fields)
                if rule == winner and kind == "full":
                    rows = [read(h / "test/metrics.json") for h in homes]
                    assert all(r["starts"] == 512 and r["trials"] == 512 * 256 for r in rows)
                    results["splice"][f"{case}/confirmation"] = averages(rows, fields)
        for name in ("splice-adaptive", "splice-nearest") + (
            ("historical",) if case == "e04" else ()
        ):
            results["splice"][f"{case}/reference/{name}"] = averages(
                [read(OUT / "references" / case / name / "confirm/metrics.json")], fields
            )
    for arm in ("random", "decision", "critic", "critic-total", "splice", "continue"):
        modes = (
            ("base",)
            if arm == "continue"
            else ("existing",)
            if arm == "splice"
            else ("existing", "all")
        )
        for mode in modes:
            rows = [read(OUT / f"reuse/s{i}/{arm}/{mode}/eval/metrics.json") for i in range(3)]
            results["reuse"][f"{arm}/{mode}"] = averages(rows, fields)
        if "all" in modes:
            results["reuse"][arm + "/evidence"] = averages(
                [read(OUT / f"reuse/s{i}/{arm}/evidence.json") for i in range(3)],
                (
                    "new_pairs_per_1000_steps",
                    "new_pairs_per_1000_steps_including_labels",
                    "successful_peers_and_parents",
                ),
            )
    for actor in ("source", "splice"):
        seeds = [read(OUT / f"timing/s{i}/{actor}/result.json")["metrics"] for i in range(3)]
        for method in ("ordinary", "random", "decision", "critic", "pickup"):
            for task in "BC":
                key = method + "-" + task
                results["timing"][actor + "/" + key] = averages(
                    [r[key] for r in seeds],
                    (
                        "delivery",
                        "intervention",
                        "motor_draws",
                        "critic_candidates",
                        "decision_candidates",
                    ),
                )
    for p in (25, 50, 100):
        for method in ("mc", "td"):
            rows = [read(OUT / f"critics/s{i}/p{p}/{method}/result.json") for i in range(3)]
            other_method = "td" if method == "mc" else "mc"
            peers = [read(OUT / f"critics/s{i}/p{p}/{other_method}/result.json") for i in range(3)]
            assert all(
                r["steps"] == s["steps"] and r["resets"] == s["resets"]
                for r, s in zip(rows, peers, strict=True)
            )
            result = averages(rows, ("steps", "resets", "rows"))
            result["completed_suffixes"] = result["resets"] * 12
            for split in ("test", "audit"):
                result[split] = averages(
                    [r["metrics"][split] for r in rows],
                    ("chosen", "random", "brier", "rare_prediction", "rare_observed"),
                )
            for task in "BC":
                result["delivery-" + task] = float(
                    np.mean([r["metrics"]["delivery-" + task]["delivery"] for r in rows])
                )
            results["critic"][f"{p}/{method}"] = result
    record(OUT / "summary.json", results)


if __name__ == "__main__":
    main()
