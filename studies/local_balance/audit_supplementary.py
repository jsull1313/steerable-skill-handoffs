"""Cross-check the later independent confirmations and the 42-policy transfer study."""

from pathlib import Path

import numpy as np
from analyze import BEST, FINAL_VARIANTS, REPORT, load, write_rows
from core import OUT, metrics, sha
from exhaustive_native import simultaneous_absolute_bound
from hindsight import transition_metrics
from matched_slice import NATIVE
from native_continuous import DEST as CONTINUOUS_NATIVE
from package_policy import NAME
from precision import fixed_grid_interval


def verify(names, readouts, missing, mismatch):
    rows = []

    def check(f):
        if not f.is_file():
            missing.append(str(f))
            return False
        return True

    loc = OUT / "independent_positions" / "base998999-n4096"
    seeds = set()
    for row in readouts:
        d = loc / str(row["seed"]) / row["name"]
        if not check(d / "receipt.json"):
            continue
        j = load(d / "receipt.json")
        if j["sha256"] != row["sha256"] or j["position_seed"] in seeds:
            mismatch.append(str(d) + " unique seed or model mismatch")
        seeds.add(j["position_seed"])
        for k in ("uniform", "tight"):
            with np.load(d / (k + ".npz")) as archive:
                o = archive["outcomes"]
                bad = np.flatnonzero(np.any(o != [0, 1], axis=1))
                if (
                    o.shape != (4096, 2)
                    or len(bad) != j[k + "_incorrect_pairs"]
                    or not np.array_equal(bad, archive["error_indices"])
                ):
                    mismatch.append(str(d) + " independent outcomes mismatch")
        variant = FINAL_VARIANTS[int(row["seed"]) - 1] + "-irls"
        edge_dir = OUT / "dense_edges" / "n8192-inner" / variant / row["name"]
        if check(edge_dir / "receipt.json"):
            edge = load(edge_dir / "receipt.json")
            with np.load(edge_dir / "outcomes.npz") as archive:
                o = archive["outcomes"]
                if (
                    edge["sha256"] != row["sha256"]
                    or o.shape != (16384, 2)
                    or not np.array_equal(archive["purple"], [-0.32, 0.32])
                    or not np.array_equal(
                        archive["plunger"], -0.93 + (np.arange(8192) + 0.5) * 1.86 / 8192
                    )
                    or int(np.all(o == [0, 1], axis=1).sum()) != edge["metrics"]["correct_pairs"]
                ):
                    mismatch.append(str(edge_dir) + " dense boundary results")
    checks = [
        (OUT / "native_calibration" / "s998901" / "receipt.json", "confirmation.npz", (960, 2048)),
        (
            OUT / "exhaustive_native" / "s2000000011-n16384" / "receipt.json",
            "outcomes.npz",
            (960, 16384),
        ),
        (
            OUT
            / "deep"
            / "s998201-n4096"
            / "outputs"
            / "local_balance"
            / "selected"
            / "ordinary-diffusion"
            / "receipt.json",
            "outcomes.npz",
            (960, 4096),
        ),
    ]
    for f, data, shape in checks:
        if not check(f):
            continue
        j = load(f)
        if sha(Path(j["path"])) != j["sha256"]:
            mismatch.append(str(f) + " wrong weights")
        o = np.load(f.parent / data)["outcomes"]
        m = metrics(o)
        ci = fixed_grid_interval(o)
        if o.shape != shape or m != j["metrics"] or ci != j["uncertainty"]:
            mismatch.append(str(f) + " numerical inconsistency")
        if (
            "simultaneous_absolute_bound" in j
            and abs(simultaneous_absolute_bound(o) - j["simultaneous_absolute_bound"]) > 1e-10
        ):
            mismatch.append(str(f) + " simultaneous confidence bounds")
        rows.append(
            dict(
                path=str(f),
                sha256=j["sha256"],
                episodes=o.size,
                rmse=m["rmse"],
                success=m["success"],
            )
        )
    offgrid = CONTINUOUS_NATIVE / "receipt.json"
    if check(offgrid):
        rows_off = load(offgrid)["results"]
        if len(rows_off) != 4:
            mismatch.append(str(offgrid) + " missing comparison")
        for v in rows_off:
            f = CONTINUOUS_NATIVE / v["panel"] / v["version"] / "outcomes.npz"
            paired = CONTINUOUS_NATIVE / v["panel"] / "before" / "outcomes.npz"
            if check(f):
                with np.load(f) as block, np.load(paired) as reference:
                    o = block["outcomes"]
                    if (
                        o.shape != (512, 2048)
                        or not np.array_equal(block["positions"], reference["positions"])
                        or v["metrics"] != metrics(o)
                        or v["uncertainty"] != fixed_grid_interval(o)
                        or sha(Path(v["path"])) != v["sha256"]
                    ):
                        mismatch.append(str(f) + " high-precision off-grid results")
    shared = []
    shared_position_seeds = set()
    for seed, v in enumerate(FINAL_VARIANTS, 1):
        kind = v.replace("-b8-", "-b2-") + "-irls-shared-even-n50-u60000"
        for n in names:
            d = OUT / "waypoint" / kind / n
            h = OUT / "continuous" / "s2002000037-n2048" / "waypoint" / kind / n
            if not (check(d / "result.json") and check(h / "receipt.json")):
                continue
            fit, held = load(d / "result.json"), load(h / "receipt.json")
            history = fit["history"][-1]
            grid = np.load(d / "best-branches.npz")["outcomes"]
            if grid.shape != (960, 2) or held["sha256"] != sha(d / "best.pt"):
                mismatch.append(str(d) + " shared readout identity")
            c = fit["calibration"]
            row = dict(
                seed=seed,
                source=n,
                sha256=held["sha256"],
                donor_calibration=c["native"]["native_trials"]
                + c["reconstructed_trials"]
                + c["probed_episodes"]
                + c["calibration_episodes"],
                training_episodes=history["train_episodes"],
                selection_episodes=history["selection_episodes"],
                gradient_updates=history["gradient_updates"],
                readout_fits=history["readout_fits"],
                grid_pairs=int(np.all(grid == [0, 1], axis=1).sum()),
            )
            for k in ("uniform", "tight"):
                o = np.load(h / (k + ".npz"))["outcomes"]
                good = int(np.all(o == [0, 1], axis=1).sum())
                if o.shape != (2048, 2) or good != held["panels"][k]["metrics"]["correct_pairs"]:
                    mismatch.append(str(h) + " raw shared-readout measurements")
                row[k + "_wrong_pairs"] = len(o) - good
            unique_dir = OUT / "independent_positions" / "base2003000007-n4096" / str(seed) / n
            if check(unique_dir / "receipt.json"):
                independent = load(unique_dir / "receipt.json")
                if (
                    independent["sha256"] != held["sha256"]
                    or independent["position_seed"] in shared_position_seeds
                ):
                    mismatch.append(str(unique_dir) + " shared readout independent identity")
                shared_position_seeds.add(independent["position_seed"])
                for k in ("uniform", "tight"):
                    with np.load(unique_dir / (k + ".npz")) as block:
                        o = block["outcomes"]
                        bad = np.flatnonzero(np.any(o != [0, 1], axis=1))
                        if (
                            o.shape != (4096, 2)
                            or len(bad) != independent[k + "_incorrect_pairs"]
                            or not np.array_equal(bad, block["error_indices"])
                        ):
                            mismatch.append(str(unique_dir) + " shared readout unique positions")
                        row[k + "_unique_errors"] = len(bad)
            shared.append(row)
    if len(shared_position_seeds) == 630:
        write_rows(REPORT / "shared-readout-three-seeds.csv", shared)
    for n in names:
        if not n.endswith("-u60000"):
            continue
        d = OUT / "native_portfolio" / "s1990100011" / n
        if not check(d / "receipt.json"):
            continue
        j = load(d / "receipt.json")
        if j["source_sha256"] != sha(OUT / "mixture" / NATIVE / n / "final.pt") or j[
            "selected_sha256"
        ] != sha(d / "selected.pt"):
            mismatch.append(str(d) + " portfolio weights")
        for k in ("before", "after"):
            o = np.load(d / (k + ".npz"))["outcomes"]
            if o.shape != (960, 128) or metrics(o) != j[k]["metrics"]:
                mismatch.append(str(d) + " portfolio native measurements")
    for seed in (993073, 998321, 2004000011):
        d = OUT / "targets" / f"s{seed}"
        if not check(d / "receipt.json"):
            continue
        j = load(d / "receipt.json")
        if len(j["known_targets"]) != 22 or sha(Path(j["path"])) != j["sha256"]:
            mismatch.append(str(d) + " prescribed surface provenance")
        for k, v in j["known_targets"].items():
            f = d / (k + ".npz")
            if check(f):
                with np.load(f) as trial:
                    o, c, t = trial["outcomes"], trial["codes"], trial["target"]
                    if (
                        v["ordinary_episodes"] != o.size
                        or v["command_errors"] != int((o != (c > 0)).sum())
                        or v["exact"] != transition_metrics(trial["branches"], t)
                        or v["sampled"] != metrics(o, t)
                    ):
                        mismatch.append(str(f) + " target probabilities or execution counts")
    for family in ("s998801", "s998801-conservative"):
        d = OUT / "archive_gates" / family
        if not check(d / "receipt.json"):
            continue
        j = load(d / "receipt.json")
        folders = list(d.glob("*/*/receipt.json"))
        if len(folders) != j["cases"] or j["motor_sha256"] != sha(
            OUT / "waypoint" / (BEST + "-irls") / NAME / "best.pt"
        ):
            mismatch.append(str(d) + " gate study identity")
        totals = errors = 0
        for f in folders:
            item = load(f)
            if item.get("episodes"):
                with np.load(f.parent / "measured.npz") as raw:
                    o, c = raw["outcomes"], raw["codes"]
                    totals += o.size
                    errors += int((o != (c > 0)).sum())
        if errors != j["command_errors"] or totals != j["sampled_episodes"]:
            mismatch.append(str(d) + " learned gate motor execution")
    for label in ("shared-readout-motor", "self-dense-motor"):
        d = OUT / "singleton" / label
        if not check(d / "receipt.json"):
            continue
        public = load(d / "receipt.json")
        if sha(OUT / "selected" / (label + ".pt")) != public["sha256"]:
            mismatch.append(str(d) + " public API weights")
        for k, n in (("grid", 960), ("continuous", 2048)):
            with np.load(d / (k + ".npz")) as raw:
                if (
                    raw["branches"].shape != (n, 2)
                    or public["panels"][k]["episodes"] != n * 3
                    or public["panels"][k]["exact"] != transition_metrics(raw["branches"])
                    or public["panels"][k]["target_exact"]
                    != transition_metrics(raw["branches"], raw["target"])
                ):
                    mismatch.append(str(d) + " public API outcomes")
    from plunger_bc.datasets import PATTERNS

    for pattern in PATTERNS:
        for width in (32, 128, 384):
            d = OUT / "selection_metric" / "s1990500031" / f"{pattern}-w{width}"
            f = d / "receipt.json"
            if not check(f):
                continue
            j = load(f)
            if len(j["bank"]) != 20 or len(j["results"]) != 2:
                mismatch.append(str(f) + " candidate bank")
            for r in j["results"]:
                a = np.load(d / (r["rule"] + ".npz"))
                seen, held = a["training_starts"], a["heldout_starts"]
                if len(seen) != 192 or len(held) != 768 or np.intersect1d(seen, held).size:
                    mismatch.append(str(f) + " selection/test overlap")
                if metrics(a["outcomes"][held])["corrected_mse"] != r["corrected_mse"]:
                    mismatch.append(str(f) + " conditional selection measurement")
    write_rows(REPORT / "supplementary-audit.csv", rows)
    return len(seeds)
