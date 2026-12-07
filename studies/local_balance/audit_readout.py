"""Validate the faster last-layer procedure and count all data, fitting, and selection."""

import numpy as np
import torch
from analyze import FINAL_VARIANTS, REPORT, load, write_rows
from core import OUT, sha, source
from hindsight import transition_metrics


def audit_readout(names, missing, mismatch):
    rows = []
    for seed, earlier in enumerate(FINAL_VARIANTS, 1):
        variant = earlier + "-irls"
        for name in names:
            d = OUT / "waypoint" / variant / name
            independent = OUT / "continuous" / "s998311-n1024" / "waypoint" / variant / name
            required = [d / "result.json", independent / "receipt.json"]
            missing.extend(str(f) for f in required if not f.exists())
            if not all(f.exists() for f in required):
                continue
            fit, test = (load(f) for f in required)
            digest = sha(d / "best.pt")
            grid = np.load(d / "best-branches.npz")["outcomes"]
            if (
                grid.shape != (960, 2)
                or fit["source_sha"] != sha(source(name))
                or digest != test["sha256"]
            ):
                mismatch.append(str(d) + " source, motor or grid")
            # best.pt is the first checkpoint with the largest verified pair count.
            valid = [h for h in fit["history"] if "grid" in h]
            best = max(
                valid,
                key=lambda h: (
                    h["grid"]["correct_pairs"] + h["continuous_dev"]["correct_pairs"],
                    -h["step"],
                ),
            )
            c = fit["calibration"]
            info = dict(
                seed=seed,
                name=name,
                sha256=digest,
                milestone=best["step"],
                readout_fits=best["readout_fits"],
                gradient_updates=best["gradient_updates"],
                grid_pairs=transition_metrics(grid)["correct_pairs"],
                development_pairs=best["continuous_dev"]["correct_pairs"],
                training_episodes=c["native"]["native_trials"]
                + c["reconstructed_trials"]
                + c["probed_episodes"]
                + c["calibration_episodes"]
                + best["train_episodes"],
                student_episodes=best["train_episodes"],
                selection_episodes=best["selection_episodes"],
                training_steps=c["native"]["native_steps"]
                + c["reconstructed_steps"]
                + c["probe_steps"]
                + c["calibration_steps"]
                + best["train_steps"]
                + best["fork_steps"],
                selection_steps=best["selection_steps"],
                fit_seconds=best["fit_seconds"],
                total_seconds=c["native"]["seconds"] + c["seconds"] + fit["seconds"],
            )
            original = torch.load(source(name), weights_only=True)["actor"]
            stored = torch.load(d / "best.pt", weights_only=True)["actor"]
            preserved = all(
                torch.equal(original[key][2:], value[2:])
                if key in ("head.4.weight", "head.4.bias")
                else torch.equal(original[key], value)
                for key, value in stored.items()
            )
            info["frozen_except_first_two_outputs"] = preserved
            if info["gradient_updates"] == 0 and not preserved:
                mismatch.append(str(d) + " frozen representation changed")
            if info["grid_pairs"] != best["grid"]["correct_pairs"]:
                mismatch.append(str(d) + " grid results")
            for panel in ("uniform", "tight"):
                raw = np.load(independent / (panel + ".npz"))["outcomes"]
                m = test["panels"][panel]["metrics"]
                if (
                    raw.shape != (1024, 2)
                    or transition_metrics(raw)["correct_pairs"] != m["correct_pairs"]
                ):
                    mismatch.append(str(independent) + " independent results")
                info[panel + "_pairs"] = m["correct_pairs"]
                info[panel + "_wrong"] = int((raw != [0, 1]).sum())
                info[panel + "_scalar_differences"] = m["scalar_differences"]
            rows.append(info)
    write_rows(REPORT / "readout-costs-and-validation.csv", rows)
    return rows


def audit_self_seeds(names, missing, mismatch):
    rows = []
    specs = [
        (927511, 927501, 996339, 1990400051),
        (927512, 927502, 996340, 1990400053),
        (927513, 927503, 996341, 1990400057),
    ]
    for s, c, p, k in specs:
        variant = f"s{s}-c{c}"
        parent = f"s{p}-g12-k25-{variant}-continuous"
        dense = f"s{k}-g12-k25-{variant}-continuous-dense"
        for name in names:
            base = OUT / "self_pipeline" / variant / name
            early = OUT / "reward_search" / parent / name
            late = OUT / "reward_search" / dense / name
            held = OUT / "continuous" / "s1990400027-n4096" / "reward_search"
            d1 = held / parent / name
            d2 = held / dense / name
            files = [
                base / "result.json",
                early / "result.json",
                late / "result.json",
                d1 / "receipt.json",
                d2 / "receipt.json",
            ]
            missing.extend(str(f) for f in files if not f.exists())
            if not all(f.exists() for f in files):
                continue
            b, r, d, h1, h2 = map(load, files)
            if (
                b["sha256"] != sha(base / "best.pt")
                or h1["sha256"] != sha(early / "best.pt")
                or h2["sha256"] != sha(late / "best.pt")
                or d["sha256_input"] != h1["sha256"]
            ):
                mismatch.append(str(late) + " self-only provenance")
            row = dict(
                seed=s,
                name=name,
                grid_before=b["final"]["correct_pairs"],
                grid_after=d["final"]["correct_pairs"],
                dense_development=d["development"]["correct_pairs"],
                dense_development_size=d["development"]["cells"],
                initial_episodes=b["total_interactions_including_selection"],
                continuous_extra=r["native_reward_episodes"] + r["reconstruction_episodes"],
                dense_extra=d["native_reward_episodes"] + d["reconstruction_episodes"],
            )
            for key in ("uniform", "tight"):
                for label, folder in (("before", d1), ("after", d2)):
                    with np.load(folder / (key + ".npz")) as data:
                        o = data["outcomes"]
                        if o.shape != (4096, 2):
                            mismatch.append(str(folder) + " wrong shape")
                        bad = int((o != [0, 1]).any(1).sum())
                        row[label + "_" + key + "_wrong_pairs"] = bad
                        row[label + "_" + key + "_wrong_branches"] = int((o != [0, 1]).sum())
                        if label == "before":
                            reference = data["positions"]
                        elif not np.array_equal(data["positions"], reference):
                            mismatch.append(str(folder) + " mismatched continuous positions")
            rows.append(row)
    write_rows(REPORT / "self-only-three-seeds.csv", rows)
    return rows
