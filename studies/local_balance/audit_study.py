"""Audit selected checkpoint hashes, expected panels, and exact-grid certificates."""

import argparse
import platform
import subprocess
from pathlib import Path

import numpy as np
import torch
from analyze import FINAL_VARIANTS, PPO, REPORT, load, write_rows
from audit_readout import audit_readout, audit_self_seeds
from audit_supplementary import verify as verify_supplementary
from core import OUT, ROOT, record, sha, source
from hindsight import transition_metrics
from sweep import sources


def check(strict):
    names = sources("factorial")
    rep = sources("representative")
    costs = []
    missing = []
    mismatch = []
    verified = []
    summary = {}
    online = []
    for name in names:
        group = OUT / "online" / ("rarity-" + PPO) / name
        if not (group / "config.json").is_file():
            missing.append(str(group / "config.json"))
            continue
        if load(group / "config.json")["source_sha"] != sha(source(name)):
            mismatch.append(name + " source checksum")
        for method, step, folder in [
            ("rarity", 128, "rarity-" + PPO),
            ("rarity", 512, "rarity-" + PPO),
            ("entropy", 128, "conditional-entropy-" + PPO + "-compact128"),
        ]:
            d = OUT / "online" / folder / name
            f = d / f"grid-{step}.json"
            if not f.is_file():
                missing.append(str(f))
                continue
            m = load(f)
            if m["weights"] != sha(d / f"u{step}.pt"):
                mismatch.append(str(f) + " checkpoint checksum")
            with np.load(d / f"grid-{step}.npz") as values:
                if values["outcomes"].shape != (960, 16):
                    mismatch.append(str(f) + " outcome shape")
            online.append((method, step, name))
        for i, variant in enumerate(FINAL_VARIANTS, 1):
            d = OUT / "waypoint" / variant / name
            f = d / "result.json"
            if not f.is_file():
                missing.append(str(f))
                continue
            j = load(f)
            h = j["history"][-1]
            c = j["calibration"]
            weights = sha(d / "best.pt")
            b = np.load(d / "best-branches.npz")["outcomes"]
            if b.shape != (960, 2):
                mismatch.append(str(f) + " branch shape")
            m = transition_metrics(b)
            v = h.get("grid", {})
            if m["correct_pairs"] != v.get("correct_pairs"):
                mismatch.append(str(f) + " selected versus terminal grid record")
            costs.append(
                dict(
                    seed=i,
                    name=name,
                    source_hash=j["source_sha"],
                    checkpoint_hash=weights,
                    updates=h["step"],
                    grid_correct=m["correct_pairs"],
                    development_correct=h["continuous_dev"]["correct_pairs"],
                    native_collection=c["native"]["native_trials"],
                    trajectory_reconstruction=c["reconstructed_trials"],
                    one_step_gain_probes=c["probed_episodes"],
                    teacher_search=c["calibration_episodes"],
                    student_episodes=h["train_episodes"],
                    training_episodes=c["native"]["native_trials"]
                    + c["reconstructed_trials"]
                    + c["probed_episodes"]
                    + c["calibration_episodes"]
                    + h["train_episodes"],
                    training_steps=c["native"]["native_steps"]
                    + c["reconstructed_steps"]
                    + c["probe_steps"]
                    + c["calibration_steps"]
                    + h["train_steps"]
                    + h["fork_steps"],
                    selection_episodes=h["selection_episodes"],
                    selection_steps=h["selection_steps"],
                    fit_seconds=h["fit_seconds"],
                    wall_seconds=c["native"]["seconds"] + c["seconds"] + j["seconds"],
                )
            )
            d2 = OUT / "continuous" / "s993071-n1024" / "waypoint" / variant / name
            f2 = d2 / "receipt.json"
            if not f2.exists():
                missing.append(str(f2))
                continue
            doc = load(f2)
            if doc["sha256"] != weights:
                mismatch.append(str(f2) + " holdout checksum")
            for panel, p in doc["panels"].items():
                raw = np.load(d2 / (panel + ".npz"))["outcomes"]
                mm = transition_metrics(raw)
                if mm["correct_pairs"] != p["metrics"]["correct_pairs"]:
                    mismatch.append(str(f2) + " holdout counts")
                verified.append(
                    dict(
                        seed=i,
                        name=name,
                        panel=panel,
                        cells=len(raw),
                        correct_pairs=mm["correct_pairs"],
                        success=mm["success"],
                        rmse=mm["rmse"],
                        wrong_branches=int((raw != [0, 1]).sum()),
                        scalar_differences=p["metrics"].get("scalar_differences"),
                        checkpoint_hash=weights,
                    )
                )
    mdir = OUT / "confirmation" / "s937601-n128"
    for n in rep:
        for mode in (
            "source",
            "rarity@128",
            "rarity@1536",
            "rarity@512",
            "waiting@512",
            "worst-side@512",
            "conditional-entropy@1536",
            "crossfit@1536",
            "useful-variance@1536",
            "pooled-rarity@1536",
            "exact@1536",
            "masked",
            "stochastic",
        ):
            d = mdir / mode / n
            f = d / "receipt.json"
            if not f.exists():
                missing.append(str(f))
                continue
            j = load(f)
            if j["sha256"] != sha(Path(j["path"])) or np.load(d / "outcomes.npz")[
                "outcomes"
            ].shape != (960, 128):
                mismatch.append(str(f) + " stochastic panel")
    for mode in ("rarity", "conditional-entropy", "crossfit", "exact", "useful-variance"):
        folder = mode + "-" + PPO + ("-compact1536" if mode == "useful-variance" else "")
        for n in rep:
            f = OUT / "online" / folder / n / "grid-1536.json"
            if not f.is_file():
                missing.append(str(f))
    native_group = (
        OUT / "mixture" / "s984011-lr0.001-u1024-tie1-rb1-ce1-n32-b0.015-constant-0.5-screen"
    )
    for n in names:
        if not (native_group / n / "result.json").exists():
            missing.append(str(native_group / n / "result.json"))
    matched = []
    self_rows = []
    robust_rows = []
    base_variant = "s927511-c927501"
    robust_variant = "s996339-g12-k25-" + base_variant + "-continuous"
    for n in names:
        d = OUT / "self_pipeline" / "s927511-c927501" / n
        f = d / "result.json"
        held_f = (
            OUT
            / "continuous"
            / "s996331-n1024"
            / "self_pipeline"
            / "s927511-c927501"
            / n
            / "receipt.json"
        )
        if not f.exists():
            missing.append(str(f))
        if not held_f.exists():
            missing.append(str(held_f))
        if f.exists() and held_f.exists():
            js = load(f)
            hv = load(held_f)
            digest = sha(d / "best.pt")
            if hv["sha256"] != digest or js["sha256"] != digest:
                mismatch.append(str(f) + " self-policy checksum")
            self_rows.append(
                dict(
                    source=n,
                    grid_pairs=js["final"]["correct_pairs"],
                    stages=len(js["stages"]),
                    updates=js["total_gradient_updates"],
                    total_episodes_including_selection=js["total_interactions_including_selection"],
                    total_steps=js["total_simulator_steps"],
                    uniform_pairs=hv["panels"]["uniform"]["metrics"]["correct_pairs"],
                    tight_pairs=hv["panels"]["tight"]["metrics"]["correct_pairs"],
                )
            )
        extra = OUT / "reward_search" / robust_variant / n
        repairs = extra / "result.json"
        blind = OUT / "continuous" / "s996343-n1024"
        original_panel = blind / "self_pipeline" / base_variant / n
        repaired_panel = blind / "reward_search" / robust_variant / n
        required = [repairs, original_panel / "receipt.json", repaired_panel / "receipt.json"]
        missing.extend(str(f) for f in required if not f.exists())
        if all(f.exists() for f in required):
            repair = load(repairs)
            checkpoint = sha(extra / "best.pt")
            if sha(d / "best.pt") != repair["sha256_input"]:
                mismatch.append(str(repairs) + " self-robust input")
            if (
                sha(d / "best.pt") != load(required[1])["sha256"]
                or checkpoint != load(required[2])["sha256"]
            ):
                mismatch.append(str(repairs) + " self-robust blind checkpoint")
            raw = np.load(extra / "best-branches.npz")
            info = dict(
                source=n,
                sha256=checkpoint,
                grid_pairs=transition_metrics(raw["outcomes"])["correct_pairs"],
                development_pairs=transition_metrics(raw["development"])["correct_pairs"],
                additional_episodes=repair["native_reward_episodes"]
                + repair["reconstruction_episodes"],
            )
            for label in ("uniform", "tight"):
                for prefix, folder in (("before", original_panel), ("after", repaired_panel)):
                    with np.load(folder / (label + ".npz")) as archive:
                        arr = archive["outcomes"]
                        positions = archive["positions"]
                        if arr.shape != (1024, 2):
                            mismatch.append(str(folder) + " branch array")
                        if prefix == "before":
                            reference = positions
                        elif not np.array_equal(positions, reference):
                            mismatch.append(str(folder) + " common held positions")
                        info[prefix + "_" + label + "_pairs"] = transition_metrics(arr)[
                            "correct_pairs"
                        ]
                        info[prefix + "_" + label + "_wrong"] = int((arr != [0, 1]).sum())
            robust_rows.append(info)
        if not n.endswith("-u60000"):
            continue
        for mode in ("source", "rarity", "entropy", "native"):
            d = OUT / "matched_slice" / "s997701-n64" / mode / n
            f = d / "receipt.json"
            if not f.exists():
                missing.append(str(f))
                continue
            doc = load(f)
            if doc["sha256"] != sha(Path(doc["path"])) or np.load(d / "outcomes.npz")[
                "outcomes"
            ].shape != (960, 64):
                mismatch.append(str(f) + " matched-slice data")
            matched.append(dict(source=n, method=mode, episodes=doc["episodes"], **doc["metrics"]))
    write_rows(REPORT / "matched-60k.csv", matched)
    write_rows(REPORT / "self-only.csv", self_rows)
    write_rows(REPORT / "self-robust.csv", robust_rows)
    write_rows(REPORT / "final-costs.csv", costs)
    write_rows(REPORT / "continuous-confirmation.csv", verified)
    summary["expected_sources"] = len(names)
    summary["certificates"] = len(costs)
    summary["on_grid_exact"] = sum(x["grid_correct"] == 960 for x in costs)
    summary["development_exact"] = sum(x["development_correct"] == 770 for x in costs)
    summary["confirmed_policy_panels"] = len(verified)
    summary["matched_online_panels"] = len(online)
    summary["wrong_continuous_branches"] = sum(x["wrong_branches"] for x in verified)
    summary["scalar_packed_disagreements"] = sum(x["scalar_differences"] or 0 for x in verified)
    speed = audit_readout(names, missing, mismatch)
    summary["readout_fits_checked"] = len(speed)
    summary["readout_exact_grid"] = sum(x["grid_pairs"] == 960 for x in speed)
    summary["readout_heldout_mistakes"] = sum(x["uniform_wrong"] + x["tight_wrong"] for x in speed)
    summary["unique_position_panel_pairs"] = verify_supplementary(names, speed, missing, mismatch)
    self_all = audit_self_seeds(names, missing, mismatch)
    summary["dense_self_only_fits"] = len(self_all)
    summary["dense_self_only_grid_exact"] = sum(r["grid_after"] == 960 for r in self_all)
    summary["missing"] = missing
    summary["mismatch"] = mismatch
    summary["repo_commit"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    summary["python"] = platform.python_version()
    summary["torch"] = torch.__version__
    summary["numpy"] = np.__version__
    summary["platform"] = platform.platform()
    summary["study_sources"] = {f.name: sha(f) for f in sorted(Path(__file__).parent.glob("*.py"))}
    record(REPORT / "audit.json", summary)
    print(
        {k: v for k, v in summary.items() if k not in {"missing", "mismatch", "study_sources"}},
        len(missing),
        "pending",
        mismatch[:3],
    )
    if mismatch or (strict and missing):
        raise RuntimeError("Study audit is incomplete; see audit.json")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--strict", action="store_true")
    check(p.parse_args().strict)
