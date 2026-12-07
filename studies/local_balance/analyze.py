"""Assemble the complete paired factorial and method-level research tables."""

import csv
import json
import re
from pathlib import Path

import numpy as np
from core import OUT, ROOT, metrics
from sweep import sources

from plunger_bc.datasets import PATTERNS

REPORT = OUT / "report"
PPO = "s916010-lr8e-05-e4-b0.015"
DIRECT = "transfer-direct-s916120-lr0.0003-n8-q4-r16-c916100"
SYM = "mirror-compact-cells16-n2-s927511-c927501-lr0.001-u4096"
WAY = "mirror-compact-s953011-c927501-n2-lr0.001-u4096-b16"
CONT = WAY + "-stride1-continuous-fast"
BEST = "mirror-compact-s953011-c927501-n2-lr0.003-u4096-b8-stride1-continuous-fast-mixed-stress"
FINAL_VARIANTS = [
    BEST,
    BEST.replace("s953011-c927501", "s953012-c927502"),
    BEST.replace("s953011-c927501", "s953013-c927503"),
]
SEEDS = {
    "rarity": "Lucas rarity",
    "conditional-entropy": "Conditional entropy",
    "exact": "8-draw coverage",
    "crossfit": "Cross-fit rarity",
}
COLS = ["success", "right", "rmse", "corrected_mse", "joint_rmse", "both", "valid"]


def load(path):
    return json.loads(path.read_text())


def write_rows(path, rows):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fields)
        w.writeheader()
        w.writerows(rows)


def source_array(name):
    fam = "splits" if "-n50-" in name else "patterns"
    with np.load(ROOT / "experiments" / fam / "outcomes/grid" / (name + ".npz")) as f:
        return f["outcomes"].reshape(960, -1)


def method_columns(row, tag, m):
    for k in COLS:
        if k in m:
            row[f"{tag}_{k}"] = m[k]


def factorial():
    rows = []
    for name in sources("factorial"):
        pattern, width, bc = re.fullmatch(r"(.*)-w(\d+)-u(\d+)", name).groups()
        row = dict(source=name, pattern=pattern, width=int(width), bc=int(bc))
        method_columns(row, "bc", metrics(source_array(name)))
        for tag, folder, step in [
            ("lucas128", "rarity-" + PPO, 128),
            ("lucas512", "rarity-" + PPO, 512),
            ("entropy128", "conditional-entropy-" + PPO + "-compact128", 128),
            ("entropy512", "conditional-entropy-" + PPO + "-compact512", 512),
        ]:
            d = OUT / "online" / folder / name
            f = d / f"grid-{step}.json"
            if f.exists():
                method_columns(row, tag, load(f))
                cost = load(d / f"eval-{step}.json")
                for k in ("rollouts", "env_steps", "train_seconds"):
                    row[tag + "_" + k] = cost[k]
        direct = OUT / "hindsight" / DIRECT / name
        if (direct / "eval-4096.json").exists():
            h = sorted([load(p) for p in direct.glob("eval-*.json")], key=lambda x: x["step"])
            h = [m for m in h if m["step"] <= 4096]
            best = max(h, key=lambda m: m["correct_pairs"])
            last = h[-1]
            row.update(
                direct_best_pairs=best["correct_pairs"],
                direct_best_step=best["step"],
                direct_final_pairs=last["correct_pairs"],
                direct_final_success=last["success"],
                direct_final_rmse=last["rmse"],
                direct_first_exact=next((m["step"] for m in h if m["correct_pairs"] == 960), None),
            )
        for tag, fam, variant in [
            ("sym", "symmetry", SYM),
            ("way4", "waypoint", WAY),
            ("way1", "waypoint", WAY + "-stride1"),
            ("continuous", "waypoint", CONT),
            ("logistic", "waypoint", CONT + "-logistic"),
        ] + [(f"final{i + 1}", "waypoint", v) for i, v in enumerate(FINAL_VARIANTS)]:
            f = OUT / fam / variant / name / "result.json"
            if not f.exists():
                continue
            j = load(f)
            hs = j["history"]
            if tag == "sym":
                best = max(hs, key=lambda h: h["correct_pairs"])
                m = best
                row[tag + "_training_episodes"] = (
                    j["native_episodes"] + j["vetted_trials"] + j["reconstructed_trials"]
                )
                row[tag + "_training_steps"] = (
                    j["native_steps"] + j["vetted_steps"] + j["reconstructed_steps"]
                )
            else:
                valid = [h for h in hs if "grid" in h]
                best = max(
                    valid,
                    key=lambda h: (
                        h["grid"]["correct_pairs"]
                        + h.get("continuous_dev", {}).get("correct_pairs", 0),
                        -(h["step"]),
                    ),
                )
                m = best["grid"]
                c = j["calibration"]
                row[tag + "_training_episodes"] = (
                    c["native"]["native_trials"]
                    + c["reconstructed_trials"]
                    + c["probed_episodes"]
                    + c["calibration_episodes"]
                    + best["train_episodes"]
                )
                row[tag + "_training_steps"] = (
                    c["native"]["native_steps"]
                    + c["reconstructed_steps"]
                    + c["probe_steps"]
                    + c["calibration_steps"]
                    + best["train_steps"]
                    + best["fork_steps"]
                )
            row[tag + "_pairs"] = m["correct_pairs"]
            row[tag + "_step"] = best["step"]
            row[tag + "_success"] = m["success"]
            row[tag + "_rmse"] = m["rmse"]
            row[tag + "_first_exact"] = next(
                (h["step"] for h in hs if h.get("grid", h).get("correct_pairs") == 960), None
            )
            row[tag + "_selection_episodes"] = best["selection_episodes"]
            row[tag + "_selection_steps"] = best["selection_steps"]
            row[tag + "_fit_seconds"] = best["fit_seconds"]
            if tag != "sym":
                row[tag + "_wall_seconds"] = best["seconds"] + c["seconds"] + c["native"]["seconds"]
            else:
                row[tag + "_wall_seconds"] = best["seconds"]
            for seed in [963017, 983071, 993071]:
                cf = OUT / "continuous" / f"s{seed}-n1024" / fam / variant / name / "receipt.json"
                if cf.exists():
                    cj = load(cf)
                    for panel, stats in cj["panels"].items():
                        row[f"{tag}_{seed}_{panel}_pairs"] = stats["metrics"]["correct_pairs"]
                        row[f"{tag}_{seed}_{panel}_success"] = stats["metrics"]["success"]
                        row[f"{tag}_{seed}_{panel}_rmse"] = stats["metrics"]["rmse"]
        rows.append(row)
    rows.sort(key=lambda a: (PATTERNS.index(a["pattern"]), a["width"], a["bc"]))
    write_rows(REPORT / "factorial.csv", rows)
    return rows


def summaries(rows):
    groups = [("all", "all", rows)]
    for var in ["width", "bc", "pattern"]:
        for key in dict.fromkeys(r[var] for r in rows):
            groups.append((var, key, [r for r in rows if r[var] == key]))
    out = []
    for var, key, group in groups:
        data = dict(factor=var, level=key, n=len(group))
        for tag in ("bc", "lucas128", "entropy128", "lucas512", "entropy512"):
            valid = [r for r in group if tag + "_corrected_mse" in r]
            if valid:
                data[tag + "_n"] = len(valid)
                data[tag + "_pooled_rmse"] = float(
                    np.sqrt(max(0, np.mean([r[tag + "_corrected_mse"] for r in valid])))
                )
                data[tag + "_success"] = float(np.mean([r[tag + "_success"] for r in valid]))
                data[tag + "_median_both"] = float(np.median([r[tag + "_both"] for r in valid]))
        for tag, field in [
            ("direct", "direct_best_pairs"),
            ("sym", "sym_pairs"),
            ("way4", "way4_pairs"),
            ("way1", "way1_pairs"),
            ("continuous", "continuous_pairs"),
            ("logistic", "logistic_pairs"),
            ("final1", "final1_pairs"),
            ("final2", "final2_pairs"),
            ("final3", "final3_pairs"),
        ]:
            valid = [r for r in group if field in r]
            if not valid:
                continue
            exact = [r for r in valid if r[field] == 960]
            data[tag + "_n"] = len(valid)
            data[tag + "_exact"] = len(exact)
            if exact:
                data[tag + "_median_first_exact"] = float(
                    np.median([r[f"{tag}_first_exact"] for r in exact])
                )
        out.append(data)
    write_rows(REPORT / "factor-summary.csv", out)
    return out


def comparisons():
    rows = []
    for name in sources("representative"):
        for method in [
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
            "rarity@8192",
            "exact@1536",
            "masked",
            "stochastic",
        ]:
            f = OUT / "confirmation" / "s937601-n128" / method / name / "receipt.json"
            if f.exists():
                j = load(f)
                from precision import fixed_grid_interval

                ci = fixed_grid_interval(np.load(f.parent / "outcomes.npz")["outcomes"])
                rows.append(
                    dict(
                        source=name,
                        method=method,
                        measurement_episodes=j["episodes"],
                        measurement_steps=j["environment_steps"],
                        rmse_lo=ci["rmse_interval"][0],
                        rmse_hi=ci["rmse_interval"][1],
                        **j["metrics"],
                    )
                )
    write_rows(REPORT / "representative-confirmation.csv", rows)
    ablations = []
    for family in ("refine", "native_fit", "mixture"):
        for f in sorted((OUT / family).glob("*/*/result.json")):
            j = load(f)
            for label, s in j["confirmation"].items():
                ablations.append(
                    dict(
                        family=family,
                        variant=f.parent.parent.name,
                        name=j["name"],
                        checkpoint=label,
                        step=j["selected_step"]
                        if label == "selected"
                        else j["history"][-1]["step"],
                        **s["metrics"],
                    )
                )
    write_rows(REPORT / "native-ablations.csv", ablations)
    deep = []
    for f in sorted((OUT / "deep").rglob("receipt.json")):
        j = load(f)
        path = Path(j["path"])
        ci = j["uncertainty"]
        if path.parent == OUT / "selected":
            exported = load(path.parent / "manifest.json")
            path = Path(exported[path.stem]["original_trained_path"])
        deep.append(
            dict(
                variant=path.parents[1].name,
                source=path.parent.name,
                checkpoint=path.stem,
                seed=j["seed"],
                episodes=j["episodes"],
                environment_steps=j["environment_steps"],
                rmse_lo=ci["rmse_interval"][0],
                rmse_hi=ci["rmse_interval"][1],
                **j["metrics"],
            )
        )
    write_rows(REPORT / "high-precision.csv", deep)
    return rows


if __name__ == "__main__":
    rows = factorial()
    print(summaries(rows)[0])
    comparisons()
