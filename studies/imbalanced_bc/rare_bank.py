"""OSCAR entry points for the nested 99-right/1-left and 990-right/10-left banks."""

import argparse
from pathlib import Path

import torch
from anchors import prepare
from evaluate import SHARDS
from evaluate_imbalance import evaluate_shard
from fit_imbalance import STEPS, train_condition

BANKS = ((99, 100), (990, 1000))


def compare_banks(curves):
    rows = []
    for panel in ("grid", "heldout"):
        for seed in range(3):
            results = {
                row["demos_per_start"]: row
                for row in curves
                if row["updates"] == STEPS[-1] and row["panel"] == panel and row["seed"] == seed
            }
            small, large = results[100], results[1000]
            rows.append(dict(panel=panel, seed=seed,
                             ten_minus_one_rare_rms_pp=large["rms_pp"] - small["rms_pp"],
                             ten_minus_one_rare_success_pp=large["success_pct"] - small["success_pct"]))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("anchors", "fit", "eval", "summarize"))
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--task", type=int, default=0)
    args = parser.parse_args()
    if args.action == "summarize":
        from summarize import main as summarize

        summarize(args.root, [(right, "balanced") for right, _ in BANKS], dict(BANKS), compare_banks)
        return
    limits = {"anchors": 4, "fit": 6, "eval": 6 * SHARDS}
    if not 0 <= args.task < limits[args.action]:
        parser.error("Task index outside the selected array")
    if args.action in ("fit", "anchors") and args.cache is None:
        parser.error("The demonstration cache is required for this stage")
    if args.action == "anchors":
        bank, fold = divmod(args.task, 2)
        nright, total = BANKS[bank]
        prepare(args.cache, args.root / "indices", nright, fold, total)
    elif args.action == "fit":
        bank, seed = divmod(args.task, 3)
        nright, total = BANKS[bank]
        train_condition(args.cache, args.root, nright, "balanced", seed, total)
    else:
        fit_idx, shard = divmod(args.task, SHARDS)
        bank, seed = divmod(fit_idx, 3)
        torch.set_num_threads(1)
        evaluate_shard(args.root, BANKS[bank][0], "balanced", seed, shard)


if __name__ == "__main__":
    main()
