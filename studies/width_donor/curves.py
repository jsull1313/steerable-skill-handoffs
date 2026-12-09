"""Train one width sweep source and evaluate every saved checkpoint on matched layouts."""

import argparse
import os
from pathlib import Path

import torch

from plunger_bc.files import digest, read, record
from plunger_bc.policy import load_policy
from studies.width_donor.run import evaluate, prepare, train


def main(design_path, index, device):
    design = read(design_path)
    item = design["sources"][index]
    out = design_path.parent / item["name"]
    out.mkdir(exist_ok=True)
    source = Path(item["path"])
    assert digest(source) == item["sha256"]
    schedule = design["evaluation_updates"]
    assert schedule[0] == 0 and sorted(set(schedule)) == schedule and len(schedule) >= 2
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    model = load_policy(source, device)
    assert (model.obs_dim, model.start_dim, model.cfg["hidden"]) == (26, 23, item["width"])

    def score(step, actor, checksum):
        label = f"eval-{step}"
        receipt = out / f"{label}.json"
        if not receipt.exists():
            evaluate(out, label, actor, checksum)
        info = read(receipt)
        assert info["checkpoint_sha256"] == checksum
        assert info["results_sha256"] == digest(out / f"{label}-outcomes.npz")
        return info

    metrics = {0: score(0, model, item["sha256"])}
    if not (out / "bank.json").exists():
        prepare(out, model)
    if not (out / "fit.json").exists():
        train(out, model, item["sha256"], tuple(schedule[1:]))
    fit = read(out / "fit.json")
    assert fit["source_sha256"] == item["sha256"]
    assert fit["bank_sha256"] == digest(out / "bank.npz")
    assert set(map(int, fit["checkpoints"])) == set(schedule[1:])
    for step in schedule[1:]:
        path = out / f"ema-{step}.pt"
        checksum = digest(path)
        assert checksum == fit["checkpoints"][str(step)]
        metrics[step] = score(step, load_policy(path, device), checksum)
    record(out / "curve.json", dict(source=item, metrics=metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("design", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    args = parser.parse_args()
    main(args.design, args.index, args.device)
