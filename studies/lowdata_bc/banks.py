"""Prepare all four samplers from the same observed trajectories at nested budgets."""

import os
import sys

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from studies.atlas_bc import verified_trial as trial
from studies.atlas_bc.resampling import balance
from studies.lowdata_bc.design import BANKS, bank_folder


def build(index):
    expert, n, rep = BANKS[index]
    folder = bank_folder(index)
    receipt = folder / "design.json"
    if receipt.exists():
        return
    os.environ["CLAW_ROUND"] = str(folder.parents[2])
    from studies.claw_confirm import splice
    from studies.claw_confirm.protocol import RULES

    path = trial.SOURCE / "banks" / f"expert-{expert:02d}.npz"
    archive = read(path.parent / "ready.json")
    token = digest(path)
    assert archive["experts"][str(expert)]["sha256"] == token
    assert archive["master"] == read(trial.MASTER / "ready.json")["bank"]
    with np.load(path) as z:
        ix = np.random.default_rng(813901).choice(len(z["q"]), 3000, replace=False)
        ix = ix.reshape(3, 1000)[rep, :n]
        ids, right = z["ids"][ix], z["right"][ix].astype(bool)
    np.testing.assert_array_equal(ids % 1_000_000, ix)
    original = folder / "original"
    trial.compact_source(original, ids, right)
    xy = np.load(original / "scene.npy")
    local, groups = balance(xy, right, condition_on_support=True)
    counts = np.bincount(right.astype(int), minlength=2)
    observed = int(np.count_nonzero(counts))
    global_weights = 1 / (observed * counts[right.astype(int)])
    trial.write_npz(
        folder / "sampling.npz",
        ids=ids,
        layouts=ix,
        right=right,
        plain=np.full(n, 1 / n),
        local=local,
        **{"global": global_weights},
    )
    for rule in RULES:
        splice.ledger(f"n{n}", rep, rule, original=original)
    splice.prepare(f"n{n}", rep, "diverse", original=original, full_only=True)
    full = folder / "diverse/full"
    strong = read(full / "bank.json")
    support = sum(g["demonstrations"] > 0 for g in groups)
    record(
        receipt,
        dict(
            expert=expert,
            originals=n,
            replicate=rep,
            left=int(counts[0]),
            right=int(counts[1]),
            source_sha256=token,
            groups=groups,
            local_target_covered=support / 4,
            global_target_covered=observed / 2,
            splices=strong,
            sampling_sha256=digest(folder / "sampling.npz"),
        ),
    )
    print(folder, counts, strong, flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    build(int(sys.argv[1]))
