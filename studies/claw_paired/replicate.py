"""Train the archived splice-adaptive recipe on the matched score-ordered banks."""

import sys
from types import SimpleNamespace

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from studies.atlas_bc import verified_trial as trial
from studies.atlas_bc.fair_training import fit_weighted_bank, learned_sampler
from studies.claw_confirm.protocol import verified
from studies.claw_round.common import OUT, SOURCE
from studies.commute.base import make_view
from studies.policy_adaptation import evaluation

LAST = OUT.parent / "claw-four-20261207-NajFj3"


def bank(case, rep, rule):
    return LAST / f"banks/{case}/b{rep}/{rule}/full"


def prepare(case, rep):
    home = OUT / f"replication/{case}/b{rep}"
    receipts = {}
    recipients = None
    for rule in ("score", "diverse"):
        base = bank(case, rep, rule)
        with np.load(base.parent / "ledger.npz") as z:
            rows = z["rows"]
            if recipients is None:
                recipients = z["recipients"]
            else:
                np.testing.assert_array_equal(recipients, z["recipients"])
        info = read(base / "bank.json")
        rows = rows[rows[:, -1].cumsum() <= info["budget"]]
        with np.load(base / "accepted.npz") as z:
            np.testing.assert_array_equal(z["proposals"], rows[rows[:, 4] == rows[:, 5], :5])
        assert int(rows[:, -1].sum()) == info["steps"]
        receipts[rule] = dict(**info, ledger_sha256=digest(base.parent / "ledger.npz"))
    assert receipts["score"]["budget"] == receipts["diverse"]["budget"]
    cache = bank(case, rep, "score") / "augmented"
    make_view(home, cache, trial.bank(cache), np.load(cache / "lineage.npy"))
    record(home / "pair.json", dict(recipients=len(recipients), banks=receipts))
    print(case, rep, receipts, flush=True)


def pair(case, rep, seed):
    home = OUT / f"replication/{case}/b{rep}"
    read(home / "pair.json")
    fit = fit_weighted_bank(
        home, bank(case, rep, "score") / "augmented", "self", seed, 200000, learned_sampler
    )
    candidate = bank(case, rep, "diverse") / f"generic/fits/self-nearest-s{seed}"
    design = SimpleNamespace(
        test_starts=512,
        test_repeats=256,
        chain_starts=64,
        chain_repeats=2,
        panel_seed_offset=6023100,
    )
    assets = evaluation.steering_assets(SOURCE)
    dest = home / f"s{seed}"
    summary = {}
    for arm, directory in (("original", fit), ("diverse", candidate)):
        path = verified(directory / "ema-200000.pt")
        meta = read(path.with_suffix(".json"))
        assert (
            meta["seed"] == seed
            and meta["updates"] == 200000
            and meta["time_sampling"] == "learned"
        )
        summary[arm] = evaluation.evaluate(dest / arm, path, design, assets)
    with np.load(dest / "original/outcomes.npz") as a, np.load(dest / "diverse/outcomes.npz") as b:
        np.testing.assert_array_equal(a["starts"], b["starts"])
    record(
        dest / "pair.json",
        dict(metrics=summary, delta_J4=summary["diverse"]["J4"] - summary["original"]["J4"]),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    op, case, *args = sys.argv[1:]
    {"prepare": prepare, "pair": pair}[op](case, *map(int, args))
