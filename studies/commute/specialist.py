"""Paired specialist acquisition with matched replay steps and accepted-bank sizes."""

import sys

import numpy as np
import torch

from studies.atlas_bc.fair_training import fit_weighted_bank, learned_sampler
from studies.atlas_bc.splice_replay import replay_batch
from studies.atlas_bc.verified_splices import propose
from studies.commute.base import ARCHIVE, ROOT, focus_view, record, score, trial

ARMS = ("score", "uniform-prefix", "diverse")


def acquire(arm):
    data = trial.bank(ARCHIVE / "e04/original")
    proposals = {}
    for row in propose(
        data, data["side"], np.random.default_rng(914036), 2048, order_rule=arm, ordering_seed=349
    ):
        proposals.setdefault(row[0], []).append(row)
    rows = []
    done = set()
    for rank in range(6):
        pending = [v[rank] for k, v in proposals.items() if k not in done and len(v) > rank]
        for i in range(0, len(pending), 128):
            batch = np.asarray(pending[i : i + 128], int)
            o, accepted, steps = replay_batch(data, batch, return_steps=True)
            rows.extend(np.column_stack((batch, o, steps)))
            done.update(ep[0] for ep in accepted)
    out = ROOT / "specialist" / arm
    arr = np.asarray(rows)
    np.testing.assert_equal(len(proposals), 2048)
    trial.write_npz(out / "ledger.npz", ledger=arr, recipients=np.array(sorted(proposals)))
    record(
        out / "acquisition.json",
        dict(accepted=len(done), steps=int(arr[:, -1].sum()), attempts=len(arr)),
    )


def matched(arm):
    data = trial.bank(ARCHIVE / "e04/original")
    dest = ROOT / "specialist" / arm
    ledgers = {}
    recipients = None
    for method in ARMS:
        with np.load(ROOT / "specialist" / method / "ledger.npz") as f:
            if recipients is not None:
                np.testing.assert_array_equal(recipients, f["recipients"])
            recipients = f["recipients"]
            ledgers[method] = f["ledger"]
    limit = min(int(a[:, -1].sum()) for a in ledgers.values())
    hits = {}
    for method, a in ledgers.items():
        panel = a[a[:, -1].cumsum() <= limit]
        hits[method] = panel[panel[:, 4] == panel[:, 5]]
    size = min(map(len, hits.values()))
    if not size:
        raise ValueError("No common accepted-bank size")
    chosen = np.random.default_rng(914037).choice(len(hits[arm]), size, replace=False)
    selected = hits[arm][np.sort(chosen), :5]
    eps = []
    for i in range(0, size, 128):
        batch = selected[i : i + 128]
        o, saved = replay_batch(data, batch)
        np.testing.assert_array_equal(o, batch[:, 4])
        eps.extend(saved)
    groups = trial.add_episodes(dest / "augmented", data, eps)
    focus_view(dest, dest / "augmented", groups)
    record(
        dest / "match.json",
        dict(
            step_limit=limit,
            verified_at_limit={k: len(v) for k, v in hits.items()},
            matched_size=size,
            distinct_donors=len(set(selected[:, 2])),
            reconstruction_replays=size,
        ),
    )


def fit(arm, seed):
    dest = ROOT / "specialist" / arm
    fits = fit_weighted_bank(dest, dest / "augmented", "self", seed, 25000, learned_sampler)
    score(dest / f"eval-s{seed}", fits / "ema-25000.pt")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "fit":
        fit(sys.argv[2], int(sys.argv[3]))
    elif sys.argv[1] == "acquire":
        acquire(sys.argv[2])
    else:
        matched(sys.argv[2])
