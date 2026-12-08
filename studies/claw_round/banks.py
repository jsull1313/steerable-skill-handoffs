"""Equal-step ledger reconstruction and acquisition by weighting factorial."""

import sys

import numpy as np
import torch

from plunger_bc.batched import MirroredBatch
from plunger_bc.files import digest, read, record
from plunger_bc.policy import DiffusionPolicy
from studies.atlas_bc import verified_trial as trial
from studies.atlas_bc.fair_training import fit_weighted_bank, learned_sampler
from studies.atlas_bc.splice_replay import replay_batch
from studies.atlas_bc.study import uniform
from studies.atlas_bc.verified_splices import propose
from studies.claw_round.common import OUT, PRIOR, score
from studies.commute.base import ARCHIVE, focus_view
from studies.commute.transfer import weights


def e17_ledger(arm):
    data = trial.bank(ARCHIVE / "e17/original")
    grouped = {}
    for row in propose(data, data["side"], np.random.default_rng(914049), 2048, order_rule=arm):
        grouped.setdefault(row[0], []).append(row)
    done = set()
    ledger = []
    for rank in range(6):
        pending = [rs[rank] for key, rs in grouped.items() if key not in done and len(rs) > rank]
        for i in range(0, len(pending), 128):
            batch = np.asarray(pending[i : i + 128], int)
            o, accepted, steps = replay_batch(data, batch, return_steps=True)
            ledger.append(np.column_stack((batch, o, steps)))
            done.update(x[0] for x in accepted)
    trial.write_npz(
        OUT / "banks/e17" / arm / "ledger.npz",
        ledger=np.concatenate(ledger),
        recipients=np.array(sorted(grouped)),
    )


def prepare(case, arm):
    dest = OUT / "banks" / case / arm
    src = PRIOR / "specialist" if case == "e04" else OUT / "banks/e17"
    arms = ("score", "uniform-prefix", "diverse") if case == "e04" else ("score", "diverse")
    ledgers = {}
    recipients = []
    for rule in arms:
        with np.load(src / rule / "ledger.npz") as f:
            ledgers[rule] = f["ledger"]
            recipients.append(f["recipients"])
    for ids in recipients[1:]:
        np.testing.assert_array_equal(ids, recipients[0])
    limit = min(int(ledger[:, -1].sum()) for ledger in ledgers.values())
    data = trial.bank(ARCHIVE / case / "original")
    a = ledgers[arm]
    a = a[a[:, -1].cumsum() <= limit]
    hits = a[a[:, 4] == a[:, 5], :5]
    if case == "e04":
        assert (
            limit == 88547
            and len(hits) == {"score": 2000, "diverse": 1708, "uniform-prefix": 431}[arm]
        )
    episodes = []
    for i in range(0, len(hits), 128):
        batch = hits[i : i + 128]
        o, saved = replay_batch(data, batch)
        np.testing.assert_array_equal(o, batch[:, 4])
        episodes.extend(saved)
    cache = dest / "augmented"
    groups = trial.add_episodes(cache, data, episodes)
    focus_view(dest / "archived", cache, groups)
    record(
        dest / "receipt.json",
        dict(
            limit=limit,
            steps=int(a[:, -1].sum()),
            accepted=len(episodes),
            original=len(data["side"]),
            distinct_donors=len(set(hits[:, 2])),
            ledger=digest(src / arm / "ledger.npz"),
        ),
    )


def generic(case, arm):
    home = OUT / "banks" / case / arm
    cache = home / "augmented"
    data = trial.bank(cache)
    groups = trial.independent_groups(data["episode_start"], np.load(cache / "lineage.npy"))
    torch.manual_seed(633023)
    model = DiffusionPolicy(hidden=128, obs_dim=33, start_dim=30).eval()
    # Only calibration trajectories enter the probe-loss regression in transfer.weights.
    probe = np.zeros(len(groups))
    for label in np.unique(data["side"]):
        ii = np.flatnonzero(data["side"] == label)
        chosen = np.random.default_rng(75813).choice(ii, min(4096, len(ii)), replace=False)
        probe[chosen] = trial.probe_losses(data, chosen, model)
    anchors = MirroredBatch(uniform(65536, 81453)).raw() / 2
    w, info = weights(data["episode_start"], data["side"], groups, probe, anchors)
    assert np.isclose(w.sum(), 1)
    dest = home / "generic/banks/self"
    trial.write_npz(dest / "view.npz", ids=np.arange(len(w)), episode_weight=w)
    record(
        dest / "ready.json",
        dict(view_sha256=digest(dest / "view.npz"), cache_id=read(cache / "ready.json")["bank"]),
    )
    record(home / "generic/weights.json", info)


def fit(case, arm, mode, seed):
    home = OUT / "banks" / case / arm
    for n in (25000, 200000):
        fitdir = fit_weighted_bank(
            home / mode, home / "augmented", "self", seed, n, learned_sampler
        )
        score(home / mode / f"s{seed}/eval-{n}", fitdir / f"ema-{n}.pt")


if __name__ == "__main__":
    torch.set_num_threads(1)
    stage, *a = sys.argv[1:]
    if stage == "fit":
        fit(*a[:3], int(a[3]))
    elif stage == "ledger":
        e17_ledger(*a)
    elif stage == "prepare":
        prepare(*a)
    elif stage == "generic":
        generic(*a)
    else:
        raise ValueError(stage)
