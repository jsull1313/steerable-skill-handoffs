"""Fit and score exact nearest-direction rebalancing on the recorded atlas banks."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from studies.atlas_bc.study import EXPERTS, MASTER, MILLION, ROOT, atlas

SOURCE = Path(os.environ.get("PLUNGER_ATLAS_SOURCE", ROOT))
WIDTH, STOP, SEED = 128, 200_000, 0


def name(expert):
    return f"expert-{expert:02d}"


def prepare(expert):
    from studies.atlas_bc.resampling import balance

    bank = SOURCE / "banks" / f"{name(expert)}.npz"
    parent = read(SOURCE / "banks/ready.json")
    cache = MASTER / "cache"
    assert read(cache / "ready.json")["bank"] == parent["master"]
    token = digest(bank)
    assert token == parent["experts"][str(expert)]["sha256"]
    with np.load(bank) as z:
        ids, right, q = (z[k] for k in ("ids", "right", "q"))
    assert len(ids) == MILLION
    coords = np.load(cache / "scene.npy", mmap_mode="r")[ids]
    weights, groups = balance(coords, right, condition_on_support=(expert == 4))
    observed = [g for g in groups if g["demonstrations"]]
    assert len(observed) == (2 if expert == 4 else 4)
    design = f"Uniform continuous anchors, same-band nearest observed side; parent {token}"
    folder = ROOT / "banks" / name(expert)
    view = folder / "view.npz"
    assert len(np.unique(ids)) == len(ids) and np.all(np.where(right, q, 1 - q) > 0)
    atomic(
        view,
        lambda f: np.savez_compressed(
            f, ids=ids, right=right, propensity=q, density=np.ones(len(ids)), episode_weight=weights
        ),
    )
    record(
        folder / "ready.json",
        dict(
            design=design,
            cache_id=parent["master"],
            episodes=len(ids),
            right=int(right.sum()),
            view_sha256=digest(view),
        ),
    )
    record(
        ROOT / "banks" / name(expert) / "support.json",
        dict(
            parent_sha256=token,
            feasible_request_mass=len(observed) / 4,
            groups=groups,
            ess=float(1 / (weights @ weights)),
            rms_transport=float(np.sqrt(np.mean([g["transport_rms"] ** 2 for g in observed]))),
        ),
    )
    print(name(expert), groups, flush=True)


def _control_sampler(cache, ends, chunk):
    """Reproduce the original upsampling control on its recorded focus offsets."""
    anchors = cache / "anchor.npy"
    focus = np.load(anchors, mmap_mode="r")

    def sample(rng, episodes):
        uniform = episodes[:192]
        times = np.r_[rng.integers(ends[uniform], ends[uniform + 1]), focus[episodes[192:]]]
        return times, None

    return sample, ("upsampling-control", digest(Path(__file__)), digest(anchors))


def train_upsampling_control(root, cache, bank, seed, stop, *, initial_policy=None):
    from studies.atlas_bc.fair_training import fit_weighted_bank

    return fit_weighted_bank(root, cache, bank, seed, stop, _control_sampler, initial_policy)


def fit(expert):
    bank = name(expert)
    train_upsampling_control(ROOT, MASTER / "cache", bank, SEED, STOP)
    dest = ROOT / "fits" / f"{bank}-nearest-s{SEED}"
    state = torch.load(dest / "resume.pt", map_location="cpu", weights_only=True)
    final_ema = dest / f"ema-{STOP}.pt"
    ema = torch.load(final_ema, map_location="cpu", weights_only=True)
    assert state["step"] == STOP and ema["actor_config"]["hidden"] == WIDTH
    assert all(torch.equal(ema["actor"][k], v) for k, v in state["ema"].items())
    meta = read(final_ema.with_suffix(".json"))
    assert meta["sha256"] == digest(final_ema) and meta["view"] == state["signature"][0]
    path = dest / f"raw-{STOP}.pt"
    atomic(
        path, lambda f: torch.save(dict(actor_config=ema["actor_config"], actor=state["raw"]), f)
    )
    record(path.with_suffix(".json"), dict(meta, variant="raw", sha256=digest(path)))


def evaluate_pair(expert):
    from studies.atlas_bc.measure import evaluate

    for variant in ("raw", "ema"):
        dest = ROOT / "evaluation" / name(expert) / variant
        weights = ROOT / "fits" / f"{name(expert)}-nearest-s{SEED}" / f"{variant}-{STOP}.pt"
        evaluate(expert, WIDTH, STOP, weights=weights, dest=dest, variant=variant)


def report():
    rows = []
    for expert in EXPERTS:
        bank = name(expert)
        support = read(ROOT / "banks" / bank / "support.json")
        for variant in ("raw", "ema"):
            dest = ROOT / "evaluation" / bank / variant
            data = read(dest / "results.json")
            assert (data["expert"], data["variant"], data["updates"]) == (expert, variant, STOP)
            assert data["weights"] == read(dest / "surface.json")["weights"]
            assert data["weights"] == read(dest / "repeated.json")["weights"]
            assert (dest / "surfaces.npz").is_file() and (
                dest / "rollouts-and-surfaces.png"
            ).is_file()
            m = data["repeated"]
            assert m["trials"] == 512 * 256 and data["surface"]["trials"] == 131072
            rows.append(
                dict(
                    expert=expert,
                    name=atlas.DESIGNS[expert][0],
                    weights=variant,
                    fair_rms_pp=m["fair_rms_pp"],
                    fair_mse=m["fair_mse"],
                    valid_starts=m["valid"],
                    clearance=m["success"],
                    J4=m["J4"],
                    feasible_request_mass=support["feasible_request_mass"],
                )
            )
    record(ROOT / "summary.json", rows)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="mode", required=True)
    for stage in ("prepare", "train", "eval"):
        stages.add_parser(stage).add_argument("index", type=int, choices=range(len(EXPERTS)))
    stages.add_parser("report")
    args = parser.parse_args()
    if args.mode == "report":
        report()
    else:
        {"prepare": prepare, "train": fit, "eval": evaluate_pair}[args.mode](EXPERTS[args.index])
