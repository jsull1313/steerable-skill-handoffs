"""Prepare radial BC banks with equal target mass for each of the three hallways."""

import argparse
import csv
import json
from math import comb
from pathlib import Path

import numpy as np
import torch

from plunger_bc import FourWayPlungerEnv, FourWayScene
from plunger_bc.files import digest, record
from plunger_bc.policy import DiffusionPolicy
from plunger_bc.radial_collection import DEFAULT_EXPERTS, DISKS
from studies.atlas_bc.learned_decisions import learned_anchors
from studies.atlas_bc.resampling import cells
from studies.atlas_bc.verified_splices import propose
from studies.atlas_bc.verified_trial import probe_losses, write_npz
from studies.commute.transfer import weights as adaptive_weights

METHODS = ("global", "local", "donor-diverse")


def subset(data, ids):
    ends = np.r_[0, data["duration"].cumsum()]
    rows = np.concatenate([np.arange(ends[i], ends[i + 1]) for i in ids])
    return {
        **{k: data[k][ids] for k in ("duration", "scene", "episode_start", "outcome", "expert")},
        **{k: data[k][rows] for k in ("obs", "actions")},
        **{k: data[k] for k in ("distance", "rotation")},
    }


def splice(data, env, rng):
    ends = np.r_[0, data["duration"].cumsum()]
    originals = len(ends) - 1
    fields = {
        k: [] for k in ("obs", "actions", "duration", "scene", "episode_start", "outcome", "expert")
    }
    ledger = []
    accepted = set()
    # Disjoint start blocks prevent donor ancestry from crossing decision-focus folds.
    groups = np.empty(originals, dtype=int)
    for group, ids in enumerate(np.array_split(rng.permutation(originals), 4)):
        groups[ids] = group
        block = subset(data, ids)
        block["ends"] = np.r_[0, block["duration"].cumsum()]
        for rec, rcut, don, dcut, target in propose(
            block, block["outcome"], rng, len(ids), order_rule="diverse"
        ):
            rec, don = ids[rec], ids[don]
            if rec in accepted:
                continue
            actions = np.concatenate(
                (
                    data["actions"][ends[rec] : ends[rec] + rcut],
                    data["actions"][ends[don] + dcut : ends[don + 1]],
                )
            )
            start = data["scene"][rec]
            obs, _ = env.reset(
                options={
                    "scene": FourWayScene(
                        float(data["distance"]), tuple(start), int(data["rotation"])
                    )
                }
            )
            centers = np.stack([env.boxes[name] for name in DISKS])
            seen = []
            outcome = -1
            for action in actions:
                seen.append(obs)
                obs, _, done, truncated, info = env.step(action)
                if done or truncated:
                    if done and info["success"] and len(seen) > rcut:
                        outcome = int(np.argmax(centers @ env.boxes["red"]))
                    break
            ledger.append((rec, rcut, don, dcut, target, outcome, len(seen)))
            if outcome != target:
                continue
            accepted.add(rec)
            fields["obs"].append(np.stack(seen))
            fields["actions"].append(actions[: len(seen)])
            fields["duration"].append(len(seen))
            for key in ("scene", "episode_start", "expert"):
                fields[key].append(data[key][rec])
            fields["outcome"].append(outcome)
    if not accepted:
        raise ValueError("No verified donor branches for this expert bank")
    ledger = np.asarray(ledger)
    verified = ledger[ledger[:, 4] == ledger[:, 5]]
    for key, values in fields.items():
        extra = np.concatenate(values) if key in ("obs", "actions") else np.asarray(values)
        data[key] = np.concatenate((data[key], extra))
    return data, np.r_[groups, groups[verified[:, 0]]], ledger


def prepare(bank, output):
    with np.load(bank) as source:
        raw = dict(source)
    metadata = {}
    with FourWayPlungerEnv(hallways=3, render_mode=None) as env:
        for expert in DEFAULT_EXPERTS:
            original = subset(raw, np.flatnonzero(raw["expert"] == expert))
            if len(original["duration"]) != 100 or len(np.unique(original["scene"], axis=0)) != 100:
                raise ValueError(f"Expected 100 distinct original starts for {expert}")
            labels = original["outcome"]
            counts = np.bincount(labels, minlength=3)
            if counts.min() == 0:
                raise ValueError(f"Missing global hallway support for {expert}")
            global_weights = 1 / (3 * counts[labels])
            local = np.zeros(len(labels))
            local_rms = []
            for k in range(3):
                take = labels == k
                area, transport, _ = cells((original["scene"][take] + 1) / 2)
                local[take] = area / 3
                local_rms.append(2 * np.sqrt(transport.sum()))

            augmented, groups, ledger = splice(original.copy(), env, np.random.default_rng(8431))
            ends = np.r_[0, augmented["duration"].cumsum()]
            labels_aug = augmented["outcome"]
            focus, gain = learned_anchors(
                augmented["obs"], augmented["actions"], ends, labels_aug, groups
            )
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(633023)
                starts = augmented["episode_start"]
                model = DiffusionPolicy(
                    obs_dim=augmented["obs"].shape[1], start_dim=starts.shape[1], action_dim=3
                )
            probe = probe_losses({**augmented, "ends": ends}, np.arange(len(starts)), model)
            anchors = np.repeat(starts[:1], 65536, axis=0)
            anchors[:, :2] = np.random.default_rng(81453).uniform(-1, 1, size=(len(anchors), 2))
            # Augmentations inherit their recipient's start lineage for the adaptive mixture.
            _, lineages = np.unique(starts, axis=0, return_inverse=True)
            adaptive, tuning = adaptive_weights(starts, labels_aug, lineages, probe, anchors)
            verified = ledger[ledger[:, 4] == ledger[:, 5]]
            dest = output / expert
            metadata[expert] = dict(
                originals=100,
                original_counts=counts.tolist(),
                local_rms=local_rms,
                verified=len(verified),
                distinct_donors=len(np.unique(verified[:, 2])),
                verified_counts=np.bincount(verified[:, 4], minlength=3).tolist(),
                proposals=len(ledger),
                replay_steps=int(ledger[:, -1].sum()),
                focused_episodes=int((focus >= 0).sum()),
                adaptive_tuning=tuning,
            )
            for method, data, sampling in zip(
                METHODS,
                (original, original, augmented),
                (global_weights, local, adaptive),
                strict=True,
            ):
                np.testing.assert_allclose(
                    np.bincount(data["outcome"], weights=sampling), [1 / 3] * 3, atol=1e-9
                )
                extras = (
                    dict(focus=focus, gain_bits=gain, splice_ledger=ledger, focus_groups=groups)
                    if method == "donor-diverse"
                    else {}
                )
                path = dest / f"{method}.npz"
                write_npz(path, **data, **extras, episode_weights=sampling, method=method)
                metadata[expert][method] = dict(
                    sha256=digest(path), effective_episodes=float(1 / (sampling @ sampling))
                )
    record(
        output / "design.json",
        dict(original_bank_sha256=digest(bank), hallways=list(DISKS), experts=metadata),
    )


def report(experiment, plain):
    """Score paired rollouts against the locally uniform three-hallway target."""
    rows = []
    for expert in DEFAULT_EXPERTS:
        baseline = plain / f"{expert}.npz"
        with np.load(baseline) as panel:
            starts = panel["starts"]
        for method in ("plain", *METHODS):
            dest = experiment / "fits" / method
            files = [baseline] if method == "plain" else sorted(dest.glob(f"{expert}*.npz"))
            if method != "plain" and not (dest / f"{expert}.npz").is_file():
                raise FileNotFoundError(f"Missing final rollouts for {expert}/{method}")
            for path in files:
                meta = json.loads(path.with_suffix(".json").read_text())
                updates = meta["updates"]
                if meta["evaluation_seed"] != 871331:
                    raise ValueError(f"Unexpected rollout seed in {path}")
                if path.stem == expert and updates != 600000:
                    raise ValueError(f"Expected 600,000 updates in {path}")
                with np.load(path) as bank:
                    np.testing.assert_array_equal(bank["starts"], starts)
                    outcomes = bank["outcomes"]
                if outcomes.shape != (128, 16):
                    raise ValueError(f"Unexpected held-out panel in {path}")
                counts = np.stack([(outcomes == value).sum(1) for value in (0, 1, 2, -1)], axis=1)
                frequencies = counts / 16
                # Target has 1/3 unconditional probability in each hallway and no failures.
                tv = 0.5 * np.abs(frequencies - [1 / 3, 1 / 3, 1 / 3, 0]).sum(1)
                availability = 1 - np.array(
                    [[comb(16 - int(c), 4) / comb(16, 4) for c in start] for start in counts[:, :3]]
                )
                rows.append(
                    dict(
                        expert=expert,
                        method=method,
                        updates=updates,
                        clearance=1 - frequencies[:, 3].mean(),
                        empirical_fair_tv=tv.mean(),
                        mean_target_availability_at_4=availability.mean(),
                        starts_seen_all_three=int((counts[:, :3] > 0).all(axis=1).sum()),
                        blue=int(counts[:, 0].sum()),
                        yellow=int(counts[:, 1].sum()),
                        purple=int(counts[:, 2].sum()),
                        failed=int(counts[:, 3].sum()),
                    )
                )
    with (experiment / "scores.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(
            sorted(rows, key=lambda row: (row["expert"], row["method"], row["updates"]))
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser("prepare")
    collect.add_argument("bank", type=Path)
    collect.add_argument("output", type=Path)
    summarize = commands.add_parser("report")
    summarize.add_argument("experiment", type=Path)
    summarize.add_argument("plain", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "prepare":
        prepare(args.bank, args.output)
    else:
        report(args.experiment, args.plain)
