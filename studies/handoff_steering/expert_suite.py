"""Train one task-conditioned steerer per expert law and supervision method."""

import argparse
import csv
import json
import os
import socket
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import digest as sha256
from plunger_bc.successors import delivery_frame
from studies.handoff_steering.expert_full_rollouts import (
    BUDGETS,
    collect,
    proposal_indices,
    proposals,
)
from studies.handoff_steering.expert_roster import TITLES
from studies.handoff_steering.learned_comparison import HASHES, TASKS, fit, load_data, save_data

ARMS = [(policy, method) for policy in TITLES for method in ("direct", "proposal")]


class PortableSuccessor:
    """Replay the previously verified deterministic export of the frozen SAC actor."""

    def __init__(self, task, folder, original_hash):
        self.task = task
        weights = folder / f"skill-{task}.pt"
        receipt = json.loads((folder / "verification.json").read_text())[task]
        assert receipt["original_sha256"] == original_hash
        assert receipt["exported_sha256"] == sha256(weights)
        self.net = torch.jit.load(str(weights), map_location="cpu").eval()

    @torch.inference_mode()
    def act(self, observations):
        x, direction = delivery_frame(observations, self.task, reflect=True)
        scaled = self.net(torch.from_numpy(x)).numpy()
        actions = -1 + (0.5 * (scaled + 1)) * 2
        actions[..., 0] *= direction
        return actions


def disjoint(left, right):
    assert set(map(tuple, left["starts"])).isdisjoint(map(tuple, right["starts"]))


def rate(bank, sides, p):
    return dict(
        draws=sides.size,
        expected_right=float(p.mean()),
        observed_right=float(sides.mean()),
        clearance=float((bank["ending"] >= 0).mean()),
    )


def train_arm(root, arm):
    policy, method = ARMS[arm]
    out = root / policy / method
    out.mkdir(parents=True, exist_ok=True)
    train = load_data(root / "train.npz")
    x, y, sides, p = proposals(train, policy)
    rates = {"train": rate(train, sides, p)}
    assert y.shape == (1024, 1, 2)

    if method == "direct":
        scorer = fit(x, y[:, 0], 731)
    else:
        train_indices, _ = proposal_indices(train, policy)
        endpoint = train["endpoint"][train_indices][:, 0]
        classifier = fit(endpoint, y[:, 0], 732)
        torch.save(classifier.state_dict(), out / "endpoint.pt")
        extra = load_data(root / "extra.npz")
        disjoint(train, extra)
        x_extra, labels, sides_extra, p_extra = proposals(extra, policy)
        assert labels is None and len(x_extra) == 2048
        extra_indices, _ = proposal_indices(extra, policy)
        extra_endpoint = extra["endpoint"][extra_indices][:, 0]
        with torch.inference_mode():
            targets = classifier(torch.from_numpy(extra_endpoint)).sigmoid().numpy()
        scorer = fit(x_extra, targets, 731)
        rates["extra"] = rate(extra, sides_extra, p_extra)
    torch.save(scorer.state_dict(), out / "steerer.pt")

    test = load_data(root / "test.npz")
    disjoint(train, test)
    if method == "proposal":
        disjoint(extra, test)
    np.testing.assert_array_equal(test["starts"][::2], test["starts"][1::2])
    x_test, outcomes, sides_test, p_test = proposals(test, policy)
    assert outcomes.shape == (384, max(BUDGETS), len(TASKS))
    rates["test"] = rate(test, sides_test, p_test)
    with torch.inference_mode():
        scores = scorer(x_test).numpy().reshape(outcomes.shape)
    reports = []
    arrays = {"starts": test["starts"], "proposed_sides": sides_test}
    for k in BUDGETS:
        picks = scores[:, :k].argmax(axis=1)
        selected = outcomes[np.arange(len(outcomes))[:, None], picks, np.arange(2)]
        oracle = outcomes[:, :k].any(axis=1)
        assert np.all(selected <= oracle)
        if k == 1:
            np.testing.assert_array_equal(selected, outcomes[:, 0])
        arrays[f"k{k}_chosen"] = picks
        arrays[f"k{k}_delivered"] = selected
        arrays[f"k{k}_oracle"] = oracle
        reports.append(
            dict(
                policy=policy,
                method=method,
                candidates=k,
                requests_per_skill=len(selected),
                B=selected[:, 0].mean(),
                C=selected[:, 1].mean(),
                mean=selected.mean(),
                oracle=oracle.mean(),
            )
        )
    if method == "proposal":
        idx, _ = proposal_indices(test, policy)
        with torch.inference_mode():
            prob = classifier(torch.from_numpy(test["endpoint"][idx][:, 0])).sigmoid().numpy()
        arrays["endpoint_probabilities_k1"] = prob
    save_data(out / "evaluation.npz", **arrays)
    with (out / "delivery.csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=reports[0])
        writer.writeheader()
        writer.writerows(reports)
    receipt = dict(
        policy=policy,
        method=method,
        trained_on=socket.gethostname(),
        job=os.environ.get("SLURM_ARRAY_JOB_ID"),
        index=arm,
        rates=rates,
        labeled_A=len(train["starts"]),
        A_only=2048 if method == "proposal" else 0,
        steerer_sha256=sha256(out / "steerer.pt"),
    )
    if method == "proposal":
        receipt["classifier_sha256"] = sha256(out / "endpoint.pt")
    (out / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(reports[2], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    sub = parser.add_subparsers(dest="stage", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("split", choices=("train", "extra", "test"))
    prep.add_argument(
        "--successors", type=Path, help="Optional directory with verified TorchScript exports"
    )
    sub.add_parser("fit").add_argument("arm", type=int, choices=range(len(ARMS)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage == "prepare":
        actors = (
            None
            if args.split == "extra" or args.successors is None
            else [
                PortableSuccessor(task, args.successors, digest)
                for task, digest in zip(TASKS, HASHES[1:], strict=True)
            ]
        )
        collect(args.split, args.root, portable=actors)
    else:
        train_arm(args.root, args.arm)


if __name__ == "__main__":
    main()
