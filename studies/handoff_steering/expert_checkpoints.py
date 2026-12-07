"""Track every classifier and steerer fit on paired held-out expert rollouts."""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from studies.handoff_steering.expert_full_rollouts import proposal_indices, proposals
from studies.handoff_steering.expert_suite import ARMS, disjoint
from studies.handoff_steering.learned_comparison import fit, load_data

BUDGETS = (4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 1024)
STEPS = (0, 1, 2, 4, 8, 16, 32, 64, 128, 256, 400, 650)
REPEATS = 8
K = 4


def write_rows(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def balanced_panel(test):
    # Choose equal numbers of layouts from each blue starting band, preserve both
    # repeats, and take both physical red-parking outcomes from the first candidate.
    starts = test["starts"]
    np.testing.assert_array_equal(starts[::2], starts[1::2])
    blue = starts[::2, 0]
    half = min(np.sum(blue < 0), np.sum(blue > 0))
    rng = np.random.default_rng(481735)
    layouts = np.concatenate(
        [rng.choice(np.flatnonzero(group), half, replace=False) for group in (blue < 0, blue > 0)]
    )
    rows = (2 * layouts[:, None] + np.arange(2)).ravel()
    x = test["endpoint"][rows, 0].reshape(-1, 33)
    y = test["delivered"][rows, 0].reshape(-1, 2)
    return torch.from_numpy(x), y


def panels(test, policy):
    idx, _ = proposal_indices(test, policy)
    row, _, side = idx
    first = (row[:, 0], 0, side[:, 0])
    classifiers = {
        "on_policy": (torch.from_numpy(test["endpoint"][first]), test["delivered"][first]),
        "balanced": balanced_panel(test),
    }
    x, labels, _, _ = proposals(test, policy)
    x = x.reshape(len(labels), labels.shape[1], -1)[:, :K].reshape(-1, x.shape[-1])
    return classifiers, x, labels[:, :K]


@torch.inference_mode()
def classifier_metrics(model, data):
    x, y = data
    prob = model(x).sigmoid()
    p = prob.numpy()
    accuracy = ((p >= 0.5) == y).mean(axis=0)
    brier = ((p - y) ** 2).mean(axis=0)
    return dict(
        B_accuracy=accuracy[0],
        C_accuracy=accuracy[1],
        accuracy=accuracy.mean(),
        B_brier=brier[0],
        C_brier=brier[1],
        brier=brier.mean(),
        endpoints=len(y),
    ), prob


@torch.inference_mode()
def steerer_metrics(model, x, labels):
    scores = model(x).reshape(labels.shape)
    picks = scores.argmax(dim=1)
    chosen = labels[np.arange(len(labels))[:, None], picks.numpy(), np.arange(2)]
    available = labels.any(axis=1)
    assert np.all(chosen <= available)
    baseline = labels[:, 0].mean()
    assert baseline == 0.5
    oracle, delivery = available.mean(), chosen.mean()
    gain = (delivery - baseline) / (oracle - baseline) if oracle > baseline else None
    if gain is None:
        assert np.all(labels == labels[:, :1])
    return dict(
        B_delivery=chosen[:, 0].mean(),
        C_delivery=chosen[:, 1].mean(),
        delivery=delivery,
        baseline=baseline,
        oracle=oracle,
        fraction_of_gain=gain,
        requests_per_skill=len(chosen),
    ), picks.to(torch.uint8)


def state(model):
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def run_arm(root, arm, *, budgets=BUDGETS, repeats=REPEATS):
    policy, method = ARMS[arm]
    train, test = [load_data(root / "banks" / f"{name}.npz") for name in ("train", "test")]
    disjoint(train, test)
    train_x, labels, train_sides, _ = proposals(train, policy)
    idx, _ = proposal_indices(train, policy)
    endpoints, y = train["endpoint"][idx][:, 0], labels[:, 0]
    classifier_panels, test_x, outcomes = panels(test, policy)
    assert len(y) == 1024 and outcomes.shape == (384, K, 2)
    if method == "proposal":
        extra = load_data(root / "banks" / "extra.npz")
        disjoint(train, extra)
        disjoint(extra, test)
        extra_x, absent, _, _ = proposals(extra, policy)
        idx, _ = proposal_indices(extra, policy)
        extra_endpoints = torch.from_numpy(extra["endpoint"][idx][:, 0])
        assert absent is None and len(extra_x) == 2048

    def fit_budget(prefix, subset, rep):
        n = len(subset)
        info = dict(
            policy=policy,
            method=method,
            repeat=rep,
            labeled_A=n,
            successor_runs=2 * n,
            train_right=int(train_sides[subset].sum()),
            train_B_success=int(y[subset, 0].sum()),
            train_C_success=int(y[subset, 1].sum()),
        )
        records = []
        bundle = {"info": info, "subset": torch.from_numpy(subset.copy()), "steerer": {}}
        if method == "proposal":
            bundle["classifier"] = {}

            def record_classifier(step, model):
                ckpt = {"weights": state(model)}
                for panel, data in classifier_panels.items():
                    stats, ckpt[panel] = classifier_metrics(model, data)
                    records.append(
                        dict(
                            **info,
                            stage="classifier",
                            panel=panel,
                            updates=step,
                            prior_classifier_updates=0,
                            A_only=0,
                            **stats,
                        )
                    )
                bundle["classifier"][step] = ckpt

            classifier = fit(
                endpoints[subset],
                y[subset],
                732 + 2 * rep,
                checkpoints=STEPS,
                on_checkpoint=record_classifier,
            )
            with torch.inference_mode():
                targets = classifier(extra_endpoints).sigmoid().numpy()
            x_fit = extra_x
        else:
            x_fit, targets = train_x[subset], y[subset]

        def record_steerer(step, model):
            stats, choices = steerer_metrics(model, test_x, outcomes)
            bundle["steerer"][step] = {"weights": state(model), "choices": choices}
            records.append(
                dict(
                    **info,
                    stage="steerer",
                    panel="on_policy",
                    updates=step,
                    prior_classifier_updates=650 if method == "proposal" else 0,
                    A_only=2048 if method == "proposal" else 0,
                    **stats,
                )
            )

        fit(x_fit, targets, 731 + 2 * rep, checkpoints=STEPS, on_checkpoint=record_steerer)
        assert len(records) == len(STEPS) * (3 if method == "proposal" else 1)
        tmp = prefix.with_suffix(".pt.tmp")
        torch.save(bundle, tmp)
        tmp.replace(prefix.with_suffix(".pt"))
        write_rows(prefix.with_suffix(".csv"), records)
        print(f"{policy} {method} repeat={rep} labels={n} checkpoints={len(STEPS)}", flush=True)

    for rep in range(repeats):
        order = np.random.default_rng(710100 + rep).permutation(len(y))
        folder = root / "results" / policy / method / f"repeat-{rep}"
        folder.mkdir(parents=True, exist_ok=True)
        for n in budgets:
            prefix = folder / f"n{n:04d}"
            if prefix.with_suffix(".csv").exists() and prefix.with_suffix(".pt").exists():
                continue
            fit_budget(prefix, order[:n], rep)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("arm", type=int, choices=range(len(ARMS)))
    args = parser.parse_args()
    torch.set_num_threads(1)
    run_arm(args.root, args.arm)
