"""Find outcome-informative action chunks in the archived 960-layout demonstrations."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

HORIZON = 4


def audit_reference(observations, actions):
    """Old hand-coded rule, used only as an evaluation label."""
    moves = (observations[:, 9] > 0.5) & (abs(actions[:, 0]) > 1e-6)
    return np.flatnonzero(moves)[0] // HORIZON


def read_chunks(archive):
    context, action, labels, layouts, counts, reference = [], [], [], [], [], []
    with zipfile.ZipFile(archive) as bundle:
        for name in sorted(n for n in bundle.namelist() if n.startswith("shards/")):
            with np.load(io.BytesIO(bundle.read(name))) as data:
                obs, actions, offsets = data["obs"], data["actions"], data["offsets"]
                side, layout = data["right"], data["layout_seed"]
                for ep in np.flatnonzero(data["replicate"] < 10):
                    start, end = offsets[ep : ep + 2]
                    length = (end - start) // HORIZON
                    t = start + HORIZON * np.arange(length)
                    chunks = actions[start : start + length * HORIZON].reshape(length, -1)
                    previous = np.zeros_like(chunks)
                    previous[1:] = chunks[:-1]
                    first_obs = np.broadcast_to(obs[start], obs[t].shape)
                    context.append(np.concatenate([first_obs, obs[t], previous], axis=1))
                    action.append(chunks)
                    labels.append(side[ep])
                    layouts.append(layout[ep])
                    counts.append(length)
                    reference.append(audit_reference(obs[start:end], actions[start:end]))
    assert np.all(np.array(reference) < counts)
    return (
        np.concatenate(context),
        np.concatenate(action),
        np.array(labels),
        np.array(layouts),
        np.array(counts),
        np.array(reference),
    )


def outcome_predictor(input_dim):
    return nn.Sequential(
        nn.Linear(input_dim, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)
    )


def fit_predictor(features, labels):
    """Fit one outcome predictor with scaling estimated on its training chunks."""
    torch.manual_seed(20261206)
    fit = torch.from_numpy(features)
    mean, scale = fit.mean(0), fit.std(0).clamp(min=0.01)
    fit = (fit - mean) / scale
    y = torch.from_numpy(labels.astype(np.float32))
    model = outcome_predictor(fit.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for _ in range(10):
        for rows in torch.randperm(len(fit)).split(512):
            optimizer.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(fit[rows]).flatten(), y[rows])
            loss.backward()
            optimizer.step()
    return model.eval(), mean, scale


@torch.inference_mode()
def logits(predictor, features):
    model, mean, scale = predictor
    return model((torch.from_numpy(features) - mean) / scale).flatten().numpy()


def predict(features, labels, training):
    """Held-out logits with fixed architecture, schedule, and train-only scaling."""
    return logits(fit_predictor(features[training], labels[training]), features[~training])


def measure(logit_before, logit_after, labels, counts, reference):
    direction = np.where(np.repeat(labels, counts), 1, -1)
    loss_before = np.logaddexp(0, -direction * logit_before) / np.log(2)
    loss_after = np.logaddexp(0, -direction * logit_after) / np.log(2)
    gain = loss_before - loss_after
    offsets = np.r_[0, np.cumsum(counts)]
    peaks = np.array([gain[a:b].argmax() for a, b in zip(offsets[:-1], offsets[1:], strict=True)])
    index = np.arange(len(gain)) - np.repeat(offsets[:-1] + reference, counts)
    region = {}
    for label, mask in [("before", index < 0), ("reference", index == 0), ("after", index > 0)]:
        region[label] = {
            "chunks": int(mask.sum()),
            "mean_gain_bits": float(gain[mask].mean()),
            "before_accuracy": float(((direction * logit_before)[mask] > 0).mean()),
            "after_accuracy": float(((direction * logit_after)[mask] > 0).mean()),
        }
    return {
        "top_at_reference": float((peaks == reference).mean()),
        "uniform_chunk_at_reference": float((1 / counts).mean()),
        "mean_gain_bits": float(gain.mean()),
        "regions": region,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    ctx, actions, original, layouts, counts, reference = read_chunks(args.archive)
    rng = np.random.default_rng(1206)
    groups = np.unique(layouts)
    held = rng.choice(groups, size=len(groups) // 5, replace=False)
    train_episode = ~np.isin(layouts, held)
    train_rows = np.repeat(train_episode, counts)
    shuffled = original.copy()
    for group in groups:
        ix = np.flatnonzero(layouts == group)
        shuffled[ix] = rng.permutation(original[ix])
    results = {
        "train_layouts": len(groups) - len(held),
        "test_layouts": len(held),
        "train_episodes": int(train_episode.sum()),
        "test_episodes": int((~train_episode).sum()),
    }
    for experiment, target in [("actual", original), ("within_layout_shuffle", shuffled)]:
        y = np.repeat(target, counts)
        before = predict(ctx, y, train_rows)
        after = predict(np.column_stack([ctx, actions]), y, train_rows)
        results[experiment] = measure(
            before, after, target[~train_episode], counts[~train_episode], reference[~train_episode]
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
