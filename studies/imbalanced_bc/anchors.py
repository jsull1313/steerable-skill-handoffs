"""Cross-fit predictive-information selectors on the permitted demonstration banks."""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
from branch_detection import HORIZON, fit_predictor, logits, outcome_predictor
from design import DYNAMIC, PER_SIDE, SCENES, atomic, record
from learning import open_data

BANK_SIZE = 1000


def episode_ids(cells, slots, nright, bank_size=BANK_SIZE):
    """Convert compact bank slots to archived left-first, right-second episode IDs."""
    nleft = bank_size - nright
    return 2 * PER_SIDE * cells + slots + np.where(slots >= nleft, PER_SIDE - nleft, 0)


def observe(data, rows):
    if "obs" in data:
        return data["obs"][rows]
    obs = data["templates"][data["template_id"][rows]]
    obs[:, DYNAMIC] = data["dynamic"][rows]
    return obs


def chunks(data, episodes):
    starts = data["ends"][episodes]
    counts = (data["ends"][episodes + 1] - starts) // HORIZON
    if np.any(counts < 1):
        raise ValueError("An episode has no complete action chunk")
    offsets = np.r_[0, counts.cumsum()]
    order = np.arange(offsets[-1]) - np.repeat(offsets[:-1], counts)
    row = np.repeat(starts, counts) + HORIZON * order
    actions = data["actions"][row[:, None] + np.arange(HORIZON)].reshape(len(row), -1)
    previous = np.zeros_like(actions)
    previous[1:] = actions[:-1]
    previous[offsets[:-1]] = 0
    context = np.column_stack([np.repeat(observe(data, starts), counts, axis=0),
                               observe(data, row), previous])
    return context, actions, row, offsets


def predictor_slots(ncells, nright, bank_size):
    """Select 20 distinct episodes per start at the native fold-wide side ratio."""
    rng = np.random.default_rng(1206)
    nleft = bank_size - nright
    base, remainder = np.divmod(20 * nleft, bank_size)
    if np.ndim(nright) == 0:
        per_cell = np.full(ncells, base)
        extra = round(ncells * remainder / bank_size)
        if extra:
            per_cell[rng.choice(ncells, extra, replace=False)] += 1
    else:
        # Randomized systematic rounding gives each cell its native expected quota.
        order = rng.permutation(ncells)
        cumulative = np.r_[0, np.cumsum(remainder[order], dtype=np.int64)]
        increments = np.diff((cumulative + rng.integers(bank_size)) // bank_size)
        per_cell = base.copy()
        per_cell[order] += increments
    left = np.broadcast_to(nleft, (ncells,))
    right = np.broadcast_to(nright, (ncells,))
    return np.stack([np.r_[rng.choice(available_left, n, replace=False), available_left + rng.choice(r, 20 - n, replace=False)]
                     for available_left, r, n in zip(left, right, per_cell, strict=True)])


def training_set(data, cells, nright, bank_size=BANK_SIZE):
    local = nright if np.ndim(nright) == 0 else nright[cells]
    slots = predictor_slots(len(cells), local, bank_size)
    local = local if np.ndim(local) == 0 else local[:, None]
    eps = episode_ids(cells[:, None], slots, local, bank_size).ravel()
    ctx, acts, _, offsets = chunks(data, eps)
    return ctx, acts, np.repeat((slots >= bank_size - local).ravel(), np.diff(offsets))


def score_episodes(data, episodes, right, before, after):
    ctx, actions, row, offsets = chunks(data, episodes)
    sign = np.repeat(np.where(right, 1, -1), np.diff(offsets))
    prior = logits(before, ctx)
    updated = logits(after, np.column_stack([ctx, actions]))
    bits = (np.logaddexp(0, -sign * prior) - np.logaddexp(0, -sign * updated)) / np.log(2)
    if not np.isfinite(bits).all():
        raise ValueError("Nonfinite chunk score")
    best = np.maximum.reduceat(bits, offsets[:-1])
    candidates = np.where(bits == np.repeat(best, np.diff(offsets)), row, np.iinfo(row.dtype).max)
    return np.minimum.reduceat(candidates, offsets[:-1]), best


def audit_reference(data, episodes):
    """Independent diagnostic, computed only after selecting the learned anchors."""
    starts = data["ends"][episodes]
    lengths = data["ends"][episodes + 1] - starts
    offsets = np.r_[0, lengths.cumsum()]
    rows = np.repeat(starts, lengths) + np.arange(offsets[-1]) - np.repeat(offsets[:-1], lengths)
    moving = (data["templates"][data["template_id"][rows], 9] > 0.5) & (
        abs(data["actions"][rows, 0]) > 1e-6)
    first = np.minimum.reduceat(np.where(moving, rows, np.iinfo(rows.dtype).max), offsets[:-1])
    if np.any(first >= starts + lengths):
        raise ValueError("Reference event absent during detector audit")
    return starts + HORIZON * ((first - starts) // HORIZON)


def save_predictors(path, before, after):
    payload = [dict(weights=model.state_dict(), mean=mean, scale=scale)
               for model, mean, scale in (before, after)]
    atomic(path, lambda f: torch.save(payload, f))


def load_predictors(path):
    heads = []
    # Loading a scoring model must not advance the caller's random stream.
    with torch.random.fork_rng(devices=[]):
        for head in torch.load(path, weights_only=True, map_location="cpu"):
            model = outcome_predictor(head["mean"].numel())
            model.load_state_dict(head["weights"])
            heads.append((model.eval(), head["mean"], head["scale"]))
    return heads


def prepare(cache, dest, nright, fold, bank_size=BANK_SIZE, bank_name=None, keep_predictors=False):
    tic = time.monotonic()
    torch.set_num_threads(2)
    data = open_data(cache)
    splits = np.array_split(np.random.default_rng(20261206).permutation(len(SCENES)), 2)
    fit_cells, test_cells = np.sort(splits[1 - fold]), np.sort(splits[fold])
    ctx, acts, labels = training_set(data, fit_cells, nright, bank_size)
    before = fit_predictor(ctx, labels)
    after = fit_predictor(np.column_stack([ctx, acts]), labels)
    del ctx, acts, labels
    anchors = np.empty((len(test_cells), bank_size), np.int32)
    matches = np.zeros(2, np.int64)
    count = np.zeros(2, np.int64)
    gain = np.zeros(2)
    for i in range(0, len(test_cells), 4):
        cells = test_cells[i:i + 4]
        slots = np.broadcast_to(np.arange(bank_size), (len(cells), bank_size))
        local = nright if np.ndim(nright) == 0 else nright[cells, None]
        eps = episode_ids(cells[:, None], slots, local, bank_size).ravel()
        right = (slots >= bank_size - local).ravel()
        selected, best = score_episodes(data, eps, right, before, after)
        anchors[i:i + len(cells)] = selected.reshape(len(cells), -1)
        reference = audit_reference(data, eps)
        for side in (0, 1):
            mask = right == side
            count[side] += mask.sum()
            matches[side] += np.sum(selected[mask] == reference[mask])
            gain[side] += best[mask].sum()
    key = nright if bank_name is None else bank_name
    outfile = dest / f"anchors-{key}-{fold}.npz"
    if keep_predictors:
        save_predictors(outfile.with_suffix(".pt"), before, after)
    atomic(outfile, lambda f: np.savez(f, cells=test_cells, anchors=anchors, nright=nright, fold=fold))
    audit = dict(right_per_start=nright if np.ndim(nright) == 0 else [int(nright.min()), int(nright.max())], per_start=bank_size, fold=fold, train_starts=len(fit_cells),
                 test_starts=len(test_cells), predictor_episodes=20 * len(fit_cells),
                 selection="argmax realized log2 probability gain; earliest tied complete chunk",
                 matches_left_right=matches.tolist(), episodes_left_right=count.tolist(),
                 agreement_left_right=(matches / count).tolist(), mean_peak_bits_left_right=(gain / count).tolist(),
                 seconds=time.monotonic() - tic)
    record(outfile.with_suffix(".json"), audit)
    print(audit, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cache", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("task", type=int, choices=range(4))
    args = parser.parse_args()
    bank, fold = divmod(args.task, 2)
    prepare(args.cache, args.dest, (600, 900)[bank], fold)
