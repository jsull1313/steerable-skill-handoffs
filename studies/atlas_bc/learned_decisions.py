"""Cross-fitted predictive-information chunk selector from the balanced-BC study."""

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from torch import nn
from torch.nn import functional as F


def independent_groups(starts, lineages=None):
    """Keep repeated starts and any shared recipient/donor ancestry in the same fold."""
    _, layout = np.unique(starts, axis=0, return_inverse=True)
    if lineages is None or not len(layout):
        return layout
    _, lineage = np.unique(lineages, return_inverse=True)
    if len(lineage) != len(layout):
        raise ValueError("Each trajectory must have one lineage")
    size = int(layout.max()) + 1
    n = size + int(lineage.max()) + 1
    edges = coo_matrix((np.ones(len(layout), bool), (layout, size + lineage)), shape=(n, n))
    _, groups = connected_components(edges, directed=False)
    return groups[layout]


def _chunks(obs, actions, ends, episodes, chunk):
    starts = ends[episodes]
    counts = (ends[episodes + 1] - starts) // chunk
    bounds = np.r_[0, np.cumsum(counts)]
    order = np.arange(bounds[-1]) - np.repeat(bounds[:-1], counts)
    rows = np.repeat(starts, counts) + order * chunk
    moves = actions[rows[:, None] + np.arange(chunk)].reshape(len(rows), chunk * actions.shape[1])
    previous = np.zeros_like(moves)
    previous[1:] = moves[:-1]
    previous[bounds[:-1]] = 0
    context = np.column_stack((np.repeat(obs[starts], counts, axis=0), obs[rows], previous))
    return context, moves, rows, bounds


def _fit(features, labels, classes):
    """The historical two-hidden-layer predictor, with a categorical head for K > 2."""
    features = torch.as_tensor(features, dtype=torch.float32)
    mean = features.mean(0)
    scale = features.std(0).clamp_min(0.01)
    features = (features - mean) / scale
    binary = classes == 2
    y = torch.as_tensor(labels, dtype=torch.float32 if binary else torch.long)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(20261206)
        model = nn.Sequential(
            nn.Linear(features.shape[1], 64),
            nn.ReLU(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Linear(64, 1 if binary else classes),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        for _ in range(10):
            for batch in torch.randperm(len(y)).split(512):
                logits = model(features[batch])
                loss = (
                    F.binary_cross_entropy_with_logits(logits[:, 0], y[batch])
                    if binary
                    else F.cross_entropy(logits, y[batch])
                )
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
    return model.eval(), mean, scale


@torch.inference_mode()
def _log_probability(head, features, labels):
    model, mean, scale = head
    x = torch.as_tensor(features, dtype=torch.float32)
    logits = model((x - mean) / scale)
    if logits.shape[1] == 1:
        sign = 2 * labels - 1
        return -np.logaddexp(0, -sign * logits[:, 0].numpy())
    return logits.log_softmax(1)[np.arange(len(labels)), labels].numpy()


def _score(obs, actions, ends, episodes, labels, chunk, before, after):
    context, moves, rows, bounds = _chunks(obs, actions, ends, episodes, chunk)
    y = np.repeat(labels, np.diff(bounds))
    gain = (
        _log_probability(after, np.column_stack((context, moves)), y)
        - _log_probability(before, context, y)
    ) / np.log(2)
    if not np.isfinite(gain).all():
        raise ValueError("Nonfinite decision score")
    peak = np.maximum.reduceat(gain, bounds[:-1])
    best = np.where(gain == np.repeat(peak, np.diff(bounds)), rows, np.iinfo(rows.dtype).max)
    return np.minimum.reduceat(best, bounds[:-1]), peak


def learned_anchors(obs, actions, ends, labels, groups, chunk=4):
    """Select the earliest highest-gain complete chunk of each held-out episode.

    Return an absolute frame index and its score in bits per trajectory. -1/NaN
    denotes a short trajectory or an outcome without independent training support.
    """
    ends, labels, groups = map(np.asarray, (ends, labels, groups))
    if (
        labels.ndim != 1
        or groups.shape != labels.shape
        or ends.shape != (len(labels) + 1,)
        or ends.dtype.kind not in "iu"
        or ends[0] != 0
        or (np.diff(ends) <= 0).any()
        or ends[-1] != len(obs)
        or len(obs) != len(actions)
        or chunk < 1
    ):
        raise ValueError(
            "Expected aligned observations/actions, episode boundaries, labels and groups"
        )
    anchors = np.full(len(labels), -1, dtype=np.int64)
    peaks = np.full(len(labels), np.nan)
    complete = np.diff(ends) >= chunk
    eligible = np.flatnonzero(complete)
    group_ids = np.unique(groups[eligible])
    if len(group_ids) < 2 or len(np.unique(labels[eligible])) < 2:
        return anchors, peaks
    obs = np.asarray(obs).reshape(len(obs), -1)
    actions = np.asarray(actions).reshape(len(actions), -1)
    rng = np.random.default_rng(20261206)
    for held in np.array_split(rng.permutation(group_ids), 2):
        test = np.isin(groups, held)
        pool = np.flatnonzero(complete & ~test)
        classes = np.unique(labels[pool])
        if len(classes) < 2:
            continue
        # Bound the fit on large banks at native frequencies, retaining rare class support.
        fit = rng.choice(pool, min(8192, len(pool)), replace=False)
        absent = np.setdiff1d(classes, labels[fit])
        if len(absent):
            fit = np.r_[fit, [rng.choice(pool[labels[pool] == label]) for label in absent]]
        ctx, moves, _, bounds = _chunks(obs, actions, ends, fit, chunk)
        y = np.repeat(np.searchsorted(classes, labels[fit]), np.diff(bounds))
        before = _fit(ctx, y, len(classes))
        after = _fit(np.column_stack((ctx, moves)), y, len(classes))
        scored = np.flatnonzero(complete & test & np.isin(labels, classes))
        for i in range(0, len(scored), 512):
            ep = scored[i : i + 512]
            anchors[ep], peaks[ep] = _score(
                obs, actions, ends, ep, np.searchsorted(classes, labels[ep]), chunk, before, after
            )
    return anchors, peaks
