"""Propose continuations using only labeled expert observations and actions."""

import numpy as np
from scipy.spatial import cKDTree


def _scale(rows):
    sd = rows.std(axis=0, dtype=np.float64)
    return np.where(sd > np.finfo(np.float64).eps, sd, 1.0)


def _history(data, episodes, ticks):
    """Current observation, last change and previous action, with a reset indicator."""
    base = data["ends"][episodes]
    now = base + ticks
    prev = np.maximum(base, now - 1)
    obs = data["obs"][now].astype(np.float64)
    previous_action = data["actions"][prev] * (ticks > 0)[:, None]
    return np.column_stack((obs, obs - data["obs"][prev], previous_action, ticks == 0))


def _boundaries(ends, episodes):
    lengths = np.diff(ends)[episodes]
    owners = np.repeat(episodes, lengths)
    ticks = np.arange(len(owners)) - np.repeat(np.r_[0, lengths.cumsum()[:-1]], lengths)
    return owners, ticks


def propose(data, labels, rng, budget, *, attempts=6, order_rule="score", ordering_seed=0):
    """Yield (recipient, recipient cut, donor, donor cut, target) in preference order.

    Outcomes are categorical. Observations/actions are numeric vectors recorded before
    and at each action. The search budget counts recipients; each tries one other class.
    """
    if order_rule not in ("score", "uniform-prefix", "diverse"):
        raise ValueError("Unknown candidate ordering")
    order_rng = np.random.default_rng(ordering_seed)
    donor_use = {}
    labels = np.asarray(labels)
    ends = np.asarray(data["ends"])
    if (
        labels.ndim != 1
        or ends.ndim != 1
        or ends.dtype.kind not in "iu"
        or len(ends) != len(labels) + 1
        or ends[0] != 0
        or np.any(np.diff(ends) <= 0)
        or ends[-1] != len(data["obs"])
        or ends[-1] != len(data["actions"])
        or budget < 0
        or attempts < 1
    ):
        raise ValueError("Invalid trajectory boundaries, labels or search budget")
    classes = np.unique(labels)
    budget = min(budget, len(labels))
    if budget == 0 or len(classes) < 2:
        return
    data = dict(
        ends=ends,
        obs=np.asarray(data["obs"]).reshape(ends[-1], -1),
        actions=np.asarray(data["actions"]).reshape(ends[-1], -1),
    )

    # Estimate coordinate scales from the expert bank. No named coordinate or phase.
    sample = rng.choice(len(data["actions"]), min(32768, len(data["actions"])), replace=False)
    owners = np.searchsorted(ends[1:], sample, side="right")
    history_scale = _scale(_history(data, owners, sample - ends[owners]))
    action_scale = _scale(data["actions"][sample])
    hdim = np.sqrt(len(history_scale))
    adim = np.sqrt(len(action_scale))

    pool = rng.choice(len(labels), min(len(labels), 4 * budget), replace=False)
    starts = data["obs"][ends[pool]]
    start_scale = _scale(starts)
    gap = np.full((len(pool), len(classes)), -np.inf)
    donor_pools = []
    for j, target in enumerate(classes):
        available = np.flatnonzero(labels == target)
        donors = rng.choice(available, min(len(available), 8192), replace=False)
        donor_pools.append(donors)
        other = labels[pool] != target
        tree = cKDTree(data["obs"][ends[donors]] / start_scale)
        gap[other, j] = tree.query(starts[other] / start_scale)[0]
    half = budget // 2
    # Randomize ties between alternate labels. Keep half the recipient queries uniform.
    tie_order = rng.permutation(len(classes))
    target_id = tie_order[gap[:, tie_order].argmax(axis=1)]
    if half:
        target_id[:half] = np.where(
            np.isfinite(gap[:half]), rng.random(gap[:half].shape), -1
        ).argmax(1)
    gap_size = gap.max(1)
    chosen = np.r_[
        np.arange(half), half + np.argsort(-gap_size[half:], kind="stable")[: budget - half]
    ]

    for j, target in enumerate(classes):
        recipients = pool[chosen[target_id[chosen] == j]]
        if not len(recipients):
            continue
        de, dt = _boundaries(ends, donor_pools[j])
        if len(dt) > 32768:
            ix = rng.choice(len(dt), 32768, replace=False)
            de, dt = de[ix], dt[ix]
        tree = cKDTree(_history(data, de, dt) / history_scale)
        donor_actions = data["actions"][ends[de] + dt] / action_scale
        k = min(16, len(dt))
        for batch in np.array_split(recipients, (len(recipients) + 63) // 64):
            re, rt = _boundaries(ends, batch)
            dist, nn = tree.query(_history(data, re, rt) / history_scale, k=list(range(1, k + 1)))
            ra = data["actions"][ends[re] + rt] / action_scale
            delta = np.linalg.norm(ra[:, None] - donor_actions[nn], axis=2) / adim
            # Nearby observed histories with distinct next controls make informative proposals.
            # Use log distance affinity and a bounded action discrepancy for scale stability.
            with np.errstate(divide="ignore"):
                score = -0.5 * (dist / hdim) ** 2 + np.log(-np.expm1(-0.5 * delta**2))
            boundaries = np.r_[0, np.diff(ends)[batch].cumsum()]
            for i, recipient in enumerate(batch):
                lo, hi = boundaries[i : i + 2]
                scores = score[lo:hi].ravel()
                different = np.flatnonzero(np.isfinite(scores))
                approximate = dist[lo:hi].ravel()[different] > 0
                order = np.lexsort((-scores[different], approximate))
                choices = different[order]
                if order_rule == "uniform-prefix" and len(choices):
                    # Shuffle times, then retain the strongest available match at each time.
                    _, first = np.unique(choices // k, return_index=True)
                    choices = choices[order_rng.permutation(first)]
                elif order_rule == "diverse":
                    # Break ties within the same proximity tier and a narrow log-score band.
                    tier = (dist[lo:hi].ravel()[choices] > 0).astype(int)
                    bins = np.floor(scores[choices] / 0.05)
                    owners = de[nn[lo:hi].ravel()[choices]]
                    usage = np.array([donor_use.get(int(d), 0) for d in owners])
                    choices = choices[np.lexsort((-scores[choices], usage, -bins, tier))]
                for pick in choices[:attempts]:
                    t, col = divmod(int(pick), k)
                    donor = nn[lo + t, col]
                    if order_rule == "diverse":
                        owner = int(de[donor])
                        donor_use[owner] = donor_use.get(owner, 0) + 1
                    yield int(recipient), t, int(de[donor]), int(dt[donor]), target
