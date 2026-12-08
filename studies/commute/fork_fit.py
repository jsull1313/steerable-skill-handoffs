"""Direct counterfactual BC and held-out, executed action ranking from a shared fork panel."""

import sys

import numpy as np
import torch
from torch import nn

from plunger_bc.files import read, record
from studies.commute.base import ROOT, paths, score, trial
from studies.commute.branches import frozen
from studies.commute.learning import Chunks, Episodes, Learner


def load(folder, rule):
    with np.load(folder / "histories.npz") as h, np.load(folder / (rule + ".npz")) as a:
        return dict(h), dict(a)


def marginal(peers, outcomes):
    return ((outcomes >= 0) & (peers[:, None, None, :] != outcomes[:, :, :, None]).all(-1)) * 0.5


def complete(h, a):
    offsets = np.r_[0, a["duration"].cumsum()]
    owners = a["owner"]
    outcomes = a["outcomes"].ravel()
    keep = np.flatnonzero(outcomes >= 0)
    owners = owners[keep]
    data = {
        "xy": h["xy"][owners],
        "episode_start": h["start"][owners],
        "side": outcomes[keep] == 1,
        "duration": h["cut"][owners] + a["duration"][keep],
    }
    for k, prefix in (("obs", "prefix_obs"), ("actions", "prefix_act")):
        parts = []
        for i, j in zip(keep, owners, strict=True):
            parts.extend((h[prefix][j, : h["cut"][j]], a[k][offsets[i] : offsets[i + 1]]))
        data[k] = np.concatenate(parts)
    data["ends"] = np.r_[0, data["duration"].cumsum()]
    groups = trial.independent_groups(data["episode_start"])
    anchors, _ = trial.learned_anchors(
        data["obs"], data["actions"], data["ends"], data["side"], groups
    )
    w, _ = trial.weights(data, groups, 60931)
    return Episodes(data, anchors, w)


def actor_fit(seed, rule, mode):
    folder = ROOT / "branches" / f"s{seed}"
    h, a = load(folder / "train", rule)
    q = marginal(h["peers"], a["outcomes"]).mean(-1)
    if mode == "complete":
        bank = complete(h, a)
    else:
        # Exponential weighting of within-history measured advantages stays bounded.
        weights = np.exp(2 * (q - q.mean(1, keepdims=True)))
        weights /= weights.sum(1, keepdims=True)
        duration = a["duration"].reshape(a["outcomes"].shape).max(-1)
        mask = np.repeat(np.arange(4) < duration[:, :, None], 2, axis=2)
        bank = Chunks(
            np.repeat(h["obs"], 3, axis=0),
            np.repeat(h["start"], 3, axis=0),
            h["candidates"].reshape(-1, 4, 2),
            mask.reshape(-1, 8),
            weights.ravel(),
        )
    student = Learner(frozen(seed), seed)
    out = folder / f"{rule}-{mode}"
    policy = student.update(
        Episodes.base(paths("adapt", seed)), bank, 25000, out, checkpoints=(256, 2500)
    )
    for step in (256, 2500, 25000):
        score(out / f"eval-{step}", out / f"ema-{step}.pt")
    record(
        out / "result.json",
        dict(
            rule=rule,
            mode=mode,
            contrast_histories=int((np.ptp(q, axis=1) > 0).sum()),
            actual_cost=read(folder / "train/receipt.json")["rules"][rule],
            policy=str(policy),
        ),
    )


def features(h, kind):
    x = h["start"] if kind == "start" else h["hist"]
    x = np.repeat(x[:, None], 3, axis=1)
    if kind == "chunk":
        x = np.concatenate((x, h["candidates"].reshape(len(x), 3, -1)), axis=-1)
    return x.reshape(-1, x.shape[-1]).astype(np.float32)


def fit_probs(train_x, target, width, seed):
    x = torch.tensor(train_x)
    mean = x.mean(0)
    scale = x.std(0).clamp_min(0.01)
    x = (x - mean) / scale
    y = torch.tensor(target.reshape(len(x), 3), dtype=torch.float32)
    torch.manual_seed(81735 + seed)
    net = nn.Sequential(
        nn.Linear(x.shape[-1], width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 3),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    for _ in range(40):
        for batch in torch.randperm(len(x)).split(128):
            loss = -(net(x[batch]).log_softmax(-1) * y[batch]).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()

    def predict(test_x):
        with torch.no_grad():
            return net((torch.tensor(test_x) - mean) / scale).softmax(-1).numpy().reshape(-1, 3, 3)

    return predict, net, mean, scale


def critic(seed, width):
    home = ROOT / "branches" / f"s{seed}"
    th, ta = load(home / "train", "learner")
    ends = ta["outcomes"]
    target = np.stack([(ends == j).mean(-1) for j in (0, 1, -1)], axis=-1)
    out = home / f"critic-{width}"
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    train_layouts = set(map(tuple, th["xy"]))
    used = set(train_layouts)
    panels = {}
    for split in ("test", "audit"):
        h, a = load(home / split, "learner")
        layouts = set(map(tuple, h["xy"]))
        assert not used.intersection(layouts)
        used |= layouts
        panels[split] = (h, a)
    for kind in ("start", "history", "chunk"):
        predict, net, avg, scale = fit_probs(features(th, kind), target, width, seed)
        torch.save(dict(model=net.state_dict(), mean=avg, scale=scale), out / (kind + ".pt"))
        for split, (h, a) in panels.items():
            probs = predict(features(h, kind))
            terminal = a["outcomes"]
            truth = np.stack([terminal == j for j in (0, 1, -1)], axis=-1)
            missing = np.stack([(h["peers"] != j).all(1) for j in (0, 1)], axis=1)
            value = (probs[:, :, :2] * missing[:, None, :]).sum(2) / 2
            # Shared fixed tie-breaking for the selectors with identical action scores.
            jitter = np.random.default_rng(756).uniform(size=value.shape) * 1e-10
            selected = (value + jitter).argmax(1)
            gain = marginal(h["peers"], terminal)
            oracle = gain[:, :, ::2].mean(2).argmax(1)
            ix = np.arange(len(h["xy"]))
            score_by_h = gain[ix, selected, 1::2].mean(1)
            report[kind + "-" + split] = dict(
                brier=float(((probs[:, :, None, :] - truth) ** 2).sum(-1).mean()),
                selected_increment=float(score_by_h.mean()),
                uniform_increment=float(gain[:, :, 1::2].mean()),
                independent_empirical_best=float(gain[ix, oracle, 1::2].mean()),
                predicted=probs.mean((0, 1)).tolist(),
                observed=truth.mean((0, 1, 2)).tolist(),
            )
            trial.write_npz(
                out / (kind + "-" + split + ".npz"),
                predicted=probs,
                selected=selected,
                executed_gain=score_by_h,
            )
    record(out / "result.json", report)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if sys.argv[1] == "critic":
        critic(int(sys.argv[2]), int(sys.argv[3]))
    else:
        actor_fit(int(sys.argv[2]), sys.argv[3], sys.argv[4])
