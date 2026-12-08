"""Compare terminal Monte Carlo and lagged one-chunk TD on identical archived transitions."""

import copy
import sys

import numpy as np
import torch
from torch import nn

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import rollout
from studies.atlas_bc.study import uniform
from studies.atlas_bc.verified_trial import write_npz
from studies.claw_confirm.protocol import OUT, PRIOR, SOURCE, adaptation
from studies.claw_confirm.timing import metrics, panel
from studies.claw_round.episodes import H
from studies.commute.base import TEACHER
from studies.commute.branches import sample
from studies.commute.fork_fit import load
from studies.policy_adaptation.evaluation import steering_assets


def prepare(seed):
    folder = PRIOR / f"branches/s{seed}/train"
    h, a = load(folder, "learner")
    src = adaptation(seed, "source")
    assert digest(src) == read(folder / "receipt.json")["policy"]
    actor = load_policy(src)
    teacher = load_policy(TEACHER)
    rng = torch.Generator().manual_seed(414000 + (seed + 1) * 1000 + 1)
    # Recover complete proposed chunks even for terminal chunks truncated by the simulator.
    proposals = np.stack([sample(m, h["obs"], h["start"], rng) for m in (actor, actor, teacher)], 1)
    np.testing.assert_allclose(proposals, h["candidates"], atol=1e-5, rtol=1e-5)
    xy = h["xy"][::2]
    np.testing.assert_array_equal(h["xy"], np.repeat(xy, 2, 0))
    salt = 414000 + (seed + 1) * 1000
    o, parent_d, *_ = rollout(actor, np.repeat(xy, 5, 0), 0, noise_seed=salt + 3)
    np.testing.assert_array_equal(np.repeat(o.reshape(-1, 5)[:, :3], 2, 0), h["peers"])
    sizes = a["duration"].astype(int)
    group = a["owner"] // 2
    group_cost = parent_d.reshape(-1, 5).sum(1).astype(int) + np.bincount(
        group, weights=sizes, minlength=len(xy)
    ).astype(int)
    receipt = read(folder / "receipt.json")
    assert (
        int(group_cost.sum())
        == receipt["peer_and_parent_steps"] + receipt["rules"]["learner"]["steps"]
    )
    ends = np.r_[0, sizes.cumsum()]
    labels = a["outcomes"].ravel().astype(int)
    x = []
    y = []
    sid = []
    ticks = []
    terminal = []
    for lo in range(0, len(sizes), 96):
        ix = np.arange(lo, min(lo + 96, len(sizes)))
        for t in range(0, sizes[ix].max(), 4):
            ids = ix[sizes[ix] > t]
            owner = a["owner"][ids]
            obs = a["obs"][ends[ids] + t]
            st = h["start"][owner]
            if t:
                moves = sample(actor, obs, st, rng)
                prev = a["actions"][ends[ids] + t - 1]
            else:
                moves = proposals[owner, a["candidate"][ids]]
                prev = h["hist"][owner, -3:-1]
            for j in range(4):
                ii = sizes[ids] > t + j
                np.testing.assert_allclose(
                    moves[ii, j], a["actions"][ends[ids[ii]] + t + j], atol=1e-5, rtol=1e-5
                )
            hist = np.column_stack((st, obs, prev, (h["cut"][owner] + t) / H))
            x.append(np.column_stack((hist, moves.reshape(len(ids), 8))))
            sid.append(ids)
            ticks.append(np.full(len(ids), t))
            terminal.append(sizes[ids] <= t + 4)
            y.append(np.where(labels[ids] >= 0, labels[ids], 2))
    sid = np.concatenate(sid)
    ticks = np.concatenate(ticks)
    order = np.lexsort((ticks, sid))
    x = np.concatenate(x)[order].astype(np.float32)
    done = np.concatenate(terminal)[order]
    sib = sid[order]
    time = ticks[order]
    active = np.flatnonzero(~done)
    assert np.array_equal(sib[active], sib[active + 1]) and np.all(
        time[active + 1] - time[active] == 4
    )
    assert done.sum() == len(sizes)
    dest = OUT / f"critics/s{seed}"
    write_npz(
        dest / "chunks.npz",
        x=x,
        y=np.concatenate(y)[order],
        terminal=done,
        group=group[sib],
        cost=group_cost,
        layouts=xy,
    )
    record(
        dest / "ready.json",
        dict(
            actor=digest(src),
            train=digest(folder / "learner.npz"),
            all_steps=int(group_cost.sum()),
            resets=len(xy),
            suffixes=len(sizes),
        ),
    )


def calibration(prob, outcome):
    bins = []
    for lo in np.arange(10) * 0.1:
        take = (prob >= lo) & ((prob < lo + 0.1) if lo < 0.9 else (prob <= 1))
        if take.any():
            bins.append(
                dict(
                    n=int(take.sum()),
                    predicted=float(prob[take].mean()),
                    observed=float(outcome[take].mean()),
                )
            )
    return bins


def fit(seed, percentage, method):
    base = OUT / f"critics/s{seed}"
    with np.load(base / "chunks.npz") as z:
        x = z["x"]
        y = z["y"]
        done = z["terminal"]
        groups = z["group"]
        cost = z["cost"]
        layouts = z["layouts"]
    order = np.random.default_rng(362108 + seed).permutation(len(cost))
    take = order[cost[order].cumsum() <= int(cost.sum() * percentage // 100)]
    ii = np.flatnonzero(np.isin(groups, take))
    assert len(take) > 0
    xt = torch.from_numpy(x)
    labels = torch.from_numpy(y).long()
    mean, scale = xt[ii].mean(0), xt[ii].std(0).clamp_min(0.01)
    xt = (xt - mean) / scale
    torch.manual_seed(727009 + seed)
    net = nn.Sequential(
        nn.Linear(x.shape[1], 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3)
    )
    slow = copy.deepcopy(net).eval().requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), lr=0.001)
    batches = np.random.default_rng(193009 + seed)
    for _ in range(1500):
        idx = batches.choice(ii, size=128, replace=True)
        target = nn.functional.one_hot(labels[idx], 3).float()
        if method == "td":
            active = ~done[idx]
            with torch.no_grad():
                target[active] = slow(xt[idx[active] + 1]).softmax(-1)
        logits = net(xt[idx])
        loss = -(target * logits.log_softmax(-1)).sum(-1).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if method == "td":
            with torch.no_grad():
                for dst, src in zip(slow.parameters(), net.parameters(), strict=True):
                    dst.lerp_(src, 0.02)
    assert torch.isfinite(loss)
    net.eval()
    dest = base / f"p{percentage}/{method}"
    atomic(
        dest / "model.pt",
        lambda f: torch.save(dict(state=net.state_dict(), mean=mean, scale=scale), f),
    )

    @torch.inference_mode()
    def predict(hist, chunks):
        n, k = chunks.shape[:2]
        f = np.column_stack((np.repeat(hist, k, axis=0), chunks.reshape(n * k, 8))).astype(
            np.float32
        )
        return net((torch.from_numpy(f) - mean) / scale).softmax(-1).numpy().reshape(n, k, 3)

    tests = {}
    used = set(map(tuple, layouts))
    for split in ("test", "audit"):
        h, a = load(PRIOR / f"branches/s{seed}/{split}", "learner")
        unique = set(map(tuple, h["xy"]))
        assert not used.intersection(unique)
        used.update(unique)
        q = predict(h["hist"], h["candidates"])
        o = a["outcomes"]
        hits = np.stack([o == j for j in (0, 1, -1)], axis=-1)
        # Rank the two native actor proposals; evaluate across independent realized suffixes.
        native = q[:, :2]
        actual = hits[:, :2].mean(2)
        rr = np.arange(len(q))
        achieved = np.stack([actual[rr, native[:, :, j].argmax(1), j] for j in (0, 1)], axis=1)
        peers = np.stack([(h["peers"] == j).sum(1) for j in (0, 1)], axis=1)
        rare = peers.argmin(1)
        valid = peers[:, 0] != peers[:, 1]
        rare_prob = native[rr, :, rare][valid].ravel()
        rare_obs = actual[rr, :, rare][valid].ravel()
        tests[split] = dict(
            chosen=float(achieved.mean()),
            random=float(actual[:, :, :2].mean()),
            brier=float(((q[:, :, None] - hits) ** 2).sum(-1).mean()),
            rare_calibration=calibration(rare_prob, rare_obs),
            rare_prediction=float(rare_prob.mean()),
            rare_observed=float(rare_obs.mean()),
        )
        write_npz(
            dest / (split + ".npz"), q=q, outcomes=o, xy=h["xy"], peers=h["peers"], chosen=achieved
        )
    actor = load_policy(adaptation(seed, "source"))
    _, successors = steering_assets(SOURCE)
    xy = np.repeat(uniform(128, 2915113), 4, axis=0)
    for task in (0, 1):
        p = panel(actor, successors, predict, None, xy, 2915224, task, "pickup")
        name = "delivery-" + "BC"[task]
        write_npz(dest / (name + ".npz"), **p)
        tests[name] = metrics(p)
    write_npz(dest / "train-resets.npz", indices=take, coordinates=layouts[take])
    record(
        dest / "result.json",
        dict(
            method=method,
            fraction=percentage,
            steps=int(cost[take].sum()),
            resets=len(take),
            rows=len(ii),
            updates=1500,
            seed=seed,
            metrics=tests,
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    stage = sys.argv[1]
    seed = int(sys.argv[2])
    if stage == "prepare":
        prepare(seed)
    elif stage == "fit":
        fit(seed, int(sys.argv[3]), sys.argv[4])
    else:
        raise ValueError(stage)
