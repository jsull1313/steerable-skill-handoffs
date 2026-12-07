"""Fine-tune the source neural motor on verified, outcome-relabelled continuations.

The optional bit is drawn once at reset. The selected decoder runs the learned
network on the current native observation at every four-action boundary.
"""

import argparse
import time

import numpy as np
import torch
from core import (
    DEV,
    OUT,
    SCENES,
    array_record,
    atomic_save,
    evaluate,
    load_policy,
    metrics,
    record,
    rollout,
    save_actor,
    sha,
    source,
)
from filelock import FileLock
from replay import collect, play, read_plans

from plunger_bc.policy import DiffusionPolicy


class Corpus:
    def __init__(self, entries):
        self.cell = np.array([c for c, _, _ in entries])
        self.side = np.array([s for _, s, _ in entries])
        self.duration = np.array([len(p) for _, _, p in entries])
        self.ends = np.r_[0, self.duration.cumsum()]
        observations = []
        actions = []
        for i in range(0, len(entries), 192):
            cs, ss, ps = zip(*entries[i : i + 192], strict=True)
            outcomes, d, frames = play(cs, ps, features=True)
            np.testing.assert_array_equal(outcomes, ss)
            np.testing.assert_array_equal(d, [len(p) for p in ps])
            frames = np.stack(frames)
            observations.extend(frames[:n, j].copy() for j, n in enumerate(d))
            actions.extend(ps)
        self.obs = torch.from_numpy(np.concatenate(observations))
        self.actions = torch.from_numpy(np.concatenate(actions))
        from core import Batch

        self.starts = torch.from_numpy(Batch(SCENES, 1).raw() / np.float32(2))
        # A cell with only one successful side contributes the same total
        # training weight as any other covered cell. Empty cells are counted.
        key = self.cell * 2 + self.side
        counts = np.bincount(key, minlength=1920)
        present = (counts.reshape(960, 2) > 0).sum(1)
        weights = 1 / (counts[key] * present[self.cell])
        self.prob = weights / weights.sum()
        self.cdf = self.prob.cumsum()
        self.cdf[-1] = 1.0

    def batch(self, actor, rng, size, condition):
        ep = np.searchsorted(self.cdf, rng.random(size))
        j = rng.integers(self.ends[ep], self.ends[ep + 1])
        rows = j[:, None] + np.arange(4)
        mask = rows < self.ends[ep + 1, None]
        rows = np.minimum(rows, self.ends[ep + 1, None] - 1)
        enc = actor.encode(self.obs[j], self.starts[self.cell[ep]])
        if condition:
            enc[:, -1] = torch.from_numpy(self.side[ep] * 2.0 - 1.0).float()
        return enc, self.actions[rows].reshape(-1, 8), torch.from_numpy(np.repeat(mask, 2, axis=1))


def branch_outcomes(actor, ids, decoder="direct", scenes=SCENES, stride=4):
    parts = []
    for i in range(0, len(ids), 128):
        cells = ids[i : i + 128]
        o, *_ = rollout(
            actor,
            [scenes[j] for j in cells],
            2,
            None,
            codes=np.tile([-1, 1], len(cells)),
            decoder=decoder,
            stride=stride,
        )
        parts.append(o)
    return np.concatenate(parts)


def transition_metrics(branches, target=0.5):
    """Integrate the reset coin exactly over the deterministic native dynamics."""
    target = np.broadcast_to(target, (len(branches),))
    weights = np.stack((1 - target, target), axis=1)
    right = ((branches == 1) * weights).sum(1)
    left = ((branches == 0) * weights).sum(1)
    success = left + right
    valid = success > 0
    err = np.abs(right[valid] / success[valid] - target[valid])
    joint = np.stack((right - target, left - (1 - target), 1 - success), axis=1)
    return dict(
        success=float(success.mean()),
        min_success=float(success.min()),
        right=float(right.sum() / success.sum()) if valid.any() else None,
        rmse=float(np.sqrt((err**2).mean())) if valid.any() else None,
        joint_rmse=float(np.sqrt((joint**2).sum(1).mean() / 2)),
        worst_error=float(err.max()) if valid.any() else None,
        valid=int(valid.sum()),
        cells=len(branches),
        both=int(((right > 0) & (left > 0)).sum()),
        correct_pairs=int(((branches[:, 0] == 0) & (branches[:, 1] == 1)).sum()),
        one_or_more_failures=int((branches < 0).any(1).sum()),
    )


def one_update(actor, opt, corpus, rng, size, decoder, condition):
    enc, acts, mask = corpus.batch(actor, rng, size, condition)
    if decoder == "direct":
        step = torch.full((len(enc),), actor.denoise - 1, dtype=torch.long)
        pred = actor.clean(enc, torch.zeros_like(acts), step)
        loss = (((pred - acts).square() * mask).sum(1) / mask.sum(1)).mean()
    else:
        loss = actor.denoising_loss(enc, acts, mask).mean()
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    return float(loss.detach())


def tune(
    name,
    dataset="transfer",
    decoder="direct",
    seed=916120,
    end=2048,
    lr=0.0003,
    draws=8,
    quota=4,
    rounds=16,
    collect_seed=916100,
    batch=256,
    subset="all",
    scratch=False,
):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    data = collect(name, collect_seed, draws, quota, rounds, subset)
    if dataset == "portable":
        from portable import build

        build(data)
    tag = f"{dataset}-{decoder}-s{seed}-lr{lr:g}-n{draws}-q{quota}-r{rounds}-c{collect_seed}"
    if subset != "all":
        tag += "-cells" + subset
    if scratch:
        tag += "-scratch"
    dest = OUT / "hindsight" / tag / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / f"eval-{end}.json").exists():
            return dest
        actor = load_policy(source(name))
        condition = decoder != "masked"
        if scratch:
            actor = DiffusionPolicy(**actor.cfg)
        if condition:
            # Activate a dormant direction channel without changing the
            # original motor output at initialization.
            with torch.no_grad():
                actor.head[0].weight[:, actor.encoded_dim - 1].zero_()
        opt = torch.optim.Adam(actor.parameters(), lr=lr)
        rng = np.random.default_rng(seed)
        tic = time.monotonic()
        corpus = Corpus(read_plans(data / (dataset + ".npz")))
        setup_seconds = time.monotonic() - tic
        state = dest / "resume.pt"
        first = 0
        seconds = 0.0
        if state.exists():
            s = torch.load(state, weights_only=False)
            actor.load_state_dict(s["actor"])
            opt.load_state_dict(s["optimizer"])
            rng.bit_generator.state = s["rng"]
            torch.set_rng_state(s["torch_rng"])
            first, seconds = s["info"]
        else:
            record(
                dest / "config.json",
                dict(
                    name=name,
                    source_sha=sha(source(name)),
                    data=str(data),
                    dataset=dataset,
                    data_sha=sha(data / (dataset + ".npz")),
                    seed=seed,
                    decoder=decoder,
                    batch=batch,
                    lr=lr,
                    setup_seconds=setup_seconds,
                    subset=subset,
                    scratch=scratch,
                ),
            )
        milestones = {0, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, end}
        for step in range(first, end + 1):
            if step > first:
                start = time.monotonic()
                one_update(actor, opt, corpus, rng, batch, decoder, condition)
                seconds += time.monotonic() - start
            if step not in milestones or (dest / f"eval-{step}.json").exists():
                continue
            if decoder in ("direct", "mean"):
                ids = np.arange(960)
                o = branch_outcomes(actor, ids, decoder)
                result = transition_metrics(o)
            else:
                ids = DEV
                o = evaluate(actor, ids, 32, 916002, code_probability=0.5 if condition else None)
                result = metrics(o)
            array_record(dest / f"outcomes-{step}.npz", outcomes=o, ids=ids)
            save_actor(dest / f"u{step}.pt", actor, decoder=decoder, condition=condition)
            atomic_save(
                dict(
                    actor=actor.state_dict(),
                    optimizer=opt.state_dict(),
                    rng=rng.bit_generator.state,
                    torch_rng=torch.get_rng_state(),
                    info=(step, seconds),
                ),
                state,
            )
            record(dest / f"eval-{step}.json", dict(step=step, train_seconds=seconds, **result))
            print(
                name,
                dataset,
                decoder,
                step,
                round(seconds, 1),
                result["success"],
                result["rmse"],
                flush=True,
            )
    return dest


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--dataset", choices=["native", "transfer", "portable"], default="transfer")
    p.add_argument(
        "--decoder", choices=["masked", "stochastic", "mean", "direct"], default="direct"
    )
    for key, default in dict(
        seed=916120, end=2048, draws=8, quota=4, rounds=16, collect_seed=916100, batch=256
    ).items():
        p.add_argument("--" + key.replace("_", "-"), type=int, default=default)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument("--subset", default="all")
    p.add_argument("--scratch", action="store_true")
    tune(**vars(p.parse_args()))
