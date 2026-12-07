"""Symmetry and phase balancing for the original side-masked eight-step diffusion policy."""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from core import (
    DEV,
    OUT,
    array_record,
    evaluate,
    load_policy,
    metrics,
    record,
    save_actor,
    sha,
    source,
)
from filelock import FileLock
from hindsight import Corpus
from losses import diffusion_loss
from replay import collect, read_plans
from sweep import sources


def nuisance_columns(actor):
    # Remove purple's horizontal coordinate, elapsed time and fixed reset descriptor.
    return [5, 17, *range(actor.obs_dim, actor.obs_dim + actor.start_dim)]


def reflected(inputs, actor):
    out = inputs.clone()
    for base, width in ((0, 1.0), (actor.obs_dim, 0.8)):
        for col, size in ((0, None), (1, 3), (5, 7)):
            out[:, base + col] = width - inputs[:, base + col]
            if size is not None:
                out[:, base + col] -= inputs[:, base + size]
        out[:, base + 13] = width - inputs[:, base + 14]
        out[:, base + 14] = width - inputs[:, base + 13]
    out[:, [15, 16]] *= -1
    if inputs.shape[-1] > actor.encoded_dim:
        out[:, actor.encoded_dim : actor.encoded_dim + actor.dim : 2] *= -1
    return out


class Project:
    """Project onto two mirrored halves in each hidden layer at fixed source width."""

    def __init__(self, actor):
        n = actor.head[0].in_features
        z = torch.zeros(1, n)
        self.b = reflected(z, actor)[0]
        self.A = (reflected(torch.eye(n), actor) - self.b).T
        self.sign = torch.tensor([-1.0, 1.0]).repeat(actor.chunk)
        h = actor.cfg["hidden"]
        self.perm = torch.arange(h).roll(h // 2)
        if h % 2:
            raise ValueError("Requires paired hidden units")

    @torch.no_grad()
    def apply(self, actor):
        p = self.perm
        first, middle, last = actor.head[0], actor.head[2], actor.head[4]
        fw, fb = first.weight.clone(), first.bias.clone()
        first.weight.copy_((fw + fw[p] @ self.A) * 0.5)
        first.bias.copy_((fb + (fw @ self.b + fb)[p]) * 0.5)
        middle.weight.copy_((middle.weight + middle.weight[p][:, p]) * 0.5)
        middle.bias.copy_((middle.bias + middle.bias[p]) * 0.5)
        last.weight.copy_((last.weight + self.sign[:, None] * last.weight[:, p]) * 0.5)
        last.bias.copy_((last.bias + self.sign * last.bias) * 0.5)


def run(spec):
    name, seed, end, lr, subset, draws, phase, project, compact, augment, loss_kind = spec
    tag = f"s{seed}-u{end}-lr{lr:g}-c{subset}-n{draws}-phase{int(phase)}-tie{int(project)}-mask{int(compact)}-aug{int(augment)}"
    if loss_kind != "mse":
        tag += "-" + loss_kind
    dest = OUT / "native_fit" / tag / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").is_file():
            return
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        q = 4 if subset == "all" else 2
        d = collect(name, 916100, draws, q, 16, subset)
        tic = time.monotonic()
        corpus = Corpus(read_plans(d / "transfer.npz"))
        actor = load_policy(source(name))
        opt = torch.optim.Adam(actor.parameters(), lr=lr)
        j_to_ep = np.repeat(np.arange(len(corpus.cell)), corpus.duration)
        X = actor.encode(corpus.obs, corpus.starts[corpus.cell[j_to_ep]])
        Xmirror = reflected(X, actor)
        strata = np.where(
            corpus.obs[:, 9].numpy() < 0.5, 0, np.where(abs(corpus.obs[:, 16].numpy()) < 0.13, 1, 2)
        )
        side = corpus.side[j_to_ep]
        pools = [np.flatnonzero((strata == g) & (side == s)) for g in range(3) for s in range(2)]
        if phase and any(not len(v) for v in pools):
            raise RuntimeError("Absent side or motor phase")
        cols = nuisance_columns(actor)
        projection = Project(actor) if project else None

        def constrain():
            with torch.no_grad():
                if compact:
                    actor.head[0].weight[:, cols] = 0
                if projection:
                    projection.apply(actor)
                    if compact:
                        actor.head[0].weight[:, cols] = 0

        constrain()
        best = None
        history = []
        fit_seconds = 0.0
        selection_steps = selection_eps = 0
        for step in range(end + 1):
            if step:
                start = time.monotonic()
                if phase:
                    # Motion to pickup, early transport/commitment, and late transport/drop.
                    group = rng.choice(6, size=256, p=[0.15, 0.15, 0.22, 0.22, 0.13, 0.13])
                    j = np.empty(256, int)
                    for k, pool in enumerate(pools):
                        keep = group == k
                        j[keep] = rng.choice(pool, keep.sum())
                    ep = j_to_ep[j]
                else:
                    ep = np.searchsorted(corpus.cdf, rng.random(256))
                    j = rng.integers(corpus.ends[ep], corpus.ends[ep + 1])
                rows = j[:, None] + np.arange(4)
                mask = torch.from_numpy(np.repeat(rows < corpus.ends[ep + 1, None], 2, axis=1))
                rows = np.minimum(rows, corpus.ends[ep + 1, None] - 1)
                acts = corpus.actions[rows].clone()
                enc = X[j].clone()
                if augment:
                    flip = rng.random(len(j)) < 0.5
                    acts[flip, :, 0] *= -1
                    enc[flip] = Xmirror[j[flip]]
                loss = diffusion_loss(actor, enc, acts.reshape(-1, 8), mask, loss_kind)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                constrain()
                fit_seconds += time.monotonic() - start
            if step not in {0, 16, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768, end}:
                continue
            o, steps = evaluate(actor, DEV, 64, 947601, return_steps=True)
            m = metrics(o)
            selection_steps += steps
            selection_eps += o.size
            score = (20 * max(0.0, 0.99 - m["success"]) + m["joint_rmse"], step)
            if best is None or score < best:
                best = score
                save_actor(dest / "selected.pt", actor)
            history.append(
                dict(
                    step=step,
                    fit_seconds=fit_seconds,
                    selection_episodes=selection_eps,
                    selection_steps=selection_steps,
                    seconds=time.monotonic() - tic,
                    metrics=m,
                )
            )
            record(dest / "progress.json", history)
            displayed = None if m["rmse"] is None else round(m["rmse"], 4)
            print(name, tag, step, round(m["success"], 4), displayed, flush=True)
        save_actor(dest / "final.pt", actor)
        confirm = {}
        for label in ("selected", "final"):
            o, steps = evaluate(
                load_policy(dest / (label + ".pt")), np.arange(960), 64, 947611, return_steps=True
            )
            array_record(dest / (label + "-grid.npz"), outcomes=o)
            confirm[label] = dict(metrics=metrics(o), episodes=o.size, environment_steps=steps)
        record(
            dest / "result.json",
            dict(
                name=name,
                source_hash=sha(source(name)),
                data=str(d),
                seed=seed,
                end=end,
                lr=lr,
                phase=phase,
                project=project,
                compact=compact,
                augment=augment,
                loss=loss_kind,
                reconstructed_trials=len(corpus.cell),
                reconstructed_steps=int(corpus.duration.sum()),
                seconds=time.monotonic() - tic,
                history=history,
                selected_step=best[1],
                confirmation=confirm,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=947501)
    p.add_argument("--end", type=int, default=8192)
    p.add_argument("--lr", type=float, default=0.0005)
    p.add_argument("--subset", default="all")
    p.add_argument("--draws", type=int, default=8)
    p.add_argument("--ordinary", action="store_true")
    p.add_argument("--tied", action="store_true")
    p.add_argument("--all-features", action="store_true")
    p.add_argument("--no-reflect", action="store_true")
    p.add_argument("--loss", choices=["mse", "logistic"], default="mse")
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                run,
                [
                    (
                        n,
                        a.seed,
                        a.end,
                        a.lr,
                        a.subset,
                        a.draws,
                        not a.ordinary,
                        a.tied,
                        not a.all_features,
                        not a.no_reflect,
                        a.loss,
                    )
                    for n in a.names or sources("representative")
                ],
            )
        )
