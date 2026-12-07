"""Fit the original source weights in a goal-relative frame, using only source rollouts."""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import torch
from core import OUT, SCENES, array_record, load_policy, record, save_actor, sha, source
from filelock import FileLock
from frames import canonical
from hindsight import Corpus, transition_metrics
from losses import clean_logits, normalized_cross_entropy
from replay import collect, play, read_plans
from sweep import sources

from plunger_bc.policy import DiffusionPolicy


def get_entries(native, robust):
    if not robust:
        return native, 0, 0
    kept = []
    trials = steps = 0
    for i in range(0, len(native), 32):
        group = native[i : i + 32]
        cells = []
        plans = []
        for cell, side, plan in group:
            row = cell % 32 if side == 1 else 31 - cell % 32
            p = plan.copy()
            if side == 0:
                p[:, 0] *= -1
            for col in (0, 14, 15, 29):
                cells.append(32 * col + row)
                plans.append(p)
        outcomes, durations, _ = play(cells, plans)
        mask = (outcomes.reshape(-1, 4) == 1).all(1)
        kept.extend(entry for entry, ok in zip(group, mask, strict=True) if ok)
        trials += len(cells)
        steps += int(durations.sum())
    # A deficient source may have no portable trajectory. Preserve this
    # observation and let the weak policy use all its actual successes.
    return kept, trials, steps


def run(spec, *, stride=4, loss_kind="mse", events=False, readout=False):
    name, subset, draws, seed, data_seed, decoder, lr, end, robust, alignment, scratch = spec
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    tag = f"{decoder}-cells{subset}-n{draws}-s{seed}-c{data_seed}-lr{lr:g}-u{end}"
    if robust:
        tag += "-vetted"
    if alignment:
        tag += "-aligned"
    if scratch:
        tag += "-scratch"
    if stride != 4:
        tag += f"-stride{stride}"
    if loss_kind != "mse":
        tag += "-" + loss_kind
    if events:
        tag += "-events"
    if readout:
        tag += "-irls"
    dest = OUT / "symmetry" / tag / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").exists():
            return
        tic = time.monotonic()
        folder = collect(name, data_seed, draws, 1, 0, subset)
        collection = json.loads((folder / "collection.json").read_text())
        native = read_plans(folder / "native.npz")
        entries, trials, env_steps = get_entries(native, robust)
        vetted = len(entries)
        fallback = not entries
        corpus = Corpus(entries or native)
        canonical_y = np.where(corpus.side == 1, corpus.cell % 32, 31 - corpus.cell % 32)
        counts = np.bincount(canonical_y, minlength=32)
        weights = 1 / counts[canonical_y]
        cdf = (weights / weights.sum()).cumsum()
        cdf[-1] = 1.0
        torch.manual_seed(seed)
        actor = load_policy(source(name))
        if scratch:
            actor = DiffusionPolicy(**actor.cfg)
        opt = torch.optim.Adam(actor.parameters(), lr=lr)
        best = -1
        history = []
        fit_seconds = 0.0
        selection_episodes = selection_steps = 0
        # Precompute all transformed observations and actions once; features
        # and reset descriptions are fixed for stored verified trajectories.
        all_ep = np.repeat(np.arange(len(corpus.cell)), corpus.duration)
        all_code = corpus.side[all_ep] * 2 - 1
        X = canonical(
            actor,
            corpus.obs,
            corpus.starts[corpus.cell[all_ep]],
            all_code,
            decoder == "mirror-compact",
        )
        acts = corpus.actions.clone()
        acts[:, 0] *= torch.from_numpy(all_code).float()
        holding = corpus.obs[:, 9].numpy() > 0.5
        idle = corpus.obs[:, 19].numpy() > 0.5
        positions = np.arange(len(holding))
        event_indices = np.array([], int)
        if events:
            near = np.zeros(len(holding), bool)
            for offset in range(1, 5):
                future = np.minimum(positions + offset, corpus.ends[all_ep + 1] - 1)
                near |= holding[positions] != holding[future]
            event_indices = np.flatnonzero(near)
            # Only the sign matters for a pick or drop. The actuator ignores
            # this channel during an already active operation.
            op = acts[:, 1].numpy()
            trigger = np.where(holding, np.where(op < 0, -1.0, 1.0), np.where(op > 0, 1.0, -1.0))
            acts[:, 1] = torch.from_numpy(trigger).float()
        for step in range(end + 1):
            if readout and step == 1:
                from readout import fit_readout

                start = time.monotonic()
                j = np.flatnonzero(positions + stride <= corpus.ends[all_ep + 1])
                if alignment:
                    j = j[(j - corpus.ends[all_ep[j]]) % 4 == 0]
                chunks = acts[j[:, None] + np.arange(stride)].reshape(len(j), 2 * stride)
                fit_readout(actor, X[j], chunks, "irls", outputs=2 * stride)
                fit_seconds += time.monotonic() - start
            elif step:
                start = time.monotonic()
                ep = np.searchsorted(cdf, rng.random(256))
                if alignment:
                    offset = 4 * rng.integers((corpus.duration[ep] + 3) // 4)
                    j = corpus.ends[ep] + offset
                else:
                    j = rng.integers(corpus.ends[ep], corpus.ends[ep + 1])
                if events and len(event_indices):
                    j[:64] = rng.choice(event_indices, 64)
                    ep = all_ep[j]
                rows = j[:, None] + np.arange(4)
                mask = torch.from_numpy(np.repeat(rows < corpus.ends[ep + 1, None], 2, axis=1))
                rows = np.minimum(rows, corpus.ends[ep + 1, None] - 1)
                inputs = X[j]
                targets = acts[rows].reshape(-1, 8)
                t = torch.full((len(j),), actor.denoise - 1, dtype=torch.long)
                logits = clean_logits(actor, inputs, torch.zeros_like(targets), t)
                error = (logits.tanh() - targets).square()
                if loss_kind == "mixed":
                    error += 0.15 * normalized_cross_entropy(logits, targets)
                if events:
                    mask[:, 1::2] &= torch.from_numpy(idle[rows])
                mask = mask[:, : 2 * stride]
                error = error[:, : 2 * stride]
                loss = ((error * mask).sum(1) / mask.sum(1)).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                fit_seconds += time.monotonic() - start
            if step not in {
                0,
                8,
                16,
                32,
                64,
                128,
                256,
                512,
                1024,
                2048,
                4096,
                8192,
                16384,
                end,
            } and not (readout and step == 1):
                continue
            # Every audit is counted; stop at first exact full-grid result.
            from core import rollout

            chunks = []
            audit_steps = 0
            for i in range(0, 960, 128):
                scenes = SCENES[i : i + 128]
                o, d, *_ = rollout(
                    actor,
                    scenes,
                    2,
                    None,
                    codes=np.tile([-1, 1], len(scenes)),
                    decoder=decoder,
                    stride=stride,
                )
                chunks.append(o)
                audit_steps += int(d.sum())
            full = np.concatenate(chunks)
            selection_steps += audit_steps
            selection_episodes += 1920
            m = transition_metrics(full)
            row = dict(
                step=step,
                readout_fits=int(readout and step >= 1),
                gradient_updates=step - int(readout and step >= 1),
                fit_seconds=fit_seconds,
                selection_episodes=selection_episodes,
                selection_steps=selection_steps,
                seconds=time.monotonic() - tic,
                **m,
            )
            history.append(row)
            if m["correct_pairs"] > best:
                best = m["correct_pairs"]
                save_actor(dest / "best.pt", actor, decoder=decoder, condition=True, stride=stride)
                array_record(dest / "best-branches.npz", outcomes=full)
            if best == 960:
                break
        record(
            dest / "result.json",
            dict(
                name=name,
                decoder=decoder,
                source_sha=sha(source(name)),
                subset=subset,
                seed=seed,
                collection_seed=data_seed,
                data=str(folder),
                native_episodes=collection["native_trials"],
                native_steps=collection["native_steps"],
                native_successes=len(native),
                vetted=vetted,
                fallback=fallback,
                vetted_trials=trials,
                vetted_steps=env_steps,
                represented_y=int((counts > 0).sum()),
                reconstructed_trials=len(corpus.cell),
                reconstructed_steps=int(corpus.duration.sum()),
                lr=lr,
                alignment=alignment,
                stride=stride,
                loss=loss_kind,
                events=events,
                scratch=scratch,
                seconds=time.monotonic() - tic,
                history=history,
            ),
        )
        print(
            name,
            decoder,
            step,
            best,
            "native",
            collection["native_trials"],
            "vetted",
            vetted,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--which", default="representative")
    p.add_argument("--names", nargs="+")
    p.add_argument("--subset", default="64")
    p.add_argument("--draws", default=4, type=int)
    p.add_argument("--workers", default=1, type=int)
    p.add_argument("--seed", default=927511, type=int)
    p.add_argument("--data-seed", default=927501, type=int)
    p.add_argument("--lr", default=0.001, type=float)
    p.add_argument("--decoder", choices=["mirror", "mirror-compact"], default="mirror-compact")
    p.add_argument("--end", default=4096, type=int)
    p.add_argument("--vetted", action="store_true")
    p.add_argument("--aligned", action="store_true")
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--stride", type=int, choices=[1, 2, 4], default=4)
    p.add_argument("--loss", choices=["mse", "mixed"], default="mse")
    p.add_argument("--events", action="store_true")
    p.add_argument("--readout", action="store_true")
    a = p.parse_args()
    names = a.names or sources(a.which)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                partial(run, stride=a.stride, loss_kind=a.loss, events=a.events, readout=a.readout),
                [
                    (
                        n,
                        a.subset,
                        a.draws,
                        a.seed,
                        a.data_seed,
                        a.decoder,
                        a.lr,
                        a.end,
                        a.vetted,
                        a.aligned,
                        a.scratch,
                    )
                    for n in names
                ],
            )
        )
