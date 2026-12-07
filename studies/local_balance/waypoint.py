"""Fit a geometry-informed training teacher and distill it into each source motor.

The teacher uses the observed cup, red center, attachment bit, and target center.
The deployed checkpoint uses a neural decoder only. Native rollouts select the
drop distance, and search costs and four-step teacher forks are accounted.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import torch
from core import (
    OUT,
    SCENES,
    Batch,
    array_record,
    load_policy,
    record,
    rollout,
    save_actor,
    sha,
    source,
)
from distill import prediction
from filelock import FileLock
from frames import action_frame, canonical
from hindsight import Corpus, transition_metrics
from losses import direct_loss
from replay import collect, read_plans, training_ids
from sweep import sources

from plunger_bc.environment import Scene
from plunger_bc.policy import DiffusionPolicy

PROBE = training_ids("16")
CHECK = np.unique(np.r_[PROBE, np.random.default_rng(953020).choice(960, 16, replace=False)])


def control(env, codes, distance, gain):
    raw = env.raw()
    holding = raw[:, 9] > 0.5
    red = raw[:, 1] + raw[:, 3] / 2
    target = (raw[:, 13] + raw[:, 14]) / 2
    error = np.where(holding, target + distance * codes - red, red - raw[:, 0])
    # Scale by the measured displacement of a full horizontal motor action.
    dx = np.tanh(error / (1.10 * gain))
    # The sign of the second action requests pick or drop only when idle.
    # A smooth trigger is easier for the student to imitate around contact.
    tol = 0.27 * gain
    near = np.tanh((tol - abs(error - dx * gain)) / (0.18 * gain))
    suction = np.where(holding, -near, near)
    return np.column_stack((dx, suction)).astype(np.float32)


def calibrate(name, data_seed, draws, fast=False):
    folder = collect(name, data_seed, draws, 1, 0, "16")
    dest = folder / ("waypoint-fast.json" if fast else "waypoint.json")
    with FileLock(folder / "waypoint.lock"):
        if dest.exists():
            return json.loads(dest.read_text())
        tic = time.monotonic()
        entries = read_plans(folder / "native.npz")
        corpus = Corpus(entries)
        last = corpus.ends[1:] - 1
        radii = abs(corpus.obs[last, 16].numpy() / 4)
        env = Batch([SCENES[i] for i in PROBE], 1)
        old = env.x.copy()
        env.step(np.tile([0.5, -1.0], (len(PROBE), 1)).astype(np.float32))
        gain = float(np.median((env.x - old) / 0.5))
        if gain <= 0:
            raise RuntimeError("Horizontal probe did not identify positive motion gain")
        # Search a range around source placements; extend on either side by
        # four measured action lengths to accommodate narrow valid intervals.
        low = max(gain, float(np.quantile(radii, 0.1)) - 4 * gain)
        high = float(np.quantile(radii, 0.9)) + 4 * gain
        cal_ids = np.array([14 * 32, 14 * 32 + 15, 15 * 32 + 16, 15 * 32 + 31]) if fast else PROBE

        def probe(distances):
            scene_ids = np.tile(np.repeat(cal_ids, 2), len(distances))
            codes = np.tile([-1, 1], len(scene_ids) // 2)
            goals = np.repeat(distances, len(cal_ids) * 2)
            panel = Batch([SCENES[i] for i in scene_ids], 1)
            while not panel.done.all():
                panel.step(control(panel, codes, goals, gain))
            outcomes = panel.outcome.reshape(len(distances), -1)
            return (
                (outcomes == (codes > 0).reshape(len(distances), -1)).sum(1),
                len(scene_ids),
                int(panel.steps.sum()),
            )

        distances = np.linspace(low, high, 13 if fast else 33)
        counts, trials, steps = probe(distances)
        if fast:
            ix = np.flatnonzero(counts == counts.max())
            around = np.linspace(
                distances[max(0, ix[0] - 1)], distances[min(len(distances) - 1, ix[-1] + 1)], 9
            )
            around = np.setdiff1d(around, distances)
            if len(around):
                extra, more, extra_steps = probe(around)
                trials += more
                steps += extra_steps
                distances = np.r_[distances, around]
                counts = np.r_[counts, extra]
                sort = np.argsort(distances)
                distances = distances[sort]
                counts = counts[sort]
        # Midpoint of the widest contiguous highest-performing interval gives
        # clearance margin on each side of the selected waypoint.
        winners = np.flatnonzero(counts == counts.max())
        runs = np.split(winners, np.where(np.diff(winners) > 1)[0] + 1)
        chosen = max(runs, key=len)
        index = int(chosen[len(chosen) // 2])
        item = dict(
            distance=float(distances[index]),
            gain=gain,
            source=name,
            path=str(folder),
            native=json.loads((folder / "collection.json").read_text()),
            probed_episodes=len(PROBE),
            probe_steps=len(PROBE),
            reconstructed_trials=len(entries),
            reconstructed_steps=int(corpus.duration.sum()),
            calibration_episodes=trials,
            calibration_steps=steps,
            max_correct=int(counts.max()),
            possible=len(cal_ids) * 2,
            distances=distances.tolist(),
            counts=counts.tolist(),
            seconds=time.monotonic() - tic,
        )
        record(dest, item)
        return item


def inspect(actor, ids, decoder, stride=4, scenes=None):
    outcomes = []
    steps = 0
    scenes = SCENES if scenes is None else scenes
    for i in range(0, len(ids), 128):
        ss = [scenes[j] for j in ids[i : i + 128]]
        o, d, *_ = rollout(
            actor, ss, 2, None, codes=np.tile([-1, 1], len(ss)), decoder=decoder, stride=stride
        )
        outcomes.append(o)
        steps += int(d.sum())
    return np.concatenate(outcomes), steps


@torch.no_grad()
def gather(actor, ss, rng, distance, gain, fraction, decoder, stride):
    codes = np.tile([-1, 1], len(ss))
    env = Batch(ss, 2)
    starts = env.raw() / np.float32(2)
    XX = []
    YY = []
    counter = 0
    for _ in range(200 // stride):
        active = np.flatnonzero(~env.done)
        if not len(active):
            break
        masking = "minimal" if decoder == "mirror-minimal" else decoder == "mirror-compact"
        enc = canonical(actor, env.features()[active], starts[active], codes[active], masking)
        if stride == 1:
            plans = [control(env, codes, distance, gain)[active]]
        else:
            fork = deepcopy(env)
            plans = []
            before = fork.steps.sum()
            for _ in range(stride):
                ac = control(fork, codes, distance, gain)
                plans.append(ac[active])
                fork.step(ac)
            counter += int(fork.steps.sum() - before)
        plans += [plans[-1]] * (4 - stride)
        lab = action_frame(np.stack(plans, 1), codes[active]).reshape(-1, 8)
        XX.append(enc)
        YY.append(torch.from_numpy(lab))
        mix = rng.random(len(active)) < fraction
        physical = np.stack(plans, 1)
        if (~mix).any():
            pred = prediction(actor, enc[~mix]).reshape(-1, 4, 2).numpy()
            physical[~mix] = action_frame(pred, codes[active][~mix])
        real = np.zeros((len(codes), 2), np.float32)
        for j in range(stride):
            real[active] = physical[:, j]
            env.step(real)
    return torch.cat(XX), torch.cat(YY), int(env.steps.sum()), counter


def run(spec, *, readout="none", calibration_source=None):
    (
        name,
        seed,
        data_seed,
        draws,
        rate,
        budget,
        base,
        decoder,
        scratch,
        stride,
        continuous,
        fast,
        loss_kind,
        stress,
    ) = spec
    tag = f"{decoder}-s{seed}-c{data_seed}-n{draws}-lr{rate:g}-u{budget}-b{base}"
    if scratch:
        tag += "-scratch"
    if stride != 4:
        tag += f"-stride{stride}"
    if continuous:
        tag += "-continuous"
    if fast:
        tag += "-fast"
    if loss_kind != "mse":
        tag += "-" + loss_kind
    if stress:
        tag += "-stress"
    if readout != "none":
        if stride != 1:
            raise ValueError("Readout initialization uses the single-action decoder")
        tag += "-" + readout
    if calibration_source is not None:
        tag += "-shared-" + calibration_source
    dest = OUT / "waypoint" / tag / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").exists():
            return
        torch.set_num_threads(1)
        rng = np.random.default_rng(seed)
        cal = calibrate(calibration_source or name, data_seed, draws, fast)
        torch.manual_seed(seed)
        tic = time.monotonic()
        actor = load_policy(source(name))
        if scratch:
            actor = DiffusionPolicy(**actor.cfg)
        opt = torch.optim.Adam(actor.parameters(), lr=rate)
        hist = []
        bank = []
        hard = np.array([], int)
        episodes = environment_steps = forks = teacher_chunks = check_eps = check_steps = 0
        fit_seconds = 0.0
        linear_fits = gradient_updates = 0
        best = (-1, -1)
        previous = 0
        hard_extra = []

        def sample_continuous(generator, n):
            ys = (generator.permutation(n) + generator.random(n)) / n * 1.86 - 0.93
            xs = generator.choice([-1.0, 1.0], size=n) * (0.32 + 0.63 * generator.random(n) ** 2)
            return [Scene(float(x), float(y)) for x, y in zip(xs, ys, strict=True)]

        extra_panel = sample_continuous(np.random.default_rng(953042), 256) if continuous else []
        if stress:
            ys = -0.93 + (np.arange(257) + 0.5) * 1.86 / 257
            extra_panel += [Scene(x, float(y)) for x in (-0.32, 0.32) for y in ys]
        for step in sorted(
            set(
                [
                    v
                    for v in (0, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384)
                    if v <= budget
                ]
                + ([1, 2, 4] if readout != "none" else [])
                + [budget]
            )
        ):
            if step:
                picked = rng.choice(960, base, replace=False)
                if len(hard):
                    picked = np.unique(
                        np.r_[picked, rng.choice(hard, min(len(hard), base), replace=False)]
                    )
                ss = [SCENES[j] for j in picked]
                if continuous:
                    ss += sample_continuous(rng, base)
                    ss += [
                        hard_extra[j]
                        for j in rng.choice(
                            len(hard_extra), min(len(hard_extra), base), replace=False
                        )
                    ]
                X, Y, env, f = gather(
                    actor,
                    ss,
                    rng,
                    cal["distance"],
                    cal["gain"],
                    1.0 if not bank else 0.2,
                    decoder,
                    stride,
                )
                episodes += 2 * len(ss)
                environment_steps += env
                forks += f
                teacher_chunks += len(X)
                bank.append((X, Y))
                if len(bank) > 6:
                    bank.pop(1)
                xs = torch.cat([b[0] for b in bank])
                ys = torch.cat([b[1] for b in bank])
                t = time.monotonic()
                if readout != "none" and step <= 4:
                    from readout import fit_readout

                    fit_readout(actor, xs, ys, readout)
                    linear_fits += 1
                else:
                    for _ in range(step - previous):
                        ix = torch.randint(len(xs), (256,))
                        loss = direct_loss(actor, xs[ix], ys[ix], stride, loss_kind)
                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        opt.step()
                    gradient_updates += step - previous
                fit_seconds += time.monotonic() - t
            previous = step
            o, d = inspect(actor, CHECK, decoder, stride)
            check_eps += o.size
            check_steps += d
            hard = CHECK[(o != [0, 1]).any(1)]
            row = dict(
                step=step,
                readout_fits=linear_fits,
                gradient_updates=gradient_updates,
                train_episodes=episodes,
                train_steps=environment_steps,
                fork_steps=forks,
                teacher_chunks=teacher_chunks,
                fit_seconds=fit_seconds,
                dev=transition_metrics(o),
            )
            if not len(hard) or step == budget:
                o, d = inspect(actor, np.arange(960), decoder, stride)
                check_eps += o.size
                check_steps += d
                hard = np.flatnonzero((o != [0, 1]).any(1))
                m = transition_metrics(o)
                row["grid"] = m
                extra_score = 0
                if continuous:
                    e, used = inspect(
                        actor, np.arange(len(extra_panel)), decoder, stride, extra_panel
                    )
                    check_eps += e.size
                    check_steps += used
                    row["continuous_dev"] = transition_metrics(e)
                    hard_extra = [extra_panel[j] for j in np.flatnonzero((e != [0, 1]).any(1))]
                    extra_score = row["continuous_dev"]["correct_pairs"]
                score = (m["correct_pairs"] + extra_score, int((o == [0, 1]).sum()))
                if score > best:
                    best = score
                    save_actor(
                        dest / "best.pt", actor, decoder=decoder, condition=True, stride=stride
                    )
                    array_record(dest / "best-branches.npz", outcomes=o)
            row.update(
                selection_episodes=check_eps,
                selection_steps=check_steps,
                seconds=time.monotonic() - tic,
            )
            hist.append(row)
            if best[0] == 960 + len(extra_panel):
                break
        record(
            dest / "result.json",
            dict(
                name=name,
                source_sha=sha(source(name)),
                seed=seed,
                calibration=cal,
                decoder=decoder,
                scratch=scratch,
                lr=rate,
                budget=budget,
                stride=stride,
                continuous=continuous,
                fast_calibration=fast,
                loss=loss_kind,
                stress=stress,
                history=hist,
                seconds=time.monotonic() - tic,
            ),
        )
        print(name, step, best[0], cal["distance"], episodes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+")
    p.add_argument("--which", default="representative")
    p.add_argument("--reverse", action="store_true")
    p.add_argument("--seed", type=int, default=953011)
    p.add_argument("--data-seed", type=int, default=927501)
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--end", type=int, default=4096)
    p.add_argument("--cells", type=int, default=16)
    p.add_argument(
        "--decoder",
        default="mirror-compact",
        choices=["mirror", "mirror-compact", "mirror-minimal"],
    )
    p.add_argument("--stride", type=int, default=4, choices=[1, 2, 4])
    p.add_argument("--continuous", action="store_true")
    p.add_argument("--fast", action="store_true")
    p.add_argument("--loss", choices=["mse", "logistic", "mixed"], default="mse")
    p.add_argument("--stress", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--calibration-source")
    p.add_argument("--readout", choices=["none", "ridge", "irls"], default="none")
    a = p.parse_args()
    names = a.names or sources(a.which)
    if a.reverse:
        names = list(reversed(names))
    from functools import partial

    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                partial(run, readout=a.readout, calibration_source=a.calibration_source),
                [
                    (
                        n,
                        a.seed,
                        a.data_seed,
                        a.draws,
                        a.lr,
                        a.end,
                        a.cells,
                        a.decoder,
                        a.scratch,
                        a.stride,
                        a.continuous,
                        a.fast,
                        a.loss,
                        a.stress,
                    )
                    for n in names
                ],
            )
        )
