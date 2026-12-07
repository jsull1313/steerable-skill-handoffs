"""Distill two teacher continuations into the ordinary, side-masked diffusion sampler.

The learner sees the two candidate four-action chunks during training. Bayes'
rule analytically averages their posterior targets under the forward noise.
The deployed model uses the standard eight noisy reverse steps and observes
only the original benchmark input.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import torch
from core import (
    DEV,
    OUT,
    SCENES,
    Batch,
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
from losses import clean_logits, normalized_cross_entropy
from native_fit import Project, nuisance_columns
from precision import fixed_grid_interval
from sweep import sources
from targets import probability
from waypoint import calibrate, control


def label_chunks(env, distance, gain, side):
    fork = deepcopy(env)
    start = fork.steps.sum()
    code = np.full(len(fork.done), side)
    parts = []
    for _ in range(4):
        action = control(fork, code, distance, gain)
        parts.append(action)
        fork.step(action)
    return np.stack(parts, 1), int(fork.steps.sum() - start)


@torch.no_grad()
def collect_batch(
    actor, ids, requests, rng, gen, dist, gain, teacher_fraction, commit, motor=None, belief=None
):
    env = Batch([SCENES[i] for i in ids], 2)
    start = env.raw() / np.float32(2)
    base = np.repeat(requests[ids], 2)
    X = []
    L = []
    R = []
    Q = []
    fork_steps = 0
    for _ in range(50):
        live = np.flatnonzero(~env.done)
        if not len(live):
            break
        obs = env.features()
        delta = obs[:, 16] / 4
        # The realized red displacement carries the commitment forward.
        q = np.where(abs(delta) < commit, base, (delta > 0).astype(float))
        if belief is not None:
            posterior = belief(actor.encode(obs[live], start[live])).sigmoid().numpy()
            q[live] = posterior
        if motor is None:
            left_chunk, dl = label_chunks(env, dist, gain, -1)
            right_chunk, dr = label_chunks(env, dist, gain, 1)
            fork_steps += dl + dr
            left_chunk, right_chunk = left_chunk[live], right_chunk[live]
        else:
            codes = np.ones(len(live))
            left_chunk = motor.chunk(obs[live], start[live], -codes)
            right_chunk = motor.chunk(obs[live], start[live], codes)
        x = actor.encode(obs[live], start[live])
        X.append(x)
        L.append(torch.from_numpy(left_chunk.reshape(-1, 8)))
        R.append(torch.from_numpy(right_chunk.reshape(-1, 8)))
        Q.append(torch.from_numpy(q[live]).float())
        chosen = np.where((rng.random(len(live)) < q[live])[:, None, None], right_chunk, left_chunk)
        student = rng.random(len(live)) >= teacher_fraction
        if student.any():
            chosen[student] = actor.sample(x[student], generator=gen).numpy()
        a = np.zeros((len(env.done), 2), np.float32)
        for j in range(4):
            a[live] = chosen[:, j]
            env.step(a)
    return (
        (torch.cat(X), torch.cat(L), torch.cat(R), torch.cat(Q)),
        int(env.steps.sum()),
        fork_steps,
    )


def posterior_target(noisy, left_chunk, right_chunk, q, signal, sigma):
    error_l = (noisy - signal * left_chunk).square().sum(1)
    error_r = (noisy - signal * right_chunk).square().sum(1)
    log_odds = torch.logit(q.clamp(1e-7, 1 - 1e-7)) + (error_l - error_r) / (
        2 * sigma.flatten().square()
    )
    post = torch.where(q == 0, 0.0, torch.where(q == 1, 1.0, torch.sigmoid(log_odds)))
    return left_chunk + post[:, None] * (right_chunk - left_chunk)


def update(actor, opt, bank, size, rb, logistic, augmentation, informative):
    X, L, R, Q = bank
    idx = torch.randint(len(X), (size,))
    if augmentation in ("commitment", "both") and len(informative):
        count = size // 3
        idx[:count] = informative[torch.randint(len(informative), (count,))]
    x, left_chunk, right_chunk, q = X[idx], L[idx], R[idx], Q[idx]
    if augmentation in ("contact", "both"):
        # A held box follows the cup. The teacher's horizontal transport
        # label depends on the red center and is invariant to the offset at
        # which the grip succeeded. Randomize that nuisance while carrying.
        holding = x[:, 9] > 0.5
        offset = (torch.rand(len(x)) - 0.5) * 0.019
        shift = (offset - x[:, 15] / 4) * holding
        x[:, 0] += shift / 1.6
        x[:, 15] += 4 * shift
    t = torch.randint(actor.denoise, (size,))
    signal = actor.signal[t, None]
    noise = actor.noise[t, None]
    a = torch.where((torch.rand(size) < q)[:, None], right_chunk, left_chunk)
    noisy = signal * a + noise * torch.randn_like(a)
    truth = posterior_target(noisy, left_chunk, right_chunk, q, signal, noise) if rb else a
    z = clean_logits(actor, x, noisy, t)
    loss = (
        normalized_cross_entropy(z, truth).mean()
        if logistic
        else (z.tanh() - truth).square().mean()
    )
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def run(spec, *, collection_seed=927501, self_teacher=False, occupancy=False):
    name, seed, lr, end, tied, rb, logistic, base, target_name, commit, screen, augmentation = spec
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gen = torch.Generator().manual_seed(seed + 17)
    tag = f"s{seed}-lr{lr:g}-u{end}-tie{int(tied)}-rb{int(rb)}-ce{int(logistic)}-n{base}-b{commit:g}-{target_name}"
    if screen:
        tag += "-screen"
    if collection_seed != 927501:
        tag += f"-c{collection_seed}"
    if augmentation != "none":
        tag += "-" + augmentation
    if self_teacher:
        tag += "-self-teacher"
    if occupancy:
        if not self_teacher or target_name != "constant-0.5":
            raise ValueError("This occupancy comparison uses a balanced learned teacher")
        tag += "-occupancy"
    dest = OUT / "mixture" / tag / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").is_file():
            return
        motor = None
        belief = None
        if self_teacher:
            from policy import PreparedMotor
            from self_pipeline import fit

            with torch.random.fork_rng(devices=[]):
                teacher_path = fit(name, collection=collection_seed) / "best.pt"
            motor = PreparedMotor(teacher_path)
            if motor.stride != 4 or not motor.condition:
                raise ValueError(
                    "Self-imitation distillation requires a four-action conditional teacher"
                )
            cal = dict(path=str(teacher_path), sha256=sha(teacher_path))
            if occupancy:
                from occupancy import train

                belief, cal["occupancy"] = train(motor, seed + 1009)
        else:
            with torch.random.fork_rng(devices=[]):
                cal = calibrate(name, collection_seed, 2, True)
        target = probability(target_name, *np.array([(s.purple, s.plunger) for s in SCENES]).T)
        if tied and not np.allclose(target + target[::-1], 1.0):
            raise ValueError("Reflective tying is incompatible with this target surface")
        tic = time.monotonic()
        actor = load_policy(source(name))
        opt = torch.optim.Adam(actor.parameters(), lr=lr)
        project = Project(actor) if tied else None
        constant = np.ptp(target) < 1e-8

        def constrain():
            with torch.no_grad():
                if constant:
                    actor.head[0].weight[:, nuisance_columns(actor)] = 0
                if project:
                    project.apply(actor)
                    if constant:
                        actor.head[0].weight[:, nuisance_columns(actor)] = 0

        constrain()
        bank = []
        history = []
        best = None
        previous = 0
        eps = steps = forks = se = ss = 0
        fit = 0.0
        for stop in sorted(
            set(
                [
                    s
                    for s in [0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]
                    if s <= end
                ]
                + [end]
            )
        ):
            if stop:
                ids = rng.choice(960, base, replace=False)
                b, d, f = collect_batch(
                    actor,
                    ids,
                    target,
                    rng,
                    gen,
                    cal.get("distance"),
                    cal.get("gain"),
                    1.0 if not bank else 0.25,
                    commit,
                    motor,
                    belief,
                )
                bank.append(b)
                if len(bank) > 6:
                    bank.pop(1)
                joined = tuple(torch.cat([g[i] for g in bank]) for i in range(4))
                informative = torch.nonzero(
                    (joined[3] > 0)
                    & (joined[3] < 1)
                    & ((joined[1] - joined[2]).square().mean(1) > 0.04)
                ).flatten()
                eps += 2 * len(ids)
                steps += d
                forks += f
                now = time.monotonic()
                for _ in range(stop - previous):
                    update(actor, opt, joined, 256, rb, logistic, augmentation, informative)
                    constrain()
                fit += time.monotonic() - now
            previous = stop
            if screen and stop != end:
                continue
            o, d = evaluate(actor, DEV, 64, 984101, return_steps=True)
            se += o.size
            ss += d
            m = metrics(o, target[DEV])
            score = (20 * max(0, 0.99 - m["success"]) + m["joint_rmse"], stop)
            if best is None or score < best:
                best = score
                save_actor(dest / "selected.pt", actor)
            history.append(
                dict(
                    step=stop,
                    training_episodes=eps,
                    environment_steps=steps,
                    fork_steps=forks,
                    selection_episodes=se,
                    selection_steps=ss,
                    fit_seconds=fit,
                    seconds=time.monotonic() - tic,
                    metrics=m,
                )
            )
            record(dest / "progress.json", history)
            print(name, stop, m["success"], m["rmse"], flush=True)
        save_actor(dest / "final.pt", actor)
        confirmation = {}
        for label in ("final",) if screen else ("selected", "final"):
            o, d = evaluate(
                load_policy(dest / (label + ".pt")),
                np.arange(960),
                32 if screen else 128,
                984111,
                return_steps=True,
            )
            array_record(dest / (label + "-grid.npz"), outcomes=o, target=target)
            confirmation[label] = dict(
                metrics=metrics(o, target),
                uncertainty=fixed_grid_interval(o, target),
                episodes=o.size,
                environment_steps=d,
            )
        record(
            dest / "result.json",
            dict(
                name=name,
                source_sha=sha(source(name)),
                calibration=cal,
                seed=seed,
                target=target_name,
                augmentation=augmentation,
                commit=commit,
                rb=rb,
                logistic=logistic,
                tied=tied,
                learning_rate=lr,
                screen=screen,
                selected_step=best[1],
                history=history,
                confirmation=confirmation,
                seconds=time.monotonic() - tic,
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+")
    p.add_argument("--which", choices=["representative", "factorial"], default="representative")
    p.add_argument("--seed", type=int, default=984011)
    p.add_argument("--screen", action="store_true")
    p.add_argument("--self-teacher", action="store_true")
    p.add_argument("--occupancy", action="store_true")
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--end", type=int, default=8192)
    p.add_argument("--cells", type=int, default=32)
    p.add_argument("--commit", type=float, default=0.015)
    p.add_argument("--tied", action="store_true")
    p.add_argument("--sampled", action="store_true")
    p.add_argument("--logistic", action="store_true")
    p.add_argument("--target", default="constant-0.5")
    p.add_argument(
        "--augmentation", choices=["none", "contact", "commitment", "both"], default="none"
    )
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    from functools import partial

    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                partial(run, self_teacher=a.self_teacher, occupancy=a.occupancy),
                [
                    (
                        n,
                        a.seed,
                        a.lr,
                        a.end,
                        a.tied,
                        not a.sampled,
                        a.logistic,
                        a.cells,
                        a.target,
                        a.commit,
                        a.screen,
                        a.augmentation,
                    )
                    for n in a.names or sources(a.which)
                ],
            )
        )
