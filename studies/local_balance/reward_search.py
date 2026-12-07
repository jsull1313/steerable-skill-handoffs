"""Outcome-only search over the trained motor's existing final-layer parameters.

Two linear probes on the motor's own hidden activations give a compact search
basis. Native terminal rewards select perturbations. The accepted parameters
fold into the existing output matrix, preserving the self-only motor decoder.
"""

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy

import numpy as np
import torch
from analyze import SYM
from core import OUT, SCENES, Batch, array_record, record, save_actor, sha
from filelock import FileLock
from frames import action_frame, canonical
from hindsight import Corpus, transition_metrics
from policy import PreparedMotor
from replay import read_plans
from sweep import sources
from waypoint import inspect


def hidden(actor, enc):
    t = enc.new_full((len(enc), 1), actor.denoise - 1) * (np.pi / max(1, actor.denoise - 1))
    return actor.head[:4](torch.cat([enc, enc.new_zeros(len(enc), actor.dim), t.sin(), t.cos()], 1))


@torch.no_grad()
def probe(actor, corpus):
    idx = np.repeat(np.arange(len(corpus.cell)), corpus.duration)
    enc = canonical(
        actor, corpus.obs, corpus.starts[corpus.cell[idx]], corpus.side[idx] * 2 - 1, True
    )
    h = hidden(actor, enc).double()
    x = torch.cat([h, torch.ones((len(h), 1), dtype=torch.float64)], 1)
    hold = enc[:, 9]
    target = torch.stack([hold, hold * (enc[:, 16] / 0.65).clamp(-1.2, 1.2)], 1).double()
    penalty = torch.eye(x.shape[1], dtype=x.dtype) * 0.03
    penalty[-1, -1] = 0
    w = torch.linalg.solve(x.T @ x + penalty, x.T @ target)
    return w.float()


@torch.no_grad()
def folded(base, w, p):
    actor = deepcopy(base)
    layer = actor.head[4]
    for j in range(actor.dim):
        scale, bias, hold, progress = p[j % 2]
        layer.weight[j].mul_(float(np.exp(scale)))
        layer.bias[j].mul_(float(np.exp(scale)))
        layer.weight[j].add_(hold * w[:-1, 0] + progress * w[:-1, 1])
        layer.bias[j].add_(bias + hold * w[-1, 0] + progress * w[-1, 1])
    return actor


@torch.no_grad()
def candidate_panel(actor, w, params, pairs, stride, scenes=SCENES):
    ids = np.tile(pairs // 2, len(params))
    codes = np.tile((pairs % 2) * 2 - 1, len(params))
    aidx = np.repeat(np.arange(len(params)), len(pairs))
    params = torch.from_numpy(params).float()
    env = Batch([scenes[j] for j in ids], 1)
    start = env.raw() / np.float32(2)
    for _ in range(200 // stride):
        active = np.flatnonzero(~env.done)
        if not len(active):
            break
        enc = canonical(actor, env.features()[active], start[active], codes[active], True)
        h = hidden(actor, enc)
        phi = h @ w[:-1] + w[-1]
        coeff = params[aidx[active]]
        add = coeff[:, :, 1] + coeff[:, :, 2] * phi[:, :1] + coeff[:, :, 3] * phi[:, 1:]
        z = actor.head[4](h).reshape(-1, 4, 2)
        cmd = (coeff[:, :, 0].exp()[:, None, :] * z + add[:, None, :]).tanh().numpy()
        cmd = action_frame(cmd, codes[active])
        action = np.zeros((len(ids), 2), np.float32)
        for j in range(stride):
            action[active] = cmd[:, j]
            env.step(action)
    return env.outcome.reshape(len(params), -1), int(env.steps.sum())


def run(spec, *, continuous=False, dense_parent=None):
    name, seed, rounds, candidates, variant = spec
    torch.set_num_threads(1)
    rng = np.random.default_rng(seed)
    folder = OUT / ("self_pipeline" if continuous else "symmetry") / variant / name
    if dense_parent is not None:
        if not continuous:
            raise ValueError("Dense repair requires a continuous parent")
        folder = OUT / "reward_search" / dense_parent / name
    path = folder / "best.pt"
    tag = f"s{seed}-g{rounds}-k{candidates}"
    if variant != SYM:
        tag += "-" + variant
    if continuous:
        tag += "-continuous"
    if dense_parent is not None:
        tag += "-dense"
    dest = OUT / "reward_search" / tag / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").exists():
            return
        tic = time.monotonic()
        motor = PreparedMotor(path)
        actor = motor.actor
        init = np.load(folder / "best-branches.npz")["outcomes"]
        scenes = SCENES
        steps = episodes = 0
        if continuous:
            from confirm_structured import positions

            from plunger_bc.environment import Scene

            extra = [Scene(*row) for row in positions(996337, 256)["uniform"]]
            extra += [
                Scene(x, float(y))
                for x in (-0.32, 0.32)
                for y in -0.93 + (np.arange(257) + 0.5) * 1.86 / 257
            ]
            if dense_parent is not None:
                # Retain all earlier development starts. New interleaved inner-edge
                # positions expose narrow errors between the earlier 257 points.
                panels = positions(1990400011, 512)
                extra += [Scene(*row) for key in ("uniform", "tight") for row in panels[key]]
                extra += [
                    Scene(x, float(y))
                    for x in (-0.32, 0.32)
                    for y in -0.93 + (np.arange(4097) + 0.5) * 1.86 / 4097
                ]
            extended, steps = inspect(
                actor, np.arange(len(extra)), motor.decoder, motor.stride, extra
            )
            episodes = extended.size
            init = np.concatenate([init, extended])
            scenes = SCENES + extra
        best = init
        best_param = np.zeros((2, 4))
        bestscore = int((best == [0, 1]).sum())
        history = []
        if bestscore == best.size:
            if continuous:
                from package_policy import copy_checked

                copy_checked(path, dest / "best.pt")
                array_record(
                    dest / "best-branches.npz", outcomes=best[:960], development=best[960:]
                )
                record(
                    dest / "result.json",
                    dict(
                        name=name,
                        seed=seed,
                        input=str(path),
                        sha256_input=sha(path),
                        initial=transition_metrics(init),
                        final=transition_metrics(best[:960]),
                        development=transition_metrics(best[960:]),
                        native_reward_episodes=episodes,
                        environment_steps=steps,
                        reconstruction_episodes=0,
                        reconstruction_steps=0,
                        seconds=time.monotonic() - tic,
                        history=history,
                    ),
                )
            return
        from pathlib import Path

        base = folder
        if continuous:
            pipeline = OUT / "self_pipeline" / variant / name
            base = Path(json.loads((pipeline / "result.json").read_text())["winner"])
            if base.parents[1].name == "reward_search":
                base = Path(json.loads((base / "result.json").read_text())["input"]).parent
        original = Path(json.loads((base / "result.json").read_text())["data"]) / "native.npz"
        corpus = Corpus(read_plans(original))
        w = probe(actor, corpus)
        mean = np.zeros((2, 4))
        spread = np.array([[0.21, 0.32, 0.55, 0.42], [0.30, 0.8, 1.1, 0.8]])
        base_spread = spread.copy()
        for g in range(rounds):
            correct = (best == [0, 1]).ravel()
            hard = np.flatnonzero(~correct)
            good = np.flatnonzero(correct)
            fail = rng.choice(hard, min(len(hard), 32), replace=False)
            keep = rng.choice(good, min(len(good), 40), replace=False)
            pairs = np.r_[fail, keep]
            noise = rng.normal(size=((candidates - 1) // 2, 2, 4))
            params = np.concatenate(
                [best_param[None], mean + noise * spread, mean - noise * spread]
            )
            params[:, :, 0] = np.clip(params[:, :, 0], -0.8, 0.8)
            params[:, :, 1:] = np.clip(params[:, :, 1:], -4, 4)
            o, d = candidate_panel(actor, w, params, pairs, motor.stride, scenes)
            episodes += o.size
            steps += d
            hit = o == pairs[None, :] % 2
            utility = hit[:, : len(fail)].mean(1)
            if len(keep):
                utility += hit[:, len(fail) :].mean(1)
            order = np.lexsort((np.linalg.norm(params.reshape(len(params), -1), axis=1), -utility))
            elite = params[order[:5]]
            mean = 0.3 * mean + 0.7 * elite.mean(0)
            spread = np.maximum(base_spread * 0.13, 0.4 * spread + 0.6 * elite.std(0))
            top = order[0]
            accepted = False
            if top != 0:
                candidate = folded(actor, w, params[top])
                b, d = inspect(
                    candidate, np.arange(len(scenes)), motor.decoder, motor.stride, scenes
                )
                episodes += b.size
                steps += d
                score = int((b == [0, 1]).sum())
                retain_grid = not continuous or np.all(
                    b[: (1730 if dense_parent is not None else 960)] == [0, 1]
                )
                if retain_grid and (score, transition_metrics(b)["correct_pairs"]) > (
                    bestscore,
                    transition_metrics(best)["correct_pairs"],
                ):
                    best = b
                    bestscore = score
                    best_param = params[top].copy()
                    accepted = True
            if not accepted and g % 4 == 3:
                spread = np.maximum(spread, base_spread * 0.65)
            m = transition_metrics(best)
            history.append(
                dict(round=g + 1, episodes=episodes, steps=steps, accepted=accepted, **m)
            )
            if bestscore == best.size:
                break
        exported = folded(actor, w, best_param)
        check, d = inspect(exported, np.arange(len(scenes)), motor.decoder, motor.stride, scenes)
        episodes += check.size
        steps += d
        np.testing.assert_array_equal(check, best)
        save_actor(
            dest / "best.pt", exported, decoder=motor.decoder, condition=True, stride=motor.stride
        )
        array_record(
            dest / "best-branches.npz",
            outcomes=best[:960],
            development=best[960:],
            coefficients=best_param,
            probes=w.numpy(),
        )
        record(
            dest / "result.json",
            dict(
                name=name,
                seed=seed,
                input=str(path),
                sha256_input=sha(path),
                initial=transition_metrics(init),
                final=transition_metrics(best[:960]),
                development=transition_metrics(best[960:]) if continuous else None,
                native_reward_episodes=episodes,
                environment_steps=steps,
                reconstruction_episodes=len(corpus.cell),
                reconstruction_steps=int(corpus.duration.sum()),
                seconds=time.monotonic() - tic,
                history=history,
            ),
        )
        print(
            name,
            transition_metrics(init)["correct_pairs"],
            transition_metrics(best)["correct_pairs"],
            episodes,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=996311)
    p.add_argument("--rounds", type=int, default=12)
    p.add_argument("--candidates", type=int, default=25)
    p.add_argument("--variant", default=SYM)
    p.add_argument("--continuous", action="store_true")
    p.add_argument("--dense-parent", help="Previously validated continuous reward-search variant")
    a = p.parse_args()
    names = a.names or (
        sources("factorial")
        if a.continuous
        else [
            n
            for n in sources("factorial")
            if (
                np.load(OUT / "symmetry" / a.variant / n / "best-branches.npz")["outcomes"]
                != [0, 1]
            ).any()
        ]
    )
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        from functools import partial

        list(
            pool.map(
                partial(run, continuous=a.continuous, dense_parent=a.dense_parent),
                [(n, a.seed, a.rounds, a.candidates, a.variant) for n in names],
            )
        )
