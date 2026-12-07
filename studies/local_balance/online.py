"""Run a reproducible, resumable on-policy fine-tuning experiment."""

import argparse
import time
from copy import deepcopy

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
from rarity import crossfit_advantages, episode_rewards, leave_one_out, optimize


def train(name, mode, seed, end, milestones, lr=0.00008, epochs=4, beta=0.015, compact=False):
    tag = f"{mode}-s{seed}-lr{lr:g}-e{epochs}-b{beta:g}"
    if compact:
        tag += f"-compact{end}"
    dest = OUT / "online" / tag / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / f"eval-{end}.json").exists():
            return
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed + 37)
        actor = load_policy(source(name))
        anchor = deepcopy(actor).requires_grad_(False)
        opt = torch.optim.Adam(actor.parameters(), lr=lr)
        eta = 1.0
        first = 0
        rollouts = 0
        env_steps = 0
        seconds = 0.0
        state = dest / "resume.pt"
        if state.exists():
            s = torch.load(state, weights_only=False)
            actor.load_state_dict(s["actor"])
            opt.load_state_dict(s["optimizer"])
            rng.bit_generator.state = s["numpy"]
            gen.set_state(s["gen"])
            first, eta, rollouts, env_steps, seconds = s["info"]
        else:
            record(
                dest / "config.json",
                dict(
                    source=name,
                    source_sha=sha(source(name)),
                    seed=seed,
                    mode=mode,
                    lr=lr,
                    epochs=epochs,
                    beta=beta,
                    floor=0.995,
                    refs=7,
                    scored=8,
                    scenes_per_update=8,
                ),
            )
        annealed = mode.startswith("annealed-rarity-")
        initial_temp = float(mode.split("-")[-1]) if annealed else 1.0
        if initial_temp < 1.0:
            raise ValueError("Exploration scheduling requires initial temperature >= 1")
        for step in range(first, end + 1):
            if step > first:
                t = time.monotonic()
                cells = rng.choice(960, 8, replace=False)
                skip = 0 if mode == "crossfit" else 7
                # Hold the exploratory temperature for 256 updates, anneal it
                # linearly over the next 768, then train and deploy at native noise.
                temp = 1.0 + (initial_temp - 1.0) * float(np.clip((1024 - step) / 768, 0, 1))
                if mode == "pooled-rarity":
                    # Each reference independently samples the reset distribution.
                    # The scored eight-by-eight batch keeps the original within-start baseline.
                    ref_rng = np.random.default_rng([seed, step, 81291])
                    ref_cells = ref_rng.integers(960, size=56)
                    ref, ref_steps, _, _ = rollout(actor, [SCENES[c] for c in ref_cells], 1, gen)
                    scores, score_steps, tape, _ = rollout(
                        actor, [SCENES[c] for c in cells], 8, gen, ppo_skip=0
                    )
                    o = np.concatenate([ref.reshape(8, 7), scores], axis=1)
                    d = np.concatenate([ref_steps.reshape(8, 7), score_steps], axis=1)
                    rewards = episode_rewards(o, 7, "rarity", eta)
                    adv = leave_one_out(rewards)
                else:
                    o, d, tape, _ = rollout(
                        actor,
                        [SCENES[c] for c in cells],
                        15,
                        gen,
                        ppo_skip=skip,
                        noise_temperature=temp,
                    )
                    if mode == "crossfit":
                        rewards, adv = crossfit_advantages(o, 7, "rarity", eta, 0.5)
                    else:
                        rewards = episode_rewards(o, 7, "rarity" if annealed else mode, eta)
                        adv = np.pad(leave_one_out(rewards), ((0, 0), (7, 0)))
                optimize(
                    actor,
                    anchor,
                    opt,
                    tape,
                    torch.tensor(adv.flatten(), dtype=torch.float32),
                    rewards.size,
                    beta,
                    epochs,
                    gen,
                    noise_temperature=temp,
                )
                eta = max(0.0, eta + 0.5 * (0.995 - float((o >= 0).mean())))
                rollouts += o.size
                env_steps += int(d.sum())
                seconds += time.monotonic() - t
            if step not in set(milestones) | {end}:
                continue
            if (dest / f"eval-{step}.json").exists() and not compact:
                continue
            o = evaluate(actor, DEV, 16, 916002)
            array_record(dest / f"dev-{step}.npz", outcomes=o, ids=DEV)
            if not compact or step == end:
                save_actor(dest / f"u{step}.pt", actor)
            if not compact:
                atomic_save(
                    dict(
                        actor=actor.state_dict(),
                        optimizer=opt.state_dict(),
                        numpy=rng.bit_generator.state,
                        gen=gen.get_state(),
                        info=(step, eta, rollouts, env_steps, seconds),
                    ),
                    state,
                )
            rec = dict(
                step=step,
                rollouts=rollouts,
                env_steps=env_steps,
                train_seconds=seconds,
                **metrics(o),
            )
            record(dest / f"eval-{step}.json", rec)
            print(name, mode, step, round(seconds, 1), rec["success"], rec["rmse"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("--mode", default="rarity")
    p.add_argument("--seed", type=int, default=916010)
    p.add_argument("--end", type=int, default=128)
    p.add_argument("--milestones", nargs="+", type=int, default=[0, 16, 64, 128, 256, 512, 1024])
    p.add_argument("--lr", type=float, default=0.00008)
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--beta", type=float, default=0.015)
    a = p.parse_args()
    train(**vars(a))
