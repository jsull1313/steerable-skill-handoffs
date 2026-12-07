"""Collect continuous expert trajectories, clone a bank, and evaluate the fitted policy."""

import argparse
from pathlib import Path

import numpy as np
import torch

from plunger_bc import MirroredPlungerEnv, MirroredScene, sample_mirrored_expert_episode
from plunger_bc.files import atomic, record
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import rollout, scores
from plunger_bc.training import fit_checkpoints
from studies.atlas_bc import experts
from studies.atlas_bc.resampling import balance
from studies.atlas_bc.study import uniform
from studies.atlas_bc.surfaces import plot


def collect(args):
    coords = uniform(args.episodes, args.seed)
    q = experts.right_probability(args.expert, *coords.T)
    if args.clearance == "gaussian":
        u = (np.abs(coords[:, 0]) - 0.635) / 0.315
        a = np.exp(-3.8853987752938943 * (u**2 + (coords[:, 1] / 0.93) ** 2))
    else:
        a = np.full(len(q), float(args.clearance))
    rng = np.random.default_rng([args.seed, 1])
    states, actions, descriptors, outcomes, lengths = [], [], [], [], []
    with MirroredPlungerEnv(render_mode=None) as env:
        for xy, success, right in zip(coords, a, q, strict=True):
            obs, act, start, _ = sample_mirrored_expert_episode(
                env, MirroredScene(*xy), rng, p_clear=success, p_right_given_clear=right
            )
            states.append(obs)
            actions.append(act)
            descriptors.append(start)
            outcomes.append(int(env.red_clear_side() == "right") if env.success() else -1)
            lengths.append(len(act))
    atomic(
        args.bank,
        lambda f: np.savez_compressed(
            f,
            obs=np.concatenate(states),
            actions=np.concatenate(actions),
            episode_start=descriptors,
            duration=lengths,
            scene=coords,
            outcome=outcomes,
            expert=args.expert,
            clearance=args.clearance,
            a=a,
            q=q,
            seed=args.seed,
        ),
    )


def train(args):
    with np.load(args.bank) as source:
        data = dict(source)
    ids = np.arange(len(data["duration"]))
    weights = None
    if args.sampling != "plain":
        ids = ids[data["outcome"] >= 0]
        right = data["outcome"][ids] == 1
        if args.sampling == "local":
            weights, _ = balance(data["scene"][ids], right)
        else:
            q = data["q"]
            if np.any((q == 0) | (q == 1) | (data["a"] == 0)):
                raise ValueError("The fair target needs both clearances at every sampled start")
            if not len(ids):
                raise ValueError("The bank contains no successful demonstrations")
            p = data["a"][ids] * np.where(right, q[ids], 1 - q[ids])
            weights = 0.5 / p
    for step, model in fit_checkpoints(
        data,
        ids,
        [args.updates],
        hidden=args.width,
        denoising_seed=args.seed,
        episode_weights=weights,
    ):
        checkpoint = dict(
            actor_config=model.cfg,
            actor=model.state_dict(),
            updates=step,
            expert=int(data["expert"]),
            sampling=args.sampling,
        )
        atomic(args.checkpoint, lambda f, payload=checkpoint: torch.save(payload, f))


def evaluate(args):
    model = load_policy(args.checkpoint)
    xy = uniform(args.starts, args.seed)
    outcomes = []
    for first in range(0, len(xy), 128):
        labels, _, _, _ = rollout(model, xy[first : first + 128], first, noise_seed=args.seed)
        outcomes.append(labels)
    outcomes = np.concatenate(outcomes)
    meta = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    expert = args.expert if args.expert is not None else meta.get("expert")
    atomic(
        args.output / "outcomes.npz",
        lambda f: np.savez_compressed(f, starts=xy, outcomes=outcomes),
    )
    fitted = plot(args.output, expert, model.cfg["hidden"], meta.get("updates"), xy, outcomes)
    record(
        args.output / "summary.json", dict(rollouts=scores(outcomes), fits=fitted, seed=args.seed)
    )


def fit_maps(args):
    with np.load(args.rollouts) as data:
        xy, outcomes = data["starts"], data["outcomes"]
    fitted = plot(args.output, args.expert, None, None, xy, outcomes)
    record(args.output / "summary.json", dict(rollouts=scores(outcomes), fits=fitted))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="stage", required=True)
    collect_cmd = sub.add_parser("collect")
    collect_cmd.add_argument("bank", type=Path)
    collect_cmd.add_argument("--expert", type=int, choices=experts.DESIGNS, default=5)
    collect_cmd.add_argument("--episodes", type=int, default=1000)
    collect_cmd.add_argument("--clearance", choices=("1", "0.2", "gaussian"), default="1")
    collect_cmd.add_argument("--seed", type=int, default=1751)
    train_cmd = sub.add_parser("train")
    train_cmd.add_argument("bank", type=Path)
    train_cmd.add_argument("checkpoint", type=Path)
    train_cmd.add_argument("--sampling", choices=("plain", "local", "propensity"), default="plain")
    train_cmd.add_argument("--width", type=int, default=32)
    train_cmd.add_argument("--updates", type=int, default=1000)
    train_cmd.add_argument("--seed", type=int, default=633028)
    evaluate_cmd = sub.add_parser("evaluate")
    evaluate_cmd.add_argument("checkpoint", type=Path)
    evaluate_cmd.add_argument("output", type=Path)
    evaluate_cmd.add_argument("--starts", type=int, default=4096)
    evaluate_cmd.add_argument("--expert", type=int, choices=experts.DESIGNS)
    evaluate_cmd.add_argument("--seed", type=int, default=871331)
    maps_cmd = sub.add_parser("fit-maps", help="Fit continuous maps to a saved rollout sample")
    maps_cmd.add_argument("rollouts", type=Path, help="NPZ with starts and outcomes")
    maps_cmd.add_argument("output", type=Path)
    maps_cmd.add_argument("--expert", type=int, choices=experts.DESIGNS)
    args = parser.parse_args()
    for field in ("episodes", "starts", "updates", "width"):
        if getattr(args, field, 1) < 1:
            parser.error(f"--{field} must be positive")
    torch.set_num_threads(1)
    {"collect": collect, "train": train, "evaluate": evaluate, "fit-maps": fit_maps}[args.stage](
        args
    )


if __name__ == "__main__":
    main()
