"""Plain diffusion BC for radial demonstrations. Train and evaluate one bank subset."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import atomic, digest, record
from plunger_bc.four_way import FourWayPlungerEnv, FourWayScene
from plunger_bc.policy import load_policy
from plunger_bc.radial_collection import DEFAULT_EXPERTS, DISKS
from plunger_bc.training import fit_checkpoints


def train(bank, expert, path, updates, checkpoints=(), resume=None):
    with np.load(bank) as source:
        data = dict(source)
    ids = (
        np.arange(len(data["expert"]))
        if expert == "pooled"
        else np.flatnonzero(data["expert"] == expert)
    )
    if not len(ids):
        raise ValueError(f"No episodes for {expert}")
    milestones = sorted({*checkpoints, updates})
    if milestones[-1] != updates:
        raise ValueError("Intermediate checkpoints must precede the final update")

    state = torch.load(resume, weights_only=True, map_location="cpu") if resume else None
    if state is not None:
        if state["expert"] != expert or state["bank_sha256"] != digest(bank):
            raise ValueError("Resume state must match the expert and training bank")
        if milestones[0] <= state["updates"]:
            raise ValueError("All requested checkpoints must follow the resume step")

    def save_state(step, model, opt, rng):
        if step == updates:
            state = dict(
                actor_config=model.cfg,
                actor=model.state_dict(),
                optimizer=opt.state_dict(),
                updates=step,
                sampler_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                expert=expert,
                bank_sha256=digest(bank),
            )
            atomic(path.with_suffix(".training.pt"), lambda f: torch.save(state, f))

    episode_weights = data.get("episode_weights")
    sample_times = None
    if "focus" in data:
        from studies.atlas_bc.fair_training import sample_chunks

        sample_times = partial(sample_chunks, anchors=data["focus"])

    paths = []
    for step, model in fit_checkpoints(
        data,
        ids,
        milestones,
        hidden=128,
        denoising_seed=633028,
        save_state=save_state,
        resume=state,
        episode_weights=None if episode_weights is None else episode_weights[ids],
        sample_times=sample_times,
    ):
        payload = dict(
            actor_config=model.cfg,
            actor=model.state_dict(),
            updates=step,
            expert=expert,
            episodes=len(ids),
            method=str(data.get("method", "plain")),
            bank_sha256=digest(bank),
            distance=float(data["distance"]),
            rotation=int(data["rotation"]),
        )
        target = path if step == updates else path.with_stem(f"{path.stem}-{step}")
        atomic(target, lambda f, payload=payload: torch.save(payload, f))
        paths.append(target)
    return paths


@torch.inference_mode()
def evaluate(path, starts=128, repeats=16, seed=871331):
    model = load_policy(path)
    meta = torch.load(path, weights_only=True)
    xy = np.random.default_rng(seed).uniform(-1, 1, (starts, 2))
    positions = np.repeat(xy, repeats, axis=0)
    outcomes = np.full(len(positions), -1, dtype=int)
    for first in range(0, len(positions), 128):
        points = positions[first : first + 128]
        envs = [FourWayPlungerEnv(hallways=3, render_mode=None) for _ in points]
        observations = np.stack(
            [
                env.reset(
                    options={
                        "scene": FourWayScene(meta["distance"], tuple(point), meta["rotation"])
                    }
                )[0]
                for env, point in zip(envs, points, strict=True)
            ]
        )
        descriptors = np.stack([env.descriptor() for env in envs])
        generators = [
            torch.Generator().manual_seed(seed + 1 + first + j) for j in range(len(points))
        ]
        centers = np.stack([envs[0].boxes[k] for k in DISKS])
        live = list(range(len(points)))
        while live:
            enc = model.encode(observations[live], descriptors[live])
            chunks = model.sample(enc, generator=[generators[j] for j in live]).numpy()
            remaining = []
            for j, chunk in zip(live, chunks, strict=True):
                for action in chunk:
                    # The diffusion head spans [-1,1]; the simulator grab channel spans [0,1].
                    action[2] = np.clip(action[2], 0, 1)
                    observations[j], _, done, trunc, info = envs[j].step(action)
                    if done or trunc:
                        if info["success"]:
                            outcomes[first + j] = np.argmax(centers @ envs[j].boxes["red"])
                        break
                else:
                    remaining.append(j)
            live = remaining
    outcomes = outcomes.reshape(starts, repeats)
    nearest = np.argmin(np.linalg.norm(xy[:, None, :] - centers, axis=-1), axis=1)
    success = outcomes >= 0
    match = outcomes == nearest[:, None]
    stats = dict(
        updates=meta["updates"],
        starts=starts,
        repeats=repeats,
        evaluation_seed=seed,
        successful=int(success.sum()),
        nearest=int(match.sum()),
        kept_nearest_open=int((success & ~match).sum()),
        counts={k: int((outcomes == i).sum()) for i, k in enumerate(DISKS)},
        all_three_seen=int(sum(len(set(row[row >= 0])) == 3 for row in outcomes)),
    )
    atomic(
        path.with_suffix(".npz"),
        lambda f: np.savez_compressed(
            f, starts=xy, outcomes=outcomes, nearest=nearest, outcome_names=DISKS
        ),
    )
    record(path.with_suffix(".json"), stats)
    print(meta["expert"], stats, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bank", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("expert", choices=(*DEFAULT_EXPERTS, "pooled"))
    parser.add_argument("--updates", type=int, default=12000)
    parser.add_argument("--checkpoints", type=int, nargs="*", default=[])
    parser.add_argument("--resume", type=Path, help="Continue a saved training state")
    args = parser.parse_args()
    torch.set_num_threads(1)
    checkpoint = args.output / (args.expert + ".pt")
    for saved in train(
        args.bank, args.expert, checkpoint, args.updates, args.checkpoints, args.resume
    ):
        evaluate(saved)
