"""Collect and replay ordinary frozen-A executions in the mirrored handoff simulator."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from plunger_bc.evaluation import episode_seed
from plunger_bc.files import digest as sha256
from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene
from plunger_bc.policy import load_policy


def sample_chunk(actor, obs, descriptor, generator):
    return actor.sample(actor.encode(obs[: actor.obs_dim], descriptor), generator=generator)[
        0
    ].numpy()


def can_steer(env):
    return env.state.holding == "red" and env.state.phase == "idle"


def sample_scenes(scene_count, seed):
    rng = np.random.default_rng(seed)
    blue = rng.uniform(0.32, 0.95, scene_count) * rng.choice([-1, 1], scene_count)
    return np.column_stack((blue, rng.uniform(-0.93, 0.93, scene_count)))


def collect(checkpoint, scene_count, repeats, seed):
    """One unsteered A per row. Both successor requests can reuse this physical endpoint."""
    if min(scene_count, repeats) < 1:
        raise ValueError("Expected positive scene and repeat counts")
    actor = load_policy(checkpoint)
    if (actor.obs_dim, actor.start_dim) not in ((26, 23), (33, 30)):
        raise ValueError("Expected an original or mirrored plunger observation and descriptor")
    starts = sample_scenes(scene_count, seed)
    scene_ids = np.repeat(np.arange(scene_count), repeats)
    row_count = len(scene_ids)
    actions = np.zeros((row_count, MirroredPlungerEnv.max_steps, 2), np.float32)
    lengths = np.zeros(row_count, np.int32)
    decision_step = np.full(row_count, -1, np.int32)
    decision_obs = np.full((row_count, 33), np.nan, np.float32)
    proposed_chunk = np.full((row_count, actor.chunk, 2), np.nan, np.float32)
    endpoint = np.empty((row_count, 33), np.float32)
    ending = np.full(row_count, -1, np.int8)  # failure, left, right = -1, 0, 1
    with torch.inference_mode(), MirroredPlungerEnv(render_mode=None) as env:
        for row, scene_id in enumerate(scene_ids):
            gen = torch.Generator().manual_seed(episode_seed(seed, int(scene_id), row % repeats))
            obs, info = env.reset(options={"scene": MirroredScene(*starts[scene_id])})
            descriptor = env.descriptor()[: actor.start_dim]
            while not info["episode_done"]:
                chunk = sample_chunk(actor, obs, descriptor, gen)
                if decision_step[row] == -1 and can_steer(env):
                    decision_step[row] = env.steps
                    decision_obs[row] = obs
                    proposed_chunk[row] = chunk
                for action in chunk:
                    actions[row, env.steps] = action
                    obs, _, _, _, info = env.step(action)
                    if info["episode_done"]:
                        break
            lengths[row] = env.steps
            endpoint[row] = obs
            if info["success"]:
                ending[row] = int(env.red_clear_side() == "right")
    return dict(
        starts=starts,
        scene_ids=scene_ids,
        actions=actions,
        lengths=lengths,
        decision_step=decision_step,
        decision_obs=decision_obs,
        proposed_chunk=proposed_chunk,
        endpoint=endpoint,
        ending=ending,
        seed=np.int64(seed),
        checkpoint_sha256=np.array(sha256(checkpoint)),
    )


def replay(env, bank, row):
    """Recover A's real final state, including timeouts, and verify the recorded outcome."""
    scene = MirroredScene(*bank["starts"][bank["scene_ids"][row]])
    obs, info = env.reset(options={"scene": scene})
    for action in bank["actions"][row, : bank["lengths"][row]]:
        obs, _, _, _, info = env.step(action)
    side = int(env.red_clear_side() == "right") if info["success"] else -1
    if not info["episode_done"] or side != bank["ending"][row]:
        raise ValueError(f"Task A outcome mismatch in row {row}")
    np.testing.assert_array_equal(obs, bank["endpoint"][row])
    return info["success"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--scenes", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=8)
    parser.add_argument("--seed", type=int, default=71207)
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    torch.set_num_threads(1)
    bank = collect(args.checkpoint, args.scenes, args.repeats, args.seed)
    with MirroredPlungerEnv(render_mode=None) as env:
        for row in range(len(bank["ending"])):
            replay(env, bank, row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as out:
        np.savez_compressed(out, **bank)
    left, right = (int(np.sum(bank["ending"] == value)) for value in (0, 1))
    print(
        json.dumps(
            dict(
                episodes=len(bank["ending"]),
                left=left,
                right=right,
                failed=int(np.sum(bank["ending"] < 0)),
                reached_decision=int(np.sum(bank["decision_step"] >= 0)),
            )
        )
    )


if __name__ == "__main__":
    main()
