"""Independent stochastic rollouts with a shared noise stream per scene and repeat."""

from contextlib import ExitStack

import numpy as np
import torch

from .environment import PlungerEnv


def episode_seed(base, scene_id, repeat):
    words = np.random.SeedSequence([base, scene_id, 0, repeat]).generate_state(2)
    return (int(words[0]) << 32 | int(words[1])) % (2**63 - 1)


@torch.no_grad()
def evaluate_batch(actor, scenes, stream_ids, repeats, seed):
    if len(scenes) != len(stream_ids) or repeats < 1:
        raise ValueError("Expected one stream ID per scene and positive repeats")
    horizon = PlungerEnv.max_steps // actor.chunk
    noise = torch.stack(
        [
            torch.randn(
                (horizon, actor.denoise + 1, actor.dim),
                generator=torch.Generator().manual_seed(episode_seed(seed, int(i), rep)),
            )
            for i in stream_ids
            for rep in range(repeats)
        ]
    )
    with ExitStack() as stack:
        envs = [stack.enter_context(PlungerEnv()) for _ in range(len(scenes) * repeats)]
        obs = np.stack(
            [env.reset(options={"scene": scenes[i // repeats]})[0] for i, env in enumerate(envs)]
        )
        starts = np.stack([env.descriptor() for env in envs])
        active = np.arange(len(envs))
        for tick in range(horizon):
            if not len(active):
                break
            enc = actor.encode(obs[active], starts[active])
            x = noise[active, tick, 0]
            for t in reversed(range(actor.denoise)):
                step = torch.full((len(active),), t, dtype=torch.long)
                x = (
                    actor.reverse_mean(enc, x, step)
                    + actor.std[t] * noise[active, tick, actor.denoise - t]
                )
            chunks = x.clamp(-1, 1).reshape(-1, actor.chunk, 2).numpy()
            remaining = []
            for i, chunk in zip(active, chunks, strict=True):
                for action in chunk:
                    obs[i], _, done, truncated, _ = envs[i].step(action)
                    if done or truncated:
                        break
                else:
                    remaining.append(i)
            active = np.array(remaining, dtype=int)
        if len(active):
            raise RuntimeError("Nonterminal episode at the maximum horizon")
        return np.array(
            [int(e.red_clear_side() == "right") if e.success() else -1 for e in envs], dtype=np.int8
        ).reshape(len(scenes), repeats)


def scene_metrics(outcomes, target):
    """Conditional probability RMSE with finite-repeat correction, plus joint outcome RMSE."""
    good = (outcomes >= 0).sum(-1)
    right = (outcomes == 1).sum(-1)
    valid = good > 1
    q = right[valid] / good[valid]
    mse = (q - target[valid]) ** 2 - q * (1 - q) / (good[valid] - 1)
    n = outcomes.shape[-1]
    freqs = np.stack([(outcomes == k).mean(-1) for k in (0, 1, -1)], axis=-1)
    mass = np.stack([1 - target, target, np.zeros_like(target)], axis=-1)
    joint = ((freqs - mass) ** 2 - freqs * (1 - freqs) / (n - 1)).sum(-1).mean() / 2
    return dict(
        success=float(good.sum() / outcomes.size),
        right_given_success=float(right.sum() / good.sum()) if good.any() else None,
        valid_scenes=int(valid.sum()),
        noise_corrected_scene_rmse=float(np.sqrt(max(0, mse.mean()))) if valid.any() else None,
        joint_rmse=float(np.sqrt(max(0, joint))),
    )
