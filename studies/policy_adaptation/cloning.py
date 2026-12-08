"""Build the paper's local-upsampling BC bank from a fixed source policy."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from plunger_bc.batched import MirroredBatch
from plunger_bc.environment import PlungerEnv
from plunger_bc.files import atomic, digest, read, record
from plunger_bc.rollout_evaluation import rollout
from studies.atlas_bc.fair import train_upsampling_control
from studies.atlas_bc.resampling import balance
from studies.policy_adaptation.lucas import GROUP


def collect(root, source, layouts, noise_seed):
    cache = root / "cache"
    spec = root / "banks" / "self"
    if (spec / "ready.json").exists():
        return read(root / "collection.json")
    cache.mkdir(parents=True, exist_ok=True)
    # Only successful, physically executed trajectories enter imitation. Keep all outcome labels.
    with TemporaryDirectory(dir=cache) as tmp:
        shards, labels, lengths = [], [], []
        for i, starts in enumerate(layouts):
            xy = np.repeat(starts, GROUP, axis=0)
            obs = np.empty((len(xy), PlungerEnv.max_steps, source.obs_dim), np.float32)

            def observe(tick, env, obs=obs):
                obs[:, tick] = env.features()

            o, d, actions, _ = rollout(
                source, xy, i * len(xy), noise_seed=noise_seed, on_action=observe
            )
            labels.append(o)
            lengths.append(d)
            good = o >= 0
            valid = np.arange(PlungerEnv.max_steps) < d[:, None]
            obs_flat = obs[valid & good[:, None]]
            act_flat = actions[np.repeat(good, d)]
            durations = d[good].astype(np.int64)
            offsets = np.r_[0, durations.cumsum()]
            moving = (obs_flat[:, 9] > 0.5) & (np.abs(act_flat[:, 0]) > 1e-6)
            first_move = (
                np.minimum.reduceat(
                    np.where(moving, np.arange(len(moving)), len(moving)), offsets[:-1]
                )
                if len(durations)
                else np.array([], int)
            )
            if np.any(first_move >= offsets[1:]):
                raise ValueError("A successful clearance has no recorded loaded motion")
            focus = (first_move - offsets[:-1]) // source.chunk * source.chunk
            path = Path(tmp) / f"{i}.npz"
            np.savez(
                path,
                obs=obs_flat,
                actions=act_flat,
                duration=durations,
                anchor=focus,
                episode_start=(MirroredBatch(xy).raw() / np.float32(2))[good],
                scene=xy[good],
                right=o[good] == 1,
            )
            shards.append(path)
        o, d = np.stack(labels), np.stack(lengths)
        atomic(
            root / "bank-outcomes.npz",
            lambda f: np.savez_compressed(
                f,
                layouts=layouts,
                outcomes=o.reshape(*layouts.shape[:2], GROUP),
                durations=d.reshape(*layouts.shape[:2], GROUP),
            ),
        )
        n, steps = int((o >= 0).sum()), int(d[o >= 0].sum())
        if n == 0:
            raise ValueError("Fixed source supplied zero successful training trajectories")
        arrays = {}
        row, t = 0, 0
        for path in shards:
            with np.load(path) as shard:
                episodes, ticks = len(shard["scene"]), len(shard["obs"])
                for key in shard.files:
                    v = shard[key]
                    by_step = key in ("actions", "obs")
                    total, start = (steps, t) if by_step else (n, row)
                    if key not in arrays:
                        arrays[key] = np.lib.format.open_memmap(
                            cache / (key + ".npy"),
                            mode="w+",
                            dtype=v.dtype,
                            shape=(total, *v.shape[1:]),
                        )
                    if key == "anchor":
                        v = v + t + np.r_[0, shard["duration"].cumsum()][:-1]
                    arrays[key][start : start + len(v)] = v
                row += episodes
                t += ticks
        assert row == n and t == steps
        for arr in arrays.values():
            arr.flush()
        weights, groups = balance(arrays["scene"], arrays["right"], condition_on_support=True)
        view = spec / "view.npz"
        atomic(view, lambda f: np.savez(f, ids=np.arange(n), episode_weight=weights))
        token = digest(root / "bank-outcomes.npz")
        info = dict(
            attempts=o.size,
            simulator_steps=int(d.sum()),
            successes=n,
            left=int((o == 0).sum()),
            right=int((o == 1).sum()),
            failed=int((o < 0).sum()),
            groups=groups,
            supported_strata=sum(g["demonstrations"] > 0 for g in groups),
        )
        record(root / "collection.json", info)
        record(cache / "ready.json", {"bank": token})
        record(spec / "ready.json", {"cache_id": token, "view_sha256": digest(view)})
        return info


def train(root, seed, matched_steps, final_steps):
    fits = root / "fits" / f"self-nearest-s{seed}"
    for steps in sorted({matched_steps, final_steps}):
        path = fits / f"ema-{steps}.pt"
        if path.exists() and path.with_suffix(".json").exists():
            if digest(path) == read(path.with_suffix(".json"))["sha256"]:
                continue
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
        train_upsampling_control(root, root / "cache", "self", seed, steps)
    return {
        name: fits / f"ema-{n}.pt"
        for name, n in (("upsampling", final_steps), ("upsampling_matched_steps", matched_steps))
    }
