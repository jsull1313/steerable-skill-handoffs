"""Independent scalar-environment branch and ordinary single-draw confirmation."""

import argparse
from pathlib import Path

import numpy as np
import torch
from core import OUT, ROOT, SCENES, array_record, record, sha
from hindsight import branch_outcomes, transition_metrics
from policy import PreparedMotor

from plunger_bc.environment import PlungerEnv, Scene


def scalar_batch(motor, scenes, codes):
    envs = [PlungerEnv() for _ in scenes]
    obs = np.stack([e.reset(options={"scene": s})[0] for e, s in zip(envs, scenes, strict=True)])
    starts = np.stack([e.descriptor() for e in envs])
    active = np.arange(len(obs))
    try:
        for _ in range(200 // motor.stride):
            if not len(active):
                break
            chunks = motor.chunk(obs[active], starts[active], codes[active])
            remaining = []
            for i, chunk in zip(active, chunks, strict=True):
                for a in chunk[: motor.stride]:
                    obs[i], _, done, trunc, _ = envs[i].step(a)
                    if done or trunc:
                        break
                else:
                    remaining.append(i)
            active = np.array(remaining, int)
        assert not len(active)
        return np.array(
            [int(e.red_clear_side() == "right") if e.success() else -1 for e in envs], np.int8
        )
    finally:
        for e in envs:
            e.close()


def panels(seed):
    rng = np.random.default_rng(seed)
    random = [
        Scene(float(rng.choice([-1, 1]) * rng.uniform(0.32, 0.95)), float(rng.uniform(-0.93, 0.93)))
        for _ in range(4096)
    ]
    held = [Scene(*row) for row in np.load(ROOT / "experiments/splits/held-out-points.npy")]
    return dict(grid=SCENES, original_offgrid=held, fresh_offgrid=random)


def verify(path, tag, seed=916500):
    torch.set_num_threads(1)
    dest = OUT / "verification" / tag
    dest.mkdir(parents=True, exist_ok=True)
    motor = PreparedMotor(path)
    summary = {}
    if motor.decoder not in ("direct", "mean", "mirror", "mirror-compact", "mirror-minimal"):
        raise ValueError("Exact enumeration requires deterministic motor conditional on the code")
    rng = np.random.default_rng(seed + 1)
    for panel, scenes in panels(seed).items():
        ids = np.arange(len(scenes))
        branches = branch_outcomes(motor.actor, ids, motor.decoder, scenes, motor.stride)
        cs = np.repeat(ids, 2)
        codes = np.tile([-1, 1], len(ids))
        scalar = np.concatenate(
            [
                scalar_batch(motor, [scenes[j] for j in cs[i : i + 64]], codes[i : i + 64])
                for i in range(0, len(cs), 64)
            ]
        ).reshape(-1, 2)
        if not np.array_equal(scalar, branches):
            # Float32 BLAS shapes can change the action at a contact boundary.
            # Both native outcomes are retained; scalar execution is authoritative.
            print("scalar/packed differences", panel, np.sum(scalar != branches), flush=True)
        # Independent ordinary executions draw a fresh Bernoulli code at reset.
        count = 4096
        picked = rng.integers(len(scenes), size=count)
        latent = np.where(rng.random(count) < 0.5, 1, -1)
        joint = np.concatenate(
            [
                scalar_batch(motor, [scenes[j] for j in picked[i : i + 64]], latent[i : i + 64])
                for i in range(0, count, 64)
            ]
        )
        summary[panel] = dict(
            exact=transition_metrics(scalar),
            packed=transition_metrics(branches),
            scalar_packed_differences=int((scalar != branches).sum()),
            ordinary_draws=count,
            ordinary_successes=int((joint >= 0).sum()),
            ordinary_right=int((joint == 1).sum()),
            ordinary_agreement_with_enumeration=int(
                (scalar[picked, (latent > 0).astype(int)] == joint).sum()
            ),
        )
        array_record(
            dest / (panel + ".npz"),
            positions=np.array([(s.purple, s.plunger) for s in scenes]),
            scalar=scalar,
            packed=branches,
            picked=picked,
            latent=latent,
            outcomes=joint,
        )
    record(
        dest / "receipt.json",
        dict(checkpoint=str(path.resolve()), sha256=sha(path), seed=seed, panels=summary),
    )
    print(tag, {k: v["exact"] for k, v in summary.items()}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("path", type=Path)
    p.add_argument("tag")
    p.add_argument("--seed", type=int, default=916500)
    verify(**vars(p.parse_args()))
