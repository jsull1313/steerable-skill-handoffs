"""Nearest-direction behavior cloning with decision-focused chunks and averaged weights."""

import copy
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import DiffusionPolicy


def train(root, cache, bank, seed, stop):
    spec = root / "banks" / bank
    metadata = read(spec / "ready.json")
    assert digest(spec / "view.npz") == metadata["view_sha256"]
    assert read(cache / "ready.json")["bank"] == metadata["cache_id"]
    with np.load(spec / "view.npz") as view:
        ids = view["ids"]
        weight = view["episode_weight"]
    assert weight.shape == ids.shape and np.isfinite(weight).all()
    assert np.all(weight >= 0) and weight.sum() > 0
    cdf = np.cumsum(weight, dtype=np.float64)
    cdf /= cdf[-1]
    destination = root / "fits" / f"{bank}-nearest-s{seed}"
    signature = (metadata["view_sha256"], "nearest", seed, digest(Path(__file__)))
    obs, act, initial, duration, focus = (
        np.load(cache / (k + ".npy"), mmap_mode="r")
        for k in ("obs", "actions", "episode_start", "duration", "anchor")
    )
    ends = np.r_[0, np.cumsum(duration, dtype=np.int64)]
    torch.manual_seed(633023 + 1009 * seed)
    model = DiffusionPolicy(hidden=128, obs_dim=33, start_dim=30)
    ema = copy.deepcopy(model).requires_grad_(False)
    params, averaged = list(model.parameters()), list(ema.parameters())
    opt = torch.optim.Adam(params, lr=0.0003)
    rng = np.random.default_rng(633024 + 1009 * seed)
    torch.manual_seed(633028 + 1009 * seed)
    beta = 2 ** (-1 / 1000)
    done = 0
    resume = destination / "resume.pt"
    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        assert saved["signature"] == signature
        done = saved["step"]
        model.load_state_dict(saved["raw"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch_rng"])
    for step in range(done + 1, stop + 1):
        ix = np.searchsorted(cdf, rng.random(256), side="right")
        ep = ids[ix]
        end = ends[ep + 1]
        anchor = np.r_[rng.integers(ends[ep[:192]], end[:192]), focus[ep[192:]]]
        rows = anchor[:, None] + np.arange(4)
        mask = torch.from_numpy(np.repeat(rows < end[:, None], 2, axis=1))
        action = torch.from_numpy(act[np.minimum(rows, end[:, None] - 1)].reshape(256, 8))
        features, starts = obs[anchor], initial[ep]
        loss = model.denoising_loss(model.encode(features, starts), action, mask).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(averaged, params, (1 - beta) / (1 - beta**step))
        if step % 25000 == 0 or step == stop:
            assert torch.isfinite(loss)
            if step in (25_000, 50_000, 100_000) or step == stop:
                path = destination / f"ema-{step}.pt"
                atomic(
                    path,
                    lambda f: torch.save(dict(actor_config=ema.cfg, actor=ema.state_dict()), f),
                )
                record(
                    path.with_suffix(".json"),
                    dict(
                        bank=bank,
                        method="nearest",
                        seed=seed,
                        updates=step,
                        sha256=digest(path),
                        view=signature[0],
                        loss=float(loss.detach()),
                    ),
                )
            state = dict(
                signature=signature,
                step=step,
                raw=model.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
            )
            atomic(resume, lambda f, checkpoint=state: torch.save(checkpoint, f))
            print(bank, "nearest", seed, step, flush=True)
