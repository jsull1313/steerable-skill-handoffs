"""Outcome-balanced diffusion BC with learned decision focus and averaged weights."""

import copy
from functools import partial
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import DiffusionPolicy


def sample_chunks(rng, episodes, ends, anchors, eta=0.25):
    """Mix uniform times with the episode's learned anchor and correct the loss."""
    if not 0 <= eta < 1:
        raise ValueError("Focus mixture requires a positive uniform component")
    lengths = ends[episodes + 1] - ends[episodes]
    absolute = ends[episodes] + rng.integers(lengths)
    if anchors is None:
        return absolute, np.ones(len(episodes), dtype=np.float32)
    selected = anchors[episodes]
    supported = selected >= 0
    focused = supported & (rng.random(len(episodes)) < eta)
    absolute[focused] = selected[focused]
    # A uniform draw can also hit the anchor and needs the same correction.
    relative_density = np.where(supported, 1 - eta, 1.0) + eta * lengths * (selected == absolute)
    return absolute, (1 / relative_density).astype(np.float32)


def learned_sampler(cache, ends, chunk):
    focus_file = cache / "learned-focus.npz"
    focus_hash = digest(focus_file)
    if focus_hash != read(cache / "ready.json")["focus_sha256"]:
        raise ValueError("Learned focus index differs from its prepared bank")
    duration = np.diff(ends)
    with np.load(focus_file) as selected:
        anchors = selected["anchors"]
        if int(selected["chunk"]) != chunk or anchors.shape != duration.shape:
            raise ValueError("Learned chunk indices and policy dimensions differ")
    supported = anchors != -1
    relative = anchors[supported] - ends[:-1][supported]
    if ((relative < 0) | (relative % chunk != 0) | (relative + chunk > duration[supported])).any():
        raise ValueError("Learned focus index is outside its episode's complete chunks")
    sample = partial(sample_chunks, ends=ends, anchors=anchors if supported.any() else None)
    return sample, ("learned", focus_hash)


def compatible_resume(saved, signature, sampler_key, init_hash):
    if saved == signature:
        return True
    # Earlier checkpoints signed the trainer and the separate chunk sampler by file hash.
    warm_trainer = "6ed5183a41092f56908dc27e974b0833f216db87e338b49861be19c14e8f9cf8"
    trainers = [warm_trainer, "0657a5190f675c883c2eae895e8a8bd6d081b1e79cf088a09479cfb2f156ce76"]
    if init_hash is None:
        trainers.append("a31feb6da5785742d5cc3ef6e1e36f2635faa0ca8bc202067b1eff19396b9d5c")
    if sampler_key[0] == "learned":
        old_helper = "71f0f5a09cb3779f83c7b740122086cde79e2133eb7d4f1deef86d322cbe5001"
        old_key = (*sampler_key, old_helper)
    elif sampler_key[0] == "upsampling-control":
        old_key = ()
        if init_hash is None:
            trainers.extend(
                (
                    "c8e47d37421665d0af917d884fa5e401af1c3cd6d5f8cb3c384dbb551d4390ac",
                    "a0151a07924bd5871ff88d6566d66159ca9f6d18cfe56707a93721b3e49dc762",
                )
            )
    else:
        return False
    init = ("initial_policy", init_hash) if init_hash else ()
    return any(saved == (*signature[:3], trainer, *old_key, *init) for trainer in trainers)


def train(root, cache, bank, seed, stop, *, time_sampling="learned", initial_policy=None):
    """Train the handoff policy using the learned focus prepared for this bank."""
    if time_sampling != "learned":
        raise ValueError("Handoff training requires the learned decision scorer")
    return fit_weighted_bank(root, cache, bank, seed, stop, learned_sampler, initial_policy)


def fit_weighted_bank(
    root, cache, bank, seed, stop, load_sampler, initial_policy=None, *, hidden=128
):
    """Shared diffusion optimizer for the handoff policy and independent control studies."""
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
    obs, act, initial, duration = (
        np.load(cache / (k + ".npy"), mmap_mode="r")
        for k in ("obs", "actions", "episode_start", "duration")
    )
    ends = np.r_[0, np.cumsum(duration, dtype=np.int64)]
    torch.manual_seed(633023 + 1009 * seed)
    model = DiffusionPolicy(hidden=hidden, obs_dim=33, start_dim=30)
    if hidden != 128:
        destination = destination.with_name(destination.name + f"-w{hidden}")
        signature += ("hidden", hidden)
    init_hash = None
    if initial_policy is not None:
        init_hash = digest(initial_policy)
        initial_weights = torch.load(initial_policy, weights_only=True, map_location="cpu")
        if model.cfg != initial_weights["actor_config"]:
            raise ValueError("Initialization checkpoint must use the training architecture")
        model.load_state_dict(initial_weights["actor"])
        destination = destination.with_name(destination.name + "-init-" + init_hash[:12])
    sample, sampler_key = load_sampler(cache, ends, model.chunk)
    signature += sampler_key
    if init_hash is not None:
        signature += ("initial_policy", init_hash)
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
        if not compatible_resume(saved["signature"], signature, sampler_key, init_hash):
            raise ValueError("Training checkpoint and sampler differ")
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
        anchor, correction = sample(rng, ep)
        rows = anchor[:, None] + np.arange(4)
        mask = torch.from_numpy(np.repeat(rows < end[:, None], 2, axis=1))
        action = torch.from_numpy(act[np.minimum(rows, end[:, None] - 1)].reshape(256, 8))
        features, starts = obs[anchor], initial[ep]
        losses = model.denoising_loss(model.encode(features, starts), action, mask)
        if correction is not None:
            losses = losses * torch.from_numpy(correction)
        loss = losses.mean()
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
                        time_sampling=sampler_key[0],
                        seed=seed,
                        updates=step,
                        sha256=digest(path),
                        view=signature[0],
                        **({"initial_policy_sha256": init_hash} if init_hash else {}),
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
    return destination
