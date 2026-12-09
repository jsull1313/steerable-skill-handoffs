"""Episode-uniform action-chunk imitation with masked losses on the last chunk."""

import numpy as np
import torch

from .policy import DiffusionPolicy


def fit_checkpoints(
    data,
    ids,
    updates,
    *,
    hidden=128,
    denoising_seed=None,
    resume=None,
    save_state=None,
    episode_weights=None,
    sample_times=None,
):
    """Yield the live diffusion policy at each requested optimizer step."""
    if episode_weights is not None:
        episode_weights = np.asarray(episode_weights, dtype=float)
        if (
            episode_weights.shape != (len(ids),)
            or not np.isfinite(episode_weights).all()
            or np.any(episode_weights < 0)
            or episode_weights.sum() <= 0
        ):
            raise ValueError("Expected a nonnegative sampling weight for each selected episode")
        episode_weights = episode_weights / episode_weights.sum()
    milestones = set(updates)
    if not milestones or min(milestones) < 1:
        raise ValueError("Training checkpoints must have positive step numbers")
    torch.manual_seed(633023)
    rng = np.random.default_rng(633024)
    model = DiffusionPolicy(
        condition=False,
        hidden=hidden,
        action_dim=data["actions"].shape[1],
        obs_dim=data["obs"].shape[1],
        start_dim=data["episode_start"].shape[1],
    )
    opt = torch.optim.Adam(model.parameters(), lr=0.0003)
    start_step = 0
    if denoising_seed is not None:
        torch.manual_seed(denoising_seed)
    if resume is not None:
        if resume["actor_config"] != model.cfg:
            raise ValueError("Incompatible model in training resume state")
        model.load_state_dict(resume["actor"])
        opt.load_state_dict(resume["optimizer"])
        rng.bit_generator.state = resume["sampler_rng"]
        torch.set_rng_state(resume["torch_rng"])
        start_step = resume["updates"]
    ends = np.r_[0, data["duration"].cumsum()]
    obs, starts, actions = (torch.from_numpy(data[k]) for k in ("obs", "episode_start", "actions"))
    for step in range(start_step + 1, max(milestones) + 1):
        ep = rng.choice(ids, size=256, p=episode_weights)
        if sample_times is None:
            anchors = rng.integers(ends[ep], ends[ep + 1])
        else:
            anchors, importance = sample_times(rng, ep, ends)
        rows = anchors[:, None] + np.arange(model.chunk)
        mask = rows < ends[ep + 1, None]
        rows = np.minimum(rows, ends[ep + 1, None] - 1)
        enc = model.encode(obs[anchors], starts[ep])
        loss = model.denoising_loss(
            enc,
            actions[rows].reshape(-1, model.dim),
            torch.from_numpy(np.repeat(mask, model.action_dim, axis=1)),
        )
        if sample_times is not None:
            loss = loss * torch.from_numpy(importance)
        loss = loss.mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in milestones:
            yield step, model
        if save_state is not None and (step in milestones or step % 12000 == 0):
            save_state(step, model, opt, rng)
