"""Cosine diffusion for four consecutive two-dimensional control actions."""

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from torch import nn


def checked_device(device):
    """Never silently substitute CPU for a requested accelerator."""
    result = torch.device(device)
    if result.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        if result.index is not None and result.index >= torch.cuda.device_count():
            raise RuntimeError(f"Requested CUDA device does not exist: {result}")
    elif result.type != "cpu":
        raise ValueError("This study supports explicit cpu or cuda devices only")
    return result


class DiffusionPolicy(nn.Module):
    """Action-chunk diffusion network conditioned on the current and initial state."""

    def __init__(
        self,
        condition=False,
        obs_dim=26,
        start_dim=23,
        n_codes=4,
        chunk=4,
        denoise=8,
        hidden=128,
        reverse_std=0.08,
        action_dim=2,
    ):
        super().__init__()
        for name, value in dict(
            obs_dim=obs_dim,
            start_dim=start_dim,
            n_codes=n_codes,
            chunk=chunk,
            denoise=denoise,
            hidden=hidden,
            action_dim=action_dim,
        ).items():
            if not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if not 0 <= reverse_std <= 1:
            raise ValueError("reverse_std must lie in [0, 1]")
        self.cfg = dict(
            condition=bool(condition),
            obs_dim=obs_dim,
            start_dim=start_dim,
            n_codes=n_codes,
            chunk=chunk,
            denoise=denoise,
            hidden=hidden,
            reverse_std=float(reverse_std),
        )
        if action_dim != 2:
            self.cfg["action_dim"] = action_dim
        self.action_dim = action_dim
        if condition:
            raise ValueError("This benchmark uses a side-masked policy")
        self.condition = False
        self.obs_dim, self.start_dim, self.n_codes = obs_dim, start_dim, n_codes
        self.chunk, self.denoise, self.dim = chunk, denoise, action_dim * chunk
        self.encoded_dim = obs_dim + start_dim + n_codes
        self.head = nn.Sequential(
            nn.Linear(self.encoded_dim + self.dim + 2, hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.SiLU(),
            nn.Linear(hidden, self.dim),
        )
        t = torch.linspace(0, 1, denoise + 1, dtype=torch.float64)
        cumulative = ((t + 0.008) / 1.008 * (np.pi / 2)).cos().square()
        beta = (1 - cumulative[1:] / cumulative[:-1]).clamp(max=0.999)
        alpha_bar = (1 - beta).cumprod(0)
        prev = torch.cat([torch.ones_like(alpha_bar[:1]), alpha_bar[:-1]])
        for name, values in {
            "signal": alpha_bar.sqrt(),
            "noise": (1 - alpha_bar).sqrt(),
            "coef_x0": beta * prev.sqrt() / (1 - alpha_bar),
            "coef_xt": (1 - prev) * (1 - beta).sqrt() / (1 - alpha_bar),
            "std": (beta * (1 - prev) / (1 - alpha_bar)).clamp_min(reverse_std**2).sqrt(),
        }.items():
            self.register_buffer(name, values.float())

    @property
    def device(self):
        return self.signal.device

    def encode(self, obs, start):
        """Concatenate state features with four zero channels used by the saved weights."""
        obs = torch.as_tensor(obs, dtype=torch.float32, device=self.device).reshape(
            -1, self.obs_dim
        )
        start = torch.as_tensor(start, dtype=torch.float32, device=self.device).reshape(
            -1, self.start_dim
        )
        start = start.expand(len(obs), -1)
        return torch.cat([obs, start, obs.new_zeros((len(obs), self.n_codes))], dim=-1)

    def clean(self, encoded, noisy, step):
        angle = step.to(encoded.dtype) * (np.pi / max(1, self.denoise - 1))
        return self.head(
            torch.cat(
                [
                    encoded,
                    noisy,
                    angle.sin()[:, None],
                    angle.cos()[:, None],
                ],
                dim=-1,
            )
        ).tanh()

    def denoising_loss(self, encoded, actions, mask):
        if actions.shape != mask.shape or actions.shape != (len(encoded), self.dim):
            raise ValueError("Actions and masks must have shape [batch,action_dim*chunk]")
        if torch.any(mask.sum(-1) <= 0):
            raise ValueError("Each training chunk needs a valid action")
        step = torch.randint(self.denoise, (len(encoded),), device=encoded.device)
        noisy = self.signal[step, None] * actions + self.noise[step, None] * torch.randn_like(
            actions
        )
        error = (self.clean(encoded, noisy, step) - actions).square()
        return (error * mask).sum(-1) / mask.sum(-1)

    def reverse_mean(self, encoded, noisy, step):
        return (
            self.coef_x0[step, None] * self.clean(encoded, noisy, step)
            + self.coef_xt[step, None] * noisy
        )

    def sample(self, encoded, deterministic=False, generator=None):
        """Return [batch,chunk,action_dim], using one generator or one per batch row.

        Per-row generators make episode draws invariant to vector-batch
        regrouping. A deterministic call consumes no random numbers.
        """
        encoded = torch.as_tensor(encoded, dtype=torch.float32, device=self.device)
        encoded = encoded.unsqueeze(0) if encoded.ndim == 1 else encoded
        if encoded.ndim != 2 or encoded.shape[1] != self.encoded_dim:
            raise ValueError("Incorrect encoded observation dimension")
        batch = len(encoded)
        row_generators = isinstance(generator, Sequence)
        if row_generators and len(generator) != batch:
            raise ValueError("Need one generator per encoded row")

        def noise():
            if row_generators:
                return torch.stack(
                    [
                        torch.randn(
                            self.dim,
                            dtype=encoded.dtype,
                            device=self.device,
                            generator=g,
                        )
                        for g in generator
                    ]
                )
            return torch.randn(
                (batch, self.dim),
                dtype=encoded.dtype,
                device=self.device,
                generator=generator,
            )

        noisy = encoded.new_zeros((batch, self.dim)) if deterministic else noise()
        for k in reversed(range(self.denoise)):
            step = torch.full((batch,), k, dtype=torch.long, device=self.device)
            noisy = self.reverse_mean(encoded, noisy, step)
            if not deterministic:
                noisy = noisy + self.std[k] * noise()
        return noisy.clamp(-1, 1).reshape(batch, self.chunk, self.action_dim)


def make_policy(*, architecture="mlp", **config):
    if architecture == "mlp":
        return DiffusionPolicy(**config)
    from plunger_bc.denoisers import ActionChunkTransformer, TemporalUNet

    models = {"ddpm-act": ActionChunkTransformer, "temporal-unet": TemporalUNet}
    if architecture not in models:
        raise ValueError(f"Unknown diffusion architecture {architecture!r}")
    return models[architecture](**config)


def load_policy(path, device="cpu"):
    path = Path(path)
    device = checked_device(device)
    payload = torch.load(path, map_location=device, weights_only=True)
    policy = make_policy(**payload["actor_config"]).to(device)
    policy.load_state_dict(payload["actor"])
    return policy.eval()
