"""Sequence denoisers for the same state interface and four-action diffusion policy."""

import numpy as np
import torch
from torch import nn

from plunger_bc.policy import DiffusionPolicy


class SequenceDiffusion(DiffusionPolicy):
    def __init__(self, *, architecture, **config):
        super().__init__(**config)
        del self.head
        self.cfg["architecture"] = architecture

    def time_features(self, step, dtype):
        angle = step.to(dtype) * (np.pi / max(1, self.denoise - 1))
        return torch.stack((angle.sin(), angle.cos()), dim=-1)


class ActionChunkTransformer(SequenceDiffusion):
    """DDPM-ACT encoder/decoder, adapted to initial and current numeric observations."""

    def __init__(self, **config):
        super().__init__(architecture="ddpm-act", **config)
        width = self.cfg["hidden"]
        self.start_token = nn.Linear(self.start_dim, width)
        self.obs_token = nn.Linear(self.obs_dim, width)
        self.time_token = nn.Linear(2, width)
        self.action_token = nn.Linear(2, width)
        self.position = nn.Parameter(torch.randn(self.chunk, width) * 0.02)
        layer = dict(
            d_model=width,
            nhead=4,
            dim_feedforward=2 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoderLayer(**layer)
        self.decoder = nn.TransformerDecoderLayer(**layer)
        self.output = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2))

    def clean(self, encoded, noisy, step):
        current, start, _ = encoded.split((self.obs_dim, self.start_dim, self.n_codes), dim=-1)
        conditioning = torch.stack(
            (
                self.start_token(start),
                self.obs_token(current),
                self.time_token(self.time_features(step, noisy.dtype)),
            ),
            dim=1,
        )
        memory = self.encoder(conditioning)
        actions = self.action_token(noisy.reshape(-1, self.chunk, 2)) + self.position
        return self.output(self.decoder(actions, memory)).flatten(1).tanh()


class ConditionalBlock(nn.Module):
    def __init__(self, width, context_dim):
        super().__init__()
        self.first = nn.Conv1d(width, width, 3, padding=1)
        self.norm = nn.GroupNorm(4, width)
        self.modulation = nn.Linear(context_dim, 2 * width)
        self.second = nn.Conv1d(width, width, 3, padding=1)
        self.activation = nn.SiLU()

    def forward(self, x, context):
        scale, offset = self.modulation(context).unsqueeze(-1).chunk(2, dim=1)
        h = self.norm(self.first(x)) * (1 + scale) + offset
        return x + self.second(self.activation(h))


class TemporalUNet(SequenceDiffusion):
    """One temporal down/up stage with FiLM conditioning and a full-resolution skip."""

    def __init__(self, **config):
        super().__init__(architecture="temporal-unet", **config)
        width = self.cfg["hidden"]
        self.context = nn.Sequential(nn.Linear(self.encoded_dim + 2, width), nn.SiLU())
        self.input = nn.Conv1d(2, width, 1)
        self.encoder = ConditionalBlock(width, width)
        self.down = nn.Conv1d(width, width * 2, 2, stride=2)
        self.middle = ConditionalBlock(width * 2, width)
        self.up = nn.ConvTranspose1d(width * 2, width, 2, stride=2)
        self.fuse = nn.Conv1d(width * 2, width, 1)
        self.decoder = ConditionalBlock(width, width)
        self.output = nn.Conv1d(width, 2, 1)

    def clean(self, encoded, noisy, step):
        context = self.context(torch.cat((encoded, self.time_features(step, noisy.dtype)), dim=1))
        actions = noisy.reshape(-1, self.chunk, 2).transpose(1, 2)
        skip = self.encoder(self.input(actions), context)
        low = self.middle(self.down(skip), context)
        up = self.up(low, output_size=skip.size())
        decoded = self.decoder(self.fuse(torch.cat((skip, up), dim=1)), context)
        return self.output(decoded).transpose(1, 2).reshape(-1, self.dim).tanh()
