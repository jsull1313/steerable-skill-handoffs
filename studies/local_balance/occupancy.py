"""Estimate which directional skill produced a state in a fair mixture of trajectories."""

import numpy as np
import torch
from core import SCENES, Batch
from native_fit import reflected
from torch import nn
from torch.nn import functional as F


@torch.no_grad()
def visits(motor, ids):
    env = Batch([SCENES[i] for i in ids], 2)
    starts = env.raw() / np.float32(2)
    codes = np.tile([-1, 1], len(ids))
    states = []
    labels = []
    for _ in range(50):
        live = np.flatnonzero(~env.done)
        if not len(live):
            break
        obs = env.features()[live]
        chunks = motor.chunk(obs, starts[live], codes[live])
        states.append(motor.actor.encode(obs, starts[live]))
        labels.append(torch.from_numpy((codes[live] > 0).astype(np.float32)))
        action = np.zeros((len(codes), 2), np.float32)
        for j in range(4):
            action[live] = chunks[:, j]
            env.step(action)
    return (
        torch.cat(states),
        torch.cat(labels),
        dict(
            episodes=len(codes),
            steps=int(env.steps.sum()),
            command_errors=int((env.outcome != (codes > 0)).sum()),
        ),
    )


class Belief(nn.Module):
    def __init__(self, actor, x):
        super().__init__()
        self.actor_config = actor
        self.cols = [i for i in range(actor.obs_dim) if i not in (5, 17)]
        both = torch.cat([x, reflected(x, actor)])[:, self.cols]
        self.register_buffer("mu", both.mean(0))
        self.register_buffer("sigma", both.std(0).clamp_min(0.02))
        self.net = nn.Sequential(
            nn.Linear(len(self.cols), 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 1)
        )

    def forward(self, x):
        a = (x[:, self.cols] - self.mu) / self.sigma
        b = (reflected(x, self.actor_config)[:, self.cols] - self.mu) / self.sigma
        return 0.5 * (self.net(a) - self.net(b)).flatten()


def train(motor, seed):
    rng = np.random.default_rng(seed)
    ids = np.array([32 * c + j for j in range(32) for c in rng.choice(30, 3, replace=False)])
    rest = np.setdiff1d(np.arange(960), ids)
    x, y, train_info = visits(motor, ids)
    xe, ye, held_info = visits(motor, rng.choice(rest, 32, replace=False))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Belief(motor.actor, x)
        # The source network stays frozen. Only the small state classifier learns.
        opt = torch.optim.Adam(model.net.parameters(), lr=0.003)
        for _ in range(512):
            ix = torch.randint(len(x), (256,))
            z = model(x[ix])
            loss = F.binary_cross_entropy_with_logits(z, 0.99 * y[ix] + 0.005)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    with torch.no_grad():
        z = model(xe)
        held_info["brier"] = float(((z.sigmoid() - ye) ** 2).mean())
        held_info["accuracy"] = float(((z > 0) == (ye > 0.5)).float().mean())
    return model.eval(), dict(training=train_info, validation=held_info, gradient_updates=512)
