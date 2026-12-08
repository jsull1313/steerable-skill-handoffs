"""Keep the actor, optimizer and EMA across rounds with a new evidence sampler each round."""

import copy

import numpy as np
import torch

from plunger_bc.files import atomic, digest, record
from studies.atlas_bc.fair_training import sample_chunks
from studies.commute.base import load_policy, trial


class Episodes:
    def __init__(self, data, anchors, weight):
        self.data = data
        self.anchors = anchors
        self.cdf = np.cumsum(weight, dtype=np.float64)
        self.cdf /= self.cdf[-1]

    @classmethod
    def base(cls, paths):
        spec, cache, name = paths
        data = trial.bank(cache)
        with np.load(spec / "banks" / name / "view.npz") as f:
            weight = np.zeros(len(data["side"]))
            weight[f["ids"]] = f["episode_weight"]
        with np.load(cache / "learned-focus.npz") as f:
            anchors = f["anchors"]
        return cls(data, anchors, weight)

    def sample(self, rng, n):
        d = self.data
        ep = np.searchsorted(self.cdf, rng.random(n), side="right")
        rows, correction = sample_chunks(rng, ep, d["ends"], self.anchors)
        idx = rows[:, None] + np.arange(4)
        end = d["ends"][ep + 1, None]
        return (
            d["obs"][rows],
            d["episode_start"][ep],
            d["actions"][np.minimum(idx, end - 1)].reshape(n, 8),
            np.repeat(idx < end, 2, axis=1),
            correction,
        )


class Chunks:
    def __init__(self, obs, start, actions, mask, weights):
        self.fields = (obs, start, actions.reshape(len(obs), 8), mask.reshape(len(obs), 8))
        self.cdf = np.cumsum(weights, dtype=float)
        if not len(self.cdf) or self.cdf[-1] <= 0:
            raise ValueError("Empty supervision for chunk update")
        self.cdf /= self.cdf[-1]

    def sample(self, rng, n):
        rows = np.searchsorted(self.cdf, rng.random(n), side="right")
        return (*(v[rows] for v in self.fields), np.ones(n, np.float32))


class Learner:
    def __init__(self, path, seed):
        self.actor = load_policy(path).train()
        self.ema = copy.deepcopy(self.actor).requires_grad_(False)
        self.opt = torch.optim.Adam(self.actor.parameters(), lr=0.0003)
        self.seed = seed
        self.rng = np.random.default_rng(93211 + seed)
        torch.manual_seed(193211 + seed)
        self.steps = 0

    def update(
        self, base, new, count, folder, checkpoints=(), *, auxiliary=None, auxiliary_scale=0.25
    ):
        aux_rng = np.random.default_rng(713827 + self.seed + self.steps)
        for _ in range(count):
            self.steps += 1
            n = 128 if new is not None else 256
            parts = [base.sample(self.rng, n)]
            if new is not None:
                parts.append(new.sample(self.rng, 256 - n))
            obs, start, moves, mask, correction = (
                np.concatenate(xs) for xs in zip(*parts, strict=True)
            )
            losses = self.actor.denoising_loss(
                self.actor.encode(obs, start), torch.from_numpy(moves), torch.from_numpy(mask)
            )
            loss = (losses * torch.from_numpy(correction)).mean()
            if auxiliary is not None:
                obs, start, actions, mask, weights = auxiliary.sample(aux_rng, 128)
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(863981 + 31 * self.steps + self.seed)
                    chunk_loss = self.actor.denoising_loss(
                        self.actor.encode(obs, start),
                        torch.from_numpy(actions),
                        torch.from_numpy(mask),
                    )
                loss = loss + auxiliary_scale * (chunk_loss * torch.from_numpy(weights)).mean()
            self.opt.zero_grad(set_to_none=True)
            loss.backward()
            self.opt.step()
            with torch.no_grad():
                beta = 2 ** (-1 / 1000)
                torch._foreach_lerp_(
                    list(self.ema.parameters()),
                    list(self.actor.parameters()),
                    (1 - beta) / (1 - beta**self.steps),
                )
            if self.steps in checkpoints:
                self.save(folder)
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite BC loss")
        return self.save(folder)

    def save(self, folder):
        path = folder / f"ema-{self.steps}.pt"
        atomic(
            path,
            lambda f: torch.save(dict(actor_config=self.ema.cfg, actor=self.ema.state_dict()), f),
        )
        record(
            path.with_suffix(".json"), dict(steps=self.steps, seed=self.seed, sha256=digest(path))
        )
        return path
