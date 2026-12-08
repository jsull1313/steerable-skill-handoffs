"""One-switch candidate universe and label-blind rankings."""

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import nn

from studies.atlas_bc.verified_splices import _history, _scale, propose


def round_robin(lists, limit):
    seen = {}
    for row in zip(*lists):
        for x in row:
            seen.setdefault(int(x), None)
        if len(seen) >= limit:
            break
    return np.fromiter(seen, dtype=int)[:limit]


class BankSearch:
    def __init__(self, data):
        self.data = data
        self.ends = data['ends']
        self.length = np.diff(self.ends)
        self.owner = np.repeat(np.arange(len(self.length)), self.length)
        self.ticks = np.arange(len(self.owner)) - self.ends[self.owner]
        self.hist = _history(data, self.owner, self.ticks)
        self.hist /= _scale(self.hist)
        self.obs = data['obs'] / _scale(data['obs'])
        self.act = data['actions'] / _scale(data['actions'])
        self.active = np.flatnonzero(self.obs.std(axis=0) > 1e-7)
        dim = len(self.active)
        rng = np.random.default_rng(2091)
        self.masks = [np.sort(rng.choice(self.active, max(1, dim // 2), replace=False))
                      for _ in range(3)]
        self.production = [[] for _ in self.length]
        for r, t, d, u, _ in propose(data, data['labels'], np.random.default_rng(934),
                                      len(self.length)):
            self.production[r].append((t, self.ends[d] + u))
        self.future = np.array([self.act[j:e].mean(axis=0)
                                for j, e in enumerate(self.ends[self.owner + 1])])

    def query(self, r):
        return Query(self, r)


class Query:
    def __init__(self, bank, r):
        self.bank, self.r = bank, r
        self.rows = np.arange(bank.ends[r], bank.ends[r + 1])
        self.drows = np.flatnonzero(bank.data['labels'][bank.owner] != bank.data['labels'][r])
        self.width = len(self.drows)
        self.size = self.width * len(self.rows)
        self.full = np.asarray([t * self.width + np.searchsorted(self.drows, row)
                                for t, row in bank.production[r]], dtype=int)

    def cuts(self, ids):
        t, j = np.divmod(ids, self.width)
        d = self.drows[j]
        return t, self.bank.owner[d], self.bank.ticks[d]

    def neighbors(self, features, fork):
        k = min(16, self.width)
        dist, nn_idx = cKDTree(features[self.drows]).query(features[self.rows], k=list(range(1, k + 1)))
        d2 = dist**2 / features.shape[1]
        if fork:
            gap = self.bank.act[self.rows, None] - self.bank.act[self.drows[nn_idx]]
            with np.errstate(divide='ignore'):
                score = -0.5 * d2 + np.log(-np.expm1(-0.5 * np.mean(gap**2, axis=2)))
        else:
            score = -d2
        t, col = np.where(np.isfinite(score))
        order = np.lexsort((col, t, -score[t, col], dist[t, col] > 0))
        return (t * self.width + nn_idx[t, col])[order]

    def rankings(self):
        obs = self.bank.obs
        state_fork = self.neighbors(obs, True)
        lists = [self.neighbors(self.bank.hist, True), self.neighbors(obs, False)]
        lists.extend(self.neighbors(obs[:, mask], False) for mask in self.bank.masks)
        # Different views have different numbers of finite candidates. Preserve all.
        max_len = max(map(len, lists))
        padded = [np.pad(v, (0, max_len - len(v)), constant_values=-1) for v in lists]
        pool = round_robin(padded, 129)
        pool = pool[pool >= 0][:128]
        return {'current': self.full, 'observation': state_fork, 'multiple_views': pool}

    def features(self, ids):
        b = self.bank
        t, j = np.divmod(ids, self.width)
        a, d = self.rows[t], self.drows[j]
        last = b.ends[b.owner[d] + 1] - 1
        # All donor information is from its recorded demonstration, never recipient replay.
        return np.column_stack((b.obs[a], b.obs[d] - b.obs[a], b.hist[a] - b.hist[d],
                                b.obs[last] - b.obs[d], b.act[a], b.act[d], b.future[d],
                                t, b.ticks[d], last - d)).astype(np.float32)


class SuccessRanker:
    def __init__(self, x, y):
        self.mean = x.mean(axis=0)
        self.scale = np.maximum(x.std(axis=0), 0.05)
        inp = torch.tensor(np.clip((x - self.mean) / self.scale, -10, 10))
        truth = torch.tensor(y, dtype=torch.float32)
        torch.manual_seed(732)
        self.net = nn.Sequential(nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Linear(48, 1))
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=0.002)
        for _ in range(25):
            for idx in torch.randperm(len(x)).split(96):
                loss = nn.functional.binary_cross_entropy_with_logits(self.net(inp[idx]).ravel(), truth[idx])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        self.net.eval()

    @torch.inference_mode()
    def rank(self, query, pool):
        features = np.clip((query.features(pool) - self.mean) / self.scale, -10, 10)
        scores = self.net(torch.tensor(features)).ravel().numpy()
        return pool[np.argsort(-scores, kind='stable')]
