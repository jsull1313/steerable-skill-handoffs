"""Paired claw audit with the demonstrated direction determined by the starting claw side."""
import json

import numpy as np

from run import HERE, SIZE, TEST_BANKS, BankSearch, budget_curve, execute, native_check
from plunger_bc.expert import expert_episode
from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene


def make_midpoint_bank(b):
    with np.load(HERE / f'claw-bank-{b}.npz') as archive:
        xy = archive['xy']
        labels = (xy[:, 1] > 0).astype(int)
        assert len(np.unique(labels)) == 2 and (xy[:, 1] != 0).all()
        # Consume the original label permutation so the expert receives the same RNG draws.
        rng = np.random.default_rng(2300 + b)
        old_labels = rng.permutation(np.repeat([0, 1], SIZE // 2))
        np.testing.assert_array_equal(old_labels, archive['labels'])
        obs, actions = [], []
        with MirroredPlungerEnv() as env:
            for r, (layout, label) in enumerate(zip(xy, labels, strict=True)):
                o, a, _, _ = expert_episode(env, MirroredScene(*layout), 2 * int(label) - 1, rng)
                if label == old_labels[r]:
                    lo, hi = archive['ends'][r:r+2]
                    np.testing.assert_array_equal(a, archive['actions'][lo:hi])
                    np.testing.assert_array_equal(o, archive['obs'][lo:hi])
                obs.append(o)
                actions.append(a)
    return dict(xy=xy, labels=labels, obs=np.concatenate(obs), actions=np.concatenate(actions),
                ends=np.r_[0, np.cumsum([len(a) for a in actions])])


def compare():
    cases = []
    for b in range(TEST_BANKS):
        data = make_midpoint_bank(b)
        xy, labels = data["xy"], data["labels"]
        bank = BankSearch(data)
        for r in range(SIZE):
            query = bank.query(r)
            values, costs = [], []
            for lo in range(0, query.size, 2048):
                ids = np.arange(lo, min(lo + 2048, query.size))
                results, steps = execute('claw', data, r, *query.cuts(ids))
                values.append(results)
                costs.append(steps)
            outcome = np.concatenate(values)
            cost = np.concatenate(costs)
            hits = outcome == 1 - labels[r]
            found, _ = budget_curve(query.full, hits, cost, bank.length[r])
            valid = np.flatnonzero(hits)
            witness = None
            if len(valid):
                idx = int(valid[0])
                rt, d, dt = (int(k) for k in query.cuts(idx))
                assert native_check('claw', data, r, rt, d, dt) == (1-labels[r], cost[idx])
                witness = [rt, d, dt]
            for idx in query.full:
                assert native_check('claw', data, r, *query.cuts(int(idx))) == (outcome[idx], cost[idx])
            cases.append(dict(bank=b, recipient=r, xy=xy[r].tolist(), original=int(labels[r]),
                              budget_4x=int(4 * bank.length[r]), first_six=hits[query.full].tolist(),
                              first_six_steps=cost[query.full].tolist(), recovered=found.tolist(),
                              reachable=bool(len(valid)), viable_joins=len(valid), candidates=query.size,
                              witness=witness))
    summary = dict(starts=len(cases), candidates=sum(c['candidates'] for c in cases),
                   reachable=sum(c['reachable'] for c in cases),
                   recovered=np.sum([c['recovered'] for c in cases], axis=0).tolist(),
                   within_six=sum(any(c['first_six']) for c in cases))
    assert len({tuple(c['xy']) for c in cases}) == len(cases)
    (HERE / 'midpoint.json').write_text(json.dumps(dict(summary=summary, queries=cases), indent=2) + '\n')
    print(json.dumps(summary))


if __name__ == '__main__':
    compare()
