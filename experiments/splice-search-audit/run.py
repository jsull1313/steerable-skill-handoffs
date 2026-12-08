"""Run using the repository interpreter, e.g. .venv/bin/python experiments/splice-search-audit/run.py."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))

from banks import SIZE, execute, make_bank, native_check
from search import BankSearch, SuccessRanker

BUDGETS = (1, 2, 4, 8)
TRAIN_BANKS = 4
TEST_BANKS = 6
RANDOM_ORDERS = 32
RULES = ('current', 'observation', 'multiple_views', 'learned', 'random')


def sample_training(task):
    x, y, steps = [], [], 0
    for b in range(TRAIN_BANKS):
        data = make_bank(task, 1300 + b, 'train', b)
        bank = BankSearch(data)
        rng = np.random.default_rng(4103 + b)
        for r in range(SIZE):
            q = bank.query(r)
            pool = q.rankings()['multiple_views']
            broad = rng.choice(q.size, min(24, q.size), replace=False)
            near = rng.choice(pool, min(24, len(pool)), replace=False)
            ids = np.unique(np.r_[near, broad])
            outcome, cost = execute(task, data, r, *q.cuts(ids))
            x.append(q.features(ids))
            y.append(outcome == 1 - data['labels'][r])
            steps += int(cost.sum())
    x, y = np.concatenate(x), np.concatenate(y)
    return SuccessRanker(x, y), dict(attempts=len(y), hits=int(y.sum()), steps=steps)


def budget_curve(order, hits, cost, length):
    success, spent = [], []
    total = np.cumsum(cost[order[:6]], dtype=np.int64)
    for mult in BUDGETS:
        budget = mult * length
        found = np.flatnonzero(hits[order[:6]] & (total <= budget))
        success.append(int(bool(len(found))))
        spent.append(int(total[found[0]]) if len(found) else min(budget, int(total[-1])) if len(total) else 0)
    return np.array(success), np.array(spent)


def run(task):
    model, train = sample_training(task)
    print(task, 'ranker training', train, flush=True)
    rows = []
    for b in range(TEST_BANKS):
        data = make_bank(task, 2300 + b, 'test', b)
        bank = BankSearch(data)
        payload = {k: v for k, v in data.items() if k != 'transitions'}
        meta = {'budgets': list(BUDGETS), 'rule_order': list(RULES)}
        payload['metadata'] = json.dumps(meta)
        for r in range(SIZE):
            q = bank.query(r)
            orders = q.rankings()
            orders['learned'] = model.rank(q, orders['multiple_views'])
            outcomes, costs = [], []
            for lo in range(0, q.size, 2048):
                ids = np.arange(lo, min(lo + 2048, q.size))
                result, steps = execute(task, data, r, *q.cuts(ids))
                outcomes.append(result)
                costs.append(steps)
            outcome = np.concatenate(outcomes)
            cost = np.concatenate(costs)
            hits = outcome == 1 - data['labels'][r]
            assert np.all(cost > 0) and np.all(cost <= 255)
            rng = np.random.default_rng(90510 + SIZE * b + r)
            check = [rng.integers(q.size)]
            for group in (hits, ~hits):
                if group.any():
                    check.append(rng.choice(np.flatnonzero(group)))
            for idx in check:
                ans = native_check(task, data, r, *q.cuts(int(idx)))
                assert ans == (outcome[idx], cost[idx]), (task, b, r, idx, ans, outcome[idx], cost[idx])
            random = [rng.choice(q.size, min(6, q.size), replace=False) for _ in range(RANDOM_ORDERS)]
            results, spending, tops = {}, {}, {}
            for rule in RULES:
                runs = random if rule == 'random' else [orders[rule][:6]]
                pairs = [budget_curve(order, hits, cost, bank.length[r]) for order in runs]
                results[rule] = np.mean([p[0] for p in pairs], axis=0).tolist()
                spending[rule] = np.mean([p[1] for p in pairs], axis=0).tolist()
                tops[rule] = float(np.mean([hits[order[:1]].any() for order in runs]))
            prefix = f'r{r:02d}_'
            payload[prefix + 'outcomes'] = outcome.astype(np.int8)
            payload[prefix + 'costs'] = cost.astype(np.uint8)
            for key, order in orders.items():
                payload[prefix + key] = order[:128].astype(np.int32)
            payload[prefix + 'random'] = np.array(random, dtype=np.int32)
            rows.append(dict(bank=b, recipient=r, length=int(bank.length[r]), candidates=q.size,
                             viable=int(hits.sum()), cost=int(cost.sum()), native_checks=len(check),
                             target=int(1-data['labels'][r]), success=results, spent=spending,
                             first=tops, pool_hit=bool(hits[orders['multiple_views']].any())))
        np.savez_compressed(HERE / f'{task}-bank-{b}.npz', **payload)
        print(task, 'finished held-out bank', b + 1, 'of', TEST_BANKS, flush=True)
    n = len(rows)
    reachable = sum(row['viable'] > 0 for row in rows)
    report = dict(training=train, starts=n, reachable=reachable,
                  candidates=sum(row['candidates'] for row in rows), viable=sum(row['viable'] for row in rows),
                  exhaustive_steps=sum(row['cost'] for row in rows),
                  native_checks=sum(row['native_checks'] for row in rows),
                  budget_steps=[sum(row['length']*k for row in rows) for k in BUDGETS],
                  pool_reachable=sum(row['pool_hit'] for row in rows), rules={})
    for rule in RULES:
        curves = np.array([row['success'][rule] for row in rows])
        report['rules'][rule] = dict(first=sum(row['first'][rule] for row in rows),
                                     recovered=curves.sum(axis=0).tolist(),
                                     spent=np.sum([row['spent'][rule] for row in rows], axis=0).tolist(),
                                     by_bank_at_4x=curves[:, 2].reshape(TEST_BANKS, SIZE).sum(axis=1).tolist())
    (HERE / f'{task}-queries.json').write_text(json.dumps(rows, separators=(',', ':')) + '\n')
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    torch.set_num_threads(1)
    results = dict(budgets=BUDGETS, max_attempts=6, random_orders=RANDOM_ORDERS)
    for task in ('claw', 'lake'):
        results[task] = run(task)
    (HERE / 'summary.json').write_text(json.dumps(results, indent=2) + '\n')
