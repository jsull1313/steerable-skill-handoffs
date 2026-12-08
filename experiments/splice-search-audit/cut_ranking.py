"""Trace production cut ranks and test temporal coverage without environment event labels."""
import json

import numpy as np
import torch

from midpoint import make_midpoint_bank
from pickup_grid import pickup
from search import round_robin
from run import BankSearch, HERE, SIZE, TEST_BANKS, budget_curve, native_check, sample_training
from studies.atlas_bc.verified_splices import propose


def ranked_candidates(bank):
    result = [[] for _ in bank.length]
    for r, t, d, u, _ in propose(bank.data, bank.data['labels'], np.random.default_rng(934),
                                 len(bank.length), attempts=int(bank.length.max()) * 16):
        result[r].append((t, bank.ends[d] + u))
    return result


def distinct_windows(order, query):
    # Take the best-ranked proposal in each sixth of the recipient trajectory.
    # If some windows have no admissible pair, fill the remainder by the original rank.
    windows = (order // query.width) * 6 // len(query.rows)
    _, first = np.unique(windows, return_index=True)
    return np.asarray(list(dict.fromkeys(np.r_[order[np.sort(first)], order[:6]])))[:6]


def pair_values(bank, a, b):
    dh = np.sqrt(np.mean((bank.hist[a] - bank.hist[b])**2))
    da = np.sqrt(np.mean((bank.act[a] - bank.act[b])**2))
    do = np.sqrt(np.mean((bank.obs[a] - bank.obs[b])**2))
    return dict(history=float(dh), action=float(da), observation=float(do),
                raw_actions=[bank.data['actions'][i].tolist() for i in (a, b)],
                affinity=float(np.exp(-.5 * dh**2) * (-np.expm1(-.5 * da**2))))


def compare(task, model):
    totals = {}
    trace = []
    missed = json.loads((HERE / 'midpoint.json').read_text())['queries']
    for b in range(TEST_BANKS):
        if task == 'midpoint':
            data = make_midpoint_bank(b)
        else:
            with np.load(HERE / f'{task}-bank-{b}.npz') as z:
                data = {key: z[key] for key in ('labels', 'obs', 'actions', 'ends')}
        bank = BankSearch(data)
        ranked = ranked_candidates(bank)
        for r in range(SIZE):
            q = bank.query(r)
            ranking = np.array([t*q.width + np.searchsorted(q.drows, row) for t,row in ranked[r]])
            np.testing.assert_array_equal(ranking[:6], q.full)
            t, d, u = q.cuts(ranking)
            difference = bank.hist[bank.ends[r] + t] - bank.hist[bank.ends[d] + u]
            dist_only = ranking[np.argsort(np.sum(difference**2, axis=1), kind='stable')]
            orders = {'current': q.full, 'time_windows': distinct_windows(ranking, q),
                      'distance_after_fork_filter': dist_only[:6],
                      'alternate_scores': round_robin([ranking, dist_only], 6)}
            if task == 'midpoint':
                pool = q.rankings()['multiple_views']
                orders.update(multiple_views=pool[:6], learned=model.rank(q, pool)[:6],
                              learned_full_history=model.rank(q, ranking[:128])[:6])
                if not any(missed[b*SIZE+r]['first_six']):
                    pickup_rows = [bank.ends[d] + pickup(data['obs'][bank.ends[d]:bank.ends[d+1]])
                                   for d in range(SIZE)]
                    align = [i for i,(t,drow) in enumerate(ranked[r])
                             if t + bank.ends[r] == pickup_rows[r] and drow == pickup_rows[bank.owner[drow]]]
                    row = dict(bank=b, recipient=r, pickup_ranks=[i+1 for i in align],
                               recipient_pickup=int(pickup_rows[r]-bank.ends[r]),
                               selected_times=[t for t,_ in ranked[r][:6]])
                    if align:
                        t, drow = ranked[r][align[0]]
                        row['pickup'] = pair_values(bank, bank.ends[r]+t, drow)
                    t, drow = ranked[r][0]
                    row['winner'] = pair_values(bank, bank.ends[r]+t, drow)
                    trace.append(row)
            for rule, order in orders.items():
                if task == 'midpoint':
                    result, cost = np.array([native_check('claw', data, r, *q.cuts(int(k))) for k in order]).T
                else:
                    with np.load(HERE / f'{task}-bank-{b}.npz') as z:
                        result, cost = (z[f'r{r:02d}_{field}'][order] for field in ('outcomes','costs'))
                hits = result == 1-data['labels'][r]
                curve, _ = budget_curve(np.arange(len(order)), hits, cost, bank.length[r])
                totals.setdefault(rule, np.zeros(5, dtype=int))
                totals[rule] += np.r_[curve, hits.any()]
    return dict(recovered={k: v.tolist() for k,v in totals.items()}, trace=trace)


if __name__ == '__main__':
    torch.set_num_threads(1)
    model, _ = sample_training('claw')
    report = {t: compare(t, model) for t in ('midpoint','claw','lake')}
    (HERE / 'cut-ranking.json').write_text(json.dumps(report, indent=2)+'\n')
    print({t: d['recovered'] for t, d in report.items()})
    for r in report['midpoint']['trace']:
        print(r['bank'],r['recipient'],'top-six times',r['selected_times'],'first pickup',r['recipient_pickup'],
              'rank',r['pickup_ranks'][:1],'best',r['winner'],'aligned',r.get('pickup'))
