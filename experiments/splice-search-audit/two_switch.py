"""Exact depth-two feasibility on the navigation starts missed by the one-switch oracle."""

import json
from functools import cache
from pathlib import Path

import numpy as np
from gymnasium.envs.toy_text.frozen_lake import FrozenLakeEnv

HERE = Path(__file__).resolve().parent
GOALS = (1, 5)


def search(z, r, any_ending=False):
    ends, labels = z['ends'], z['labels']
    tapes = np.split(z['actions'].argmax(axis=1), ends[1:-1])
    grid = z['grids'][r]
    env = FrozenLakeEnv(desc=grid, is_slippery=False)
    start, _ = env.reset(seed=1)
    target = GOALS[1 - labels[r]]
    final_donors = (np.delete(np.arange(len(labels)), r) if any_ending
                    else np.flatnonzero(labels != labels[r]))
    terminal = np.isin(grid.ravel(), [b'G', b'H'])
    trans = np.array([[env.P[s][a][0][1] for a in range(4)] for s in range(grid.size)])
    prefix_states = [start]
    for a in tapes[r][:-1]:
        prefix_states.append(trans[prefix_states[-1], a])
    assert not terminal[prefix_states].any()

    @cache
    def final_segment(state, donor, cut):
        for action in tapes[donor][cut:]:
            state = trans[state, action]
            if terminal[state]:
                break
        return state == target

    # Only one example is needed for a positive. A negative exhausts this path class.
    # Check whether simply dropping the donor-ending filter would already work.
    single_any = False
    one_witness = None
    for t, state in enumerate(prefix_states):
        for d in range(len(tapes)):
            if d == r:
                continue
            cut = next((u for u in range(len(tapes[d])) if final_segment(state, d, u)), None)
            if cut is not None:
                single_any = True
                one_witness = dict(recipient_cut=t, donor=d, donor_cut=cut)
                env.reset(seed=1)
                for a in np.r_[tapes[r][:t], tapes[d][cut:]]:
                    cell, _, done, _, _ = env.step(a)
                    if done:
                        break
                assert cell == target
                break
        if single_any:
            break
    examined, seen = 0, set()
    # Seek witnesses using a nonempty recipient prefix first; a reset-time cut is legal.
    for t in [*range(1, len(prefix_states)), 0]:
        prefix_state = prefix_states[t]
        for m in np.argsort(labels != labels[r], kind='stable'):
            middle = tapes[m]
            if m == r:
                continue
            for u in range(len(middle)):
                state = prefix_state
                for end in range(u + 1, len(middle) + 1):
                    state = trans[state, middle[end - 1]]
                    if terminal[state]:
                        break
                    # For fixed middle identity the future options depend only on the
                    # recipient cell. This lake has deterministic dynamics and no clock limit.
                    if (state, m) in seen:
                        continue
                    seen.add((state, m))
                    for d in final_donors:
                        if d == m:
                            continue
                        for v in range(len(tapes[d])):
                            examined += 1
                            if final_segment(state, d, v):
                                route = np.concatenate((tapes[r][:t], middle[u:end], tapes[d][v:]))
                                state_native, _ = env.reset(seed=1)
                                for steps, action in enumerate(route, 1):
                                    state_native, _, done, _, _ = env.step(action)
                                    if done:
                                        break
                                assert state_native == target
                                env.close()
                                return dict(single_any=single_any, one_witness=one_witness, recipient_cut=t, middle=int(m), middle_from=u,
                                            middle_until=end, donor=int(d), donor_cut=v,
                                            realized_steps=steps, final_state=int(state_native),
                                            suffix_checks=examined)
    env.close()
    return dict(single_any=single_any, one_witness=one_witness, suffix_checks=examined)


if __name__ == '__main__':
    rows = json.loads((HERE / 'lake-queries.json').read_text())
    results = []
    for row in rows:
        if row['viable']:
            continue
        b, r = row['bank'], row['recipient']
        with np.load(HERE / f'lake-bank-{b}.npz') as z:
            result = search(z, r)
            if 'realized_steps' not in result and not result['single_any']:
                result['any_final_two'] = search(z, r, any_ending=True)
        results.append(dict(bank=b, recipient=r, **result))
    print('Previously unreachable', len(results), 'new verified routes',
          sum('realized_steps' in x for x in results))
    (HERE / 'two-switch.json').write_text(json.dumps(results, indent=2) + '\n')
