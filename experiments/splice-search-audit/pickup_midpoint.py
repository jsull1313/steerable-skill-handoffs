"""Align recipient and donor at completed pickup and audit the production shortlist."""
import json

import numpy as np

from midpoint import BankSearch, HERE, SIZE, TEST_BANKS, make_midpoint_bank, native_check
from pickup_grid import pickup


def main():
    archived = json.loads((HERE / 'midpoint.json').read_text())['queries']
    cases = []
    for b in range(TEST_BANKS):
        data = make_midpoint_bank(b)
        bank = BankSearch(data)
        cuts = [pickup(data['obs'][lo:hi]) for lo, hi in zip(data['ends'][:-1], data['ends'][1:])]
        for r in range(SIZE):
            target = 1 - data['labels'][r]
            donors = np.flatnonzero(data['labels'] == target)
            successful = [int(d) for d in donors if native_check('claw', data, r, cuts[r], d, cuts[d])[0] == target]
            q = bank.query(r)
            rt, ds, dt = q.cuts(q.full)
            original = [native_check('claw', data, r, t, d, u)[0] == target
                        for t, d, u in zip(rt, ds, dt, strict=True)]
            assert original == archived[b*SIZE + r]['first_six']
            cases.append(dict(bank=b, recipient=r, aligned_tested=len(donors), aligned_successes=len(successful),
                all_six_failed=not any(original), selected_donors=ds.tolist(),
                selected_donor_works_at_pickup=[int(d) in successful for d in ds],
                selected_cut_offsets=np.column_stack((rt-cuts[r], dt-np.asarray(cuts)[ds])).tolist()))
    missed = [c for c in cases if c['all_six_failed']]
    summary = dict(starts=len(cases), recovered=sum(c['aligned_successes']>0 for c in cases),
                   attempts=sum(c['aligned_tested'] for c in cases), successes=sum(c['aligned_successes'] for c in cases),
                   missed=len(missed), same_selected_donors_work_at_pickup=sum(any(c['selected_donor_works_at_pickup']) for c in missed),
                   shortlisted_pairs_repaired=sum(sum(c['selected_donor_works_at_pickup']) for c in missed),
                   shortlisted_pairs_before_pickup_both=sum(a<0 and b<0 for c in missed for a,b in c['selected_cut_offsets']))
    print(summary)
    (HERE / 'pickup-midpoint.json').write_text(json.dumps(dict(summary=summary, cases=cases))+'\n')


if __name__ == '__main__':
    main()
