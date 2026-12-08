"""Native pickup replay on the archived midpoint grid. Run with the original checkout's Python."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

from plunger_bc.environment import PlungerEnv
from plunger_bc.expert import expert_episode


def pickup(observations):
    # First pre-action observation with red held and the pick/lift cycle completed.
    return int(np.flatnonzero((observations[:, 9] == 1) & (observations[:, 19] == 1))[0])


def run(repo):
    sys.path.insert(0, str(repo / 'studies/dense_grid'))
    from design import PER_SIDE, SCENES, SEED, X, Y

    archive = repo / 'outputs/coverage-suite18-splice-seed0-v2/results/grid-heatmaps.npz'
    with np.load(archive) as z:
        np.testing.assert_array_equal(z['x'], X)
        np.testing.assert_array_equal(z['y'], Y)
        idx = z['banks'].tolist().index('one-side-split')
        original = z['expert'][idx].reshape(-1, 2)
        augmented = z['extra'][idx].reshape(-1, 2)
    np.testing.assert_array_equal(original.sum(1), np.full(len(SCENES), PER_SIDE))
    right = np.array([s.plunger > 0 for s in SCENES])
    np.testing.assert_array_equal(original[:, 1], right * PER_SIDE)
    reserved = np.zeros(len(right), bool)
    # Same stratified reservation and recipient draws as coverage_suite/splice.py.
    for side in (0, 1):
        mask = np.flatnonzero((~right) == bool(side))
        chosen = np.random.default_rng([813769, side]).choice(mask, len(mask)//4, replace=False)
        reserved[chosen] = True
    failed_cells = np.flatnonzero(~reserved & (augmented.sum(1) == 0))
    assert len(failed_cells) == 1755 and ((augmented.sum(1) > 0) & ~reserved).sum() == 1125
    cell_counts, failure_ids = [], []
    with PlungerEnv() as env:
        for cell in failed_cells:
            cell = int(cell)
            ix, iy = divmod(cell, len(Y))
            donor = ix * len(Y) + len(Y) - 1 - iy
            target = int(right[donor])
            assert target != int(right[cell]) and SCENES[donor].purple == SCENES[cell].purple
            donor_obs, donor_actions, _, _ = expert_episode(
                env, SCENES[donor], 2*target-1, np.random.default_rng([SEED, donor, target, 0]))
            suffix = donor_actions[pickup(donor_obs):]
            reps = np.random.default_rng([56981, cell]).choice(PER_SIDE, 8, replace=False)
            hits = 0
            for rep in reps:
                obs, actions, _, _ = expert_episode(env, SCENES[cell], 2*int(right[cell])-1,
                    np.random.default_rng([SEED, cell, int(right[cell]), int(rep)]))
                cut = pickup(obs)
                current, _ = env.reset(options={'scene': SCENES[cell]})
                for action in actions[:cut]:
                    current, _, done, trunc, _ = env.step(action)
                    assert not (done or trunc)
                np.testing.assert_array_equal(current, obs[cut])
                for action in suffix:
                    _, _, done, trunc, info = env.step(action)
                    if done or trunc:
                        break
                success = info['success'] and env.red_clear_side() == ('right' if target else 'left')
                hits += int(success)
                if not success:
                    failure_ids.append([cell, int(rep), donor])
            cell_counts.append([cell, hits])
    summary = dict(previously_missed_layouts=len(cell_counts), tested_recipient_trajectories=8*len(cell_counts),
                   layouts_recovered=sum(n>0 for _,n in cell_counts), verified_trajectories=sum(n for _,n in cell_counts))
    print(summary)
    dst = Path(__file__).with_name('pickup-grid.json')
    dst.write_text(json.dumps(dict(summary=summary, cell_hits=cell_counts, failed=failure_ids))+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('original_checkout', type=Path)
    run(parser.parse_args().original_checkout.resolve())
