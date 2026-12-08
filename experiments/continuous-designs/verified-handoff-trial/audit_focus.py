"""Read the archived training banks, sampler weights and rollout panels. Print a JSON audit."""

import json
from math import comb
from pathlib import Path

import numpy as np


def audit(folder):
    acquisition = json.loads((folder / "acquisition.json").read_text())
    original_count = acquisition["demonstrations"]
    cache = folder / "augmented"
    obs, actions, side, duration, anchor = (
        np.load(cache / f"{key}.npy", mmap_mode="r")
        for key in ("obs", "actions", "side", "duration", "anchor")
    )
    ends = np.r_[0, np.cumsum(duration, dtype=np.int64)]
    # The million-demo case only needs a check of the newly acquired trajectories.
    first_id = original_count if original_count == 1_000_000 else 0
    ids = np.arange(first_id, len(side))
    frames = np.minimum(anchor[ids, None] + np.arange(4), ends[ids + 1, None] - 1)
    moving_loaded = (obs[frames, 9] > 0.5) & (np.abs(actions[frames, 0]) > 1e-6)
    assert moving_loaded.any(axis=1).all()
    first = frames[np.arange(len(ids)), moving_loaded.argmax(axis=1)]
    move_right = actions[first, 0] > 0
    added = ids >= original_count
    mismatch = move_right != side[ids]
    with np.load(folder / "joins.npz") as joins:
        final = {row[0]: row for row in joins["attempts"]}
        accepted = np.array([final[i] for i in joins["recipients"]])
        np.testing.assert_array_equal(accepted[:, 1], joins["donors"])
        np.testing.assert_array_equal(accepted[:, 5], side[ids[added]])
    inherited = first[added] - ends[ids[added]] < accepted[:, 2]
    result = dict(
        originals_checked=int((~added).sum()),
        originals_moving_first_against_ending=int(mismatch[~added].sum()),
        splices_checked=int(added.sum()),
        left_splices=int((~side[ids[added]]).sum()),
        splices_moving_first_against_ending=int(mismatch[added].sum()),
        left_splices_first_moving_right=int((~side[ids[added]] & move_right[added]).sum()),
        mismatches_where_first_move_came_from_recipient=int((inherited & mismatch[added]).sum()),
    )
    if first_id == 0:
        for method in ("splice-nearest", "splice-adaptive"):
            view = folder / method / "banks" / f"expert-{acquisition['expert']:02d}" / "view.npz"
            with np.load(view) as bank:
                np.testing.assert_array_equal(bank["ids"], ids)
                w = bank["episode_weight"]
            result[method] = dict(
                weighted_right_ending_mass=float(w[side].sum()),
                weighted_focused_chunk_first_motion_right=float(w[move_right].sum()),
                weighted_left_ending_mass_with_right_first_motion=float(
                    w[~side & move_right].sum() / w[~side].sum()
                ),
            )
    for method in ("control", "splice-adaptive"):
        run = folder / ("adaptive" if method == "control" else method)
        with np.load(run / "heldout.npz") as panel:
            outcomes = panel["control" if method == "control" else "outcomes"]
        clears = (outcomes >= 0).sum(axis=1)
        right = (outcomes == 1).sum(axis=1)
        repeats = outcomes.shape[1]
        assert (clears > 0).all()
        # Estimate 1 - (1 - P(clear)/2)^4 at each layout with falling-factorial moments.
        fair = np.zeros(len(outcomes))
        moment = np.ones(len(outcomes))
        for k in range(1, 5):
            moment *= (clears - k + 1) / (repeats - k + 1)
            fair -= comb(4, k) * (-0.5) ** k * moment
        result[method + "_evaluation"] = dict(
            mean_per_start_right_share=float(np.mean(right / clears)),
            four_candidate_availability_if_direction_fair_at_measured_clearance=float(fair.mean()),
        )
    return result


if __name__ == "__main__":
    print(json.dumps({name: audit(Path(name)) for name in ("e04", "e17", "e11")}, indent=2))
