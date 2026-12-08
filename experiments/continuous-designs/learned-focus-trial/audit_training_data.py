"""Read completed archives to locate focus windows relative to recorded action differences."""

import os
from pathlib import Path

import numpy as np

from plunger_bc.files import digest, record


def audit(cache, focus_path, joins_file, n, adaptive_view):
    with np.load(joins_file) as z:
        recipients = z["recipients"].astype(int)
        donors = z["donors"].astype(int)
        last = {a[0]: a for a in z["attempts"]}
        cuts = np.array([last[r][2] for r in recipients], dtype=int)
    arrays = {
        k: np.load(cache / (k + ".npy"), mmap_mode="r")
        for k in ("obs", "actions", "side", "duration")
    }
    ends = np.r_[0, arrays["duration"].cumsum(dtype=np.int64)]
    side = arrays["side"]
    with np.load(focus_path) as z:
        anchors, gain = z["anchors"], z["gain_bits"]
    with np.load(adaptive_view) as z:
        w = z["episode_weight"]
    assert len(recipients) + n == len(anchors) == len(w)
    add = np.arange(n, n + len(recipients))
    np.testing.assert_array_equal(side[add], ~side[recipients])
    learned = anchors[add] - ends[add]
    divergent = np.full(len(add), -1, dtype=int)
    original_focus = np.full_like(divergent, -1)
    turns = np.zeros(len(add), dtype=bool)
    for i, (rid, ep) in enumerate(zip(recipients, add, strict=True)):
        duration = min(arrays["duration"][rid], arrays["duration"][ep])
        old_actions = arrays["actions"][ends[rid] : ends[rid] + duration]
        new_actions = arrays["actions"][ends[ep] : ends[ep + 1]]
        different = np.flatnonzero(np.any(old_actions != new_actions[:duration], axis=1))
        if len(different):
            divergent[i] = different[0]
            assert divergent[i] >= cuts[i]
        # Retrospective historical reference. Neither the matcher nor the scorer sees this flag.
        loaded = arrays["obs"][ends[ep] : ends[ep + 1], 9] > 0.5
        moving = np.flatnonzero(loaded & (abs(new_actions[:, 0]) > 1e-6))
        if len(moving):
            original_focus[i] = 4 * (moving[0] // 4)
            turns[i] = (new_actions[moving[0], 0] > 0) and not side[ep]

    def counts(eligible):
        ok = eligible & (divergent >= 0)
        return dict(
            episodes=int(eligible.sum()),
            distinct_donors=len(np.unique(donors[eligible])),
            observed_divergences=int(ok.sum()),
            old_focus_contains_first_divergence=int(
                (
                    ok
                    & (original_focus >= 0)
                    & (original_focus <= divergent)
                    & (divergent < original_focus + 4)
                ).sum()
            ),
            learned_focus_contains_first_divergence=int(
                (
                    ok & (anchors[add] >= 0) & (learned <= divergent) & (divergent < learned + 4)
                ).sum()
            ),
            zero_recipient_prefix=int((eligible & (cuts == 0)).sum()),
        )

    def support(mask):
        good = mask & (anchors >= 0)
        return dict(
            episodes=int(mask.sum()),
            scored=int(good.sum()),
            weighted_mass_scored=float(w[good].sum() / w[mask].sum()),
            median_peak_bits=float(np.median(gain[good])) if good.any() else None,
        )

    return dict(
        focus_sha256=digest(focus_path),
        joins_sha256=digest(joins_file),
        episode_weights_sha256=digest(adaptive_view),
        label_right_training_mass=float(w[side].sum()),
        original=support(np.arange(len(w)) < n),
        acquired=support(np.arange(len(w)) >= n),
        all_added=counts(np.ones(len(add), bool)),
        left_added=counts(~side[add]),
        right_first_left_ending=counts(turns),
    )


if __name__ == "__main__":
    run = Path(os.environ["PLUNGER_RUN"]) / "learned-focus"
    prior = Path(os.environ["PRIOR_RUN"])
    scores = {}
    for e, n in ((4, 1000000), (17, 10000), (11, 10000)):
        base = run / f"e{e:02d}"
        bank = base / "augmented"
        scores[str(e)] = audit(
            bank,
            bank / "learned-focus.npz",
            base / "joins.npz",
            n,
            base / "splice-adaptive/banks" / f"expert-{e:02d}" / "view.npz",
        )
    other = run / "e17/old-bank-learned"
    path = prior / "e17"
    scores["17_fixed_bank"] = audit(
        path / "augmented",
        other / "cache/learned-focus.npz",
        path / "joins.npz",
        10000,
        other / "banks/expert-17/view.npz",
    )
    assert scores["17_fixed_bank"]["episode_weights_sha256"] == digest(
        path / "splice-adaptive/banks/expert-17/view.npz"
    )
    record(run / "focus-audit.json", scores)
