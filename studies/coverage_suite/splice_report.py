"""Matched final-only EMA results for every bank and the local transfer strata."""

import numpy as np
from design import X, Y, read, record
from evaluate import SHARDS, panel
from splice import eligible, path_for
from splice_worker import panel_path
from suite import FOCUS, STEPS, counts, matrix
from summarize import csvfile, metrics


def neighbors(mask):
    """Eight immediate grid neighbors, never wrapping or crossing the gap in purple positions."""
    bands = mask.reshape(2, len(X) // 2, len(Y))
    result = np.zeros_like(bands)
    pad = np.pad(bands, ((0, 0), (1, 1), (1, 1)))
    for dx in range(3):
        for dy in range(3):
            if (dx, dy) != (1, 1):
                result |= pad[:, dx : dx + bands.shape[1], dy : dy + bands.shape[2]]
    return result.ravel()


def strata(nr, total, targeted, reserve, augmented):
    adjacent = neighbors(augmented) & ~targeted
    onesided = (nr == 0) | (nr == total)
    return dict(
        all=np.ones(len(nr), bool),
        originally_one_sided=onesided,
        targeted=targeted,
        augmented=augmented,
        targeted_no_acceptance=targeted & ~augmented,
        untouched_neighbors=adjacent,
        untouched_one_sided_neighbors=adjacent & onesided,
        already_two_sided_neighbors=adjacent & ~onesided,
        reserved_probes=reserve,
        untouched_non_neighbors=~targeted & ~adjacent,
    )


def load_panel(root, row, augmented, name):
    pieces = []
    for shard in range(SHARDS):
        ids, scenes, n, _ = panel(name, shard)
        with np.load(panel_path(root, row, augmented, name, shard)) as f:
            np.testing.assert_array_equal(f["ids"], ids)
            np.testing.assert_array_equal(f["points"], [[s.purple, s.plunger] for s in scenes])
            out = f["outcomes"]
            if (
                int(f["step"]) != STEPS[-1]
                or out.shape != (len(ids), n)
                or not np.isin(out, [-1, 0, 1]).all()
            ):
                raise ValueError("Invalid EMA rollout panel")
            pieces.append(out)
    return np.concatenate(pieces)


def scores(out, members, missing):
    left = (out[members] == 0).sum(1)
    right = (out[members] == 1).sum(1)
    m = metrics(left, right, out.shape[1], 0.5) if len(left) else {}
    result = {
        k: m.get(k, np.nan)
        for k in ("success_pct", "left_pct", "right_pct", "rms_pp", "valid_starts")
    }
    if len(left) and ((left + right) < 2).all():
        result["rms_pp"] = np.nan
    use = missing[members] >= 0
    got = np.where(missing[members][use] == 1, right[use], left[use])
    result["missing_side_success_pct"] = 100 * got.mean() / out.shape[1] if len(got) else np.nan
    return result


def report(root):
    rows = matrix(root)
    names = {r["bank"] for r in eligible(rows)}
    results = []
    for row in (r for r in rows if r["recipe"] == FOCUS):
        bank = row["bank"]
        nr, total = counts(root, bank)
        targeted = np.zeros(len(nr), bool)
        reserve = targeted.copy()
        augmented = targeted.copy()
        if bank in names:
            path = path_for(root, bank)
            with np.load(path) as f:
                targeted, reserve = f["targets"], f["reserved"]
                augmented[f["cells"]] = True
            assert augmented.sum() == read(path.with_suffix(".json"))["augmented_starts"]
        for name in ("grid", "heldout"):
            control = load_panel(root, row, False, name)
            treatment = load_panel(root, row, True, name) if augmented.any() else control
            groups = (
                strata(nr, total, targeted, reserve, augmented)
                if name == "grid"
                else {"all": np.ones(len(control), bool)}
            )
            missing = (
                np.where(nr == 0, 1, np.where(nr == total, 0, -1))
                if name == "grid"
                else np.full(len(control), -1)
            )
            for group, mask in groups.items():
                result = dict(
                    bank=bank,
                    panel=name,
                    group=group,
                    starts=int(mask.sum()),
                    missing_side_starts=int((mask & (missing >= 0)).sum()),
                    shared_policy=not bool(augmented.any()),
                    weights="ema",
                    seed=0,
                )
                base = scores(control, mask, missing)
                added = scores(treatment, mask, missing)
                for key in base:
                    result[f"control_{key}"] = base[key]
                    result[f"splice_{key}"] = added[key]
                    if key != "valid_starts":
                        result[f"delta_{key}"] = added[key] - base[key]
                results.append(result)
    dest = root / "results"
    dest.mkdir(exist_ok=True)
    csvfile(dest / "splice-final.csv", results)
    record(dest / "splice-complete.json", dict(banks=len(rows) // 4, rows=len(results)))
