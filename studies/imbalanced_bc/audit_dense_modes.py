"""Apply the frozen archive endpoint partition to the dense grid, without fitting."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from discover_modes import positions


def audit(cache, audit_file, dest):
    model = json.loads(audit_file.read_text())["results"]["balanced"]["positions"]
    ends, templates, template_id, dynamic = (
        np.load(cache / (name + ".npy"), mmap_mode="r")
        for name in ("ends", "templates", "template_id", "dynamic")
    )
    bank = 2000
    cells, rest = divmod(len(ends) - 1, bank)
    if rest or cells != len(np.load(cache / "starts.npy", mmap_mode="r")):
        raise ValueError("Unexpected dense archive index")
    cuts = model["cuts"]
    assert len(cuts) == 1
    right_group = model["right_group"]
    by_view = {name: np.zeros((2, 2), dtype=np.int64) for name in ("pool", "600R400L", "900R100L")}
    imperfect = {name: 0 for name in by_view}
    for lo in range(0, cells, 8):
        hi = min(lo + 8, cells)
        rows = ends[lo * bank + 1 : hi * bank + 1] - 1
        obs = templates[template_id[rows]]
        obs[:, [0, 1, 15, 16]] = dynamic[rows]
        score = (positions(obs) - model["offset"]) @ model["direction"]
        predicted = (np.digitize(score, cuts) == right_group).reshape(-1, bank)
        # Only here use the published index order to audit the frozen predictions.
        index = np.arange(bank)
        right = index >= 1000
        for name, nright in (("pool", 1000), ("600R400L", 600), ("900R100L", 900)):
            nleft = 1000 if name == "pool" else 1000 - nright
            keep = (index < nleft) | ((right) & (index - 1000 < nright))
            caught = predicted[:, keep]
            expected = right[keep]
            imperfect[name] += np.sum(np.any(caught != expected, axis=1)).item()
            for side in (0, 1):
                subset = caught[:, expected == side]
                by_view[name][side] += [subset.size - subset.sum(), subset.sum()]
    result = dict(
        frozen_source_sha256=hashlib.sha256(audit_file.read_bytes()).hexdigest(),
        scene_count=cells,
        by_view={
            name: dict(
                true_by_predicted_left_right=m.tolist(),
                errors=int(m[1, 0] + m[0, 1]),
                episodes=int(m.sum()),
                imperfect_starts=imperfect[name],
            )
            for name, m in by_view.items()
        },
    )
    dest.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("audit_file", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    audit(args.cache, args.audit_file, args.dest)
