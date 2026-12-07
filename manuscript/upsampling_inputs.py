"""Collect the paper inputs from the four frozen atlas runs and refit the expert labels."""

import argparse
import csv
import hashlib
import json
from functools import partial
from pathlib import Path

import numpy as np

from studies.atlas_bc.experts import BANDS, right_probability
from studies.atlas_bc.surfaces import fit_band

HERE = Path(__file__).resolve().parent
DATA = HERE / "data" / "upsampling"
BUDGETS = (1_000, 10_000, 100_000, 1_000_000)
RARE, SPECKLES, WAVE = 17, 18, 13


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def verified_file(run, manifest, rel):
    path = run / rel
    assert digest(path) == manifest[rel], path
    return path


def collect(outputs, banks, scene_file):
    DATA.mkdir(parents=True, exist_ok=True)
    scenes = np.load(scene_file, mmap_mode="r")
    bank_hashes, labels = {}, {}
    starts = scenes[: BUDGETS[-1]]
    for expert in (RARE, SPECKLES, WAVE):
        path = banks / f"expert-{expert:02d}.npz"
        bank_hashes[expert] = digest(path)
        with np.load(path) as bank:
            np.testing.assert_array_equal(scenes[bank["ids"]], starts)
            np.testing.assert_allclose(bank["q"], right_probability(expert, *starts.T), atol=2e-14)
            labels[expert] = bank["right"]

    records, source_fits = [], []
    maps = {"rare_left_1k": starts[:1000][~labels[RARE][:1000]]}
    for n in BUDGETS:
        slug = "atlas-fair-bc" if n == BUDGETS[-1] else f"atlas-fair-n{n}"
        run = outputs / f"{slug}-20261207a"
        manifest = dict(
            line.split(maxsplit=1)[::-1]
            for line in (run / "report-files.sha256").read_text().splitlines()
        )

        verified = partial(verified_file, run, manifest)
        summary = read_json(verified("summary.json"))
        assert len({(r["expert"], r["weights"]) for r in summary}) == len(summary) == 30
        for row in summary:
            expert, variant = row["expert"], row["weights"]
            name = f"expert-{expert:02d}"
            support = read_json(verified(f"banks/{name}/support.json"))
            evaluation = read_json(verified(f"evaluation/{name}/{variant}/results.json"))
            score = evaluation["repeated"]
            assert row.get("demonstrations", 1_000_000) == n
            assert evaluation["width"] == 128 and evaluation["updates"] == 200_000
            assert score["valid"] == score["starts"] == 512 and score["trials"] == 512 * 256
            assert score["fair_rms_pp"] == row["fair_rms_pp"]
            assert (score["success"], score["J4"]) == (row["clearance"], row["J4"])
            counts = [g["demonstrations"] for g in support["groups"]]
            left = sum(g["demonstrations"] for g in support["groups"] if not g["right"])
            assert sum(counts) == n
            records.append(
                dict(
                    demonstrations=n,
                    expert=expert,
                    name=row["name"],
                    weights=variant,
                    left=left,
                    supported_groups=sum(c > 0 for c in counts),
                    rms_pp=score["fair_rms_pp"],
                    clearance=score["success"],
                    J4=score["J4"],
                )
            )
            if expert not in labels or variant != "ema":
                continue
            assert support["parent_sha256"] == bank_hashes[expert]
            for group in support["groups"]:
                observed = (starts[:n, 0] > 0) == group["blue_positive"]
                observed &= labels[expert][:n] == group["right"]
                assert observed.sum() == group["demonstrations"]
            with np.load(verified(f"evaluation/{name}/ema/surfaces.npz")) as grids:
                if expert in (RARE, SPECKLES):
                    maps[f"clone_{expert}_{n}"] = grids["direction"].astype(np.float32)
                if expert == WAVE:
                    blue, claw = grids["blue"], grids["claw"]
                    truth = np.stack([right_probability(expert, b, claw[:, None]) for b in blue])
                    np.testing.assert_allclose(truth, grids["expert"], atol=2e-14)
                    maps.update(blue=blue, claw=claw, truth=truth.astype(np.float32))

        # Use only unweighted recorded endpoints to fit the source. Reserve the analytic
        # probabilities for scoring the completed fit on the uniform, equal-area mesh.
        validation = np.zeros(n, bool)
        validation[np.random.default_rng(871335).permutation(n)[: n // 5]] = True
        fields, bands = [], []
        for lo, hi in BANDS:
            mask = (lo <= starts[:n, 0]) & (starts[:n, 0] <= hi)
            grid, details = fit_band(
                starts[:n][mask], labels[WAVE][:n][mask], validation[mask], (lo, hi)
            )
            fields.append(grid)
            bands.append(details)
        fitted = np.stack(fields)
        rms = 100 * np.sqrt(np.mean((fitted - truth) ** 2))
        maps[f"source_{n}"] = fitted.astype(np.float32)
        source_fits.append(dict(demonstrations=n, rms_pp=rms, bands=bands))

    with (DATA / "budget-results.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    (DATA / "source-fits.json").write_text(
        json.dumps(dict(source_expert=WAVE, bank_sha256=bank_hashes, fits=source_fits), indent=2)
        + "\n"
    )
    np.savez_compressed(DATA / "direction-maps.npz", **maps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "outputs", type=Path, help="Directory containing the four fair-study run folders"
    )
    parser.add_argument("banks", type=Path, help="atlas-native-bc-20261207a/banks")
    parser.add_argument(
        "scene", type=Path, help="continuous-balance-20261207a/paired/cache/scene.npy"
    )
    args = parser.parse_args()
    collect(args.outputs, args.banks, args.scene)
