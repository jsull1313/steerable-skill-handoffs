"""Fit target surfaces from archived expert labels and evaluate actual motor execution."""

import io
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

import numpy as np
import torch
from analyze import BEST, REPORT, load, write_rows
from core import OUT, ROOT, SCENES, array_record, record, sha
from filelock import FileLock
from fit_surface import fit
from package_policy import NAME
from policy import PreparedMotor
from surface_study import draw
from targets import design, fit_gate, probability, sigmoid

DEST = OUT / "archive_gates" / "s998801"
ARCHIVE = ROOT / "artifacts" / "expert-trajectories.zip"
VIEWS = ROOT / "experiments" / "patterns" / "views.npz"
MOTOR = OUT / "waypoint" / (BEST + "-irls") / NAME / "best.pt"


def data():
    with ZipFile(ARCHIVE) as archive:
        right = []
        cells = []
        for row in range(30):
            with np.load(io.BytesIO(archive.read(f"shards/row-{row:02d}.npz"))) as shard:
                right.extend(shard["right"])
                cells.extend(shard["layout_seed"])
    with np.load(VIEWS) as view:
        ids = view["episode_ids"]
        labels = np.array(right, int)[ids]
        np.testing.assert_array_equal(
            np.array(cells)[ids], np.broadcast_to(np.arange(960)[None, :, None], ids.shape)
        )
        np.testing.assert_array_equal(labels.sum(2), view["right_counts"].reshape(-1, 960))
        archive_data = {
            str(name): (labels[i], labels[i].mean(1)) for i, name in enumerate(view["names"])
        }
    rng = np.random.default_rng(134899)
    xy = np.array([(s.purple, s.plunger) for s in SCENES])
    for name, q in [
        ("independent-soft", rng.uniform(0.02, 0.98, 960)),
        ("asymmetric-wave", probability("asymmetric-wave", *xy.T)),
    ]:
        archive_data[name] = (rng.random((960, 50)) < q[:, None], q)
    return archive_data


def evaluate_case(spec):
    name, labels, target, ncells, nlabels, seed, conservative = spec
    torch.set_num_threads(1)
    root = DEST.with_name(DEST.name + "-conservative") if conservative else DEST
    dest = root / name / f"cells{ncells}-labels{nlabels}-s{seed}"
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "receipt.json").exists():
            return load(dest / "receipt.json")
        rng = np.random.default_rng(seed)
        measured = np.sort(rng.choice(960, ncells, replace=False))
        chosen = np.argsort(rng.random(labels.shape), axis=1)[:, :nlabels]
        hits = np.zeros(960, int)
        totals = np.zeros(960, int)
        hits[measured] = np.take_along_axis(labels, chosen, axis=1)[measured].sum(1)
        totals[measured] = nlabels
        q, details = fit(hits, totals, seed + 11, conservative=conservative)
        held = np.setdiff1d(np.arange(960), measured)
        f = design(*np.array([(s.purple, s.plunger) for s in SCENES]).T)
        # Use the same regularized smooth fit as in the original gate study.
        smooth = sigmoid(f @ fit_gate(f[measured], hits[measured], nlabels))
        tab = np.full(960, hits.sum() / totals.sum())
        tab[measured] = hits[measured] / nlabels
        summary = dict(
            surface=name,
            cells=ncells,
            labels=nlabels,
            seed=seed,
            data="synthetic" if name in ("asymmetric-wave", "independent-soft") else "archived",
            **details,
        )
        for key, values in (("adaptive", q), ("smooth", smooth), ("local", tab)):
            for panel, idx in (("all", np.arange(960)), ("held", held), ("seen", measured)):
                if len(idx):
                    summary[f"{key}_{panel}_rms"] = float(
                        np.mean((values[idx] - target[idx]) ** 2) ** 0.5
                    )
        array_record(
            dest / "gate.npz",
            probabilities=q.reshape(30, 32),
            right=hits.reshape(30, 32),
            total=totals.reshape(30, 32),
            target=target.reshape(30, 32),
        )
        if (
            seed == 998801
            and nlabels == 16
            and name
            in (
                "plunger-ramp",
                "single-cell-checkerboard",
                "balanced-shuffle",
                "wavy-boundary",
                "independent-soft",
                "asymmetric-wave",
            )
        ):
            motor = PreparedMotor(MOTOR)
            o, c, steps = draw(motor, SCENES, q, 64, rng)
            summary.update(
                episodes=o.size,
                steps=steps,
                command_errors=int((o != (c > 0)).sum()),
                actual_success=float((o >= 0).mean()),
                motor_sha256=sha(MOTOR),
            )
            array_record(dest / "measured.npz", outcomes=o, codes=c.astype(np.int8))
        record(dest / "receipt.json", summary)
        return summary


def run(conservative=False):
    root = DEST.with_name(DEST.name + "-conservative") if conservative else DEST
    targets = data()
    tasks = [
        (n, lab, t, c, k, s, conservative)
        for n, (lab, t) in targets.items()
        for c in (192, 960)
        for k in (1, 4, 16)
        for s in (
            (998801, 998803, 998807, 998811, 998813, 998817)
            if conservative
            else (998801, 998803, 998807)
        )
    ]
    with ProcessPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(evaluate_case, tasks))
    filename = "targets-from-expert-labels" + ("-conservative" if conservative else "") + ".csv"
    write_rows(REPORT / filename, results)
    record(
        root / "receipt.json",
        dict(
            archive_sha256=sha(ARCHIVE),
            views_sha256=sha(VIEWS),
            cases=len(results),
            motor_sha256=sha(MOTOR),
            sampled_episodes=sum(row.get("episodes", 0) for row in results),
            command_errors=sum(row.get("command_errors", 0) for row in results),
        ),
    )
    print(load(root / "receipt.json"), flush=True)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--conservative", action="store_true")
    run(**vars(p.parse_args()))
