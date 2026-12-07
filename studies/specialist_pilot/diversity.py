"""Compare equal-quota specialist rollouts selected for endpoint variance or path coverage."""

import argparse

import numpy as np
import torch
from design import digest, record
from long_training import ROOT as TEACHERS
from pilot import QUOTA, npz, panels, run_fit
from rollouts import ATTEMPTS, actor, evaluate, record_attempts, verify_scalar
from summarize import metrics
from teacher_noise import SEEDS, evaluation_panels

from plunger_bc.environment import PlungerEnv

ROOT = TEACHERS.with_name("specialist-pilot-90-diversity")
METHODS = ("ordinary", "endpoint", "path")
BLOCKS = 4
STUDENT_STEP = 50000
FEATURES = (
    "box_center_at_finish",
    "grip_offset_at_first_pickup",
    "steps_to_first_pickup",
    "steps_holding",
)


def describe(env, obs):
    # Only successful trajectories enter selection and diversity statistics.
    holding = (obs[:, :, 9] > 0.5) & (np.arange(obs.shape[1]) < env.steps[:, None])
    assert holding[env.outcome >= 0].any(axis=1).all()
    pickup = holding.argmax(axis=1)
    return np.column_stack(
        [
            env.red + PlungerEnv.sizes["red"][0] / 2,
            obs[np.arange(len(obs)), pickup, 15] / 4,
            pickup,
            holding.sum(axis=1),
        ]
    )


def widest_endpoints(values, count):
    # A maximizing subset can consist of a lower tail and an upper tail.
    # With the other count-1 values fixed, variance is convex in the remaining value.
    order = np.argsort(values, kind="stable")
    tails = [np.r_[order[:k], order[len(order) - count + k :]] for k in range(count + 1)]
    return max(tails, key=lambda ids: values[ids].var())


def path_coordinates(features):
    low, high = np.quantile(features, [0.05, 0.95], axis=0)
    return np.clip((features - low) / np.where(high > low, high - low, 1), 0, 1) * (high > low)


def cover_paths(coords, count):
    # Greedy farthest-first coverage in the clipped, equally scaled feature coordinates.
    first = int(np.argmin(((coords - np.median(coords, axis=0)) ** 2).sum(axis=1)))
    selected = []
    nearest = np.full(len(coords), np.inf)
    index = first
    for _ in range(count):
        selected.append(index)
        nearest = np.minimum(nearest, ((coords - coords[index]) ** 2).sum(axis=1))
        nearest[index] = -np.inf
        index = int(nearest.argmax())
    return np.asarray(selected)


def generate():
    design = dict(
        teacher_steps=200000,
        student_steps=STUDENT_STEP,
        student_seeds=list(SEEDS),
        quota_per_side=QUOTA,
        candidates_per_start_side=BLOCKS * ATTEMPTS,
        selection_features=list(FEATURES),
        ordinary="first 32 verified successes",
        endpoint="exact maximum sample variance of terminal horizontal box center",
        path="greedy farthest-first, each coordinate clipped at group 5th and 95th percentiles",
        primary="per-start RMS of right share among successful placements, 128 unseen starts",
        secondary="success rate and within-start, within-side spread of successful placements",
        teacher_sha256=[
            digest(TEACHERS / "fits" / side / "ema-200000.pt") for side in ("left", "right")
        ],
    )
    record(ROOT / "design.json", design)
    _, scenes, _ = panels()
    models = [actor(s, 200000, root=TEACHERS) for s in ("left", "right")]
    shape = (len(scenes), 2, ATTEMPTS * BLOCKS)
    outcomes = np.empty(shape, np.int8)
    features = np.empty((*shape, len(FEATURES)))
    chosen = {key: np.empty((*shape[:2], QUOTA), int) for key in METHODS}
    starts, trajectories = [], {key: [] for key in METHODS}
    for cell, scene in enumerate(scenes):
        for side, model in enumerate(models):
            blocks = []
            for b in range(BLOCKS):
                seed = 1000000 + 2 * cell + side + 10000 * b
                env, obs, acts, start = record_attempts(model, scene, seed)
                if side == 0 and b == 0:
                    starts.append(start)
                sl = slice(b * ATTEMPTS, (b + 1) * ATTEMPTS)
                outcomes[cell, side, sl] = env.outcome
                features[cell, side, sl] = describe(env, obs)
                blocks.append((obs, acts, env.steps))
            valid = np.flatnonzero(outcomes[cell, side] == side)
            assert len(valid) >= QUOTA
            f = features[cell, side, valid]
            subsets = (
                valid[:QUOTA],
                valid[widest_endpoints(f[:, 0], QUOTA)],
                valid[cover_paths(path_coordinates(f), QUOTA)],
            )
            for method, indices in zip(METHODS, subsets, strict=True):
                ids = np.sort(indices)
                assert len(np.unique(ids)) == QUOTA
                chosen[method][cell, side] = ids
                for i, attempt in enumerate(ids):
                    block, row = divmod(attempt, ATTEMPTS)
                    ob, ac, lengths = blocks[block]
                    n = lengths[row]
                    o, a = ob[row, :n].copy(), ac[row, :n].copy()
                    if i == 0:
                        verify_scalar(scene, o, a, side)
                    trajectories[method].append((o, a))
    for method, eps in trajectories.items():
        observations, actions = zip(*eps, strict=True)
        bank = dict(
            obs=np.concatenate(observations),
            actions=np.concatenate(actions),
            ends=np.r_[0, np.cumsum([len(a) for a in actions])],
            starts=np.stack(starts),
            cell=np.repeat(np.arange(len(scenes)), 2 * QUOTA),
            side=np.tile(np.repeat([0, 1], QUOTA), len(scenes)),
            attempt=chosen[method].ravel(),
        )
        if method == "ordinary":
            with np.load(TEACHERS / "synthetic.npz") as old:
                for key, value in bank.items():
                    np.testing.assert_array_equal(value, old[key])
        else:
            npz(ROOT / f"{method}.npz", **bank)
    selections = {f"chosen_{method}": ids for method, ids in chosen.items()}
    npz(ROOT / "candidates.npz", features=features, outcomes=outcomes, **selections)
    print("Candidate pools, selections, and original-bank equivalence verified", flush=True)


def student_details(method, seed):
    if method == "ordinary":
        return TEACHERS, f"student_s{seed}"
    return ROOT, f"{method}_s{seed}"


def run(method, seed):
    root, name = student_details(method, seed)
    if method != "ordinary":
        run_fit(name, bank=method, seed=seed, root=root, steps=(STUDENT_STEP,))
        evaluate(name, STUDENT_STEP, root=root, scene_panels=evaluation_panels()[1:])
    model = actor(name, STUDENT_STEP, root=root)
    spread = []
    for panel_idx, (_, scenes, _) in enumerate(evaluation_panels()[1:]):
        for cell, scene in enumerate(scenes):
            env, obs, _, _ = record_attempts(model, scene, 8100000 + 1000 * panel_idx + cell)
            desc = describe(env, obs)
            for side in (0, 1):
                vals = desc[env.outcome == side]
                assert len(vals) >= 2
                spread.append(vals.std(axis=0, ddof=1))
    npz(ROOT / f"spread-{method}-{seed}.npz", within_group_sd=np.stack(spread))


def report():
    result = {}
    with np.load(ROOT / "candidates.npz") as data:
        feat, outcome = data["features"], data["outcomes"]
        for method in METHODS:
            rows = []
            for seed in SEEDS:
                root, name = student_details(method, seed)
                arrays = []
                for panel, _, _ in evaluation_panels()[1:]:
                    with np.load(root / f"eval-{name}-{STUDENT_STEP}-{panel}.npz") as ev:
                        arrays.append(ev["outcomes"])
                v = np.concatenate(arrays)
                assert v.shape == (128, 1024)
                m = metrics((v == 0).sum(1), (v == 1).sum(1), v.shape[1], 0.5)
                with np.load(ROOT / f"spread-{method}-{seed}.npz") as ef:
                    spread = ef["within_group_sd"]
                assert spread.shape == (256, len(FEATURES))
                rows.append(
                    dict(
                        seed=seed,
                        **m,
                        student_endpoint_sd_pct_width=100 * spread[:, 0].mean() / PlungerEnv.width,
                        mean_student_feature_sd=spread.mean(0).tolist(),
                    )
                )
            selection = data[f"chosen_{method}"]
            sds, distances, middle = [], [], []
            for cell, side in np.ndindex(feat.shape[:2]):
                f = feat[cell, side]
                valid = np.flatnonzero(outcome[cell, side] == side)
                ids = selection[cell, side]
                assert np.isin(ids, valid).all()
                coords = path_coordinates(f[valid])
                chosen = coords[np.searchsorted(valid, ids)]
                nearest = np.sqrt(((coords[:, None] - chosen[None, :]) ** 2).sum(-1).min(1))
                distances.append(nearest.mean())
                sds.append(f[ids, 0].std(ddof=1))
                lower, upper = np.quantile(f[valid, 0], [0.25, 0.75])
                middle.append(np.mean((lower <= f[ids, 0]) & (f[ids, 0] <= upper)))
            result[method] = dict(
                seed_scores=rows,
                mean={
                    k: float(np.mean([row[k] for row in rows]))
                    for k in (
                        "rms_pp",
                        "success_pct",
                        "right_given_success_pct",
                        "student_endpoint_sd_pct_width",
                    )
                },
                selected_endpoint_sd_pct_width=100 * np.mean(sds) / PlungerEnv.width,
                selected_in_middle_half_pct=100 * np.mean(middle),
                mean_nearest_selected_path_distance=float(np.mean(distances)),
            )
        result["pool"] = dict(
            attempts=int(outcome.size),
            successful_requested_side=int((outcome == np.arange(2)[None, :, None]).sum()),
        )
    record(ROOT / "results.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["generate", "report", *METHODS])
    p.add_argument("--seed", type=int, choices=SEEDS, default=0)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.stage == "generate":
        generate()
    elif args.stage == "report":
        report()
    else:
        run(args.stage, args.seed)
