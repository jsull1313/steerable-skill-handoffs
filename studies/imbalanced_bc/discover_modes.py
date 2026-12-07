"""Unsupervised same-start mode discovery and independent archive-label audits."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np


def positions(obs):
    """Cartesian positions of all bodies, in simulator length units."""
    pos = obs[:, [0, 18, 1, 2, 5, 6]].astype(np.float64)
    pos[:, [0, 2, 3, 4, 5]] *= 1.6
    return pos


def read_traces(archive):
    start, end, action_profiles, first, sides, paths = [], [], [], [], [], []
    with zipfile.ZipFile(archive) as z:
        for path in sorted(p for p in z.namelist() if p.startswith("shards/")):
            with np.load(io.BytesIO(z.read(path))) as d:
                obs, actions, offsets = d["obs"], d["actions"], d["offsets"]
                start.append(positions(obs[offsets[:-1]]))
                end.append(positions(obs[offsets[1:] - 1]))
                rows = offsets[:-1, None] + (np.diff(offsets)[:, None] - 1) * np.arange(12) // 11
                paths.append(positions(obs[rows.ravel()]).reshape(len(rows), -1))
                first.append(actions[offsets[:-1], 0])
                # Average actions in 12 equal fractions of each episode, without event markers.
                edges = offsets[:-1, None] + np.diff(offsets)[:, None] * np.arange(13) // 12
                lengths = np.diff(edges, axis=1)
                if np.any(lengths == 0):
                    raise ValueError("A trace is too short for time normalization")
                sums = np.vstack((np.zeros((1, 2)), np.cumsum(actions, axis=0, dtype=np.float64)))
                profile = np.diff(sums[edges], axis=1) / lengths[:, :, None]
                action_profiles.append(profile.reshape(len(edges), -1))
                sides.append(d["right"])  # Kept separate and accessed only by the audit.
        with np.load(io.BytesIO(z.read("views.npz"))) as v:
            skew_ids = v["right90_50"]
    return (*map(np.concatenate, (start, end, action_profiles, first, sides, paths)), skew_ids)


def fit(x, scene):
    # Estimate directions of repeated-demo variation at identical physical starts.
    _, group = np.unique(scene, return_inverse=True)
    sums = np.zeros((group.max() + 1, x.shape[1]))
    np.add.at(sums, group, x)
    residuals = x - (sums / np.bincount(group)[:, None])[group]
    cov = residuals.T @ residuals / len(x)
    eig, vectors = np.linalg.eigh(cov)
    direction = vectors[:, -1]
    direction *= np.sign(direction[np.argmax(abs(direction))])
    offset = x.mean(axis=0)
    score = (x - offset) @ direction
    return direction, offset, score, float(eig[-1] / eig.sum()) if eig.sum() > 1e-14 else 0.0


def partitions(score, resolution):
    score = np.sort(score)
    span = np.subtract(*np.quantile(score, [0.99, 0.01]))
    delta = np.diff(score)
    if span <= 1e-12:
        return np.array([]), np.array([])
    cuts = np.flatnonzero(delta > resolution * span)
    return (score[cuts] + score[cuts + 1]) / 2, np.sort(delta)[-2:][::-1] / span


def discover(x, scene, train, test):
    direction, offset, score, fraction = fit(x[train], scene[train])
    cuts, gaps = partitions(score, 0.02)
    return dict(
        direction=direction.tolist(),
        offset=offset.tolist(),
        cuts=cuts.tolist(),
        within_start_pc1_fraction=fraction,
        largest_gap_fractions=gaps.tolist(),
        groups_by_resolution={
            str(r): 1 + len(partitions(score, r)[0]) for r in (0.01, 0.02, 0.05, 0.10)
        },
        n_train=len(train),
        n_test=len(test),
    ), np.digitize((x - offset) @ direction, cuts)


def audit(pred, end, scene, train, test, right):
    groups = np.unique(pred[train])
    counts = np.array(
        [[np.sum((pred[test] == g) & (right[test] == y)) for y in (False, True)] for g in groups]
    )
    result = dict(group_by_recorded_left_right=counts.tolist())
    if len(groups) == 2:
        # Name the groups by mean final box position on the fit set, after discovery.
        right_group = int(
            groups[np.argmax([end[train[pred[train] == g], 2].mean() for g in groups])]
        )
        agree = (pred[test] == right_group) == right[test]
        acc = [agree[scene[test] == s].mean() for s in np.unique(scene[test])]
        result.update(
            right_group=right_group,
            correct=int(agree.sum()),
            total=len(test),
            lowest_start_accuracy=min(acc),
            held_out_starts=len(acc),
            perfect_starts=sum(int(r == 1.0) for r in acc),
        )
    return result


def make_figure(path, start, end, side, test, model):
    import matplotlib.pyplot as plt

    score = (end - model["offset"]) @ model["direction"]
    if len(model["cuts"]) != 1:
        return
    rng = np.random.default_rng(71455)
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.7), gridspec_kw={"width_ratios": [1.5, 1]})
    scatter, hist = axes
    sample = rng.choice(test, min(4800, len(test)), replace=False)
    for y, color, name in [(False, "#3978ac", "Expert left"), (True, "#bd4a42", "Expert right")]:
        take = sample[side[sample] == y]
        scatter.scatter(start[take, 0], score[take], c=color, alpha=0.27, s=5, linewidths=0)
        hist.hist(
            score[test[side[test] == y]],
            bins=np.linspace(score[test].min() - 0.01, score[test].max() + 0.01, 64),
            color=color,
            alpha=0.9,
            label=name,
        )
    scatter.axhline(model["cuts"][0], color="#424242", ls="--", lw=1)
    hist.axvline(model["cuts"][0], color="#424242", ls="--", lw=1)
    scatter.set(
        xlabel="Initial claw x (simulator units)",
        ylabel="Learned endpoint score",
        title="Same two groups across starting positions",
    )
    hist.set(
        xlabel="Learned endpoint score",
        ylabel="Held-out episodes",
        title="Held-out score distribution",
    )
    hist.legend(facecolor="white", edgecolor="none", framealpha=1)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def main(archive, dest):
    start, end, actions, first_action, side, paths, skew = read_traces(archive)
    positions_unique, scene = np.unique(start, axis=0, return_inverse=True)
    rng = np.random.default_rng(20261207)
    held = rng.permutation(len(positions_unique))[: len(positions_unique) // 5]
    hold = np.isin(scene, held)
    # Shuffle rows before any fit; preserve an audit-only mapping to episode labels.
    views = {"balanced": np.arange(len(scene)), "archived_90R10L": skew}
    report = dict(archive=archive.name, scenes=len(positions_unique), results={})
    path_results = {}
    dest.mkdir(parents=True, exist_ok=True)
    for name, ids in views.items():
        train = rng.permutation(ids[~hold[ids]])
        test = rng.permutation(ids[hold[ids]])
        rows = {}
        for desc, x in (("positions", end), ("actions", actions)):
            model, pred = discover(x, scene, train, test)
            info = audit(pred, end, scene, train, test, side)
            rows[desc] = dict(**model, **info)
        report["results"][name] = rows
        path_model, path_groups = discover(paths, scene, train, test)
        path_results[name] = dict(**path_model, **audit(path_groups, end, scene, train, test, side))
        if name == "balanced":
            model = rows["positions"]
            cluster = np.digitize((end - model["offset"]) @ model["direction"], model["cuts"])
            np.savez_compressed(
                dest / "inferred-outcomes.npz",
                episode_index=np.arange(len(end)),
                group=cluster,
                inferred_right=(cluster == model["right_group"]),
                heldout_start=hold,
            )
            make_figure(dest / "heldout.png", start, end, side, test, model)
            first = first_action[test] > 0
            acc = (first == side[test]).mean()
            toward_center = start[test, 0] < np.median(positions_unique[:, 0])
            report["initial_motion_control"] = dict(
                accuracy_for_outcome_best_orientation=float(max(acc, 1 - acc)),
                accuracy_for_initial_claw_half=float((first == toward_center).mean()),
            )
    # Single-outcome reference is an explicit audit intervention, never discovery input for the main fits.
    control = np.flatnonzero(~hold & side)
    model, _ = discover(end, scene, rng.permutation(control), np.flatnonzero(hold & side))
    report["right_only_reference"] = model
    (dest / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    (dest / "path-audit.json").write_text(json.dumps(path_results, indent=2) + "\n")
    for view, rows in report["results"].items():
        for k, r in rows.items():
            print(
                view,
                k,
                {
                    i: r.get(i)
                    for i in (
                        "n_train",
                        "n_test",
                        "groups_by_resolution",
                        "correct",
                        "group_by_recorded_left_right",
                        "within_start_pc1_fraction",
                        "largest_gap_fractions",
                    )
                },
            )
    print(
        "first action",
        report["initial_motion_control"],
        "right-only",
        model["groups_by_resolution"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("dest", type=Path)
    args = p.parse_args()
    main(args.archive, args.dest)
