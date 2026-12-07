"""Discover groups in D3IL state recordings, then audit against benchmark behavior IDs.

Run with uv run --no-sync --with scipy --with scikit-learn python
studies/imbalanced_bc/discover_d3il.py EXTRACTED_DATA_ROOT OUTPUT_JSON.
"""

import argparse
import io
import json
import pickle
import zlib
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
from discover_modes import partitions
from scipy.cluster.hierarchy import cut_tree, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.model_selection import KFold

# The same feature extraction operates on the planar bodies available to the state policy.
OBJECTS = {
    "avoiding": (),
    "aligning": ("push-box", "target-box"),
    "pushing": ("red-box", "green-box"),
}
STATE_DIR = {"avoiding": "data", "aligning": "all_data/state", "pushing": "all_data"}


class ArrayUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module in ("numpy.core.multiarray", "numpy._core.multiarray") and name in (
            "_reconstruct",
            "scalar",
        ):
            return getattr(np._core.multiarray, name)
        if module == "numpy" and name in ("ndarray", "dtype"):
            return getattr(np, name)
        raise ValueError(f"Unexpected class in state file: {module}.{name}")


def recordings(root, task):
    directory = root / task / STATE_DIR[task]
    if not directory.is_dir():
        directory = root / task
    files = sorted(directory.glob("env_*.pkl")) or sorted(directory.glob("env_*.pkl.deflate"))
    if not files:
        raise FileNotFoundError(directory)
    return files


def read_state(path):
    data = path.read_bytes()
    if path.suffix == ".deflate":
        data = zlib.decompress(data, -15)
    return ArrayUnpickler(io.BytesIO(data)).load()


def features(trace, objects):
    robot = trace["robot"]["c_pos"][:, :2]
    tracks = np.stack([robot, *(trace[obj]["pos"][:, :2] for obj in objects)], axis=1)
    frames = np.arange(12) * (len(tracks) - 1) // 11
    sampled = tracks[frames]
    views = {"endpoint": sampled[-1].ravel(), "path": sampled.ravel()}
    if objects:
        pairs = list(combinations(range(tracks.shape[1]), 2))
        distances = np.stack(
            [np.linalg.norm(sampled[:, i] - sampled[:, j], axis=1) for i, j in pairs], axis=1
        )
        views["endpoint_distances"] = distances[-1]
        views["path_distances"] = distances.ravel()
    # Initial layout for matching. The nonconstant orientation is rotation around the z axis.
    angles = [2 * np.arctan2(trace[obj]["quat"][0, 3], trace[obj]["quat"][0, 0]) for obj in objects]
    start = np.r_[tracks[0, 1:].ravel(), angles] if objects else robot[0]
    return start, views


def audit_label(task, file):
    if task != "avoiding":
        return int(file.name.split(".")[0].rsplit("_", 1)[1])
    # Replay the paper's three obstacle-row tests on the recorded robot trajectory.
    x, y = read_state(file)["robot"]["c_pos"][:, :2].T
    route = []
    for region, boundaries in [
        (abs(y + 0.1) <= 0.03, [0.5]),
        (abs(y - 0.08) <= 0.03, [0.425, 0.575]),
        (y >= 0.26, [0.35, 0.5, 0.65]),
    ]:
        hits = np.flatnonzero(region)
        if not len(hits) or x[hits[0]] in boundaries:
            return -1
        route.append(np.searchsorted(boundaries, x[hits[0]]))
    return int(route[0] * 12 + route[1] * 4 + route[2])


def physical_mode(task, file):
    """Independent audit using the published environment's geometry on logged frames."""
    record = read_state(file)
    if task == "aligning":
        delta = record["robot"]["c_pos"][-1, :2] - record["push-box"]["pos"][-1, :2]
        return int(np.linalg.norm(delta) >= 0.051)
    pairs = [
        (box, target)
        for box in ("red-box", "green-box")
        for target in ("red-target", "green-target")
    ]
    close = np.column_stack(
        [np.linalg.norm(record[b]["pos"] - record[t]["pos"], axis=1) <= 0.05 for b, t in pairs]
    )
    contacts = np.flatnonzero(close.any(axis=1))
    success = np.flatnonzero((close[:, 0] & close[:, 3]) | (close[:, 1] & close[:, 2]))
    if not len(contacts) or not len(success) or success[0] <= contacts[0]:
        return -1
    first = int(np.argmax(close[contacts[0]]))
    arrived = close[success[0]].copy()
    arrived[first] = False
    return {(0, 3): 0, (3, 0): 1, (1, 2): 2, (2, 1): 3}.get((first, int(np.argmax(arrived))), -1)


def neighbors(start, train, test):
    if len(np.unique(start[train], axis=0)) == 1:
        return None
    scale = np.std(start[train], axis=0)
    scaled = start / np.where(scale > 1e-8, scale, 1)
    within = cdist(scaled[train], scaled[train])
    np.fill_diagonal(within, np.inf)
    cross = cdist(scaled[test], scaled[train])
    return (np.argpartition(within, 14, axis=1)[:, :15], np.argpartition(cross, 14, axis=1)[:, :15])


def center(fit, test, near):
    if near is None:
        return fit - fit.mean(axis=0), test - fit.mean(axis=0)
    train_neighbors, test_neighbors = near
    return fit - fit[train_neighbors].mean(axis=1), test - fit[test_neighbors].mean(axis=1)


def ward(fit, test, seed):
    counts = np.arange(2, min(32, len(fit) - 1) + 1)
    labels = cut_tree(linkage(fit, method="ward"), n_clusters=counts)
    sample = np.random.default_rng(seed).choice(len(fit), min(500, len(fit)), replace=False)
    distances = cdist(fit[sample], fit[sample])

    def score(col):
        subset = col[sample]
        if len(np.unique(subset)) < 2:
            return -1
        return silhouette_score(distances, subset, metric="precomputed")

    quality = np.array([score(col) for col in labels.T])
    best = np.argmax(quality)
    # Simple one-cluster fallback when no split shows appreciable separation.
    chosen = labels[:, best] if quality[best] >= 0.25 else np.zeros(len(fit), dtype=int)
    means = np.stack([fit[chosen == k].mean(axis=0) for k in np.unique(chosen)])
    return chosen, cdist(test, means).argmin(axis=1), float(quality[best])


def evaluate(task, directory):
    files = recordings(directory, task)
    starts = []
    collected = defaultdict(list)
    for file in files:
        start, desc = features(read_state(file), OBJECTS[task])
        starts.append(start)
        for name, data in desc.items():
            collected[name].append(data)
    start = np.array(starts)
    predictions = defaultdict(list)
    selected_views = []
    folds = KFold(n_splits=5, shuffle=True, random_state=7319)
    for fold, (train, test) in enumerate(folds.split(start)):
        near = neighbors(start, train, test)
        candidates = []
        for name, rows in collected.items():
            x = np.array(rows)
            fit, held = x[train], x[test]
            resid, held_resid = center(fit, held, near)
            _, v = np.linalg.eigh(resid.T @ resid)
            axis = v[:, -1]
            raw_score, held_score = fit @ axis, held @ axis
            for res in [0.01, 0.02, 0.05, 0.10]:
                cuts, _ = partitions(raw_score, res)
                predictions[f"{name}/pc_gap_{res:.2f}"].append(
                    (train, test, np.digitize(raw_score, cuts), np.digitize(held_score, cuts))
                )
            for kind, (a, b) in {"raw": (fit, held), "local": (resid, held_resid)}.items():
                pa, pb, quality = ward(a, b, 1103 + fold)
                if kind == "raw":
                    candidates.append((quality, name, pa, pb))
                predictions[f"{name}/ward_{kind}"].append((train, test, pa, pb))

        # Label-free common rule: prefer the representation with the best silhouette on training data.
        _, name, pa, pb = max(candidates, key=lambda candidate: candidate[0])
        selected_views.append(name)
        predictions["automatic_view/ward_raw"].append((train, test, pa, pb))

    # All fits and predictions above are complete before reading any behavior labels.
    y = np.array([audit_label(task, file) for file in files])
    # Interpret coarse groups after fitting, using the benchmark's component decisions.
    components = {}
    if task == "avoiding":
        components = {"last_row_passage": y % 4}
    elif task == "pushing":
        components = {
            "first_box": y % 2,
            "color_matching_assignment": y // 2,
            "first_target": np.isin(y, [1, 2]).astype(int),
        }
    component_scores = {
        name: [
            float(adjusted_rand_score(labels[test][y[test] >= 0], pred[y[test] >= 0]))
            for _, test, _, pred in predictions["automatic_view/ward_raw"]
        ]
        for name, labels in components.items()
    }
    report = {}
    for key, rows in predictions.items():
        summary = {"groups": [], "ari": [], "correct_bijection": [], "test_sizes": []}
        for train, test, fitted, pred in rows:
            ok = y[test] >= 0
            k = np.unique(fitted)
            valid_y = np.unique(y[train][y[train] >= 0])
            summary["groups"].append(len(k))
            summary["ari"].append(float(adjusted_rand_score(y[test][ok], pred[ok])))
            summary["test_sizes"].append(int(ok.sum()))
            if len(k) == len(valid_y):
                counts = np.array(
                    [[np.sum((fitted == g) & (y[train] == c)) for c in valid_y] for g in k]
                )
                i, j = linear_sum_assignment(-counts)
                naming = dict(zip(k[i], valid_y[j], strict=True))
                summary["correct_bijection"].append(
                    int(np.sum(np.array([naming[p] for p in pred[ok]]) == y[test][ok]))
                )
            else:
                summary["correct_bijection"].append(None)
        report[key] = summary
    # Diagnostic only: can the initial layout itself predict the benchmark mode?
    baseline = Counter()
    for train, test in folds.split(start):
        near = neighbors(start, train, test)
        for idx, row in enumerate(test):
            local_labels = y[train] if near is None else y[train[near[1][idx]]]
            majority = Counter(int(a) for a in local_labels if a >= 0).most_common(1)[0][0]
            if y[row] >= 0:
                baseline["correct"] += int(majority == y[row])
                baseline["total"] += 1
    physical_audit = None
    if task != "avoiding":
        physical = np.array([physical_mode(task, f) for f in files])
        physical_audit = {
            str(class_id): dict(Counter(map(int, physical[y == class_id])))
            for class_id in np.unique(y)
        }
    return {
        "selected_group_ari_by_benchmark_component": component_scores,
        "silhouette_selected_views": selected_views,
        "collection_id_by_offline_physical_mode": physical_audit,
        "trajectories": len(files),
        "distinct_start_layouts": len(np.unique(start, axis=0)),
        "benchmark_counts": dict(sorted(Counter(map(int, y)).items())),
        "start_only_label_probe": dict(baseline),
        "discovery": report,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    output = {}
    for task in OBJECTS:
        output[task] = evaluate(task, args.dataset)
        print(task, output[task]["benchmark_counts"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
