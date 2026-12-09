"""Matched continuous-atlas test of adaptive donor weights and simulator-verified splices."""

import argparse
import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.stats import qmc

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import DiffusionPolicy, load_policy
from plunger_bc.rollout_evaluation import availability, load, rollout, summarize
from studies.atlas_bc.fair_training import train
from studies.atlas_bc.learned_decisions import independent_groups, learned_anchors
from studies.atlas_bc.resampling import balance
from studies.atlas_bc.splice_replay import generate
from studies.atlas_bc.study import panels

CASES = ((4, 1_000_000), (17, 10_000), (11, 10_000))
ARMS = ("adaptive", "splice-nearest", "splice-adaptive")
PRIMARY_ARM = "splice-adaptive"
ROOT = Path(os.environ.get("PLUNGER_RUN", ".")).resolve()
SOURCE = ROOT.parent / "atlas-native-bc-20261207a"
MASTER = ROOT.parent / "continuous-balance-20261207a" / "paired" / "cache"


def write_npz(path, **arrays):
    atomic(path, lambda f: np.savez_compressed(f, **arrays))


def compact_source(cache, ids, side):
    cache.mkdir(parents=True, exist_ok=True)
    originals = {
        key: np.load(MASTER / (key + ".npy"), mmap_mode="r")
        for key in ("obs", "actions", "scene", "episode_start", "duration")
    }
    ends = np.r_[0, np.cumsum(originals["duration"], dtype=np.int64)]
    lengths = originals["duration"][ids]
    local_ends = np.r_[0, np.cumsum(lengths, dtype=np.int64)]
    for key in ("obs", "actions"):
        src = originals[key]
        out = np.lib.format.open_memmap(
            cache / (key + ".npy"),
            mode="w+",
            dtype=src.dtype,
            shape=(int(local_ends[-1]), src.shape[1]),
        )
        for lo in range(0, len(ids), 4096):
            rows = ids[lo : lo + 4096]
            local = np.arange(local_ends[lo], local_ends[lo + len(rows)])
            index = local + np.repeat(
                ends[rows] - local_ends[lo : lo + len(rows)], lengths[lo : lo + len(rows)]
            )
            out[local[0] : local[-1] + 1] = src[index]
        out.flush()
    for key, value in (
        ("scene", originals["scene"][ids]),
        ("episode_start", originals["episode_start"][ids]),
        ("duration", lengths),
        ("side", side),
        ("source_ids", ids),
    ):
        np.save(cache / (key + ".npy"), value)


def bank(cache):
    data = {
        k: np.load(cache / (k + ".npy"), mmap_mode="r")
        for k in ("side", "obs", "actions", "scene", "episode_start", "duration")
    }
    data["ends"] = np.r_[0, np.cumsum(data["duration"], dtype=np.int64)]
    data["xy"] = data["scene"]
    return data


def add_episodes(dest, data, episodes):
    dest.mkdir(parents=True, exist_ok=True)
    n = len(data["side"])
    lengths = np.array([len(ep[4]) for ep in episodes], dtype=np.int64)
    new_ends = data["ends"][-1] + np.r_[0, lengths.cumsum()]
    recipients = np.array([ep[0] for ep in episodes], dtype=np.int64)
    donors = np.array([ep[1] for ep in episodes], dtype=np.int64)
    for key, col in (("obs", 3), ("actions", 4)):
        source = data[key]
        out = np.lib.format.open_memmap(
            dest / (key + ".npy"),
            mode="w+",
            dtype=source.dtype,
            shape=(int(new_ends[-1]), source.shape[1]),
        )
        out[: len(source)] = source
        for i, episode in enumerate(episodes):
            out[new_ends[i] : new_ends[i + 1]] = episode[col]
        out.flush()
    for key, extra in (
        ("duration", lengths),
        ("scene", data["xy"][recipients]),
        ("episode_start", data["episode_start"][recipients]),
        ("side", np.array([ep[2] for ep in episodes], dtype=bool)),
    ):
        np.save(dest / (key + ".npy"), np.concatenate((data[key], extra)))
    graph = coo_matrix((np.ones(len(donors)), (donors, recipients)), shape=(n, n))
    _, labels = connected_components(graph, directed=False)
    return np.r_[labels, labels[recipients]]


def prepare(case):
    expert, n = CASES[case]
    folder = ROOT / "learned-focus" / f"e{expert:02d}"
    parent = SOURCE / "banks" / f"expert-{expert:02d}.npz"
    archived = read(SOURCE / "banks" / "ready.json")
    token = digest(parent)
    assert token == archived["experts"][str(expert)]["sha256"]
    assert read(MASTER / "ready.json")["bank"] == archived["master"]
    with np.load(parent) as z:
        ids, side = z["ids"][:n], z["right"][:n]
    np.testing.assert_array_equal(ids % 1_000_000, np.arange(n))
    compact_source(folder / "original", ids, side)
    data = bank(folder / "original")
    rng = np.random.default_rng(914_032 + expert)
    episodes, attempts = generate(data, rng, 8192 if n > 10000 else 2048)
    write_npz(
        folder / "joins.npz",
        attempts=attempts,
        recipients=np.array([e[0] for e in episodes]),
        donors=np.array([e[1] for e in episodes]),
    )
    groups = add_episodes(folder / "augmented", data, episodes)
    np.save(folder / "augmented/lineage.npy", groups)
    for cache in ("original", "augmented"):
        path = folder / cache
        rows = bank(path)
        folds = independent_groups(rows["episode_start"], groups if cache == "augmented" else None)
        anchors, gain_bits = learned_anchors(
            rows["obs"], rows["actions"], rows["ends"], rows["side"], folds
        )
        focus = path / "learned-focus.npz"
        write_npz(focus, anchors=anchors, gain_bits=gain_bits, chunk=4)
        focus_hash = digest(focus)
        record(
            path / "ready.json",
            dict(
                bank=f"{token}:learned:{cache}:{focus_hash}", source=token, focus_sha256=focus_hash
            ),
        )
    record(
        folder / "acquisition.json",
        dict(
            expert=expert,
            decision_method="learned",
            demonstrations=n,
            left=int((~side).sum()),
            attempts=len(attempts),
            accepted=len(episodes),
            distinct_recipients=len(set(e[0] for e in episodes)),
            distinct_donors=len(set(e[1] for e in episodes)),
            accepted_left=sum(not e[2] for e in episodes),
            accepted_right=sum(e[2] for e in episodes),
            attempt_log_sha256=digest(folder / "joins.npz"),
            source_sha256=token,
        ),
    )
    print(read(folder / "acquisition.json"), flush=True)


def mixture(dist, lineage, ratio):
    """Exact simplex minimizer of squared displacement plus ratio^2 times lineage concentration."""
    unique = np.ones(dist.shape, bool)
    for j in range(1, dist.shape[1]):
        unique[:, j] = (lineage[:, :j] != lineage[:, j, None]).all(axis=1)
    if ratio == 0:
        w = np.zeros_like(dist)
        w[:, 0] = 1
        return w
    d = np.where(unique, dist, 0.0)
    s1, s2 = np.cumsum(d, axis=1), np.cumsum(d * d, axis=1)
    active = unique & (dist * s1 < ratio * ratio + s2)
    i = np.max(np.where(active, np.arange(dist.shape[1]), 0), axis=1)
    row = np.arange(len(i))
    slope = s1[row, i] / (ratio * ratio + s2[row, i])
    raw = np.where(active, np.maximum(0.0, 1.0 - slope[:, None] * dist), 0.0)
    return raw / raw.sum(axis=1, keepdims=True)


def probe_losses(data, ids, model):
    # Matched-noise pilot denoising losses, computed once per episode from its native trajectory.
    result = []
    for lo in range(0, len(ids), 256):
        batch = ids[lo : lo + 256]
        loss = np.zeros(len(batch))
        for fraction in (0.15, 0.4, 0.65, 0.9):
            ix = data["ends"][batch] + (data["duration"][batch] * fraction).astype(int)
            frames = ix[:, None] + np.arange(model.chunk)
            valid = frames < data["ends"][batch + 1, None]
            act = data["actions"][np.minimum(frames, data["ends"][batch + 1, None] - 1)]
            with torch.no_grad(), torch.random.fork_rng():
                torch.manual_seed(10327)
                # Match diffusion corruption for every probe in this time stratum.
                losses = []
                for level in (1, 4, 7):
                    cond = model.encode(data["obs"][ix], data["episode_start"][batch])
                    truth = torch.as_tensor(act.reshape(-1, model.dim))
                    noise = torch.randn(1, model.dim).expand_as(truth)
                    step = torch.full((len(batch),), level)
                    noisy = model.signal[step, None] * truth + model.noise[step, None] * noise
                    pred = model.clean(cond, noisy, step)
                    mask = torch.from_numpy(np.repeat(valid, model.action_dim, axis=1))
                    losses.append((((pred - truth) ** 2 * mask).sum(1) / mask.sum(1)).numpy())
                loss += np.mean(losses, axis=0) / 4
        result.extend(loss)
    return np.array(result)


def weights(data, groups, seed):
    rng = np.random.default_rng(seed)
    xy, side = data["xy"], data["side"]
    # This evaluation uses the historical atlas deployment measure for episode weights.
    # The proposal and decision routines never receive these band coordinates.
    coords = np.column_stack(((np.abs(xy[:, 0]) - 0.32) / 0.63, (xy[:, 1] + 0.93) / 1.86))
    torch.manual_seed(633023)
    probe = DiffusionPolicy(hidden=128, obs_dim=33, start_dim=30).eval()
    totals = np.zeros(len(side))
    report = []
    for positive in (False, True):
        for is_right in (False, True):
            ii = np.flatnonzero(((xy[:, 0] > 0) == positive) & (side == is_right))
            if not len(ii):
                continue
            tree = cKDTree(coords[ii])
            # Select the ratio by held-lineage prediction of a fixed probe actor's loss.
            cal = rng.choice(ii, min(4096, len(ii)), replace=False)
            gids = np.unique(groups[cal])
            rng.shuffle(gids)
            ratios = np.array([0.0, 0.25, 1.0, 4.0, 16.0]) / np.sqrt(len(ii))
            errors = np.zeros(len(ratios))
            tested = 0
            values = probe_losses(data, cal, probe)
            for held in np.array_split(gids, 4):
                test = np.isin(groups[cal], held)
                tr = np.flatnonzero(~test)
                if not len(tr) or not test.any():
                    continue
                k = min(12, len(tr))
                dist, nn = cKDTree(coords[cal[tr]]).query(
                    coords[cal[test]], k=list(range(1, k + 1))
                )
                candidates = tr[nn]
                # Compare dimensionless ratios at the density of the calibration set.
                scale = np.sqrt(len(ii) / len(tr))
                for v, ratio in enumerate(ratios):
                    w = mixture(dist, groups[cal[candidates]], ratio * scale)
                    errors[v] += np.square((w * values[candidates]).sum(1) - values[test]).sum()
                tested += int(test.sum())
            ratio = ratios[errors.argmin()] if tested else 0.0
            # Scrambled Sobol integration over the same uniform deployment anchors as Voronoi BC.
            power = max(17, int(np.ceil(np.log2(len(ii)))) + 2)
            anchors = qmc.Sobol(
                2, scramble=True, seed=seed + 2 * int(positive) + int(is_right)
            ).random_base2(power)
            for lo in range(0, len(anchors), 8192):
                dist, nn = tree.query(
                    anchors[lo : lo + 8192], k=list(range(1, min(12, len(ii)) + 1))
                )
                chosen = ii[nn]
                w = mixture(dist, groups[chosen], ratio)
                np.add.at(totals, chosen.ravel(), w.ravel() / len(anchors))
            report.append(
                dict(
                    positive=positive,
                    right=is_right,
                    episodes=len(ii),
                    ratio=float(ratio),
                    anchors=len(anchors),
                    validation_episodes=tested,
                    errors=errors.tolist(),
                )
            )
    totals /= totals.sum()
    return totals, report


def execute_fit(case, arm=PRIMARY_ARM):
    if arm not in ARMS:
        raise ValueError(f"Unknown learned-focus training arm {arm!r}")
    expert, n = CASES[case]
    folder = ROOT / "learned-focus" / f"e{expert:02d}"
    cache = folder / ("augmented" if arm.startswith("splice") else "original")
    data = bank(cache)
    spec = folder / arm
    name = f"expert-{expert:02d}"
    dest = spec / "banks" / name
    if arm == "splice-nearest":
        w, detail = balance(data["xy"], data["side"], condition_on_support=True)
    else:
        groups = (
            np.load(cache / "lineage.npy") if (cache / "lineage.npy").exists() else np.arange(n)
        )
        w, detail = weights(data, groups, 60931)
    assert np.isfinite(w).all() and w.min() >= 0 and np.isclose(w.sum(), 1)
    write_npz(dest / "view.npz", ids=np.arange(len(w)), episode_weight=w)
    record(
        dest / "ready.json",
        dict(view_sha256=digest(dest / "view.npz"), cache_id=read(cache / "ready.json")["bank"]),
    )
    record(spec / "weights.json", dict(groups=detail, ess=float(1 / (w @ w))))
    train(spec, cache, name, 0, 200000, time_sampling="learned")


def evaluate(case, arm):
    expert, n = CASES[case]
    spec = ROOT / "learned-focus" / f"e{expert:02d}" / arm
    path = spec / "fits" / f"expert-{expert:02d}-nearest-s0" / "ema-200000.pt"
    assert digest(path) == read(path.with_suffix(".json"))["sha256"]
    model = load_policy(path)
    _, starts = panels()
    repeats = 256
    baseline = ROOT.parent / (
        "atlas-fair-bc-20261207a" if n == 1000000 else "atlas-fair-n10000-20261207a"
    )
    directory = baseline / "evaluation" / f"expert-{expert:02d}" / "ema"
    with ZipFile(directory / "repeated.zip") as archive:
        np.testing.assert_array_equal(load(archive, "starts"), starts)
        old = load(archive, "outcomes")
    result = np.empty_like(old)
    for lo in range(0, result.size, 512):
        at = np.arange(lo, min(lo + 512, result.size))
        result.flat[at] = rollout(model, starts[at // repeats], lo, noise_seed=871334)[0]
    assert result.shape == (512, 256)
    write_npz(spec / "heldout.npz", starts=starts, outcomes=result, control=old)

    def metrics(o):
        levels = summarize(o, starts, np.full(len(starts), 0.5))
        hit = np.mean([availability((o == j).sum(1), repeats, 4) for j in (0, 1)], axis=0)
        return dict(
            rms_pp=levels["fair_rms_pp"],
            clearance=levels["success"],
            J4=float(hit.mean()),
            B4=levels["B_available_4"],
            C4=levels["C_available_4"],
            J2=(levels["B_available_2"] + levels["C_available_2"]) / 2,
        ), hit

    new, x = metrics(result)
    control, y = metrics(old)
    reference = read(directory / "results.json")["repeated"]
    assert np.isclose(control["J4"], reference["J4"]) and np.isclose(
        control["rms_pp"], reference["fair_rms_pp"]
    )
    rng = np.random.default_rng(72142)
    diff = 100 * (x - y)
    ci = np.quantile(diff[rng.integers(0, len(x), (5000, len(x)))].mean(1), [0.025, 0.975])
    record(
        spec / "result.json",
        dict(
            expert=expert,
            episodes=n,
            arm=arm,
            trained=new,
            baseline=control,
            delta_J4_pp=float(diff.mean()),
            ci95_pp=ci.tolist(),
            policy_sha256=digest(path),
            independent_starts=512,
            repeats=256,
            updates=200000,
            seed=0,
        ),
    )
    print(read(spec / "result.json"), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train and evaluate learned-focus handoff BC.")
    parser.add_argument("stage", choices=("prepare", "fit", "eval"))
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument(
        "index", type=int, nargs="?", help="numbered stage job in the trial manifest"
    )
    target.add_argument(
        "--expert", type=int, choices=dict(CASES), help="run the project's full method"
    )
    args = parser.parse_args(argv)
    if args.expert is not None:
        case = list(dict(CASES)).index(args.expert)
        arm = PRIMARY_ARM
    else:
        limit = len(CASES) if args.stage == "prepare" else len(CASES) * len(ARMS)
        if not 0 <= args.index < limit:
            parser.error(f"{args.stage} index must be between 0 and {limit - 1}")
        case = args.index if args.stage == "prepare" else args.index // len(ARMS)
        arm = ARMS[args.index % len(ARMS)]
    torch.set_num_threads(1)
    if args.stage == "prepare":
        prepare(case)
    else:
        (execute_fit if args.stage == "fit" else evaluate)(case, arm)


if __name__ == "__main__":
    main()
