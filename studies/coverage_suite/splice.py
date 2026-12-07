"""Generate missing-side demonstrations by replaying masked expert actions in Gym."""

import numpy as np
from anchors import episode_ids, load_predictors, observe, score_episodes
from design import SCENES, atomic, digest, record
from fit_imbalance import get_indices
from learning import open_data
from suite import FOCUS, counts

from plunger_bc.environment import PlungerEnv

ATTEMPTS = 8
SPLICE = "per-start-decision-focused-splice"
LEDGER = np.dtype(
    [
        ("cell", "i4"),
        ("target_right", "?"),
        ("attempt", "i2"),
        ("recipient_id", "i8"),
        ("donor_id", "i8"),
        ("recipient_cut", "i4"),
        ("donor_cut", "i4"),
        ("distance", "f8"),
        ("realized", "U20"),
        ("prefix_steps", "i4"),
        ("donor_steps", "i4"),
        ("accepted_episode", "i4"),
    ]
)


def eligible(rows):
    return [r for r in rows if r["recipe"] == FOCUS and int(r["left_only"]) + int(r["right_only"])]


def target_masks(nr, total):
    missing = (nr == 0) | (nr == total)
    reserve = np.zeros(len(nr), bool)
    if missing.all():
        # Leave genuinely untreated neighbors in the four wholly one-sided banks.
        for side in (0, 1):
            cells = np.flatnonzero((nr == 0) == bool(side))
            rng = np.random.default_rng([813769, side])
            reserve[rng.choice(cells, size=len(cells) // 4, replace=False)] = True
    return missing & ~reserve, reserve


def physical_features(obs):
    """Dimensionless handoff features. Categorical coordinates encode mismatch penalties."""
    height = PlungerEnv.ceiling - PlungerEnv.table_y
    width = PlungerEnv.width
    red_center = obs[:, 1] + obs[:, 3] / 2
    purple_center = obs[:, 5] + obs[:, 7] / 2
    target_center = (obs[:, 13] + obs[:, 14]) / 2
    return np.column_stack(
        (
            (obs[:, 0] - red_center) * 1.6 / width,
            (red_center - target_center) * 1.6 / width,
            (purple_center - target_center) * 1.6 / width,
            obs[:, 2] * 1.6 / height,
            obs[:, 18] / height,
            obs[:, 25] / height,
            obs[:, 24],
            obs[:, 9],
            obs[:, 19:22] / np.sqrt(2),
            np.column_stack((1 - obs[:, 22:24].sum(1), obs[:, 22:24])) / np.sqrt(2),
        )
    )


def archived_rows(cells, side, reps, nr, total, indices):
    local_nr = nr[cells]
    available = np.where(side, local_nr, total - local_nr)
    if not np.all((reps >= 0) & (reps < available)):
        raise ValueError("Requested trajectory is outside the masked bank")
    slots = reps + side * (total - local_nr)
    return episode_ids(cells, slots, local_nr, total), indices[cells, slots]


def donor_panel(data, indices, nr, total, side, attempt):
    available = nr if side else total - nr
    cells = np.flatnonzero(available)
    if not len(cells):
        raise ValueError("No recorded donor for the requested side anywhere in this bank")
    rng = np.random.default_rng([803723, int(side), attempt])
    reps = rng.integers(available[cells])
    episodes, frames = archived_rows(cells, side, reps, nr, total, indices)
    return episodes, frames, physical_features(observe(data, frames))


def replay(env, scene, prefix, suffix, handoff):
    """Return realized outcome and pre-action observations in the recipient simulator."""
    obs, _ = env.reset(options={"scene": scene})
    history = []
    for action in prefix:
        history.append(obs)
        obs, _, done, trunc, info = env.step(action)
        if done or trunc:
            result = env.red_clear_side() if info["success"] else "horizon"
            return result, np.asarray(history), obs, len(history), 0
    if not np.allclose(obs, handoff, rtol=0, atol=1e-6):
        return "prefix-mismatch", np.asarray(history), obs, len(history), 0
    result = "suffix-exhausted"
    for action in suffix:
        history.append(obs)
        obs, _, done, trunc, info = env.step(action)
        if done or trunc:
            result = env.red_clear_side() if info["success"] else "horizon"
            break
    return result, np.asarray(history), obs, len(prefix), len(history) - len(prefix)


def path_for(root, bank):
    return root / "splices" / bank / "replays.npz"


def generate(data, indices, nr, total, scenes, attempts=ATTEMPTS):
    targets, reserved = target_masks(nr, total)
    cells = np.flatnonzero(targets)
    if not len(cells):
        raise ValueError("No missing-side target in bank")
    desired = nr[cells] == 0
    rec_reps = np.array(
        [
            np.random.default_rng([56981, int(c)]).choice(total, attempts, replace=False)
            for c in cells
        ]
    )
    ledger = np.empty(len(cells) * attempts, LEDGER)
    observations, actions, terminals, labels, accepted_cells = [], [], [], [], []
    ends = data["ends"]
    with PlungerEnv() as env:
        for attempt in range(attempts):
            recipients, cuts = archived_rows(
                cells, ~desired, rec_reps[:, attempt], nr, total, indices
            )
            snap = observe(data, cuts)
            features = physical_features(snap)
            for side in np.unique(desired):
                de, df, donors = donor_panel(data, indices, nr, total, side, attempt)
                for k in np.flatnonzero(desired == side):
                    gap = donors - features[k]
                    squared = np.einsum("ij,ij->i", gap, gap)
                    best = squared.argmin()  # sorted donor cells break exact ties by episode ID
                    ep, donor = recipients[k], de[best]
                    prefix = data["actions"][ends[ep] : cuts[k]]
                    suffix = data["actions"][df[best] : ends[donor + 1]]
                    result, obs, terminal, used_p, used_s = replay(
                        env, scenes[cells[k]], prefix, suffix, snap[k]
                    )
                    accepted = -1
                    if result == ("right" if side else "left") and used_s:
                        accepted = len(actions)
                        observations.append(obs)
                        terminals.append(terminal)
                        actions.append(np.concatenate((prefix, suffix[:used_s])))
                        labels.append(side)
                        accepted_cells.append(cells[k])
                    ledger[k * attempts + attempt] = (
                        cells[k],
                        side,
                        attempt,
                        ep,
                        donor,
                        len(prefix),
                        df[best] - ends[donor],
                        np.sqrt(squared[best]),
                        result,
                        used_p,
                        used_s,
                        accepted,
                    )
    return dict(
        ledger=ledger,
        targets=targets,
        reserved=reserved,
        cells=np.asarray(accepted_cells, dtype=np.int32),
        right=np.asarray(labels, bool),
        ends=np.r_[0, np.cumsum([len(a) for a in actions], dtype=np.int64)],
        obs=np.concatenate(observations) if observations else np.empty((0, 26), np.float32),
        actions=np.concatenate(actions) if actions else np.empty((0, 2), np.float32),
        terminal_obs=np.asarray(terminals, np.float32).reshape(-1, 26),
    )


def generate_bank(root, row, cache):
    bank = row["bank"]
    nr, total = counts(root, bank)
    data = open_data(cache)
    indices, _ = get_indices(root, nr, data["ends"], total, bank)
    result = generate(data, indices, nr, total, SCENES)
    focused = np.full(len(result["cells"]), -1, np.int64)
    for fold in (0, 1):
        index_path = root / "indices" / f"anchors-{bank}-{fold}.npz"
        heads = load_predictors(index_path.with_suffix(".pt"))
        with np.load(index_path) as part:
            episodes = np.flatnonzero(np.isin(result["cells"], part["cells"]))
        for j in range(0, len(episodes), 256):
            group = episodes[j : j + 256]
            focused[group], _ = score_episodes(result, group, result["right"][group], *heads)
    if np.any(focused < result["ends"][:-1]) or np.any(focused + 4 > result["ends"][1:]):
        raise ValueError("Invalid decision chunk in verified replay")
    path = path_for(root, bank)
    atomic(path, lambda f: np.savez_compressed(f, **result, focus=focused))
    outcomes, n = np.unique(result["ledger"]["realized"], return_counts=True)
    record(
        path.with_suffix(".json"),
        dict(
            bank=bank,
            attempts=len(result["ledger"]),
            targets=int(result["targets"].sum()),
            reserved=int(result["reserved"].sum()),
            accepted=len(focused),
            augmented_starts=len(np.unique(result["cells"])),
            outcomes=dict(zip(outcomes, map(int, n), strict=True)),
            sha256=digest(path),
        ),
    )
