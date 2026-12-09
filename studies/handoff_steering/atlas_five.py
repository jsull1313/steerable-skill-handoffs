"""Train and evaluate four-chunk steerers for frozen atlas diffusion actors locally."""

import argparse
from pathlib import Path

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import load_policy
from plunger_bc.successors import DeliveryPolicy
from studies.atlas_bc.experts import DESIGNS
from studies.handoff_steering.direct import ChunkScorer
from studies.handoff_steering.expert_checkpoints import STEPS, classifier_metrics, state, write_rows
from studies.handoff_steering.learned_comparison import (
    HASHES,
    TASKS,
    WEIGHTS,
    fit,
    load_data,
    run_panel,
    save_data,
)
from studies.handoff_steering.rollouts import sample_scenes

POLICIES = {
    1: "Fair expert",
    2: "90% right",
    17: "99% right",
    3: "90% B-compatible",
    4: "B specialist",
}
ATLAS = Path("outputs/atlas-native-bc-20261207a")
ROOT = Path("outputs/atlas-five-steering-1152-1m-local")
SPATIAL_POLICIES = {idx: DESIGNS[idx][0] for idx in (5, 13, 19, 20, 21)}
SPATIAL_ROOT = Path("outputs/atlas-spatial-steering-1152-1m-local")
# Layout and diffusion noise seeds are separate, shared across actors and methods.
PANELS = {
    "labeled": (1024, 883101, 883201),
    "extra": (2048, 883102, 883202),
    "curve": (384, 883103, 883203),
    "final": (1024, 883104, 883204),
}
BUDGETS = (16, 64, 256, 1024)


def load_frozen(idx):
    path = ATLAS / "fits" / f"expert-{idx:02d}-w1152" / "u1000000.pt"
    spec = read(path.with_suffix(".json"))
    assert (spec["expert"], spec["width"], spec["updates"], spec["sha256"]) == (
        idx,
        1152,
        1_000_000,
        digest(path),
    )
    actor = load_policy(path)
    assert (actor.cfg["hidden"], actor.obs_dim, actor.start_dim, actor.chunk) == (1152, 33, 30, 4)
    paths = [WEIGHTS / f"skill-{t}.zip" for t in TASKS]
    assert tuple(map(digest, paths)) == HASHES[1:]
    successors = [DeliveryPolicy(p) for p in paths]
    assert tuple(s.task for s in successors) == TASKS
    return actor, successors, spec["sha256"]


def prepare(idx, out, actor, successors):
    for name, (n, layout_seed, noise_seed) in PANELS.items():
        path = out / f"{name}.npz"
        if path.exists():
            continue
        starts = sample_scenes(n, layout_seed)
        collect = name in ("labeled", "extra")
        data = run_panel(
            actor,
            successors,
            starts,
            noise_seed,
            collect=collect,
            tasks=() if name == "extra" else (0, 1),
        )
        if collect:
            np.testing.assert_array_equal(np.bincount(data["episode"]), (data["a_steps"] + 3) // 4)
        if name == "extra":
            del data["delivered"], data["successor_steps"]
        else:
            assert not data["delivered"][data["ending"] < 0].any()
        save_data(path, **data)
        print(f"actor {idx:02d} collected {name} ({n} layouts)", flush=True)


def classifier_panels(own, fair):
    clear = own["ending"] >= 0
    # Match all four physical groups on a common bank of real fair-actor endpoints.
    groups = [
        np.flatnonzero(((fair["starts"][:, 0] > 0) == sign) & (fair["ending"] == side))
        for sign in (False, True)
        for side in (0, 1)
    ]
    n = min(map(len, groups))
    assert n > 0
    rng = np.random.default_rng(883333)
    balanced = np.concatenate([rng.choice(g, n, replace=False) for g in groups])
    return {
        "own": (torch.from_numpy(own["endpoint"][clear]), own["delivered"][clear]),
        "balanced": (torch.from_numpy(fair["endpoint"][balanced]), fair["delivered"][balanced]),
    }


def train(idx, out):
    train_bank, extra, test = [
        load_data(out / f"{name}.npz") for name in ("labeled", "extra", "curve")
    ]
    panels = classifier_panels(test, load_data(ROOT / "actor-01" / "curve.npz"))
    for n in BUDGETS:
        fit_budget(idx, out, train_bank, extra, panels, n)


def fit_budget(idx, out, train_bank, extra, panels, n, *, steerer_seed=731, classifier_seed=732):
    ckpt = out / f"n{n}-models.pt"
    dest = out / f"n{n}-classifier.csv"
    if ckpt.exists() and dest.exists():
        return
    steps = STEPS if n == 1024 else (650,)
    rows = []
    bundle = {name: {} for name in ("classifier", "direct", "assisted")}

    def log_classifier(step, model):
        bundle["classifier"][step] = state(model)
        for name, panel in panels.items():
            stats, _ = classifier_metrics(model, panel)
            rows.append(dict(actor=idx, labels=n, panel=name, updates=step, **stats))

    eligible = train_bank["ending"][:n] >= 0
    classifier = fit(
        train_bank["endpoint"][:n][eligible],
        train_bank["delivered"][:n][eligible],
        classifier_seed,
        checkpoints=steps,
        on_checkpoint=log_classifier,
    )
    with torch.inference_mode():
        predicted = classifier(torch.from_numpy(extra["endpoint"])).sigmoid().numpy()
    predicted[extra["ending"] < 0] = 0
    for name, data, y in (
        ("direct", train_bank, train_bank["delivered"][:n]),
        ("assisted", extra, predicted),
    ):
        ids = data["episode"]
        selected = ids < len(y)
        ids = ids[selected]
        weights = torch.tensor(1 / np.bincount(ids)[ids], dtype=torch.float32)
        fit(
            data["x"][selected],
            y[ids],
            steerer_seed,
            weights,
            checkpoints=steps,
            on_checkpoint=lambda step, model, key=name: bundle[key].update({step: state(model)}),
        )
    atomic(ckpt, lambda f, payload=bundle: torch.save(payload, f))
    write_rows(dest, rows)
    print(f"actor {idx:02d} fitted both steerers and classifier with {n} labels", flush=True)


def restore(weights):
    model = ChunkScorer(torch.zeros(1, len(weights["center"])))
    model.load_state_dict(weights)
    return model.eval()


def evaluate(idx, out, actor, successors, *, budgets=(1024, 16, 64, 256)):
    for n in budgets:
        bundle = torch.load(out / f"n{n}-models.pt", weights_only=True, map_location="cpu")
        for panel in ("curve", "final") if n == 1024 else ("curve",):
            count, layout_seed, noise_seed = PANELS[panel]
            starts = sample_scenes(count, layout_seed)
            for step in STEPS if panel == "curve" and n == 1024 else (650,):
                for method in ("direct", "assisted"):
                    target = out / "trials" / f"{panel}-n{n}-{method}-u{step}.npz"
                    if target.exists():
                        continue
                    model = restore(bundle[method][step])
                    deliveries, endings, draws = [], [], []
                    for task in range(2):
                        trial = run_panel(
                            actor,
                            successors,
                            starts,
                            noise_seed,
                            task=task,
                            k=4,
                            mode="every",
                            scorer=model,
                            tasks=(task,),
                        )
                        np.testing.assert_array_equal(
                            trial["motor_draws"], 4 * ((trial["a_steps"] + 3) // 4)
                        )
                        deliveries.append(trial["delivered"][:, task])
                        endings.append(trial["ending"])
                        draws.append(trial["motor_draws"])
                    save_data(
                        target,
                        starts=starts,
                        delivered=np.array(deliveries).T,
                        ending=np.array(endings).T,
                        candidate_draws=np.array(draws).T,
                    )
                print(
                    f"actor {idx:02d} evaluated {panel} with {n} labels at update {step}",
                    flush=True,
                )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate"))
    parser.add_argument("actor", type=int, choices=POLICIES.keys() | SPATIAL_POLICIES.keys())
    args = parser.parse_args()
    torch.set_num_threads(1)
    root = SPATIAL_ROOT if args.actor in SPATIAL_POLICIES else ROOT
    out = root / f"actor-{args.actor:02d}"
    out.mkdir(exist_ok=True, parents=True)
    actor, successors, sha = load_frozen(args.actor)
    layouts = [set(map(tuple, sample_scenes(n, seed))) for n, seed, _ in PANELS.values()]
    assert sum(map(len, layouts)) == len(set.union(*layouts))
    if args.stage == "prepare":
        prepare(args.actor, out, actor, successors)
        record(
            out / "sources.json",
            dict(
                actor=args.actor,
                actor_sha256=sha,
                successor_sha256=HASHES[1:],
                width=1152,
                updates=1000000,
                panels=PANELS,
                chunk_size=4,
                candidates=4,
                steerer_seed=731,
                classifier_seed=732,
                checkpoints=STEPS,
                budgets=BUDGETS,
            ),
        )
    elif args.stage == "train":
        train(args.actor, out)
    else:
        evaluate(args.actor, out, actor, successors)


if __name__ == "__main__":
    main()
