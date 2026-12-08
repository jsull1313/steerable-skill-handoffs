"""Validation-locked adaptive and budget-matched controls on executed B/C deliveries."""

import sys

import numpy as np
import torch
from torch import nn

from plunger_bc.files import digest, read, record
from plunger_bc.policy import load_policy
from studies.atlas_bc.study import uniform
from studies.atlas_bc.verified_trial import write_npz
from studies.claw_confirm.protocol import verified
from studies.claw_paired.motor import MAX_POOL, SCAN, metrics, panel
from studies.claw_paired.replicate import LAST, bank
from studies.claw_round.common import OUT, SOURCE
from studies.policy_adaptation.evaluation import steering_assets

GROUPS = {"early": tuple(range(6)), "late": tuple(range(6, SCAN)), "gates": ("pickup", "yoked")}
# Every split gets independent layouts, diffusion noise and control randomization.
PANELS = {
    "validation": (64, 2, 7342201, 7440001),
    "test": (128, 4, 7342202, 7440002),
    "latency": (16, 1, 7342203, 7440003),
    "warm": (2, 1, 7342204, 7440004),
}


def assets(name, seed, budget):
    actor_path = (
        LAST / f"reuse/s{seed}/continue/base/ema-25000.pt"
        if name == "continue"
        else bank("e04", seed, "diverse") / f"generic/fits/self-nearest-s{20 + seed}/ema-200000.pt"
    )
    actor = load_policy(verified(actor_path))
    cp = LAST / f"critics/s{seed}/p{budget}/mc/model.pt"
    info = read(cp.with_name("result.json"))
    assert info["method"] == "mc" and info["fraction"] == budget and info["seed"] == seed
    params = torch.load(cp, map_location="cpu", weights_only=True)
    mean, scale = params["mean"], params["scale"]
    net = nn.Sequential(
        nn.Linear(len(mean), 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 3)
    )
    net.load_state_dict(params["state"])
    net.eval()

    def predict(hist, chunks):
        n, k = chunks.shape[:2]
        f = np.column_stack((np.repeat(hist, k, axis=0), chunks.reshape(n * k, -1))).astype(
            np.float32
        )
        return net((torch.from_numpy(f) - mean) / scale).softmax(-1).numpy().reshape(n, k, 3)

    _, successors = steering_assets(SOURCE)
    provenance = dict(
        actor=str(actor_path),
        actor_hash=digest(actor_path),
        critic=str(cp),
        critic_hash=digest(cp),
        critic_training_steps=info["steps"],
    )
    return (actor, successors, predict), provenance


def run_panel(models, split, name, config, times=None):
    count, repeats, layout_seed, noise = PANELS[split]
    xy = np.repeat(uniform(count, layout_seed), repeats, axis=0)
    n = len(xy)
    rows, costs = [], []
    for task in (0, 1):
        rng = np.random.default_rng(layout_seed + 101 * (task + 1))
        # Sample with replacement, independent of the current start. The empirical pool
        # includes -1 (no intervention) and is separate for the two downstream requests.
        u = rng.uniform(size=n)
        if name == "yoked":
            ticks = rng.choice(times[task], size=n)
        else:
            ticks = np.full(n, int(name) if str(name).isdigit() else -1)
        sizes = np.where(u < config.get("p_high", 0), config.get("high", 4), config.get("low", 4))
        rule = name if name in ("adaptive", "pickup", "ordinary") else "schedule"
        p, t = panel(
            models,
            xy,
            noise,
            task,
            rule,
            config.get("threshold", 0),
            ticks,
            sizes,
            1 if split == "latency" else 64,
        )
        rows.append(p)
        costs.append(t)
    avg = {k: (a + metrics(rows[1])[k]) / 2 for k, a in metrics(rows[0]).items()}
    return avg, rows, costs


def tune(home, models, inputs):
    tested = []
    winners = {}
    for threshold in (0.01, 0.04, 0.08, 0.16, 0.32):
        result, rows, _ = run_panel(models, "validation", "adaptive", dict(threshold=threshold))
        tested.append(dict(threshold=threshold, **result))
        winners[threshold] = [p["tick"].tolist() for p in rows]
    chosen = max(tested, key=lambda v: (v["delivery"], -v["motor_draws"]))
    record(
        home / "tune.json",
        dict(inputs=inputs, chosen=chosen, ticks=winners[chosen["threshold"]], grid=tested),
    )
    print("locked adaptive", chosen, flush=True)


def match(models, name, spec):
    target = spec["chosen"]["motor_draws"]
    measurements = {}

    def check(k):
        k = int(np.clip(k, 1, MAX_POOL))
        if k not in measurements:
            measurements[k] = run_panel(models, "validation", name, dict(low=k), spec["ticks"])[0]
        return measurements[k]

    first = check(4)
    if first["fire_rate"] > 0:
        # The upfront price of each extra proposal is the gate reach probability.
        # Re-measure full episode lengths because selecting a chunk can also alter future cost.
        estimate = 4 + (target - first["motor_draws"]) / first["fire_rate"]
        lo, hi = (
            int(np.clip(k, 1, MAX_POOL)) for k in (np.floor(estimate) - 2, np.ceil(estimate) + 2)
        )
        check(lo)
        check(hi)
        if min(v["motor_draws"] for v in measurements.values()) > target:
            check(1)
        if max(v["motor_draws"] for v in measurements.values()) < target:
            check(MAX_POOL)
    ordered = sorted(measurements, key=lambda k: measurements[k]["motor_draws"])
    lower = [k for k in ordered if measurements[k]["motor_draws"] <= target]
    upper = [k for k in ordered if measurements[k]["motor_draws"] >= target]
    lo, hi = (lower[-1] if lower else ordered[0], upper[0] if upper else ordered[-1])
    a, b = measurements[lo], measurements[hi]
    p = (
        (target - a["motor_draws"]) / (b["motor_draws"] - a["motor_draws"])
        if b["motor_draws"] > a["motor_draws"]
        else 0.0
    )
    config = dict(low=lo, high=hi, p_high=float(p))
    expected = {k: v * (1 - p) + b[k] * p for k, v in a.items()}
    return dict(
        name=name,
        config=config,
        expected=expected,
        matched=bool(lower and upper),
        measurements=measurements,
    )


def control(home, models, inputs, group):
    spec = read(home / "tune.json")
    assert spec["inputs"] == inputs
    results = [match(models, str(name), spec) for name in GROUPS[group]]
    record(home / f"{group}.json", results)
    print([(r["name"], r["matched"], r["expected"]["delivery"]) for r in results], flush=True)


def test(home, models, inputs):
    spec = read(home / "tune.json")
    assert spec["inputs"] == inputs
    controls = [r for group in GROUPS for r in read(home / f"{group}.json")]
    target = spec["chosen"]["motor_draws"]
    gate = max(
        (r for r in controls if r["name"] != "yoked"),
        key=lambda r: (
            r["matched"],
            -abs(r["expected"]["motor_draws"] - target) if not r["matched"] else 0,
            r["expected"]["delivery"],
        ),
    )
    yoked = next(r for r in controls if r["name"] == "yoked")
    configs = {
        "ordinary": ("ordinary", {}),
        "adaptive": ("adaptive", dict(threshold=spec["chosen"]["threshold"])),
        "matched_fixed_or_pickup": (gate["name"], gate["config"]),
        "matched_yoked": ("yoked", yoked["config"]),
        "yoked_four": ("yoked", {}),
        "pickup_four": ("pickup", {}),
    }
    record(
        home / "locked.json",
        dict(
            inputs=inputs,
            configs=configs,
            adaptive_target=target,
            matched_control=gate,
            matched_yoked=yoked,
            panel_design=PANELS,
        ),
    )
    run_panel(models, "warm", "adaptive", configs["adaptive"][1])
    output = {}
    order = np.random.default_rng(437 + int(home.parent.name[1:]) + int(home.name[1:])).permutation(
        list(configs)
    )
    for label in order:
        name, cfg = configs[label]
        output[label] = {}
        for split in ("test", "latency"):
            _, rows, times = run_panel(models, split, name, cfg, spec["ticks"])
            for j, (p, t) in enumerate(zip(rows, times, strict=True)):
                task = "BC"[j]
                write_npz(home / split / f"{label}-{task}.npz", **p, wall_seconds=t)
                output[label][f"{split}_{task}"] = dict(
                    **metrics(p),
                    a_ms_per_episode=1000 * t[:, 0].sum() / len(p["tick"]),
                    end_to_end_ms_per_episode=1000 * t[:, 1].sum() / len(p["tick"]),
                )
    record(home / "result.json", dict(inputs=inputs, results=output))
    print(
        "B/C delivery",
        {k: [v["test_B"]["delivery"], v["test_C"]["delivery"]] for k, v in output.items()},
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    op, name, s, b, *args = sys.argv[1:]
    seed, budget = int(s), int(b)
    assert name in ("continue", "expert04") and seed in range(3) and budget in (25, 100)
    home = OUT / f"steering/{name}/s{seed}/p{budget}"
    models, inputs = assets(name, seed, budget)
    {"tune": tune, "control": control, "test": test}[op](home, models, inputs, *args)
