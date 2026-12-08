"""One causal intervention per episode, paired motor noise and executed successors."""

import sys

import numpy as np
import torch

from plunger_bc.files import digest, read, record
from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene
from plunger_bc.policy import load_policy
from studies.atlas_bc.study import uniform
from studies.atlas_bc.verified_trial import write_npz
from studies.claw_confirm.protocol import OUT, SOURCE, adaptation
from studies.claw_round.acquire import decision_rule
from studies.claw_round.common import critic
from studies.handoff_steering.learned_comparison import measure_successors
from studies.handoff_steering.rollouts import can_steer
from studies.policy_adaptation.evaluation import steering_assets

# All history-based timing rules may inspect the first 12 chunk boundaries.
# The supplied environment gate is retained at its native time as a separate reference.
SCAN = 12
THRESHOLDS = {"critic": (0.01, 0.04, 0.08, 0.16, 0.32), "decision": (0.02, 0.1, 0.3, 0.7, 1.5)}


def row_draw(actor, encoded, rows, noise, tick, candidate):
    key = noise * 100000000 + tick * 1000000 + candidate * 100000
    generators = [torch.Generator().manual_seed(key + int(row)) for row in rows]
    return actor.sample(encoded, generator=generators).numpy()


@torch.inference_mode()
def batch(
    actor, successors, predict, decision, xy, ids, noise, task, rule, threshold, random_ticks
):
    envs = [MirroredPlungerEnv(render_mode=None) for _ in xy]
    obs = np.stack(
        [e.reset(options={"scene": MirroredScene(*v)})[0] for e, v in zip(envs, xy, strict=True)]
    )
    initial_obs = obs.copy()
    starts = np.stack([e.descriptor() for e in envs])
    n = len(xy)
    live = np.ones(n, bool)
    fired = np.full(n, -1)
    inspected = np.zeros(n, int)
    critic_evals = np.zeros(n, int)
    decision_evals = np.zeros(n, int)
    draws = np.zeros(n, int)
    max_gain = np.zeros(n)
    previous = np.zeros((n, 4, 2), np.float32)
    target = (xy[:, 0] < 0).astype(int) ^ task
    for tick in range(MirroredPlungerEnv.max_steps // 4):
        rows = np.flatnonzero(live)
        if not len(rows):
            break
        enc = actor.encode(obs[rows], starts[rows])
        actions = row_draw(actor, enc, ids[rows], noise, tick, 0)
        draws[rows] += 1
        possible = fired[rows] < 0
        if rule == "ordinary":
            possible[:] = False
        elif rule == "pickup":
            possible &= [can_steer(envs[i]) for i in rows]
        elif rule == "random":
            possible &= random_ticks[rows] == tick
        else:
            possible &= tick < SCAN
        pick = np.flatnonzero(possible)
        if len(pick):
            idx = rows[pick]
            cs = np.stack(
                [actions[pick]]
                + [row_draw(actor, enc[pick], ids[idx], noise, tick, j) for j in range(1, 4)],
                1,
            )
            inspected[idx] += 1
            draws[idx] += 3
            hist = np.column_stack(
                (
                    starts[idx],
                    obs[idx],
                    previous[idx, -1],
                    np.full(len(idx), 4 * tick / MirroredPlungerEnv.max_steps),
                )
            )
            if rule == "decision":
                context = np.column_stack(
                    (initial_obs[idx], obs[idx], previous[idx].reshape(len(idx), 8))
                )
                ds = decision(context, cs, np.eye(2)[target[idx]])
                decision_evals[idx] += 4
                gain = ds.max(1) - ds.mean(1)
                use = gain >= threshold
            else:
                use = np.ones(len(idx), bool)
            if rule == "critic":
                q = predict(hist, cs)[np.arange(len(idx)), :, target[idx]]
                critic_evals[idx] += 4
                gain = q.max(1) - q.mean(1)
                use = gain >= threshold
            if rule in ("decision", "critic"):
                max_gain[idx] = np.maximum(max_gain[idx], gain)
            ii = np.flatnonzero(use)
            if len(ii):
                chosen = idx[ii]
                if rule == "critic":
                    ranked = q[ii]
                else:
                    ranked = predict(hist[ii], cs[ii])[np.arange(len(ii)), :, target[chosen]]
                    critic_evals[chosen] += 4
                actions[pick[ii]] = cs[ii, ranked.argmax(1)]
                fired[chosen] = tick
        for j, i in enumerate(rows):
            for action in actions[j]:
                obs[i], _, done, _, _ = envs[i].step(action)
                if done:
                    live[i] = False
                    break
        previous[rows] = actions
    assert not live.any()
    ending = np.array([int(e.red_clear_side() == "right") if e.success() else -1 for e in envs])
    steps = np.array([e.steps for e in envs])
    succ, _ = measure_successors(envs, successors, (task,))
    for e in envs:
        e.close()
    return dict(
        starts=xy,
        ending=ending,
        requested=target,
        delivered=succ[:, task],
        tick=fired,
        inspected=inspected,
        critic_candidates=critic_evals,
        decision_candidates=decision_evals,
        motor_draws=draws,
        steps=steps,
        max_gain=max_gain,
    )


def panel(
    actor, successors, predict, decision, xy, noise, task, rule, threshold=0.0, random_ticks=None
):
    ids = np.arange(len(xy))
    if random_ticks is None:
        random_ticks = np.full(len(ids), -1)
    parts = [
        batch(
            actor,
            successors,
            predict,
            decision,
            xy[i : i + 64],
            ids[i : i + 64],
            noise,
            task,
            rule,
            threshold,
            random_ticks[i : i + 64],
        )
        for i in range(0, len(xy), 64)
    ]
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def metrics(p):
    return dict(
        delivery=float(p["delivered"].mean()),
        compatible=float((p["ending"] == p["requested"]).mean()),
        intervention=float((p["tick"] >= 0).mean()),
        motor_draws=float(p["motor_draws"].mean()),
        critic_candidates=float(p["critic_candidates"].mean()),
        decision_candidates=float(p["decision_candidates"].mean()),
    )


def run(stage, seed, name):
    folder = OUT / f"timing/s{seed}/{name}"
    ap = adaptation(seed, name)
    actor = load_policy(ap)
    _, successors = steering_assets(SOURCE)
    predict, chash = critic(seed)
    decision = decision_rule(seed)
    if stage == "calibrate":
        xy = np.repeat(uniform(48, 2930111), 2, axis=0)
        scores = {}
        selected = {}
        native = panel(actor, successors, predict, decision, xy, 2930222, 0, "ordinary")
        for rule, thresholds in THRESHOLDS.items():
            rows = []
            for t in thresholds:
                arms = [
                    panel(actor, successors, predict, decision, xy, 2930222, j, rule, t)
                    for j in range(2)
                ]
                rows.append(
                    dict(
                        threshold=t,
                        delivery=float(np.mean([r["delivered"].mean() for r in arms])),
                        cost=float(np.mean([r["motor_draws"].mean() for r in arms])),
                    )
                )
            best = max(rows, key=lambda r: (r["delivery"], -r["cost"]))
            scores[rule] = rows
            selected[rule] = best["threshold"]
        record(
            folder / "validation.json",
            dict(
                actor=digest(ap),
                critic=chash,
                selected=selected,
                scores=scores,
                random_lengths=np.minimum((native["steps"] + 3) // 4, SCAN).tolist(),
            ),
        )
    elif stage == "test":
        spec = read(folder / "validation.json")
        assert spec["actor"] == digest(ap) and spec["critic"] == chash
        xy = np.repeat(uniform(128, 2940111), 4, axis=0)
        rng = np.random.default_rng(2940333)
        random_ticks = rng.integers(rng.choice(spec["random_lengths"], len(xy)))
        out = {}
        for rule in ("ordinary", "random", "decision", "critic", "pickup"):
            for j in range(2):
                p = panel(
                    actor,
                    successors,
                    predict,
                    decision,
                    xy,
                    2940222,
                    j,
                    rule,
                    spec["selected"].get(rule, 0),
                    random_ticks,
                )
                key = f"{rule}-{'BC'[j]}"
                write_npz(folder / (key + ".npz"), **p)
                out[key] = metrics(p)
        record(
            folder / "result.json",
            dict(
                actor=digest(ap),
                critic=chash,
                metrics=out,
                scan_limit=SCAN,
                thresholds=spec["selected"],
            ),
        )
    else:
        raise ValueError(stage)


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(sys.argv[1], int(sys.argv[2]), sys.argv[3])
