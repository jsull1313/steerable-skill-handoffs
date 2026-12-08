"""One-intervention handoffs with paired noise and explicit accounting of all draws."""

from time import perf_counter

import numpy as np
import torch

from plunger_bc.mirrored import MirroredPlungerEnv, MirroredScene
from studies.handoff_steering.learned_comparison import measure_successors
from studies.handoff_steering.rollouts import can_steer

SCAN = 12
MAX_POOL = 128


def draw(actor, encoded, ids, noise, tick, first, count):
    # Counter fields are disjoint for every scene, boundary and candidate in this study.
    assert tick < 256 and first + count <= MAX_POOL and np.max(ids) < 8192
    keys = ((noise * 256 + tick) * MAX_POOL + np.arange(first, first + count)) * 8192 + ids[:, None]
    generators = [torch.Generator().manual_seed(int(key)) for key in keys.ravel()]
    moves = actor.sample(encoded.repeat_interleave(count, 0), generator=generators)
    return moves.numpy().reshape(len(ids), count, actor.chunk, 2)


@torch.inference_mode()
def batch(actor, successors, predict, xy, ids, noise, task, rule, threshold, ticks, sizes):
    start_time = perf_counter()
    envs = [MirroredPlungerEnv(render_mode=None) for _ in xy]
    obs = np.stack(
        [e.reset(options={"scene": MirroredScene(*v)})[0] for e, v in zip(envs, xy, strict=True)]
    )
    starts = np.stack([e.descriptor() for e in envs])
    target = (xy[:, 0] < 0).astype(int) ^ task
    live = np.ones(len(xy), bool)
    fired = np.full(len(xy), -1)
    draws = np.zeros(len(xy), int)
    scores = np.zeros(len(xy), int)
    previous = np.zeros((len(xy), 2), np.float32)
    for tick in range(MirroredPlungerEnv.max_steps // actor.chunk):
        rows = np.flatnonzero(live)
        if not len(rows):
            break
        encoded = actor.encode(obs[rows], starts[rows])
        actions = draw(actor, encoded, ids[rows], noise, tick, 0, 1)[:, 0]
        draws[rows] += 1
        if rule == "adaptive":
            eligible = (fired[rows] < 0) & (tick < SCAN)
        elif rule == "pickup":
            eligible = (fired[rows] < 0) & np.array([can_steer(envs[i]) for i in rows])
        elif rule == "schedule":
            eligible = ticks[rows] == tick
        elif rule == "ordinary":
            eligible = np.zeros(len(rows), bool)
        else:
            raise ValueError(rule)
        for k in np.unique(sizes[rows[eligible]]):
            pick = np.flatnonzero(eligible & (sizes[rows] == k))
            ii = rows[pick]
            moves = actions[pick, None]
            if k > 1:
                extra = draw(actor, encoded[pick], ids[ii], noise, tick, 1, int(k) - 1)
                moves = np.concatenate((moves, extra), axis=1)
            history = np.column_stack(
                (
                    starts[ii],
                    obs[ii],
                    previous[ii],
                    np.full(len(ii), tick * actor.chunk / MirroredPlungerEnv.max_steps),
                )
            )
            q = predict(history, moves)[np.arange(len(ii)), :, target[ii]]
            draws[ii] += k - 1
            scores[ii] += k
            use = (
                q.max(1) - q.mean(1) >= threshold if rule == "adaptive" else np.ones(len(ii), bool)
            )
            actions[pick[use]] = moves[use, q[use].argmax(1)]
            fired[ii[use]] = tick
        for j, i in enumerate(rows):
            for action in actions[j]:
                obs[i], _, done, _, _ = envs[i].step(action)
                if done:
                    live[i] = False
                    break
        previous[rows] = actions[:, -1]
    assert not live.any()
    a_time = perf_counter() - start_time
    ending = np.array([int(e.red_clear_side() == "right") if e.success() else -1 for e in envs])
    delivered, _ = measure_successors(envs, successors, (task,))
    steps = np.array([e.steps for e in envs])
    for e in envs:
        e.close()
    elapsed = perf_counter() - start_time
    return dict(
        starts=xy,
        tick=fired,
        ending=ending,
        requested=target,
        delivered=delivered[:, task],
        motor_draws=draws,
        critic_candidates=scores,
        steps=steps,
    ), (a_time, elapsed)


def panel(assets, xy, noise, task, rule, threshold, ticks, sizes, batch_size):
    ids = np.arange(len(xy))
    parts, times = [], []
    for lo in range(0, len(xy), batch_size):
        take = slice(lo, lo + batch_size)
        p, t = batch(
            *assets, xy[take], ids[take], noise, task, rule, threshold, ticks[take], sizes[take]
        )
        parts.append(p)
        times.append(t)
    return ({k: np.concatenate([p[k] for p in parts]) for k in parts[0]}, np.array(times))


def metrics(p):
    return dict(
        delivery=float(p["delivered"].mean()),
        compatible=float((p["ending"] == p["requested"]).mean()),
        fire_rate=float((p["tick"] >= 0).mean()),
        motor_draws=float(p["motor_draws"].mean()),
        critic_candidates=float(p["critic_candidates"].mean()),
    )
