"""Iterative motor repair by distilling verified continuations and preserving successes."""

import argparse
import json
import time
from copy import deepcopy

import numpy as np
import torch
from core import OUT, SCENES, array_record, load_policy, record, rollout, save_actor, sha
from filelock import FileLock
from hindsight import Corpus, one_update, transition_metrics
from replay import play, read_plans, separate


def audit_with_actions(actor):
    result = []
    steps = 0
    for k in range(0, 960, 96):
        cells = np.arange(k, min(k + 96, 960))
        o, d, _, h = rollout(
            actor,
            [SCENES[i] for i in cells],
            2,
            None,
            histories=True,
            codes=np.tile([-1, 1], len(cells)),
            decoder="direct",
        )
        ps = separate(h, o.size)
        steps += int(d.sum())
        for cell, side, achieved, plan in zip(
            np.repeat(cells, 2), np.tile([0, 1], len(cells)), o.ravel(), ps, strict=True
        ):
            result.append((int(cell), int(side), int(achieved), plan))
    return result, steps


def make_repairs(audit, available, rng):
    ok = {(c, s): p for c, s, a, p in audit if s == a}
    needed = [(c, s) for c, s, a, _ in audit if s != a]
    donors = {}
    fallback = {}
    for (c, s), p in ok.items():
        donors.setdefault((c % 32, s), []).append((c, p))
    for c, s, p in available:
        fallback.setdefault((c, s), []).append(p)
    candidates = []
    for c, s in needed:
        selected = sorted(
            donors.get((c % 32, s), []), key=lambda item: abs(item[0] // 32 - c // 32)
        )
        # Nearest, furthest, and random successful models' executions give
        # several possible corrections without a teacher or a requested action.
        if selected:
            indices = np.unique(
                [0, min(1, len(selected) - 1), len(selected) - 1, rng.integers(len(selected))]
            )
            candidates.extend((c, s, selected[j][1]) for j in indices)
    solved = {}
    env_steps = 0
    for i in range(0, len(candidates), 256):
        cs, ss, plans = zip(*candidates[i : i + 256], strict=True)
        o, d, _ = play(cs, plans)
        env_steps += int(d.sum())
        for c, s, p, a, n in zip(cs, ss, plans, o, d, strict=True):
            if a == s:
                if n > len(p):
                    p = np.pad(p, ((0, n - len(p)), (0, 0)))
                solved.setdefault((c, s), []).append(p[:n])
    fixes = []
    for key in needed:
        candidates_for_key = solved.get(key, []) or fallback.get(key, [])
        fixes.extend((*key, p) for p in candidates_for_key[:3])
    return list((c, s, p) for (c, s), p in ok.items()), fixes, needed, len(candidates), env_steps


def best_source(name, dataset):
    dirs = list(
        (OUT / "hindsight").glob(f"{dataset}-direct-s916120-lr0.0003-n8-q4-r16-c916100/{name}")
    )
    candidates = []
    for directory in dirs:
        for f in directory.glob("eval-*.json"):
            m = json.loads(f.read_text())
            if m["step"] <= 4096:
                candidates.append((-m["correct_pairs"], m["step"], directory / f"u{m['step']}.pt"))
    if not candidates:
        raise RuntimeError(f"No motor {dataset}/{name}")
    return min(candidates)[2]


def run(name, *, dataset="transfer", seed=916220, rounds=6, rate=0.0002, mix=0.42):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    path = best_source(name, dataset)
    srcdata = OUT / "replay" / "s916100-n8-q4-r16" / name
    dest = OUT / "repair" / f"{dataset}-s{seed}-lr{rate:g}-mix{mix:g}" / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").exists():
            return
        actor = load_policy(path)
        original = read_plans(srcdata / (dataset + ".npz"))
        if dataset != "transfer":
            original += read_plans(srcdata / "transfer.npz")
        bestscore = -1
        best = deepcopy(actor.state_dict())
        history = []
        optimizer_steps = 0
        trials = 0
        envsteps = 0
        tic = time.monotonic()
        for round_id in range(rounds + 1):
            actor.load_state_dict(best)
            audited, steps = audit_with_actions(actor)
            trials += 1920
            envsteps += steps
            b = np.array([a for _, _, a, _ in audited]).reshape(960, 2)
            metric = transition_metrics(b)
            score = int((b == [0, 1]).sum())
            if score < bestscore:
                raise RuntimeError("Inconsistent exact audit")
            bestscore = score
            row = dict(
                round=round_id,
                steps=optimizer_steps,
                trials=trials,
                correct_branches=score,
                **metric,
            )
            history.append(row)
            array_record(dest / f"branches-{round_id}.npz", outcomes=b)
            record(dest / "progress.json", history)
            print(
                name, dataset, round_id, optimizer_steps, score, metric["correct_pairs"], flush=True
            )
            if score == 1920 or round_id == rounds:
                break
            holds, fixes, missing, num, used = make_repairs(audited, original, rng)
            trials += num
            envsteps += used
            if not fixes:
                break
            corpus = Corpus(holds + fixes)
            # Reconstruct verified trajectories to record supervision; include
            # these native replays in the cost of the repair procedure.
            trials += len(holds) + len(fixes)
            envsteps += int(corpus.duration.sum())
            hard = np.zeros(1920, bool)
            for c, s in missing:
                hard[2 * c + s] = True
            ids = hard[2 * corpus.cell + corpus.side]
            weights = corpus.prob.copy()
            if ids.any() and (~ids).any():
                weights[ids] *= mix / weights[ids].sum()
                weights[~ids] *= (1 - mix) / weights[~ids].sum()
            corpus.cdf = weights.cumsum()
            corpus.cdf[-1] = 1
            lr = rate * (0.65 ** (round_id // 2))
            opt = torch.optim.Adam(actor.parameters(), lr=lr)
            for step in range(1, 513):
                one_update(actor, opt, corpus, rng, 256, "direct", True)
                optimizer_steps += 1
                if step in [32, 128, 256, 512]:
                    # These queries feed selection and are charged to training.
                    checked, used = audit_with_actions(actor)
                    trials += 1920
                    envsteps += used
                    hits = sum(int(side == actual) for _, side, actual, _ in checked)
                    if hits > bestscore:
                        bestscore = hits
                        best = deepcopy(actor.state_dict())
                    if hits == 1920:
                        break
        actor.load_state_dict(best)
        save_actor(dest / "motor.pt", actor, decoder="direct", condition=True)
        record(
            dest / "result.json",
            dict(
                name=name,
                input=str(path),
                input_sha=sha(path),
                source_dataset=dataset,
                seed=seed,
                optimizer_steps=optimizer_steps,
                training_queries=trials,
                environment_steps=envsteps,
                seconds=time.monotonic() - tic,
                history=history,
                final=history[-1],
            ),
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--dataset", default="transfer")
    p.add_argument("--seed", type=int, default=916220)
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--rate", type=float, default=0.0002)
    p.add_argument("--mix", type=float, default=0.42)
    a = vars(p.parse_args())
    names = a.pop("names")
    for name in names:
        run(name, **a)
