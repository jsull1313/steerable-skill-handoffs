"""Amortized adaptation with a previously learned motor as an offline training teacher.

The learned teacher labels four-action chunks at student-visited native states.
Each deployed student contains the fine-tuned source weights and one reset code.
"""

import argparse
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from core import DEV, OUT, SCENES, Batch, array_record, load_policy, record, save_actor, sha, source
from filelock import FileLock
from hindsight import branch_outcomes, transition_metrics
from sweep import sources

from plunger_bc.policy import DiffusionPolicy

CHAMPION = (
    OUT
    / "hindsight"
    / "transfer-direct-s916120-lr0.0003-n8-q4-r16-c916100"
    / "purple-side-split-w128-u240000"
    / "u1024.pt"
)


def prediction(actor, enc):
    k = torch.full((len(enc),), actor.denoise - 1, dtype=torch.long)
    return actor.clean(enc, enc.new_zeros(len(enc), actor.dim), k)


@torch.no_grad()
def label(teacher, student, ids, rng, teacher_probability):
    batch = Batch([SCENES[j] for j in ids], 2)
    start = batch.raw() / np.float32(2)
    code = np.tile([-1.0, 1.0], len(ids))
    obs, actions = [], []
    for _ in range(50):
        active = np.flatnonzero(~batch.done)
        if not len(active):
            break
        enc = student.encode(batch.features()[active], start[active])
        enc[:, -1] = torch.from_numpy(code[active]).float()
        targets = prediction(teacher, enc)
        obs.append(enc)
        actions.append(targets)
        chosen = targets.clone()
        use_student = rng.random(len(active)) >= teacher_probability
        if use_student.any():
            chosen[use_student] = prediction(student, enc[use_student])
        chosen = chosen.reshape(-1, 4, 2).numpy()
        full = np.zeros((len(start), 2), np.float32)
        for i in range(4):
            full[active] = chosen[:, i]
            batch.step(full)
    return torch.cat(obs), torch.cat(actions), int(batch.steps.sum())


def run(spec):
    name, seed, scratch, rate, base_count, end, feedback = spec
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    group = f"s{seed}-lr{rate:g}-n{base_count}-u{end}-" + ("feedback" if feedback else "teacher")
    if scratch:
        group += "-scratch"
    dest = OUT / "distill" / group / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").is_file():
            return
        tic = time.monotonic()
        teacher = load_policy(CHAMPION)
        student = load_policy(source(name))
        if scratch:
            student = DiffusionPolicy(**student.cfg)
        with torch.no_grad():
            student.head[0].weight[:, student.encoded_dim - 1].zero_()
        opt = torch.optim.Adam(student.parameters(), lr=rate)
        history = []
        episodes = transitions = teacher_calls = audit_episodes = 0
        best = (-1, 0)
        eval_seconds = 0.0
        steps = 0
        bank = []
        hard = np.array([], int)
        milestone = [0, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192]
        for stop in sorted(set([v for v in milestone if v <= end] + [end])):
            if stop > 0:
                if not bank or feedback:
                    ids = rng.choice(960, base_count, replace=False)
                    if len(hard) and feedback:
                        h = rng.choice(hard, min(len(hard), base_count // 2), replace=False)
                        ids = np.unique(np.r_[ids, h])
                    fraction = 1.0 if not bank else max(0.1, 1 / len(history))
                    X, Y, d = label(teacher, student, ids, rng, fraction)
                    bank.append((X, Y))
                    if len(bank) > 6:
                        bank.pop(1)
                    episodes += 2 * len(ids)
                    transitions += d
                    teacher_calls += len(X)
                    x = torch.cat([b[0] for b in bank])
                    y = torch.cat([b[1] for b in bank])
                for _ in range(stop - steps):
                    ix = torch.randint(len(x), (256,))
                    loss = (prediction(student, x[ix]) - y[ix]).square().mean()
                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    opt.step()
                steps = stop
            start = time.monotonic()
            branches = branch_outcomes(student, DEV)
            eval_seconds += time.monotonic() - start
            audit_episodes += 2 * len(DEV)
            m = transition_metrics(branches)
            hard = DEV[(branches != [0, 1]).any(1)]
            row = dict(
                step=steps,
                episodes=episodes,
                environment_steps=transitions,
                teacher_chunks=teacher_calls,
                selection_episodes=audit_episodes,
                wall_seconds=time.monotonic() - tic,
                evaluation_seconds=eval_seconds,
                dev=m,
            )
            # The exact grid is inspected only if the development ranking improves.
            # Selection queries are accounted, and fresh off-grid performance is measured separately.
            score = (m["correct_pairs"], int((branches == [0, 1]).sum()))
            if score >= best:
                start = time.monotonic()
                full = branch_outcomes(student, np.arange(960))
                eval_seconds += time.monotonic() - start
                audit_episodes += 1920
                mf = transition_metrics(full)
                row["grid"] = mf
                row["selection_episodes"] = audit_episodes
                if not history or mf["correct_pairs"] > max(
                    [q.get("grid", {}).get("correct_pairs", -1) for q in history], default=-1
                ):
                    save_actor(dest / "best.pt", student, decoder="direct", condition=True)
                    array_record(dest / "best-branches.npz", outcomes=full)
                best = score
                if mf["correct_pairs"] == 960:
                    history.append(row)
                    break
            history.append(row)
        record(
            dest / "result.json",
            dict(
                name=name,
                source_hash=sha(source(name)),
                teacher=str(CHAMPION),
                teacher_hash=sha(CHAMPION),
                seed=seed,
                lr=rate,
                base_count=base_count,
                scratch=scratch,
                feedback=feedback,
                updates=steps,
                episodes=episodes,
                environment_steps=transitions,
                teacher_chunks=teacher_calls,
                selection_episodes=audit_episodes,
                seconds=time.monotonic() - tic,
                selection_seconds=eval_seconds,
                history=history,
            ),
        )
        print(
            name,
            steps,
            max(h.get("grid", {}).get("correct_pairs", -1) for h in history),
            episodes,
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--which", default="representative")
    p.add_argument("--names", nargs="+")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--seed", type=int, default=927401)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--rate", type=float, default=0.001)
    p.add_argument("--cells", type=int, default=32)
    p.add_argument("--end", type=int, default=4096)
    p.add_argument("--teacher-only", action="store_true")
    a = p.parse_args()
    names = a.names or sources(a.which)
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(
            pool.map(
                run,
                [(n, a.seed, a.scratch, a.rate, a.cells, a.end, not a.teacher_only) for n in names],
            )
        )
