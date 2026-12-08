"""Measure the effect of more labeled fair-policy rollouts at fixed optimizer budgets."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.rollout_evaluation import availability
from studies.handoff_steering.atlas_five import ATLAS, PANELS, load_frozen
from studies.handoff_steering.expert_checkpoints import state, write_rows
from studies.handoff_steering.fair_duration import ACTOR, REPEATS, trials
from studies.handoff_steering.fair_duration import OUT as DURATION
from studies.handoff_steering.fair_rollout_report import paired_intervals
from studies.handoff_steering.learned_comparison import fit, load_data, run_panel, save_data
from studies.handoff_steering.rollouts import sample_scenes

OUT = ACTOR / "direct-training-size"
BATCH = 1024
SIZES = (1024, 4096, 8192)
STEPS = (650, 10400)


def collect(shard):
    torch.set_num_threads(1)
    actor, successors, sha = load_frozen(1)
    starts = sample_scenes(BATCH, 885100 + shard)
    bank = run_panel(actor, successors, starts, 885200 + shard, collect=True)
    np.testing.assert_array_equal(np.bincount(bank["episode"]), (bank["a_steps"] + 3) // 4)
    np.testing.assert_array_equal(
        bank["successor_steps"] > 0, np.repeat((bank["ending"] >= 0)[:, None], 2, axis=1)
    )
    save_data(OUT / f"additional-{shard}.npz", **bank, actor_sha256=sha)
    print(f"labeled additional bank {shard} ({len(starts)} rollouts)", flush=True)


def prepare_and_fit():
    sha = read(ACTOR / "sources.json")["actor_sha256"]
    paths = [ACTOR / "labeled.npz"] + [OUT / f"additional-{i}.npz" for i in range(1, 8)]
    banks = [load_data(p) for p in paths]
    assert all(b["actor_sha256"].item() == sha for b in banks[1:])
    starts = set(map(tuple, np.concatenate([b["starts"] for b in banks])))
    assert len(starts) == SIZES[-1]
    for name in PANELS.keys() - {"labeled"}:
        with np.load(ACTOR / f"{name}.npz") as f:
            assert starts.isdisjoint(map(tuple, f["starts"]))
    with np.load(ATLAS / "rollout-outcomes.npz") as f:
        assert starts.isdisjoint(map(tuple, f["repeated_starts"]))
    rows = []
    for n in SIZES:
        subset = banks[: n // BATCH]
        ids = np.concatenate([b["episode"] + i * BATCH for i, b in enumerate(subset)])
        x = np.concatenate([b["x"] for b in subset])
        deliver = np.concatenate([b["delivered"] for b in subset])
        good = int(sum((b["ending"] >= 0).sum() for b in subset))
        rows.append(
            dict(
                trajectories=n,
                unique_starts=n,
                action_chunks=len(x),
                clear=good,
                failed=n - good,
                successor_executions=2 * good,
            )
        )
        if n > BATCH:
            folder = OUT / f"n{n}"
            folder.mkdir(exist_ok=True)
            weights = torch.tensor(1 / np.bincount(ids)[ids], dtype=torch.float32)

            def save(step, model, dest=folder):
                atomic(dest / f"u{step}.pt", lambda f: torch.save(state(model), f))

            fit(
                x,
                deliver[ids],
                731,
                weights,
                updates=STEPS[-1],
                checkpoints=STEPS,
                on_checkpoint=save,
            )
    write_rows(OUT / "labeled-rollouts.csv", rows)
    record(
        OUT / "banks.json",
        dict(
            shard_sha256=[digest(p) for p in paths],
            actor_sha256=sha,
            layout_seeds=[885100 + i for i in range(1, 8)],
            noise_seeds=[885200 + i for i in range(1, 8)],
            steerer_seed=731,
        ),
    )
    print("finished fixed-data fits", flush=True)


def report():
    with np.load(ATLAS / "rollout-outcomes.npz") as archive:
        starts = archive["repeated_starts"]
        endings = archive["expert-01-w1152_repeated"]
    oracle = sum(availability((endings == s).sum(1), endings.shape[1], 4) for s in (0, 1)) / 2
    results = {}
    stats = []
    for n in SIZES:
        for step in STEPS:
            folder = DURATION if n == 1024 else OUT / f"n{n}"
            data = load_data(folder / f"confirm-u{step}.npz")
            np.testing.assert_array_equal(data["starts"], np.tile(starts, (REPEATS, 1)))
            assert data["steerer_sha256"].item() == digest(folder / f"u{step}.pt")
            assert data["actor_sha256"].item() == read(ACTOR / "sources.json")["actor_sha256"]
            d = data["delivered"]
            assert d.shape == (4096, 2)
            per_layout = d.reshape(REPEATS, len(starts), 2).mean(axis=(0, 2))
            results[n, step] = per_layout
            scores = paired_intervals(
                dict(
                    delivery=per_layout,
                    change=per_layout - results[1024, step],
                    gap=per_layout - oracle,
                )
            )
            stats.append(
                dict(
                    rollouts=n,
                    updates=step,
                    B=float(d[:, 0].mean()),
                    C=float(d[:, 1].mean()),
                    A_failures=int((data["ending"] < 0).sum()),
                    **{
                        f"{key}_{field}": value
                        for key, info in scores.items()
                        for field, value in info.items()
                    },
                )
            )
    write_rows(OUT / "delivery.csv", stats)
    lines = [
        "# Does a larger rollout bank improve the fair policy’s direct steerer?",
        "",
        "The 4,096- and 8,192-trajectory banks include the original 1,024 labeled trajectories. All added layouts are distinct. The frozen diffusion actor generated ordinary unsteered Skill A executions, and each successful clearance was followed by B and C on separate simulator branches. Every chunk inherited its trajectory’s two delivery labels. The actor, successors, equal-episode weighting, architecture, learning rate, model initialization seed and update budgets match across bank sizes.",
        "",
        "Each result measures actual delivery over eight executions per request at each of the same 512 atlas layouts. The paired comparisons use common layout and diffusion noise and resample layouts for their 95% intervals. All fits use one training seed. The primary comparison is 8,192 versus 1,024 labeled rollouts at 650 updates. The 10,400-update fits also measure the effect of training longer at each bank size.",
        "",
        "| Labeled rollouts | Updates | B | C | Mean requested delivery | Difference from 1,024 at same updates (95% CI) | Difference from oracle (95% CI) |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]

    def ci(r, k):
        return f"{100 * r[k + '_mean']:+.2f} [{100 * r[k + '_lower95']:+.2f}, {100 * r[k + '_upper95']:+.2f}]"

    for r in stats:
        ch = ci(r, "change") if r["rollouts"] != 1024 else "Reference"
        lines.append(
            f"| {r['rollouts']:,} | {r['updates']:,} | {100 * r['B']:.2f}% | {100 * r['C']:.2f}% | {100 * r['delivery_mean']:.2f}% | {ch} | {ci(r, 'gap')} |"
        )
    lines += [
        "",
        f"The oracle found a compatible ending among four complete trajectories on {100 * oracle.mean():.2f}% of requests. The learned steerers drew four fresh action chunks per replan. Differences are in percentage points.",
        "",
        "[Trajectory, chunk and successor counts](labeled-rollouts.csv) · [Per-request results and intervals](delivery.csv) · [Original training-duration comparison](../direct-duration/results.md)",
    ]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(collect, range(1, 8)))
        prepare_and_fit()
        futures = [
            pool.submit(trials, step, True, directory=OUT / f"n{n}")
            for n in SIZES[1:]
            for step in STEPS
        ]
        for future in futures:
            future.result()
    report()
