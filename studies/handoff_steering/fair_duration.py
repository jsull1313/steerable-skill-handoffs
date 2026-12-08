"""Hold the fair diffusion actor and 1,024 labeled rollouts fixed, then vary critic updates."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from torch.nn import functional as F

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.rollout_evaluation import availability
from studies.handoff_steering.atlas_five import ATLAS, PANELS, ROOT, load_frozen, restore
from studies.handoff_steering.expert_checkpoints import state, write_rows
from studies.handoff_steering.fair_rollout_report import paired_intervals
from studies.handoff_steering.learned_comparison import fit, load_data, run_panel, save_data

ACTOR = ROOT / "actor-01"
OUT = ACTOR / "direct-duration"
STEPS = (650, 1300, 2600, 5200, 10400)
REPEATS = 8
CONFIRM_NOISE = 884213


def train():
    bank = load_data(ACTOR / "labeled.npz")
    ids = bank["episode"]
    x = torch.from_numpy(bank["x"])
    y = torch.from_numpy(bank["delivered"][ids].astype(np.float32))
    weights = torch.tensor(1 / np.bincount(ids)[ids], dtype=torch.float32)
    original = torch.load(ACTOR / "n1024-models.pt", weights_only=True)["direct"][650]
    losses = []

    @torch.no_grad()
    def checkpoint(step, model):
        params = state(model)
        if step == 650:
            for k in original:
                torch.testing.assert_close(params[k], original[k], rtol=0, atol=0)
        atomic(OUT / f"u{step}.pt", lambda f: torch.save(params, f))
        per_chunk = F.binary_cross_entropy_with_logits(model(x), y, reduction="none").mean(1)
        losses.append(
            dict(updates=step, train_bce=float((per_chunk * weights).sum() / weights.sum()))
        )

    fit(x, y, 731, weights, updates=STEPS[-1], checkpoints=STEPS, on_checkpoint=checkpoint)
    write_rows(OUT / "train-loss.csv", losses)


def trials(step, confirm, *, directory=OUT):
    torch.set_num_threads(1)
    actor, successors, sha = load_frozen(1)
    path = directory / f"u{step}.pt"
    model = restore(torch.load(path, weights_only=True))
    if confirm:
        with np.load(ATLAS / "rollout-outcomes.npz") as archive:
            layouts = archive["repeated_starts"]
        starts = np.tile(layouts, (REPEATS, 1))
        noise = CONFIRM_NOISE
    else:
        starts = load_data(ACTOR / "final.npz")["starts"]
        noise = PANELS["final"][2]
    ending, delivered = [], []
    for task in range(2):
        bank = run_panel(
            actor,
            successors,
            starts,
            noise,
            mode="every",
            task=task,
            tasks=(task,),
            k=4,
            scorer=model,
        )
        np.testing.assert_array_equal(bank["motor_draws"], 4 * ((bank["a_steps"] + 3) // 4))
        ending.append(bank["ending"])
        delivered.append(bank["delivered"][:, task])
    prefix = "confirm" if confirm else "sweep"
    joined = np.column_stack(delivered)
    save_data(
        directory / f"{prefix}-u{step}.npz",
        starts=starts,
        delivered=joined,
        ending=np.column_stack(ending),
        actor_sha256=sha,
        steerer_sha256=digest(path),
    )
    print(f"{prefix} · update {step} · delivery {joined.mean():.4%}", flush=True)


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    train()
    with ProcessPoolExecutor(max_workers=4) as pool:
        # Only the original 650-update weights see the confirmation panel before selection.
        baseline_future = pool.submit(trials, 650, True)
        futures = [pool.submit(trials, step, False) for step in STEPS[1:]]
        for future in futures:
            future.result()
        baseline = load_data(ACTOR / "trials/final-n1024-direct-u650.npz")
        sweep = []
        for u in STEPS:
            data = baseline if u == 650 else load_data(OUT / f"sweep-u{u}.npz")
            np.testing.assert_array_equal(data["starts"], baseline["starts"])
            d = data["delivered"]
            sweep.append(
                dict(
                    updates=u,
                    B=float(d[:, 0].mean()),
                    C=float(d[:, 1].mean()),
                    delivery=float(d.mean()),
                )
            )
        chosen = max(sweep[1:], key=lambda row: row["delivery"])["updates"]
        write_rows(OUT / "duration-sweep.csv", sweep)
        record(
            OUT / "selection.json",
            dict(
                updates=chosen,
                rule="Highest equal-request delivery among the four longer runs on the original 1024 layouts; earliest update breaks a tie.",
            ),
        )
        followup = pool.submit(trials, chosen, True)
        baseline_future.result()
        followup.result()
    report(sweep, chosen)


def report(sweep, chosen):
    with np.load(ATLAS / "rollout-outcomes.npz") as archive:
        layouts = archive["repeated_starts"]
        outcomes = archive["expert-01-w1152_repeated"]
    assert outcomes.shape == (512, 256)
    lhs = availability((outcomes == 0).sum(1), outcomes.shape[1], 4)
    rhs = availability((outcomes == 1).sum(1), outcomes.shape[1], 4)
    oracle = (lhs + rhs) / 2
    atlas_result = read(ATLAS / "evaluation/expert-01-w1152/u1000000/results.json")
    np.testing.assert_allclose(oracle.mean(), atlas_result["repeated"]["J4"], rtol=0, atol=1e-12)
    confirmed = {}
    breakdown = {}
    for split in PANELS:
        with np.load(ACTOR / f"{split}.npz") as bank:
            assert set(map(tuple, layouts)).isdisjoint(map(tuple, bank["starts"]))
    for step in (650, chosen):
        data = load_data(OUT / f"confirm-u{step}.npz")
        np.testing.assert_array_equal(data["starts"], np.tile(layouts, (REPEATS, 1)))
        assert data["actor_sha256"].item() == atlas_result["weights"]
        assert data["steerer_sha256"].item() == digest(OUT / f"u{step}.pt")
        d = data["delivered"]
        confirmed[step] = d.reshape(REPEATS, len(layouts), 2).mean(axis=(0, 2))
        b = (data["starts"][:, 0] < 0).astype(int)
        compatible = data["ending"] == np.column_stack((b, 1 - b))
        assert not (d & (data["ending"] < 0)).any()
        breakdown[step] = dict(
            B=int(d[:, 0].sum()),
            C=int(d[:, 1].sum()),
            per_request=len(d),
            failed_A=int((data["ending"] < 0).sum()),
            wrong_side=int(((data["ending"] >= 0) & ~compatible).sum()),
            compatible_but_failed=int((compatible & ~d).sum()),
            delivered_from_incompatible=int((~compatible & d).sum()),
        )
    old, new = confirmed[650], confirmed[chosen]
    stats = paired_intervals(
        dict(
            original=old,
            longer=new,
            oracle=oracle,
            longer_minus_original=new - old,
            original_minus_oracle=old - oracle,
            longer_minus_oracle=new - oracle,
        )
    )
    record(
        OUT / "confirmation.json",
        dict(
            selected=chosen,
            repeats=REPEATS,
            layouts=len(layouts),
            noise_seed=CONFIRM_NOISE,
            training_bank_sha256=digest(ACTOR / "labeled.npz"),
            steerer_seed=731,
            matched_original_weights=True,
            estimates=stats,
            counts=breakdown,
        ),
    )

    def interval(key):
        r = stats[key]
        return f"{100 * r['mean']:+.2f} pp (95% CI {100 * r['lower95']:+.2f} to {100 * r['upper95']:+.2f})"

    lines = [
        "# Training duration of the fair policy’s direct steerer",
        "",
        "The frozen width-1,152 actor, 1,024 labeled trajectories, two delivery heads, optimizer, learning rate, and sampling seed match the five-policy experiment. Replaying the first 650 optimizer updates reproduced every saved parameter exactly. At each planning step the steerer ranked four new four-action chunks for the requested successor.",
        "",
        "## Duration sweep",
        "",
        "Actual successor delivery on the same 1,024 layouts and diffusion noise streams as the original final evaluation. Both requests ran once per layout.",
        "",
        "| Optimizer updates | B delivery | C delivery | Mean delivery |",
        "|---:|---:|---:|---:|",
    ]
    for row in sweep:
        lines.append(
            f"| {row['updates']:,} | {100 * row['B']:.2f}% | {100 * row['C']:.2f}% | {100 * row['delivery']:.2f}% |"
        )
    lines += [
        "",
        "## Confirmation on the oracle layouts",
        "",
        f"The strongest longer checkpoint on the duration sweep was update {chosen:,}. Both checkpoints then used eight fresh executions per request at each of the 512 atlas layouts. These starts are disjoint from the steerer training and selection panels. The two checkpoints shared diffusion noise. The oracle averages every four-rollout subset among 256 independent unsteered trajectories at each of these same layouts. An open requested route counts as available to the oracle. Steerer success requires actual delivery by the frozen successor.",
        "",
        "| Policy | Equal-request rate | Difference from four-rollout oracle |",
        "|---|---:|---:|",
        f"| Direct, 650 updates | {100 * old.mean():.2f}% | {interval('original_minus_oracle')} |",
        f"| Direct, {chosen:,} updates | {100 * new.mean():.2f}% | {interval('longer_minus_oracle')} |",
        f"| Four-full-rollout oracle | {100 * oracle.mean():.2f}% | — |",
        "",
        f"Longer training changed delivery by {interval('longer_minus_original')}. Intervals resample whole layouts, keeping both requests, repetitions, oracle values and model predictions together. This duration comparison uses one training seed and one bank.",
        "",
        "[Duration sweep](duration-sweep.csv) · [Training loss](train-loss.csv) · [Confirmation estimates and failure counts](confirmation.json)",
    ]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
