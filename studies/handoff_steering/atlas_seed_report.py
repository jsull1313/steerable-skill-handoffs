"""Average the original five actors' checkpoint scores across matched training repeats."""

import csv
from collections import defaultdict

import numpy as np
import torch

from plunger_bc.files import read
from studies.handoff_steering.atlas_five import (
    PANELS,
    POLICIES,
    STEPS,
    classifier_metrics,
    classifier_panels,
    load_data,
    restore,
    write_rows,
)
from studies.handoff_steering.atlas_five_report import delivery_row, plot
from studies.handoff_steering.atlas_seed_repeats import DEST, REPEATS, run_dir


def measurements():
    rows, baselines = [], []
    fair_final = load_data(run_dir(1, 0) / "final.npz")
    for idx, name in POLICIES.items():
        original = run_dir(idx, 0)
        banks = {p: load_data(original / f"{p}.npz") for p in ("curve", "final")}
        for panel, bank in banks.items():
            baselines.append(delivery_row(idx, "native", 0, 0, panel, bank))
        final_panels = classifier_panels(banks["final"], fair_final)
        for repeat in REPEATS:
            out = run_dir(idx, repeat)
            source = read(out / "sources.json")
            info = dict(
                actor=idx,
                policy=name,
                repeat=repeat,
                steerer_seed=source["steerer_seed"],
                classifier_seed=source["classifier_seed"],
            )
            for panel, bank in banks.items():
                for step in STEPS if panel == "curve" else (650,):
                    for method in ("direct", "assisted"):
                        trial = load_data(out / "trials" / f"{panel}-n1024-{method}-u{step}.npz")
                        np.testing.assert_array_equal(trial["starts"], bank["starts"])
                        draws = trial["candidate_draws"]
                        assert np.all((draws >= 4) & (draws % 4 == 0))
                        r = delivery_row(idx, method, 1024, step, panel, trial)
                        rows.append(
                            dict(
                                **info,
                                split=panel,
                                series=method,
                                updates=step,
                                layouts=r["held_out_layouts"],
                                score=r["delivery"],
                                B=r["B"],
                                C=r["C"],
                            )
                        )
            weights = torch.load(out / "n1024-models.pt", weights_only=True, map_location="cpu")
            model = restore(weights["classifier"][650])
            with (out / "n1024-classifier.csv").open() as f:
                stats = [dict(r, split="curve") for r in csv.DictReader(f)]
            for panel, data in final_panels.items():
                metrics, _ = classifier_metrics(model, data)
                stats.append(dict(metrics, split="final", panel=panel, updates=650))
            for r in stats:
                rows.append(
                    dict(
                        **info,
                        split=r["split"],
                        series=r["panel"],
                        updates=int(r["updates"]),
                        layouts=int(r["endpoints"]),
                        score=float(r["accuracy"]),
                        B=float(r["B_accuracy"]),
                        C=float(r["C_accuracy"]),
                    )
                )
    return rows, baselines


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["actor"], r["split"], r["series"], r["updates"]].append(r)
    summary = []
    for (idx, split, series, step), runs in groups.items():
        assert sorted(r["repeat"] for r in runs) == list(REPEATS)
        assert len({r["layouts"] for r in runs}) == 1
        assert len({r["steerer_seed"] for r in runs}) == len(REPEATS)
        assert len({r["classifier_seed"] for r in runs}) == len(REPEATS)
        row = dict(
            actor=idx,
            policy=POLICIES[idx],
            split=split,
            series=series,
            updates=step,
            fits=len(runs),
            layouts=runs[0]["layouts"],
        )
        for metric in ("score", "B", "C"):
            x = np.array([r[metric] for r in runs])
            row[f"{metric}_mean"] = float(x.mean())
            row[f"{metric}_sd"] = float(x.std(ddof=1))
        summary.append(row)
    assert len(summary) == len(POLICIES) * (len(STEPS) + 1) * 4
    return summary


def learning_plot(summary, baselines):
    delivery, classifiers = list(baselines), []
    for r in summary:
        if r["split"] != "curve":
            continue
        if r["series"] in ("direct", "assisted"):
            delivery.append(
                dict(
                    actor=r["actor"],
                    panel="curve",
                    method=r["series"],
                    labels=1024,
                    steerer_updates=r["updates"],
                    delivery=r["score_mean"],
                    delivery_sd=r["score_sd"],
                )
            )
        else:
            classifiers.append(
                dict(
                    actor=r["actor"],
                    split="curve",
                    panel=r["series"],
                    labels=1024,
                    updates=r["updates"],
                    accuracy=r["score_mean"],
                    accuracy_sd=r["score_sd"],
                )
            )
    plot(delivery, classifiers, root=DEST, seed_count=len(REPEATS))


def write_report(summary, rows, baselines):
    values = {(r["actor"], r["split"], r["series"], r["updates"]): r for r in summary}
    lines = [
        "# Learning curves across five training seeds",
        "",
        "Each of the five frozen diffusion policies had five paired direct and classifier-assisted fits. "
        "Repeat 0 is the archived original fit. Four fresh repeats varied model initialization and minibatch sampling "
        "for both steerers and the endpoint classifier. All five fits shared the actor, successor policies, "
        "1,024 labeled A rollouts, and 2,048 additional A-only rollouts for classifier-assisted training.",
        "",
        "Each point averages five measured checkpoint scores with equal weight. The shaded bands show one "
        "sample standard deviation across fits, clipped to the range of possible rates. The 384 curve layouts "
        "and diffusion noise streams were identical across repeats, checkpoints, and methods. These bands "
        "describe training variability conditional on the collected data and test panel. "
        "Each steerer ranked four chunks per replan and ran its requested successor in the simulator. "
        "Assisted steerers started after 650 classifier updates.",
        "",
        "![Checkpoint means and variation across training seeds](learning-curves.png)",
        "",
        "## Final held-out performance",
        "",
        "Values are means ± one training-seed standard deviation, in percent. Delivery averages both requests "
        f"on {PANELS['final'][0]:,} separate held-out layouts. Balanced classifier accuracy uses the same matched fair-actor endpoints for all actors.",
        "",
        "| Frozen policy | Unsteered delivery | Direct delivery | Assisted delivery | Balanced classifier accuracy |",
        "|---|---:|---:|---:|---:|",
    ]
    for idx, name in POLICIES.items():
        base = next(r["delivery"] for r in baselines if r["actor"] == idx and r["panel"] == "final")
        cells = [name, f"{100 * base:.2f}"]
        for series in ("direct", "assisted", "balanced"):
            r = values[idx, "final", series, 650]
            cells.append(f"{100 * r['score_mean']:.2f} ± {100 * r['score_sd']:.2f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## When the steerers learned",
        "",
        "For each fit we found the first measured checkpoint that reached 90% of its final gain over "
        "unsteered delivery and stayed above that level through update 650 on the curve panel. "
        "We used the original study’s minimum gain of five percentage points. Entries give the median "
        "checkpoint and the range across qualifying fits. Each checkpoint counts steerer updates.",
        "",
        "| Frozen policy | Direct, median [range] | Assisted, median [range] |",
        "|---|---:|---:|",
    ]
    for idx, name in POLICIES.items():
        base = next(r["delivery"] for r in baselines if r["actor"] == idx and r["panel"] == "curve")
        cells = [name]
        for role in ("direct", "assisted"):
            milestones = []
            for repeat in REPEATS:
                scores = {
                    r["updates"]: r["score"]
                    for r in rows
                    if r["actor"] == idx
                    and r["repeat"] == repeat
                    and r["series"] == role
                    and r["split"] == "curve"
                }
                gain = scores[650] - base
                if gain >= 0.05:
                    milestones.append(
                        next(
                            step
                            for step in STEPS
                            if min(scores[s] for s in STEPS if s >= step) >= base + 0.9 * gain
                        )
                    )
            if milestones:
                cell = f"{np.median(milestones):g} [{min(milestones)}–{max(milestones)}]"
                if len(milestones) < len(REPEATS):
                    cell += f" ({len(milestones)}/{len(REPEATS)} fits)"
                cells.append(cell)
            else:
                cells.append("All gains below 5 pp")
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "## The early dip in the fair actor’s direct steerer",
        "",
        "This table follows the same five fits from update 4 through update 64 on the curve panel.",
        "",
        "| Steerer updates | Mean delivery ± SD | Original delivery |",
        "|---:|---:|---:|",
    ]
    fair = {
        (r["repeat"], r["updates"]): r["score"]
        for r in rows
        if r["actor"] == 1 and r["split"] == "curve" and r["series"] == "direct"
    }
    for step in (4, 8, 16, 32, 64):
        r = values[1, "curve", "direct", step]
        lines.append(
            f"| {step} | {100 * r['score_mean']:.2f} ± {100 * r['score_sd']:.2f}% | {100 * fair[0, step]:.2f}% |"
        )
    dips = sum(fair[rep, 8] < fair[rep, 4] for rep in REPEATS)
    gains = sum(fair[rep, 32] > fair[rep, 16] for rep in REPEATS)
    lines += [
        "",
        f"Delivery fell from update 4 to 8 in {dips} of the five fits and rose from update 16 to 32 in {gains} of the five.",
        "",
        "[Vector figure](learning-curves.pdf) · [Per-fit scores and seeds](per-seed.csv) · "
        "[Checkpoint means and standard deviations](summary.csv)",
        "",
        "To reproduce a new fit, run `python -m studies.handoff_steering.atlas_seed_repeats ACTOR REPEAT` "
        "from the checkout with its project interpreter. Actors are 1, 2, 17, 3, and 4. Fresh repeats are "
        "1 through 4. Run `python -m studies.handoff_steering.atlas_seed_report` to rebuild this report.",
    ]
    (DEST / "results.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(1)
    rows, baselines = measurements()
    summary = summarize(rows)
    write_rows(DEST / "per-seed.csv", rows)
    write_rows(DEST / "summary.csv", summary)
    learning_plot(summary, baselines)
    write_report(summary, rows, baselines)
