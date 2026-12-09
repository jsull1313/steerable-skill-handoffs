"""Aggregate completed OSCAR cells with paired layout uncertainty and rollout costs."""

import csv
from itertools import combinations
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from plunger_bc.files import read
from studies.handoff_steering.atlas_five import BUDGETS, POLICIES, ROOT
from studies.handoff_steering.learned_comparison import load_data
from studies.handoff_steering.rollouts import sample_scenes
from studies.successor_conditioning.compare import (
    CELLS,
    DEST,
    LAYOUT_SEED,
    LAYOUTS,
    METHODS,
    cell_path,
    prefix,
    rollout_cost,
)

REPORT = Path("experiments/handoff-steering/successor-conditioning")
NAMES = {
    "direct": "Direct steerer",
    "assisted": "Classifier steerer",
    "conditional": "Goal-conditioned A",
    "specialists": "Two specialists",
}
COLORS = ["#127368", "#c66a1b", "#394e94", "#9b3771"]


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def paired_difference(samples):
    # Each row is one physical layout, already averaged over requests and fit seeds.
    rng = np.random.default_rng(892643)
    draws = []
    for _ in range(40):
        take = rng.integers(len(samples), size=(100, len(samples)))
        draws.append(samples[take].mean(axis=1))
    return np.quantile(np.concatenate(draws), [0.025, 0.975])


def summarize():
    REPORT.mkdir(parents=True, exist_ok=True)
    starts = load_data(DEST / "actor-01" / "native.npz")["starts"]
    # ARM and x86 may differ by one rounding in the uniform coordinate transform.
    np.testing.assert_allclose(starts, sample_scenes(LAYOUTS, LAYOUT_SEED), rtol=0, atol=3e-16)
    units, summary, differences, native_rows = [], [], [], []
    all_rates = {}
    for idx, policy in POLICIES.items():
        native = load_data(DEST / f"actor-{idx:02d}" / "native.npz")
        np.testing.assert_array_equal(native["starts"], starts)
        native_rows.append(
            dict(
                actor=idx,
                B=native["delivered"][:, 0].mean(),
                C=native["delivered"][:, 1].mean(),
                delivery=native["delivered"].mean(),
                clearance=(native["ending"] >= 0).mean(),
                eval_A=len(starts),
                eval_B=int((native["successor_steps"][:, 0] > 0).sum()),
                eval_C=int((native["successor_steps"][:, 1] > 0).sum()),
            )
        )
        source = ROOT / f"actor-{idx:02d}"
        bank, extra = [load_data(source / f"{key}.npz") for key in ("labeled", "extra")]
        known = set(map(tuple, bank["starts"])) | set(map(tuple, extra["starts"]))
        assert known.isdisjoint(map(tuple, starts))
        for n in BUDGETS:
            method_rates = {}
            for method in METHODS:
                repeats = range(5) if n == 1024 else range(1)
                these, deliveries = [], []
                cost = rollout_cost(prefix(bank, n), extra if method == "assisted" else None)
                for repeat in repeats:
                    out = cell_path(idx, n, method, repeat)
                    receipt = read(out / "result.json")
                    assert (
                        receipt["actor"],
                        receipt["n"],
                        receipt["method"],
                        receipt["repeat"],
                    ) == (idx, n, method, repeat)
                    assert receipt["cost"] == cost
                    data = load_data(out / "trials.npz")
                    np.testing.assert_array_equal(data["starts"], starts)
                    hit = data["delivered"]
                    assert hit.shape == (LAYOUTS, 2)
                    np.testing.assert_allclose(hit.mean(0), [receipt["B"], receipt["C"]])
                    delivered = hit.mean()
                    assert delivered == receipt["delivery"]
                    both_clear = (data["ending"] >= 0).all(axis=1)
                    different_side = data["ending"][:, 0] != data["ending"][:, 1]
                    row = dict(
                        actor=idx,
                        policy=policy,
                        n=n,
                        method=method,
                        repeat=repeat,
                        B_rate=hit[:, 0].mean(),
                        C_rate=hit[:, 1].mean(),
                        delivery=delivered,
                        clearance=(data["ending"] >= 0).mean(),
                        **cost,
                        both_requests_clear=int(both_clear.sum()),
                        side_changes=int((both_clear & different_side).sum()),
                        eval_A=hit.size,
                        eval_B=int((data["successor_steps"][:, 0] > 0).sum()),
                        eval_C=int((data["successor_steps"][:, 1] > 0).sum()),
                        eval_A_steps=int(data["a_steps"].sum()),
                        eval_B_steps=int(data["successor_steps"][:, 0].sum()),
                        eval_C_steps=int(data["successor_steps"][:, 1].sum()),
                        proposals_per_request=data["motor_draws"].mean(),
                        updates=sum(receipt["updates"]),
                        train_seconds=receipt["train_seconds"],
                        eval_seconds=receipt["evaluation_seconds"],
                    )
                    these.append(row)
                    deliveries.append(hit.astype(float))
                units.extend(these)
                rates = np.array(deliveries)
                method_rates[method] = rates.mean(axis=(0, 2))
                all_rates[idx, n, method] = method_rates[method].mean()
                summary.append(
                    dict(
                        actor=idx,
                        policy=policy,
                        n=n,
                        method=method,
                        fits=len(repeats),
                        B_rate=rates[:, :, 0].mean(),
                        C_rate=rates[:, :, 1].mean(),
                        delivery=rates.mean(),
                        fit_sd=rates.mean(axis=(1, 2)).std(ddof=1) if len(repeats) > 1 else "",
                        clearance=np.mean([r["clearance"] for r in these]),
                        **cost,
                        side_change_among_both_clear=sum(r["side_changes"] for r in these)
                        / sum(r["both_requests_clear"] for r in these),
                        proposals_per_request=np.mean([r["proposals_per_request"] for r in these]),
                        train_seconds=np.mean([r["train_seconds"] for r in these]),
                    )
                )
            for left, right in combinations(METHODS, 2):
                diff = method_rates[left] - method_rates[right]
                lo, hi = paired_difference(diff)
                differences.append(
                    dict(
                        actor=idx,
                        n=n,
                        first=left,
                        second=right,
                        first_minus_second=diff.mean(),
                        lower95=lo,
                        upper95=hi,
                    )
                )
    assert len(units) == len(CELLS)
    write_csv(REPORT / "by-fit.csv", units)
    write_csv(REPORT / "summary.csv", summary)
    write_csv(REPORT / "paired-differences.csv", differences)
    write_csv(REPORT / "unsteered.csv", native_rows)
    return summary, differences, native_rows, all_rates


def plot(summary, native):
    fig, axes = plt.subplots(1, 5, figsize=(13, 3.6), sharey=True, layout="constrained")
    for ax, (idx, title), control in zip(axes, POLICIES.items(), native, strict=True):
        ax.axhline(100 * control["delivery"], ls=":", color="0.45", lw=1.3)
        for method, color, marker in zip(METHODS, COLORS, ("o", "s", "^", "D"), strict=True):
            rows = [r for r in summary if r["actor"] == idx and r["method"] == method]
            points = np.array([r["delivery"] for r in rows]) * 100
            ax.plot(BUDGETS, points, lw=1.7, ms=4, marker=marker, label=NAMES[method], color=color)
            ax.errorbar(1024, points[-1], yerr=100 * rows[-1]["fit_sd"], color=color, capsize=3)
        ax.set_title(title, fontsize=10)
        ax.set_xscale("log", base=4)
        ax.set_xticks(BUDGETS, [str(n) for n in BUDGETS], fontsize=8)
        ax.set_ylim(0, 102)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].set_ylabel("Executed delivery (%)")
    fig.supxlabel(
        "Labeled A rollouts (classifier steerer also uses 2,048 A-only rollouts)", fontsize=10
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False
    )
    fig.savefig(REPORT / "delivery-curves.png", dpi=180)
    plt.close(fig)


def report(summary, native, rates):
    text = [
        "# Adapting a pretrained clearance policy to its successor",
        "",
        "Each percentage is an actual successful chain. Both requests ran at each of 1,024 "
        "new uniform layouts with matched diffusion noise. Full-budget results average five "
        "training seeds on one fixed bank. The lower budgets use the first training seed.",
        "",
        "| Pretrained actor | Native | Direct steerer | Classifier steerer | Goal-conditioned A | Two specialists |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for (idx, name), control in zip(POLICIES.items(), native, strict=True):
        vals = [control["delivery"]] + [rates[idx, 1024, m] for m in METHODS]
        text.append("| " + name + " | " + " | ".join(f"{100 * v:.2f}%" for v in vals) + " |")
    direct_small = rates[1, 16, "direct"]
    specialists_small = rates[1, 16, "specialists"]
    blue_delta = rates[3, 1024, "specialists"] - rates[3, 1024, "direct"]
    text.extend(
        [
            "",
            f"With the fair checkpoint and 16 labeled A episodes, the direct steerer delivered "
            f"{100 * direct_small:.1f}% of requests and two specialists delivered {100 * specialists_small:.1f}%. "
            "Both used the same 16 B and 16 C executions. At the largest budget, the two steerers "
            "reached nearly identical delivery rates on this actor.",
            "",
            f"With the 90% B-compatible checkpoint, specialists gained {100 * blue_delta:.1f} percentage "
            "points over the direct steerer at full budget. The C specialist learned from 73 successful "
            "C examples. The B-specialist checkpoint's entire training bank contained zero successful "
            "C examples, and every method remained near zero on C.",
        ]
    )
    text.extend(
        [
            "",
            "Each cell below gives **B / C delivery (%)** at 1,024 labeled rollouts. "
            "Both denominators include all requested executions.",
            "",
            "| Pretrained actor | Direct steerer | Classifier steerer | Goal-conditioned A | Two specialists |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for idx, name in POLICIES.items():
        rows = [r for r in summary if r["actor"] == idx and r["n"] == 1024]
        cells = [f"{100 * r['B_rate']:.1f} / {100 * r['C_rate']:.1f}" for r in rows]
        text.append("| " + name + " | " + " | ".join(cells) + " |")
    text.extend(
        [
            "",
            "![Executed delivery against labeled rollout budget](delivery-curves.png)",
            "",
            "The dotted line shows the frozen policy on the same layouts. The final "
            "error bars show one standard deviation over fits on the same bank.",
            "",
            "## Training experience",
            "",
            "| Actor | Labeled A | Additional A for classifier | B runs | C runs | B successes | C successes |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for r in summary:
        if r["n"] == 1024 and r["method"] == "assisted":
            text.append(
                f"| {r['policy']} | 1,024 | {r['A_only']:,} | {r['B']:,} | {r['C']:,} | "
                f"{r['positive_B']:,} | {r['positive_C']:,} |"
            )
    text.extend(
        [
            "",
            "Every method shares the same labeled prefix for its checkpoint. After each "
            "successful clearance both successors run from copies of its endpoint. Failed A "
            "episodes receive two zero outcomes without a successor execution. The paired "
            "specialists share the bank. Offline fits, repeated seeds and nested budgets reuse "
            "episodes. Figures in the table describe the experience needed for one method. "
            "This experiment reused the paper’s saved banks, so it incurred zero new training "
            "rollouts. The 1M pretraining demonstrations per actor are common sunk costs.",
            "",
            "For per-rollout prices cA, cB and cC, acquisition cost is A × cA + B × cB + C × cC. "
            "At each labeled budget the classifier-assisted method costs an additional 2,048 × cA. "
            "Both successor counts happen to coincide because each successful endpoint was branched "
            "twice. Their durations can differ substantially, so the CSV also records environment steps.",
            "",
            "## Protocol",
            "",
            "Both steerers use the paper’s 650-update recipe, with four candidates at each "
            "four-action decision. The classifier has its own 650 updates. Fine-tuning uses "
            "Adam at 0.0001, batches of 128, and 650 updates per trained model. It imitates "
            "executed chunks from successful chains, samples observed requests uniformly, "
            "then samples a successful episode and decision uniformly. Padding after a terminal "
            "action is masked. The shared actor uses two initially neutral request inputs. "
            "Each specialist starts from the same pretrained actor. A specialist with zero "
            "positive labels retains its original weights. The shared actor is still queried "
            "for both requests. Both fine-tuned methods draw one proposal per decision.",
            "",
            "The training recipe and evaluation panel were fixed before launch. The experiment "
            "compares these offline training recipes on one recorded data collection per actor. "
            "Performance with online exploration, other fine-tuning schedules, and fresh training "
            "collections remains an open question.",
            "",
            "## Measurements",
            "",
            "The summary contains B and C delivery, clearance, rollout and step counts, "
            "proposal draws per request, and training wall time. For layouts where both requests "
            "cleared, it also gives the fraction whose red parking side changed with the request. "
            "The fit-level file also "
            "separates evaluation episodes and steps by skill. Training seconds exclude "
            "loading the existing banks and writing checkpoints. OSCAR CPU nodes may differ.",
            "",
            "[Summary by actor and budget](summary.csv) · [Individual fits](by-fit.csv) · "
            "[Paired delivery differences](paired-differences.csv) · [Native control](unsteered.csv)",
            "",
            "Pairwise intervals resample physical layouts with both requests together, "
            "after averaging the fits at that layout. They are pointwise 95% intervals "
            "conditional on these fits and banks. The spread across fits is reported separately.",
            "",
            "[Run provenance](launch.json) · [Training and evaluation driver]"
            "(../../../studies/successor_conditioning/compare.py)",
            "",
        ]
    )
    (REPORT / "report.md").write_text("\n".join(text))


if __name__ == "__main__":
    stats, pairs, controls, rates = summarize()
    plot(stats, controls)
    report(stats, controls, rates)
