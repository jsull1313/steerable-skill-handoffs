"""Compare corresponding policy arms on exactly matched held-out starts and rollout streams."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np

from plunger_bc.files import read, record
from plunger_bc.rollout_evaluation import availability
from studies.atlas_bc.experts import DESIGNS
from studies.atlas_bc.verified_report import CASES, METHODS, compare, per_layout

ARMS = dict(METHODS[1:])


def panel(root, expert, method):
    folder = root / f"e{expert:02d}" / method
    m = read(folder / "result.json")
    with np.load(folder / "heldout.npz") as f:
        xy, o, control = f["starts"], f["outcomes"], f["control"]
    assert m["updates"] == 200_000 and m["seed"] == 0 and o.shape == control.shape == (512, 256)
    return xy, o, control, m


def scores(o, xy):
    q, mse, j4, clear = per_layout(o)
    left, right = (o == 0).sum(1), (o == 1).sum(1)
    b = np.where(xy[:, 0] > 0, left, right)
    c = np.where(xy[:, 0] > 0, right, left)
    b4, c4 = (100 * availability(n, o.shape[1], 4).mean() for n in (b, c))
    j2 = 50 * (availability(left, o.shape[1], 2) + availability(right, o.shape[1], 2)).mean()
    np.testing.assert_allclose(j4.mean() * 100, (b4 + c4) / 2)
    return dict(
        J4_pct=100 * j4.mean(),
        J2_pct=j2,
        B4_pct=b4,
        C4_pct=c4,
        clearance_pct=100 * clear.mean(),
        rms_pp=100 * np.sqrt(max(0, mse.mean())),
        mean_right_given_clear_pct=q.mean(),
    )


def interval(x):
    lo, hi = x["ci95"]
    return f"{x['delta']:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def fraction(hits, total):
    return f"{hits:,} ({hits / total:.1%})" if total else "—"


def run(current, old):
    data = {}
    for e, n in CASES:
        orig = read(old / f"e{e:02d}/acquisition.json")
        new = read(current / f"e{e:02d}/acquisition.json")
        assert (
            orig["source_sha256"] == new["source_sha256"]
            and orig["demonstrations"] == new["demonstrations"] == n
        )
        record_case = {}
        single = {}
        use = np.ones(512, dtype=bool)
        for key in ARMS:
            x, o, baseline, m = panel(current, e, key)
            y, p, old_control, pm = panel(old, e, key)
            np.testing.assert_array_equal(x, y)
            np.testing.assert_array_equal(old_control, baseline)
            if not single:
                single.update(baseline=baseline, starts=x)
            else:
                np.testing.assert_array_equal(single["baseline"], baseline)
                np.testing.assert_array_equal(single["starts"], x)
            a, b = scores(o, x), scores(p, x)
            for metrics, recorded in ((a, m["trained"]), (b, pm["trained"])):
                for computed, known, multiplier in (
                    ("J4_pct", "J4", 100),
                    ("J2_pct", "J2", 100),
                    ("rms_pp", "rms_pp", 1),
                    ("clearance_pct", "clearance", 100),
                    ("B4_pct", "B4", 100),
                    ("C4_pct", "C4", 100),
                ):
                    np.testing.assert_allclose(
                        metrics[computed], recorded[known] * multiplier, atol=1.0e-8
                    )
            record_case[key] = dict(
                revised=a,
                previous=b,
                vs_previous=compare(o, p, use),
                vs_upsampling=compare(o, baseline, use),
            )
            if key == "splice-adaptive":
                single.update(o=o, p=p)
        item = dict(
            original_source_sha256=new["source_sha256"],
            episodes=n,
            arms=record_case,
            upsampling=scores(baseline, x),
            acquired_previous=orig,
            acquired_revised=new,
        )
        if e == 17:
            z, fixed, ctrl, _ = panel(current, e, "old-bank-learned")
            np.testing.assert_array_equal(z, x)
            np.testing.assert_array_equal(ctrl, baseline)
            item["fixed_bank"] = dict(
                scores=scores(fixed, x),
                focus_change=compare(fixed, single["p"], use),
                bank_change=compare(single["o"], fixed, use),
            )
        data[str(e)] = item
    record(current / "version-comparison.json", data)
    lines = [
        "# Learned decision focus on the three expert banks",
        "",
        "The full policy uses verified splices and adaptive episode weights. All fits use seed 0 and 200,000 updates. Each policy was evaluated using the same 512 uniform starts and 256 candidates at each start. A four-candidate request is served when at least one skill-A endpoint is compatible with its uniformly chosen successor. Its ideal availability is 93.75%.",
        "",
        "| Source | Demonstrations | Upsampling J₄ | Previous full J₄ | Revised full J₄ | Change from previous (pp, paired 95% interval) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for e, n in CASES:
        v = data[str(e)]
        a = v["arms"]["splice-adaptive"]
        lines.append(
            f"| {DESIGNS[e][0]} | {n:,} | {v['upsampling']['J4_pct']:.3f}% | {a['previous']['J4_pct']:.3f}% | {a['revised']['J4_pct']:.3f}% | {interval(a['vs_previous']['J4_pct'])} |"
        )
    lines += [
        "",
        "The largest gain was on the 99%-right expert. Changing the focus and loss weighting on the previous bank reproduced nearly all of that gain. The B specialist still covered both downstream requests after training, but its clearance and per-start direction balance declined relative to the previous full policy. The revised specialist's splices drew on 26 donors, down from 6,853. The specialist comparison changes both the matcher and the training procedure, so it cannot isolate the effect of donor reuse. Both versions were close to the theoretical ceiling on fragmented pockets.",
        "",
        "## Full policy behavior",
        "",
        "| Source | Version | Direction RMS (pp) | Right among clears | Clearance | B at four | C at four | J₂ |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for e, _ in CASES:
        a = data[str(e)]["arms"]["splice-adaptive"]
        for label, v in (("Previous", a["previous"]), ("Revised", a["revised"])):
            lines.append(
                f"| {DESIGNS[e][0]} | {label} | {v['rms_pp']:.2f} | {v['mean_right_given_clear_pct']:.2f}% | {v['clearance_pct']:.2f}% | {v['B4_pct']:.2f}% | {v['C4_pct']:.2f}% | {v['J2_pct']:.2f}% |"
            )
    lines += [
        "",
        "## Same-bank check on the 99%-right expert",
        "",
        "One additional fit used the previous augmented bank and its exact episode weights, the learned scorer and the revised time sampler. This gives two paired differences. The first measures changing the focus and loss weighting together. The second measures changing the splice bank, refitting the focus predictors and recomputing adaptive weights while retaining the revised procedure.",
        "",
        "| Comparison | Change in J₄ (pp, paired 95% interval) | Direction RMS change (pp) | Clearance change (pp) |",
        "|---|---:|---:|---:|",
    ]
    fixed = data["17"]["fixed_bank"]
    for label, key in (
        ("Switch focus on the previous bank", "focus_change"),
        ("Switch to the new bank with learned focus", "bank_change"),
    ):
        v = fixed[key]
        lines.append(
            f"| {label} | {interval(v['J4_pct'])} | {interval(v['rms_pp'])} | {interval(v['clearance_pct'])} |"
        )
    f = fixed["scores"]
    lines += [
        "",
        f"The fixed-bank policy reached {f['J4_pct']:.3f}% J₄, {f['clearance_pct']:.2f}% clearance and {f['rms_pp']:.2f} pp direction RMS.",
        "",
        "## All matched arms",
        "",
        "| Source | Training arm | Previous J₄ | Revised J₄ | Change (pp, paired 95% interval) | Previous RMS (pp) | Revised RMS (pp) |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for e, _ in CASES:
        for key, label in ARMS.items():
            a = data[str(e)]["arms"][key]
            lines.append(
                f"| {DESIGNS[e][0]} | {label} | {a['previous']['J4_pct']:.3f}% | {a['revised']['J4_pct']:.3f}% | {interval(a['vs_previous']['J4_pct'])} | {a['previous']['rms_pp']:.2f} | {a['revised']['rms_pp']:.2f} |"
            )
    lines += [
        "",
        "## Added trajectories",
        "",
        "| Source | Version | Replay attempts | Verified additions | Added left | Distinct donors |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for e, _ in CASES:
        v = data[str(e)]
        for label, m in (("Previous", v["acquired_previous"]), ("Revised", v["acquired_revised"])):
            lines.append(
                f"| {DESIGNS[e][0]} | {label} | {m['attempts']:,} | {m['accepted']:,} | {m['accepted_left']:,} | {m['distinct_donors']:,} |"
            )
    lines += [
        "",
        "## Where did the learned scorer focus?",
        "",
        "For each verified splice whose actions diverge from its original trajectory, we located the first recorded action difference. The table counts how often each four-action focus window includes that step. Both columns use the same trajectories in each row. The historical window uses the claw-specific motion rule for this retrospective comparison. The learned window uses the gain in predicting the ending from observed actions.",
        "",
        "| Splice bank | Pairs with a recorded difference | Historical window contains first difference | Learned window contains first difference |",
        "|---|---:|---:|---:|",
    ]
    audit = read(current / "focus-audit.json")
    for key, name in [(str(e), DESIGNS[e][0]) for e, _ in CASES] + [
        ("17_fixed_bank", "99% right, previous bank")
    ]:
        v = audit[key]["all_added"]
        n = v["observed_divergences"]
        historical = fraction(v["old_focus_contains_first_divergence"], n)
        learned = fraction(v["learned_focus_contains_first_divergence"], n)
        lines.append(f"| {name} | {n:,} | {historical} | {learned} |")
    turns = audit["17_fixed_bank"]["right_first_left_ending"]
    n = turns["observed_divergences"]
    old_hits = turns["old_focus_contains_first_divergence"]
    new_hits = turns["learned_focus_contains_first_divergence"]
    lines += [
        "",
        f"On the previous 99%-right bank, {n:,} verified splices first moved the held block right and ended left. The learned window covered the first action difference from the original trajectory in {new_hits:,} of these cases. The historical window covered it in {old_hits:,}. The revised matcher produced {audit['17']['right_first_left_ending']['episodes']:,} such examples in this run. The fixed-bank comparison measures the combined effect of focus selection and loss weighting.",
        "",
        "Intervals resample paired layouts 5,000 times. They describe sampling uncertainty on this evaluation panel for one training seed. Direction RMS measures deviation from 50/50 conditional on a successful clearance, with a finite-rollout correction. B and C scores measure compatible endpoints for the requested successor. Actual successor delivery was outside this evaluation.",
        "",
        "[Previous versus revised heatmaps](version-heatmaps.png) · [All revised arms and heatmaps](results.md) · [Paired measurements](version-comparison.json) · [Run design](design.json)",
        "",
    ]
    (current / "comparison.md").write_text("\n".join(lines))


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("current", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    run(args.current, args.previous)
