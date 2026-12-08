"""Verify sparse-fair fit receipts and render the before/after and checkpoint maps."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from plunger_bc.files import digest, read, record
from plunger_bc.plots.colors import DIRECTION, GAP, INK, MUTED, SUCCESS
from plunger_bc.rollout_evaluation import availability
from studies.atlas_bc.experts import BANDS
from studies.atlas_bc.verified_heatmaps import CLEARANCE_NORM, PROB

SIZES = (1000, 300, 100, 50)
STEPS = (250, 1000, 5000, 25000, 50000, 100000, 200000)
DIRECTION_NORM = Normalize(0, 1)


def arrays(path):
    with np.load(path) as z:
        return dict(z)


def verify(root):
    index = {}
    panels = {}
    banks = []
    for rep in range(3):
        ancestor = None
        for n in SIZES:
            home = root / f"banks/n{n}/b{rep}"
            demo = arrays(home / "demonstrations.npz")
            if ancestor is None:
                ancestor = demo
                banks.append(set(demo["layout_ids"].tolist()))
            for k, v in demo.items():
                np.testing.assert_array_equal(v, ancestor[k][:n])
            design = read(home / "design.json")
            assert design["originals"] == n and design["original_right"] == demo["right"].sum()
            if n not in index:
                index[n] = []
            run = dict(design=design, curve={})
            selection = read(home / "selected.json")
            best = max(STEPS, key=lambda t: (selection["curve_J4"][str(t)], -t))
            assert selection["updates"] == best
            final_steps = sorted({STEPS[-1], best})
            for split, step in [("curve", s) for s in STEPS] + [("final", s) for s in final_steps]:
                prefix = home / split / f"u{step}"
                data = arrays(prefix.with_suffix(".npz"))
                states = data["starts"]
                if split in panels:
                    np.testing.assert_array_equal(states, panels[split])
                else:
                    panels[split] = states
                assert not set(map(tuple, states)).intersection(map(tuple, demo["starts"]))
                stats = read(prefix.with_suffix(".json"))
                h = data["left_right_failure"]
                m = stats["repeats"]
                assert (h.sum(1) == m).all() and (h >= 0).all()
                j4 = (availability(h[:, 0], m, 4) + availability(h[:, 1], m, 4)) / 2
                np.testing.assert_allclose(
                    [j4.mean(), (h[:, :2].sum(axis=1) / m).mean()], [stats["J4"], stats["success"]]
                )
                model = home / f"diverse/full/generic/fits/self-nearest-s{20 + rep}/ema-{step}.pt"
                assert (
                    digest(model)
                    == stats["actor_sha256"]
                    == read(model.with_suffix(".json"))["sha256"]
                )
                if split == "final":
                    if step == STEPS[-1]:
                        run["final"] = stats
                    if step == best:
                        run["selected"] = stats
                else:
                    run["curve"][step] = stats
            index[n].append(run)
    assert len(set.union(*banks)) == 3000
    assert not set(map(tuple, panels["curve"])).intersection(map(tuple, panels["final"]))
    return index


def surface(panel):
    xy, counts = panel["starts"], panel["left_right_failure"]
    y = np.linspace(-0.93, 0.93, 128)
    all_maps = [[], []]
    for lo, hi in BANDS:
        take = (xy[:, 0] >= lo) & (xy[:, 0] <= hi)
        x = np.linspace(lo, hi, 96)
        kx = np.exp(-0.5 * ((x[:, None] - xy[take, 0]) / (0.06 * (hi - lo))) ** 2)
        ky = np.exp(-0.5 * ((y[:, None] - xy[take, 1]) / (0.06 * 1.86)) ** 2)
        w = [(ky * counts[take, i]) @ kx.T for i in range(3)]
        cleared = w[0] + w[1]
        n = cleared + w[2]
        # Hide directions if the kernel has effectively seen fewer than one successful rollout.
        all_maps[0].append(
            np.divide(w[1], cleared, out=np.full_like(n, np.nan), where=cleared >= 1)
        )
        all_maps[1].append(cleared / n)
    return all_maps


def field(ax, values, kind):
    norm, cmap = (DIRECTION_NORM, DIRECTION) if kind == 0 else (CLEARANCE_NORM, SUCCESS)
    ax.set_facecolor(GAP)
    for (lo, hi), z in zip(BANDS, values, strict=True):
        ax.imshow(
            z,
            extent=(lo, hi, -0.93, 0.93),
            origin="lower",
            aspect="auto",
            interpolation="nearest",
            cmap=cmap,
            norm=norm,
        )
    ax.set(xlim=(-0.95, 0.95), ylim=(-0.93, 0.93))


def style(ax):
    ax.tick_params(colors=MUTED, length=2, labelsize=8, pad=2)
    for spine in ax.spines.values():
        spine.set(color="#99a2aa", linewidth=0.55)


def bar(fig, x, y, width, kind):
    if kind == 0:
        norm, cmap, ticks, labels = (
            DIRECTION_NORM,
            DIRECTION,
            [0, 0.25, 0.5, 0.75, 1],
            ["Left only", "25%", "50/50", "75%", "Right only"],
        )
    else:
        norm, cmap, ticks, labels = (
            CLEARANCE_NORM,
            SUCCESS,
            PROB,
            ["0%", "50%", "80%", "95%", "99%", "100%"],
        )
    ax = fig.add_axes([x, y, width, 0.012])
    cb = fig.colorbar(
        ScalarMappable(norm=norm, cmap=cmap), cax=ax, orientation="horizontal", ticks=ticks
    )
    cb.ax.set_xticklabels(labels)
    cb.ax.tick_params(length=2, labelsize=8)
    cb.outline.set_linewidth(0.5)


def examples(root, out, rep):
    fig, axes = plt.subplots(4, 3, figsize=(10, 9))
    fig.subplots_adjust(left=0.15, right=0.97, top=0.845, bottom=0.17, hspace=0.40, wspace=0.22)
    fig.text(
        0.035,
        0.962,
        "Learning from a fair expert with fewer demonstrations",
        weight="bold",
        fontsize=17,
    )
    fig.text(
        0.035,
        0.925,
        "One observed ending per sampled start. Each learned policy ran without a steerer.",
        color=MUTED,
        fontsize=10.5,
    )
    for ax, title in zip(
        axes[0], ["Expert demonstrations", "Learned direction", "Learned clearance"], strict=True
    ):
        ax.set_title(title, fontsize=12, pad=9, weight="bold")
    for row, n in enumerate(SIZES):
        home = root / f"banks/n{n}/b{rep}"
        demo = arrays(home / "demonstrations.npz")
        panel = arrays(home / "final/u200000.npz")
        maps = surface(panel)
        m = read(home / "final/u200000.json")
        ax = axes[row, 0]
        ax.set(xlim=(-0.95, 0.95), ylim=(-0.93, 0.93), facecolor="#fbfbfa")
        ax.axvspan(-0.32, 0.32, facecolor=GAP, edgecolor="none")
        xy = demo["starts"]
        ax.scatter(
            xy[:, 0],
            xy[:, 1],
            c=DIRECTION(demo["right"].astype(float)),
            s=5,
            linewidth=0,
            alpha=0.85,
        )
        fig.text(
            0.033,
            ax.get_position().y0 + ax.get_position().height * 0.52,
            f"{n:,}",
            fontsize=15,
            weight="bold",
            va="center",
        )
        fig.text(
            0.033,
            ax.get_position().y0 + ax.get_position().height * 0.30,
            "demos",
            fontsize=9,
            color=MUTED,
            va="center",
        )
        field(axes[row, 1], maps[0], 0)
        field(axes[row, 2], maps[1], 1)
        captions = [
            f"{np.sum(~demo['right'])} left   ·   {demo['right'].sum()} right",
            f"{100 * m['right_given_success']:.1f}% right among clears",
            f"{100 * m['success']:.2f}% of attempts cleared",
        ]
        for col, a in enumerate(axes[row]):
            a.set_xticks([])
            a.set_yticks([-0.93, 0.93] if col == 0 else [])
            a.text(
                0.5,
                -0.055,
                captions[col],
                ha="center",
                va="top",
                transform=a.transAxes,
                fontsize=8.5,
            )
            style(a)
    bar(fig, 0.17, 0.108, 0.30, 0)
    bar(fig, 0.62, 0.108, 0.30, 1)
    fig.text(
        0.035,
        0.047,
        "Blue-block position increases to the right and claw position upward. Gray marks invalid starts.",
        fontsize=9,
        color=MUTED,
    )
    fig.text(
        0.035,
        0.023,
        f"Bank {rep + 1} of 3, actor seed {20 + rep}. Final maps smooth 256 rollouts at each of 512 independent starts.",
        fontsize=9,
        color=MUTED,
    )
    fig.savefig(
        out / f"final-distributions-bank-{rep + 1}.png",
        dpi=170,
        bbox_inches="tight",
        pad_inches=0.18,
    )
    plt.close(fig)


def gallery(root, out, rep):
    for kind, name in enumerate(("direction", "clearance")):
        fig, axes = plt.subplots(4, len(STEPS), figsize=(15, 6.8))
        fig.subplots_adjust(
            left=0.087, right=0.987, top=0.85, bottom=0.195, hspace=0.45, wspace=0.14
        )
        what = "Rightward share among clears" if kind == 0 else "Clearance across all attempts"
        fig.text(0.035, 0.951, what + " during training", weight="bold", fontsize=18)
        fig.text(
            0.035,
            0.907,
            f"Bank {rep + 1} of 3   ·   actor seed {20 + rep}   ·   common panel of 256 held-out starts, 96 rollouts per start",
            color=MUTED,
            fontsize=10.5,
        )
        for row, n in enumerate(SIZES):
            home = root / f"banks/n{n}/b{rep}/curve"
            for col, step in enumerate(STEPS):
                ax = axes[row, col]
                data = arrays(home / f"u{step}.npz")
                stats = read(home / f"u{step}.json")
                field(ax, surface(data)[kind], kind)
                style(ax)
                ax.set_xticks([])
                ax.set_yticks([])
                if row == 0:
                    ax.set_title(f"{step:,} updates", fontsize=10, weight="bold")
                if col == 0:
                    ax.set_ylabel(
                        f"{n:,}\ndemos",
                        rotation=0,
                        labelpad=27,
                        va="center",
                        fontsize=10,
                        weight="bold",
                    )
                stat = stats["right_given_success" if kind == 0 else "success"]
                caption = "Undefined" if stat is None else f"{stat:.1%}"
                ax.set_xlabel(caption, fontsize=9, labelpad=3)
        bar(fig, 0.28, 0.113, 0.44, kind)
        fig.text(
            0.035,
            0.045,
            "Gray marks invalid starts. Dark navy marks insufficient local clears to estimate direction."
            if kind == 0
            else "The clearance probability scale is expanded near 100%. Gray marks invalid starts.",
            fontsize=10,
            color=MUTED,
        )
        fig.savefig(
            out / f"training-{name}-bank-{rep + 1}.png",
            dpi=150,
            bbox_inches="tight",
            pad_inches=0.15,
        )
        plt.close(fig)


def bundle(root, out):
    with ZipFile(
        out / "learned-distribution-checkpoints.zip", "w", compression=ZIP_DEFLATED, compresslevel=4
    ) as z:
        z.writestr(
            "README.txt",
            "Fair expert, donor-diverse diffusion BC. Each nNN/bR folder is one nested demonstration subset and trained actor. The checkpoints folder contains PyTorch EMA actor weights and hash receipts at seven training steps. Load a .pt with plunger_bc.policy.load_policy. Curve and final NPZ files contain starting coordinates and counts in left, right, failure order. The JSONs give metrics and panel seeds. Curve panels match across checkpoints. Final confirmation uses fresh layouts.\n",
        )
        for n in SIZES:
            for rep in range(3):
                home = root / f"banks/n{n}/b{rep}"
                name = f"n{n}/b{rep}"
                for p in [
                    home / "design.json",
                    home / "selected.json",
                    home / "demonstrations.npz",
                    *sorted((home / "curve").glob("u*")),
                    *sorted((home / "final").glob("u*")),
                ]:
                    z.write(p, f"{name}/{p.relative_to(home)}")
                for p in sorted(
                    (home / f"diverse/full/generic/fits/self-nearest-s{20 + rep}").glob("ema-*")
                ):
                    z.write(p, f"{name}/checkpoints/{p.name}")
        for p in sorted(out.glob("training-*.png")):
            z.write(p, "maps/" + p.name)
        for p in sorted(out.glob("final-distributions-bank-*.png")):
            z.write(p, "maps/" + p.name)
    with ZipFile(out / "learned-distribution-checkpoints.zip") as z:
        assert z.testzip() is None and sum(p.endswith(".pt") for p in z.namelist()) == 84


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": INK, "axes.labelcolor": MUTED})
    index = verify(args.root)
    record(args.out / "metrics.json", index)
    for r in range(3):
        examples(args.root, args.out, r)
        gallery(args.root, args.out, r)
    bundle(args.root, args.out)
