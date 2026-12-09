"""Donor-diverse fine-tuning of frozen dense-grid actors on their own continuous rollouts."""

import argparse
import copy
import os
from pathlib import Path

import numpy as np
import torch

from plunger_bc.batched import Batch
from plunger_bc.environment import PlungerEnv, Scene
from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import DiffusionPolicy, load_policy
from plunger_bc.rollout_evaluation import summarize
from studies.atlas_bc.fair_training import sample_chunks
from studies.atlas_bc.learned_decisions import learned_anchors
from studies.atlas_bc.study import uniform
from studies.atlas_bc.verified_splices import propose
from studies.atlas_bc.verified_trial import probe_losses, write_npz
from studies.commute.transfer import weights

WIDTHS = (32, 128, 384, 1152, 3456)
BATCH = 256
TRAIN_N = 4096
STEPS = 10000
MAP_N = 24576
PANEL_N, REPEATS = 256, 128


def environment(xy):
    return Batch([Scene(float(x), float(y)) for x, y in xy], 1)


@torch.inference_mode()
def execute(model, xy, seed, *, capture=False):
    """Draw a fixed noise block per reset, independently of model and termination time."""
    episodes = []
    outcomes = []
    for offset in range(0, len(xy), BATCH):
        coords = xy[offset : offset + BATCH]
        env = environment(coords)
        starts = env.raw() / np.float32(2)
        rng = torch.Generator().manual_seed(seed + offset)
        size = len(coords)
        draws = torch.randn((50, size, 9, 8), generator=rng).to(model.device)
        if capture:
            obs = np.empty((size, 200, 26), np.float32)
            actions = np.empty((size, 200, 2), np.float32)
        cmd = np.zeros((size, 2), np.float32)
        for tick in range(50):
            active = np.flatnonzero(~env.done)
            if not len(active):
                break
            enc = model.encode(env.features()[active], starts[active])
            noise = draws[tick, torch.as_tensor(active, device=model.device)]
            x = noise[:, 0]
            for t in reversed(range(8)):
                level = torch.full((len(active),), t, device=model.device, dtype=torch.long)
                x = model.reverse_mean(enc, x, level) + model.std[t] * noise[:, 8 - t]
            chunk = x.clamp(-1, 1).reshape(-1, 4, 2).cpu().numpy()
            for j in range(4):
                cmd[active] = chunk[:, j]
                if capture:
                    obs[:, 4 * tick + j] = env.features()
                    actions[:, 4 * tick + j] = cmd
                env.step(cmd)
        assert env.done.all()
        outcomes.append(env.outcome.copy())
        if capture:
            for i in np.flatnonzero(env.outcome >= 0):
                n = int(env.steps[i])
                episodes.append(
                    (
                        coords[i],
                        starts[i],
                        int(env.outcome[i]),
                        obs[i, :n].copy(),
                        actions[i, :n].copy(),
                    )
                )
    return np.concatenate(outcomes), episodes


def pack(episodes):
    xy, starts, sides, obs, actions = zip(*episodes, strict=True)
    duration = np.array([len(a) for a in actions])
    return dict(
        xy=np.stack(xy),
        episode_start=np.stack(starts),
        side=np.array(sides),
        obs=np.concatenate(obs),
        actions=np.concatenate(actions),
        duration=duration,
        ends=np.r_[0, duration.cumsum()],
    )


def replay(env, xy, actions, cut, target):
    state, _ = env.reset(options={"scene": Scene(*xy)})
    initial = env.descriptor()
    obs = []
    for action in actions:
        obs.append(state)
        state, _, finished, timeout, info = env.step(action)
        if finished or timeout:
            side = int(env.red_clear_side() == "right") if info["success"] else -1
            if len(obs) > cut and side == target:
                return (xy, initial, side, np.stack(obs), actions[: len(obs)].copy()), len(obs)
            break
    return None, len(obs)


def prepare(out, model):
    xy = uniform(TRAIN_N, 728231)
    outcome, originals = execute(model, xy, 832109, capture=True)
    if len(np.unique(outcome[outcome >= 0])) != 2:
        raise ValueError("Source rollouts did not supply both successful endings.")
    rng = np.random.default_rng(418337)
    blocks = np.array_split(rng.permutation(len(originals)), 4)
    groups = np.empty(len(originals), int)
    joins = []
    accepted = []
    extra_groups = []
    ancestry = list(range(len(originals)))
    # Each search stays inside a disjoint block, preserving an independent focus holdout.
    with PlungerEnv() as env:
        for gid, ids in enumerate(blocks):
            groups[ids] = gid
            bank = pack([originals[i] for i in ids])
            passed = set()
            for rec, rc, don, dc, goal in propose(
                bank, bank["side"], rng, 512, order_rule="diverse", ordering_seed=245 + gid
            ):
                if rec in passed:
                    continue
                r, d = int(ids[rec]), int(ids[don])
                cmd = np.concatenate((originals[r][4][:rc], originals[d][4][dc:]))
                episode, used = replay(env, originals[r][0], cmd, rc, goal)
                joins.append((r, rc, d, dc, int(goal), episode is not None, used))
                if episode is not None:
                    accepted.append(episode)
                    extra_groups.append(gid)
                    ancestry.append(r)
                    passed.add(rec)
        # Check the batch collector against the native scalar simulator through termination.
        for i in rng.choice(len(originals), 16, replace=False):
            pos, start, target, obs, actions = originals[i]
            check, _ = replay(env, pos, actions, -1, target)
            assert check is not None
            np.testing.assert_array_equal(check[1], start)
            np.testing.assert_array_equal(check[3], obs)
    if not accepted:
        raise ValueError("No simulator-verified alternate endings")
    aug = pack(originals + accepted)
    focus, gain = learned_anchors(
        aug["obs"], aug["actions"], aug["ends"], aug["side"], np.r_[groups, extra_groups]
    )
    torch.manual_seed(633023)
    probe = probe_losses(aug, np.arange(len(ancestry)), DiffusionPolicy(hidden=128).eval())
    descriptors = environment(uniform(65536, 81453)).raw() / np.float32(2)
    w, tuning = weights(aug["episode_start"], aug["side"], np.asarray(ancestry), probe, descriptors)
    np.testing.assert_allclose(np.bincount(aug["side"], weights=w), [0.5, 0.5], atol=1e-9)
    ledger = np.array(joins, dtype=np.int64)
    hits = ledger[ledger[:, 5] == 1]
    write_npz(
        out / "bank.npz",
        **aug,
        weight=w,
        focus=focus,
        gain=gain,
        groups=np.r_[groups, extra_groups],
        recipient_lineage=ancestry,
        ledger=ledger,
        train_xy=xy,
        train_outcome=outcome,
    )
    record(
        out / "bank.json",
        dict(
            attempts=len(xy),
            successes=len(originals),
            source_left=int((outcome == 0).sum()),
            source_right=int((outcome == 1).sum()),
            joins=len(hits),
            join_attempts=len(ledger),
            distinct_donors=len(np.unique(hits[:, 2])),
            left_joins=int((hits[:, 4] == 0).sum()),
            right_joins=int((hits[:, 4] == 1).sum()),
            replay_steps=int(ledger[:, -1].sum()),
            focused=int((focus >= 0).sum()),
            effective_episodes=float(1 / (w @ w)),
            weight_calibration=tuning,
            sha256=digest(out / "bank.npz"),
        ),
    )
    print("Bank", read(out / "bank.json"), flush=True)


def train(out, model, source_hash, checkpoints=(2500, STEPS)):
    bank_path = out / "bank.npz"
    bank_hash = digest(bank_path)
    assert bank_hash == read(out / "bank.json")["sha256"]
    with np.load(bank_path) as bank:
        ends, focus = bank["ends"], bank["focus"]
        cdf = np.cumsum(bank["weight"])
        cdf /= cdf[-1]
        obs, act, initial = (
            torch.as_tensor(bank[k], device=model.device)
            for k in ("obs", "actions", "episode_start")
        )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0003)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    params, averaged = list(model.parameters()), list(ema.parameters())
    rng = np.random.default_rng(633024)
    torch.manual_seed(633028)
    beta = 2 ** (-1 / 1000)
    model.train()
    final_step = max(checkpoints)
    saved = {}
    for step in range(1, final_step + 1):
        ep = np.searchsorted(cdf, rng.random(BATCH), side="right")
        t, correction = sample_chunks(rng, ep, ends, focus)
        frames = t[:, None] + np.arange(4)
        stop = ends[ep + 1, None]
        ids = torch.as_tensor(np.minimum(frames, stop - 1), device=model.device)
        mask = torch.as_tensor(np.repeat(frames < stop, 2, axis=1), device=model.device)
        encoded = model.encode(
            obs[torch.as_tensor(t, device=model.device)],
            initial[torch.as_tensor(ep, device=model.device)],
        )
        loss = (
            model.denoising_loss(encoded, act[ids].reshape(BATCH, 8), mask)
            * torch.as_tensor(correction, device=model.device)
        ).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            torch._foreach_lerp_(averaged, params, (1 - beta) / (1 - beta**step))
        if step in checkpoints:
            if not torch.isfinite(loss):
                raise FloatingPointError(step)
            cfg = dict(ema.cfg)
            # The legacy plunger loader assumes exactly two action coordinates.
            if cfg.pop("action_dim", 2) != 2:
                raise ValueError("Expected the original two-coordinate plunger action")
            payload = dict(
                actor_config=cfg, actor={k: v.cpu() for k, v in ema.state_dict().items()}
            )
            atomic(out / f"ema-{step}.pt", lambda f, state=payload: torch.save(state, f))
            saved[step] = digest(out / f"ema-{step}.pt")
            print("Trained", step, "loss", float(loss.detach()), flush=True)
    record(
        out / "fit.json",
        dict(
            source_sha256=source_hash,
            bank_sha256=bank_hash,
            adapted_sha256=saved[final_step],
            checkpoints=saved,
            updates=final_step,
            lr=0.0003,
            batch=BATCH,
            ema_half_life=1000,
        ),
    )


def evaluate(out, label, model, model_hash):
    xy = uniform(MAP_N, 729153)
    repeated = uniform(PANEL_N, 830124)
    all_coords = np.concatenate((xy, repeated, uniform(TRAIN_N, 728231), uniform(65536, 81453)))
    assert len(np.unique(all_coords, axis=0)) == len(all_coords)
    o, _ = execute(model, xy, 611190)
    panel, _ = execute(model, np.repeat(repeated, REPEATS, axis=0), 746112)
    panel = panel.reshape(PANEL_N, REPEATS)
    metrics = summarize(panel, repeated, np.full(PANEL_N, 0.5))
    write_npz(
        out / f"{label}-outcomes.npz",
        xy=xy,
        outcomes=o,
        repeated_xy=repeated,
        repeated_outcomes=panel,
    )
    record(
        out / f"{label}.json",
        dict(
            checkpoint_sha256=model_hash,
            results_sha256=digest(out / f"{label}-outcomes.npz"),
            distinct_map_starts=len(xy),
            repeated_starts=len(repeated),
            rollouts_per_repeated_start=REPEATS,
            **metrics,
        ),
    )
    print(label, metrics, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("design", type=Path)
    ap.add_argument("index", type=int)
    ap.add_argument("stage", choices=["bank", "fit", "before", "after", "all"])
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
    design = read(args.design)
    item = design["sources"][args.index]
    folder = args.design.parent / item["name"]
    folder.mkdir(exist_ok=True)
    path = Path(item["path"])
    assert digest(path) == item["sha256"]
    for stage in ["bank", "fit", "before", "after"] if args.stage == "all" else [args.stage]:
        if (folder / (stage + ".json")).is_file():
            print("Existing", stage, flush=True)
            continue
        if stage == "after":
            path = folder / f"ema-{STEPS}.pt"
            assert digest(path) == read(folder / "fit.json")["adapted_sha256"]
        model = load_policy(path, args.device)
        assert (model.obs_dim, model.start_dim, model.cfg["hidden"]) == (26, 23, item["width"])
        if stage == "bank":
            prepare(folder, model)
        elif stage == "fit":
            train(folder, model, item["sha256"])
        else:
            evaluate(folder, stage, model, digest(path))


if __name__ == "__main__":
    main()
