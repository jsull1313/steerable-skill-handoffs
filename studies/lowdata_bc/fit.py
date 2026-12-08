"""Interleave all four methods for one bank and architecture, with resumable training."""

import copy
import sys

import numpy as np
import torch

from plunger_bc.files import atomic, digest, read, record
from plunger_bc.policy import make_policy
from studies.atlas_bc.fair_training import sample_chunks
from studies.lowdata_bc.design import BANKS, METHODS, SIZES, WIDTHS, bank_folder, checkpoints
from studies.lowdata_bc.evaluate import evaluate


def inputs(folder, method):
    design = read(folder / "design.json")
    if method == "donor-diverse":
        base = folder / "diverse/full"
        cache = base / "augmented"
        view = base / "generic/banks/self/view.npz"
        with np.load(view) as f:
            w = f["episode_weight"]
            np.testing.assert_array_equal(f["ids"], np.arange(len(w)))
        with np.load(cache / "learned-focus.npz") as f:
            assert int(f["chunk"]) == 4
            anchors = f["anchors"]
        covered = np.unique(np.load(cache / "side.npy")).size / 2
        label = method if covered == 1 else method + "-observed-side-only"
    else:
        cache = folder / "original"
        view = folder / "sampling.npz"
        with np.load(view) as f:
            w = f[method]
        anchors = None
        covered = design.get(method + "_target_covered", 1)
        label = method if covered == 1 else method + "-supported-only"
    obs, act, initial, duration = [
        np.load(cache / (key + ".npy"), mmap_mode="r")
        for key in ("obs", "actions", "episode_start", "duration")
    ]
    ends = np.r_[0, np.cumsum(duration, dtype=np.int64)]
    assert len(w) == len(duration) and np.isfinite(w).all() and np.all(w >= 0)
    np.testing.assert_allclose(w.sum(), 1)
    cdf = np.cumsum(w, dtype=float)
    cdf /= cdf[-1]
    return (obs, act, initial, ends, cdf, anchors), dict(
        label=label,
        sampling_sha256=digest(view),
        source=design["source_sha256"],
        effective_episodes=float(1 / np.sum(w * w)),
        observed_target_mass=covered,
    )


def train_until(dest, batch, meta, arch, width, rep, step, *, batch_size=256):
    obs, act, initial, ends, cdf, anchors = batch
    seed = 20 + rep
    torch.manual_seed(633023 + 1009 * seed)
    model = make_policy(architecture=arch, obs_dim=33, start_dim=30, hidden=width)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    rng = np.random.default_rng(633024 + 1009 * seed)
    torch.manual_seed(633028 + 1009 * seed)
    resume = dest / "resume.pt"
    signature = (arch, width, seed, meta, batch_size)
    done = 0
    if resume.exists():
        saved = torch.load(resume, weights_only=True, map_location="cpu")
        if saved["signature"] != signature:
            raise ValueError(f"Training signature mismatch in {resume}")
        done = saved["step"]
        model.load_state_dict(saved["model"])
        ema.load_state_dict(saved["ema"])
        opt.load_state_dict(saved["opt"])
        rng.bit_generator.state = saved["rng"]
        torch.set_rng_state(saved["torch_rng"])
    if done > step:
        raise ValueError(f"Missing earlier checkpoint before saved update {done}")
    params, averaged = list(model.parameters()), list(ema.parameters())
    offsets = np.arange(model.chunk)
    beta = 2 ** (-1 / 1000)
    for update in range(done + 1, step + 1):
        ep = np.searchsorted(cdf, rng.random(batch_size), side="right")
        t, correction = sample_chunks(rng, ep, ends, anchors)
        ids = t[:, None] + offsets
        stop = ends[ep + 1, None]
        actions = torch.from_numpy(act[np.minimum(ids, stop - 1)].reshape(batch_size, -1))
        mask = torch.from_numpy(np.repeat(ids < stop, 2, axis=1))
        loss = model.denoising_loss(model.encode(obs[t], initial[ep]), actions, mask)
        loss = (loss * torch.from_numpy(correction)).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(averaged, params, (1 - beta) / (1 - beta**update))
        if update % 5000 == 0 or update == step:
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss in {dest} at {update}")
            payload = dict(
                signature=signature,
                step=update,
                model=model.state_dict(),
                ema=ema.state_dict(),
                opt=opt.state_dict(),
                rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
            )
            atomic(resume, lambda f, p=payload: torch.save(p, f))
    path = dest / f"ema-{step}.pt"
    payload = dict(
        actor_config=ema.cfg,
        actor=ema.state_dict(),
        step=step,
        method=meta["label"],
        architecture=arch,
        n_parameters=sum(p.numel() for p in params),
    )
    atomic(path, lambda f: torch.save(payload, f))
    return path


def run(index, arch, size):
    expert, n, rep = BANKS[index]
    folder = bank_folder(index)
    width = WIDTHS[arch][SIZES.index(size)]
    batches = {method: inputs(folder, method) for method in METHODS}
    for step in checkpoints(n):
        for method, (batch, meta) in batches.items():
            dest = folder / "fits" / meta["label"] / f"{arch}-{size}"
            checkpoint = dest / f"ema-{step}.pt"
            summary = dest / f"u{step}/metrics.json"
            if summary.exists():
                assert read(summary)["checkpoint_sha256"] == digest(checkpoint)
                continue
            if not checkpoint.exists():
                train_until(dest, batch, meta, arch, width, rep, step)
            evaluate(checkpoint, folder, expert, n, rep, method, meta)
            print(expert, n, rep, meta["label"], arch, size, step, flush=True)
    record(
        folder / f"complete-{arch}-{size}.json",
        dict(
            expert=expert,
            originals=n,
            replicate=rep,
            architecture=arch,
            width=width,
            checkpoints=checkpoints(n),
            methods=[m["label"] for _, m in batches.values()],
        ),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    run(int(sys.argv[1]), sys.argv[2], sys.argv[3])
