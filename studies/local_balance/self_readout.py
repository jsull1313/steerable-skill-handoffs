"""Try a single fit to the clone's own actions before its adaptive reward-only procedure."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import load
from core import OUT, array_record, record, sha
from filelock import FileLock
from hindsight import transition_metrics
from package_policy import copy_checked
from self_pipeline import fit
from sweep import sources
from symmetry import run as imitate


def run(name):
    torch.set_num_threads(1)
    seed, collection = 927511, 927501
    variant = f"self-readout-s{seed}-c{collection}"
    dest = OUT / "self_pipeline" / variant / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").exists():
            return
        imitate(
            (name, "16", 2, seed, collection, "mirror-compact", 0.001, 1, False, False, False),
            readout=True,
        )
        trial = (
            OUT
            / "symmetry"
            / f"mirror-compact-cells16-n2-s{seed}-c{collection}-lr0.001-u1-irls"
            / name
        )
        j = load(trial / "result.json")
        m = j["history"][-1]
        quick = m["correct_pairs"] == 960
        episodes = j["native_episodes"] + j["reconstructed_trials"] + m["selection_episodes"]
        steps = j["native_steps"] + j["reconstructed_steps"] + m["selection_steps"]
        stages = [dict(kind="self_readout", source=str(trial), metrics=m)]
        updates = 0
        winner = trial
        if not quick:
            fallback = fit(name, seed, collection)
            prior = load(fallback / "result.json")
            # Native source collection is cached. Charge repeated trajectory
            # reconstruction and all actual full-grid certification queries.
            episodes += prior["total_interactions_including_selection"] - j["native_episodes"]
            steps += prior["total_simulator_steps"] - j["native_steps"]
            from pathlib import Path

            winner = Path(prior["winner"])
            stages.extend(prior["stages"])
            updates = prior["total_gradient_updates"]
        copy_checked(winner / "best.pt", dest / "best.pt")
        b = np.load(winner / "best-branches.npz")["outcomes"]
        array_record(dest / "best-branches.npz", outcomes=b)
        record(
            dest / "result.json",
            dict(
                name=name,
                source_sha=j["source_sha"],
                sha256=sha(dest / "best.pt"),
                winner=str(winner),
                quick=quick,
                stages=stages,
                readout_fits=m["readout_fits"],
                total_gradient_updates=updates,
                total_interactions_including_selection=episodes,
                total_simulator_steps=steps,
                final=transition_metrics(b),
            ),
        )
        print(name, quick, updates, episodes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(run, sources("factorial")))
