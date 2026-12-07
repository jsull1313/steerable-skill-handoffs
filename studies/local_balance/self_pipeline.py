"""Adaptive fine-tuning using the source's own outcomes and terminal reward only."""

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from analyze import SYM, load
from core import OUT, array_record, record, sha
from filelock import FileLock
from hindsight import transition_metrics
from package_policy import copy_checked
from reward_search import run as search
from sweep import sources
from symmetry import run as imitate


def fit(name, seed=927511, collection=927501):
    torch.set_num_threads(1)
    reward_seed = 996311 + seed - 927511
    dest = OUT / "self_pipeline" / f"s{seed}-c{collection}" / name
    dest.mkdir(parents=True, exist_ok=True)
    with FileLock(dest / "writer.lock"):
        if (dest / "result.json").is_file():
            return dest
        stages = []
        winner = None
        best = (-1, -1)
        total_episodes = selection = total_steps = gradient_updates = 0
        for subset, draws, vetted in [("16", 2, False), ("64", 4, True)]:
            variant = (
                f"mirror-compact-cells{subset}-n{draws}-s{seed}-c{collection}-lr0.001-u4096"
                + ("-vetted" if vetted else "")
            )
            imitate(
                (
                    name,
                    subset,
                    draws,
                    seed,
                    collection,
                    "mirror-compact",
                    0.001,
                    4096,
                    vetted,
                    False,
                    False,
                )
            )
            folder = OUT / "symmetry" / variant / name
            doc = load(folder / "result.json")
            arr = np.load(folder / "best-branches.npz")["outcomes"]
            m = transition_metrics(arr)
            q = doc["native_episodes"] + doc["reconstructed_trials"] + doc["vetted_trials"]
            total_episodes += q
            selection += doc["history"][-1]["selection_episodes"]
            total_steps += (
                doc["native_steps"]
                + doc["reconstructed_steps"]
                + doc["vetted_steps"]
                + doc["history"][-1]["selection_steps"]
            )
            gradient_updates += doc["history"][-1]["step"]
            stages.append(
                dict(
                    kind="self_imitation",
                    source=str(folder),
                    training_episodes=q,
                    selection_episodes=doc["history"][-1]["selection_episodes"],
                    metrics=m,
                )
            )
            score = (m["correct_pairs"], int((arr == [0, 1]).sum()))
            if score > best:
                winner = folder
                best = score
            if score[0] == 960:
                break
            search((name, reward_seed, 12, 25, variant))
            tag = f"s{reward_seed}-g12-k25" + ("-" + variant if variant != SYM else "")
            folder = OUT / "reward_search" / tag / name
            doc = load(folder / "result.json")
            arr = np.load(folder / "best-branches.npz")["outcomes"]
            m = transition_metrics(arr)
            total_episodes += doc["native_reward_episodes"] + doc["reconstruction_episodes"]
            total_steps += doc["environment_steps"] + doc["reconstruction_steps"]
            stages.append(
                dict(
                    kind="terminal_reward_search",
                    source=str(folder),
                    reward_and_selection_episodes=doc["native_reward_episodes"],
                    reconstruction_episodes=doc["reconstruction_episodes"],
                    metrics=m,
                )
            )
            score = (m["correct_pairs"], int((arr == [0, 1]).sum()))
            if score > best:
                winner = folder
                best = score
            if score[0] == 960:
                break
        copy_checked(winner / "best.pt", dest / "best.pt")
        arr = np.load(winner / "best-branches.npz")["outcomes"]
        array_record(dest / "best-branches.npz", outcomes=arr)
        record(
            dest / "result.json",
            dict(
                name=name,
                seed=seed,
                collection_seed=collection,
                stages=stages,
                winner=str(winner),
                sha256=sha(dest / "best.pt"),
                final=transition_metrics(arr),
                total_gradient_updates=gradient_updates,
                total_interactions_including_selection=total_episodes + selection,
                total_simulator_steps=total_steps,
            ),
        )
        return dest


def job(args):
    return str(fit(*args))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--names", nargs="+")
    p.add_argument("--which", default="factorial")
    p.add_argument("--seed", type=int, default=927511)
    p.add_argument("--collection-seed", type=int, default=927501)
    p.add_argument("--workers", type=int, default=1)
    a = p.parse_args()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        list(pool.map(job, [(n, a.seed, a.collection_seed) for n in a.names or sources(a.which)]))
