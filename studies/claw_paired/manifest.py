"""Independent CPU jobs and their success dependencies for the two follow-ups."""

import json
import sys


def replication():
    jobs = []
    for case in ("e04", "e17"):
        for bank in range(3):
            prefix = f"{case}b{bank}"
            params = [case, str(bank)]
            jobs.append([prefix, ["replicate", "prepare", *params], [], 13])
            for seed in (20, 21, 22):
                jobs.append(
                    [
                        f"{prefix}s{seed}",
                        ["replicate", "pair", *params, str(seed)],
                        [prefix],
                        13 if case == "e04" else 4,
                    ]
                )
    parents = [name for name, args, _, _ in jobs if args[1] == "pair"]
    jobs.append(["rep-summary", ["summary", "replication"], parents, 2])
    return jobs


def steering():
    jobs = []
    for actor in ("continue", "expert04"):
        for seed in range(3):
            for budget in (25, 100):
                prefix = f"{actor[:3]}{seed}p{budget}"
                params = [actor, str(seed), str(budget)]
                tune = prefix + "v"
                jobs.append([tune, ["steer", "tune", *params], [], 3])
                controls = []
                for group in ("early", "late", "gates"):
                    name = prefix + group
                    jobs.append([name, ["steer", "control", *params, group], [tune], 3])
                    controls.append(name)
                jobs.append([prefix, ["steer", "test", *params], controls, 3])
    parents = [name for name, args, _, _ in jobs if args[1] == "test"]
    jobs.append(["steer-summary", ["summary", "steering"], parents, 2])
    return jobs


if __name__ == "__main__":
    print(json.dumps({"replication": replication, "steering": steering}[sys.argv[1]]()))
