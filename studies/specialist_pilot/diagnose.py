"""Audit branch timing in both matched banks and isolate the effect of focused sampling."""

import numpy as np
import torch
from design import record
from pilot import ROOT, run_fit
from rollouts import evaluate

from plunger_bc.environment import PlungerEnv


def movement_anchors(data, step_fraction):
    """Chunk containing the first observed box displacement above the threshold while held."""
    obs, ends = data["obs"], data["ends"]
    # Feature 1 is the box's horizontal position divided by 1.6.
    threshold = step_fraction * PlungerEnv.max_dx / 1.6
    anchors = []
    for start, stop in zip(ends[:-1], ends[1:], strict=True):
        delta = np.diff(obs[start:stop, 1].astype(float))
        moving = (obs[start : stop - 1, 9] > 0.5) & (abs(delta) > threshold)
        first = np.flatnonzero(moving)[0]
        anchors.append(start + 4 * (first // 4))
    return np.array(anchors)


def main():
    audit = {}
    for name, bank in [("expert_student", "expert_subset"), ("student", "synthetic")]:
        with np.load(ROOT / f"{name}-anchors.npz") as f:
            learned = f["anchor"]
        audit[name] = {}
        with np.load(ROOT / f"{bank}.npz") as data:
            side = data["side"]
            for fraction in (0.1, 0.25, 0.5):
                physical = movement_anchors(data, fraction)
                audit[name][fraction] = {
                    label: dict(
                        total=int(mask.sum()),
                        same=int(np.sum(mask & (learned == physical))),
                        earlier=int(np.sum(mask & (learned < physical))),
                        later=int(np.sum(mask & (learned > physical))),
                    )
                    for label, mask in [("left", side == 0), ("right", side == 1)]
                }
                if name == "student" and fraction == 0.25:
                    replacement = physical
    record(ROOT / "movement-audit.json", audit)
    run_fit("student_movement_025", bank="synthetic", focus_override=replacement)
    evaluate("student_movement_025")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
