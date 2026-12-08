"""Shared frozen assets and disjoint validation and confirmation panels."""

from types import SimpleNamespace

from plunger_bc.files import digest, read
from studies.claw_round.common import OUT as OUT
from studies.claw_round.common import PRIOR, SOURCE, checkpoint
from studies.policy_adaptation import evaluation

PREVIOUS = PRIOR.parent / "claw-six-20261207-jFm2h9"
RULES = ("score", "diverse", "uniform-prefix")
ACTOR_SEEDS = (20, 21, 22)
BANK_SEEDS = (0, 1, 2)


def verified(path):
    if digest(path) != read(path.with_suffix(".json"))["sha256"]:
        raise ValueError(f"Checkpoint mismatch: {path}")
    return path


def panel(folder, path, split):
    n, r, offset = {
        "validation": (128, 64, 2161000),
        "confirm": (512, 256, 2171000),
        "reuse": (128, 64, 2181000),
    }[split]
    design = SimpleNamespace(
        test_starts=n, test_repeats=r, chain_starts=64, chain_repeats=2, panel_seed_offset=offset
    )
    return evaluation.evaluate(folder, path, design, evaluation.steering_assets(SOURCE))


def adaptation(seed, actor):
    if actor == "source":
        return checkpoint("adapt", seed, 2500)
    return verified(PREVIOUS / f"acquire/s{seed}/{actor}/ema-25000.pt")
