import numpy as np
import torch

from plunger_bc.batched import MirroredBatch
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import rollout
from studies.policy_adaptation import cloning, lucas
from studies.policy_adaptation.run import ROOT


def test_split_reference_reward_and_failure_baseline():
    # Seven right references. Switch the order for a second layout.
    scored = [0, 1, -1, -1, -1, -1, -1, -1]
    labels = np.array([[1] * 7 + scored, [0] * 7 + scored])
    calculated = lucas.advantages(labels, eta=1)
    rewards = np.array([[6, 1.625] + [0] * 6, [1.625, 6] + [0] * 6])
    np.testing.assert_allclose(calculated, rewards - (rewards.sum(1, keepdims=True) - rewards) / 7)
    assert lucas.advantages(np.ones((1, 15), int), eta=1).max() == 0


def test_self_bank_records_native_trajectories_and_correct_chunk_offsets(tmp_path):
    torch.set_num_threads(1)
    actor = load_policy(ROOT / "models/clearance-b-specialist.pt")
    xy = np.array([[[-0.66, 0.13], [0.55, -0.31]], [[0.47, 0.52], [-0.85, -0.39]]])
    cloning.collect(tmp_path, actor, xy, 7715)
    cache = tmp_path / "cache"
    lengths = np.load(cache / "duration.npy")
    ends = np.r_[0, lengths.cumsum()]
    starts = np.load(cache / "scene.npy")
    observations = np.load(cache / "obs.npy")
    actions = np.load(cache / "actions.npy")
    anchors = np.load(cache / "anchor.npy")
    with np.load(tmp_path / "bank-outcomes.npz") as recorded:
        for i, coords in enumerate(xy):
            batch = np.repeat(coords, lucas.GROUP, axis=0)
            original = rollout(actor, batch, i * len(batch), noise_seed=7715)
            np.testing.assert_array_equal(original[0], recorded["outcomes"][i].ravel())
    for i in (0, len(lengths) // 2, len(lengths) - 1):
        env = MirroredBatch(starts[i : i + 1])
        rows = slice(ends[i], ends[i + 1])
        moving = np.flatnonzero((observations[rows, 9] > 0.5) & (abs(actions[rows, 0]) > 1e-6))
        assert anchors[i] == ends[i] + 4 * (moving[0] // 4)
        for j in range(ends[i], ends[i + 1]):
            np.testing.assert_array_equal(env.features()[0], observations[j])
            env.step(actions[j : j + 1])
        assert env.done[0] and env.outcome[0] >= 0
