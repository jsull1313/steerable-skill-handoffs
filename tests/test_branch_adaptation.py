import numpy as np
import torch

from plunger_bc.batched import MirroredBatch
from plunger_bc.policy import load_policy
from plunger_bc.rollout_evaluation import rollout
from studies.branch_adaptation import branching
from studies.policy_adaptation import lucas
from studies.policy_adaptation.run import ROOT


def test_fork_matches_action_replay_and_retains_original_condition():
    torch.set_num_threads(1)
    actor = load_policy(ROOT / "models/clearance-smooth.pt")
    layouts = np.array([[-0.66, 0.13], [0.55, -0.31]])
    roots, steps, coords, lengths, _, saved = branching.sample_histories(actor, layouts, 0, 321)
    native = np.repeat(layouts, lucas.GROUP, axis=0)
    o, d, _, _ = rollout(actor, native, 0, noise_seed=321)
    ids = np.arange(len(native)).reshape(-1, lucas.GROUP)[:, :9]
    np.testing.assert_array_equal(roots, o[ids])
    assert steps == d[ids].sum()
    np.testing.assert_array_equal(lengths, d[ids[:, 7:].ravel()])
    _, d, actions, _ = rollout(
        actor, native[ids.ravel()], 0, episode_ids=ids.ravel(), noise_seed=321
    )
    parents = np.arange(ids.size).reshape(ids.shape)[:, 7:].ravel()
    offsets = np.r_[0, np.cumsum(d, dtype=np.int64)]
    restored = MirroredBatch(coords)
    original_condition = restored.raw() / np.float32(2)
    for i, row in enumerate(parents):
        replay = MirroredBatch(coords[i : i + 1])
        for command in actions[offsets[row] : offsets[row] + saved["steps"][i]]:
            replay.step(command[None])
        for key in branching.STATE:
            np.testing.assert_array_equal(getattr(replay, key), saved[key][i : i + 1])
            getattr(restored, key)[i] = saved[key][i]
    endings, suffix_steps, tape = branching.continue_siblings(actor, coords, saved, 3, 0, 321)
    assert len(tape) == actor.denoise and len(tape[0][0]) == 3 * len(coords)
    enc = actor.encode(restored.features(), original_condition).repeat_interleave(3, dim=0)
    torch.testing.assert_close(tape[0][1], enc, rtol=0, atol=0)
    # Check each completed suffix and its charged duration against a separately restored row.
    total = 0
    for i, group in enumerate(endings):
        for j, outcome in enumerate(group):
            replay = MirroredBatch(coords[i : i + 1])
            for key in branching.STATE:
                getattr(replay, key)[:] = saved[key][i]
            result, elapsed, suffix_actions, _ = rollout(
                actor,
                coords[i : i + 1],
                i * 64 + j,
                batch_factory=lambda _, env=replay: env,
                initial_condition=original_condition[i : i + 1],
                noise_seed=1_000_321,
            )
            assert outcome == result[0] and elapsed[0] == len(suffix_actions)
            total += elapsed.item()
    assert total == suffix_steps


def test_reference_at_layout_and_baseline_at_history():
    references = np.array([[1] * 7, [0] * 7])
    outcomes = np.array([[0, 1, -1], [1, 1, 1], [0, 1, -1], [1, 0, 0]])
    rewards = np.array([[6, 1.625, 0], [1.625] * 3, [1.625, 6, 0], [6, 1.625, 1.625]])
    expected = rewards - (rewards.sum(1, keepdims=True) - rewards) / 2
    np.testing.assert_allclose(branching.advantages(references, outcomes, 1), expected)
