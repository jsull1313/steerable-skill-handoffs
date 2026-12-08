import numpy as np
import pytest

from studies.atlas_bc.fair_training import sample_chunks, train


@pytest.mark.parametrize("retired", ["historical", "trajectory"])
def test_handoff_trainer_rejects_retired_focus(retired, tmp_path):
    with pytest.raises(ValueError, match="learned decision scorer"):
        train(tmp_path, tmp_path, "bank", 0, 0, time_sampling=retired)


def test_named_expert_selects_full_method_and_keeps_numbered_ablations(monkeypatch):
    pytest.importorskip("scipy")
    from studies.atlas_bc import verified_trial as trial

    calls = []
    monkeypatch.setattr(trial, "execute_fit", lambda case, arm: calls.append((case, arm)))
    trial.main(["fit", "--expert", "17"])
    trial.main(["fit", "5"])
    trial.main(["fit", "3"])
    assert calls == [(1, "splice-adaptive"), (1, "splice-adaptive"), (1, "adaptive")]


def test_time_mixture_preserves_uniform_objective_and_handles_short_traces():
    ends = np.array([0, 8, 10, 11])
    anchors = np.array([4, -1, -1])
    ep = np.repeat(np.arange(3), 30_000)
    ticks, importance = sample_chunks(np.random.default_rng(3), ep, ends, anchors)
    hits = ticks == anchors[ep]
    assert np.mean(hits[ep == 0]) == pytest.approx(0.34375, abs=0.013)
    np.testing.assert_allclose(importance[ep == 0], np.where(hits[ep == 0], 1 / 2.75, 4 / 3))
    np.testing.assert_allclose(importance[ep != 0], 1)
    assert set(ticks[ep == 1]) == {8, 9}
    assert np.mean((importance * hits)[ep == 0]) == pytest.approx(0.125, abs=0.012)


@pytest.mark.parametrize("fork", [0, 3, 7])
def test_splice_search_follows_observed_fork_for_three_terminal_labels(fork):
    pytest.importorskip("scipy")
    from studies.atlas_bc.verified_splices import propose

    labels = np.array(["north", "south", "east"])
    n, length = len(labels), 8
    state = np.tile(np.arange(length), n)
    action = np.zeros((n, length))
    action[:, fork] = [3, -2, 1]
    traces = dict(obs=state, actions=action.ravel(), ends=np.arange(n + 1) * length)
    rows = list(propose(traces, labels, np.random.default_rng(42), n, attempts=1))
    assert len(rows) == n
    assert all(t == u == fork and labels[i] != labels[j] == target for i, t, j, u, target in rows)
    traces["actions"] = np.ones(n * length)
    assert list(propose(traces, labels, np.random.default_rng(42), n)) == []


def test_verified_trial_uses_learned_sampler_without_event_metadata(tmp_path, monkeypatch):
    pytest.importorskip("scipy")
    from plunger_bc.files import record
    from studies.atlas_bc import verified_trial as trial

    monkeypatch.setattr(trial, "ROOT", tmp_path)
    folder = tmp_path / "learned-focus" / "e04"
    original = folder / "original"
    original.mkdir(parents=True)
    for key, value in dict(
        obs=np.zeros((4, 3)),
        actions=np.zeros((4, 2)),
        episode_start=np.zeros((2, 1)),
        scene=np.array([[-0.7, 0], [0.7, 0]]),
        duration=[2, 2],
        side=[False, True],
    ).items():
        np.save(original / (key + ".npy"), value)
    cache = folder / "augmented"
    trial.add_episodes(cache, trial.bank(original), [])
    record(cache / "ready.json", {"bank": "test"})
    received = []
    monkeypatch.setattr(trial, "train", lambda *args, **kwargs: received.append((args, kwargs)))
    trial.execute_fit(0, "splice-nearest")
    assert received[0][0][1] == cache
    assert received[0][1] == {"time_sampling": "learned"}
    assert not (cache / "anchor.npy").exists()


def test_cross_fitted_learned_focus_on_distinct_histories_and_three_outcomes(monkeypatch):
    pytest.importorskip("scipy")
    import torch

    from studies.atlas_bc import learned_decisions as learned

    episodes = 18
    labels = np.tile(["a", "b", "c"], episodes // 3)
    # Each lineage has one episode of each outcome, each with its own starting observation.
    lineage = np.repeat(np.arange(episodes // 3), 3)
    lengths = np.full(episodes, 9)
    lengths[-1] = 1
    ends = np.r_[0, lengths.cumsum()]
    obs = np.repeat(np.arange(episodes), lengths)[:, None].astype("float32")
    actions = np.zeros((len(obs), 3), dtype="float32")
    expected = ends[:-1] + 4 * (np.arange(episodes) % 2)
    for ep in range(episodes - 1):
        actions[expected[ep], ep % 3] = 1
    actions[4, 0] = 1  # Tie on the first episode; preserve the earlier chunk.
    groups = learned.independent_groups(obs[ends[:-1]], lineage)
    fit_ids = []

    def fixed_head(features, y, classes):
        fit_ids.append(np.unique(features[:, 0]).astype(int))
        dim = features.shape[1]
        with torch.no_grad():
            model = torch.nn.Linear(dim, classes, bias=False)
            model.weight.zero_()
            # h contains 2 observations and the previous 4x3 actions.
            if dim == 26:
                model.weight[:, 14:17] = 4 * torch.eye(classes)
        return model.eval(), torch.zeros(dim), torch.ones(dim)

    monkeypatch.setattr(learned, "_fit", fixed_head)
    observed_folds = []
    score = learned._score

    def check_heldout(obs, actions, ends, ep, *args):
        assert not np.intersect1d(groups[fit_ids[-1]], groups[ep]).size
        observed_folds.extend(ep)
        return score(obs, actions, ends, ep, *args)

    monkeypatch.setattr(learned, "_score", check_heldout)
    anchors, gain = learned.learned_anchors(obs, actions, ends, labels, groups)
    np.testing.assert_array_equal(anchors[:-1], expected[:-1])
    assert sorted(observed_folds) == list(range(episodes - 1))
    assert (gain[:-1] > 0).all() and np.isnan(gain[-1]) and anchors[-1] == -1


def test_grouping_and_unavailable_outcomes_fall_back_to_uniform(monkeypatch):
    pytest.importorskip("scipy")
    from studies.atlas_bc import learned_decisions as learned

    groups = learned.independent_groups([[1], [1], [2], [3]], [10, 11, 11, 12])
    assert groups[0] == groups[1] == groups[2] != groups[3]
    obs = np.zeros((16, 2), dtype="float32")
    monkeypatch.setattr(learned, "_fit", lambda *args: pytest.fail("No supported predictor fit"))
    anchors, gain = learned.learned_anchors(
        obs, obs, np.arange(5) * 4, ["a", "a", "a", "b"], groups
    )
    assert (anchors == -1).all() and np.isnan(gain).all()
