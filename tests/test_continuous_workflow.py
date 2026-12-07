import numpy as np
import pytest

from plunger_bc import MirroredPlungerEnv, MirroredScene
from plunger_bc.rollout_evaluation import scores
from studies.atlas_bc.resampling import balance
from studies.atlas_bc.surfaces import fit_band


def test_default_reset_draws_continuous_mirrored_layouts():
    with MirroredPlungerEnv() as env:
        first, _ = env.reset(seed=27)
        scene = MirroredScene.sample_uniform(np.random.default_rng(27))
        manual, _ = env.reset(options={"scene": scene})
        np.testing.assert_array_equal(first, manual)
        blue = []
        for _ in range(128):
            env.reset()
            blue.append(env.box("blue")[0])
        assert len(set(blue)) == len(blue)


def test_nearest_weights_split_duplicate_demos_and_handle_missing_support():
    coords = np.array([(-0.6, 0), (-0.6, 0), (-0.6, 0), (0.6, 0), (0.6, 0)])
    right = np.array([True, True, False, True, False])
    weights, _ = balance(coords, right)
    np.testing.assert_allclose(weights, [0.125, 0.125, 0.25, 0.25, 0.25])
    specialist = coords[:, 0] < 0
    with pytest.raises(ValueError, match="no observed"):
        balance(coords, specialist)
    weights, groups = balance(coords, specialist, condition_on_support=True)
    np.testing.assert_allclose([row["target_mass"] for row in groups], [0, 0.5, 0.5, 0])
    np.testing.assert_allclose(weights, [1 / 6, 1 / 6, 1 / 6, 0.25, 0.25])


def test_failure_is_in_clearance_denominator_and_has_no_direction():
    labels = np.array([-1, -1, 0, 1])
    report = scores(labels)
    assert report["success"] == report["right_given_success"] == 0.5
    assert scores(labels[:2])["right_given_success"] is None
    grid, info = fit_band(np.empty((0, 2)), labels[:0], np.zeros(0, bool), (0.32, 0.95))
    assert np.isnan(grid).all() and info["trials"] == 0
