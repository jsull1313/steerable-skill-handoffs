"""Regression checks for outcome scoring, reflection, and bounded-action learning."""

from math import comb

import numpy as np
import torch
from core import SCENES, Batch, metrics
from frames import canonical
from hindsight import transition_metrics
from losses import clean_logits, normalized_cross_entropy
from native_fit import Project, reflected
from precision import fixed_grid_interval
from targets import probability

from plunger_bc.policy import DiffusionPolicy


def test_cell_error_debiases_in_expectation():
    n = 9
    for q, t in [(0.0, 0.5), (0.3, 0.8), (0.5, 0.5), (0.9, 0.2), (1.0, 1.0)]:
        estimates = []
        masses = []
        for hits in range(n + 1):
            episodes = np.array([[1] * hits + [0] * (n - hits)], dtype=np.int8)
            m = metrics(episodes, t)
            estimates.append(m["corrected_mse"])
            ci = fixed_grid_interval(episodes, t)
            np.testing.assert_allclose(ci["estimate"], estimates[-1], atol=1e-14)
            masses.append(comb(n, hits) * q**hits * (1 - q) ** (n - hits))
        np.testing.assert_allclose(np.dot(estimates, masses), (q - t) ** 2, atol=1e-14)


def test_commands_failure_conditioning_and_asymmetric_surfaces():
    o = np.array([[0, 1], [0, -1], [1, 0], [-1, -1]])
    m = transition_metrics(o, np.array([0.9, 0.25, 0.75, 0.5]))
    assert m["correct_pairs"] == 1 and m["valid"] == 3
    np.testing.assert_allclose(m["success"], (1 + 0.75 + 1) / 4)
    np.testing.assert_allclose(m["right"], (0.9 + 0 + 0.25) / (1 + 0.75 + 1))
    assert m["min_success"] == 0


def test_canonical_frame_matches_native_mirror():
    actor = DiffusionPolicy(hidden=32)
    cell = 85
    pair = 959 - cell
    a = Batch([SCENES[cell]], 1)
    b = Batch([SCENES[pair]], 1)
    sa = a.raw() / 2
    sb = b.raw() / 2
    for dx in [-0.5, 0.3, 0.8, 0.0]:
        a.step(np.array([[dx, -1]], np.float32))
        b.step(np.array([[-dx, -1]], np.float32))
        x = canonical(actor, a.features(), sa, [-1])
        y = actor.encode(b.features(), sb)
        # The native derived offsets subtract separately rounded float32
        # box edges, then magnify the difference by four.
        torch.testing.assert_close(x, y, atol=5e-7, rtol=0)


def test_tied_denoiser_and_unclipped_logistic_gradient():
    actor = DiffusionPolicy(hidden=32)
    projection = Project(actor)
    projection.apply(actor)
    x = torch.randn(13, actor.head[0].in_features)
    z = actor.head(x)
    zm = actor.head(reflected(x, actor))
    torch.testing.assert_close(zm, z * projection.sign, atol=3e-6, rtol=3e-6)
    enc = torch.randn(5, actor.encoded_dim)
    noise = torch.randn(5, actor.dim)
    step = torch.arange(5)
    torch.testing.assert_close(
        clean_logits(actor, enc, noise, step).tanh(), actor.clean(enc, noise, step)
    )
    logits = torch.tensor([20.0, -20.0], requires_grad=True)
    target = torch.tensor([-1.0, 1.0])
    normalized_cross_entropy(logits, target).sum().backward()
    torch.testing.assert_close(logits.grad, logits.detach().tanh() - target)


def test_target_grid_order_and_continuous_gate():
    p = np.array([s.purple for s in SCENES])
    y = np.array([s.plunger for s in SCENES])
    np.testing.assert_array_equal(probability("purple-side-split", p, y), p > 0)
    ramp = probability("continuous-ramp", p, y).reshape(30, 32)
    np.testing.assert_allclose(ramp[:, [0, -1]], np.tile([0.2, 0.8], (30, 1)))


def test_two_continuation_denoising_posterior():
    from mixture_motor import posterior_target

    left = torch.tensor([[-1.0, 0.0]]).repeat(4, 1)
    right = -left
    q = torch.tensor([0.0, 1.0, 0.5, 0.8])
    posterior = posterior_target(
        torch.zeros_like(left), left, right, q, torch.ones(4, 1), torch.ones(4, 1)
    )
    torch.testing.assert_close(posterior[:, 0], torch.tensor([-1.0, 1.0, 0.0, 0.6]))


def test_gate_calibration_on_the_outcome_simplex():
    from calibrated_gate import gated

    target = np.array([0.8, 0.5, 0.2])
    left = np.array([[1.0, 0.0, 0.0], [0.8, 0.1, 0.1], [0.3, 0.6, 0.1]])
    right = np.array([[0.0, 1.0, 0.0], [0.1, 0.8, 0.1], [0.3, 0.6, 0.1]])
    g, feasible = gated(target, left, right)
    np.testing.assert_allclose(g["joint"], [0.8, 0.5, 0.2])
    np.testing.assert_allclose(g["conditional"][:2], [0.8, 0.5])
    assert feasible == 2


def test_same_start_waiting_and_worst_side_credit():
    from rarity import episode_rewards

    # Independent reference counts left/right are (3, 1), then (1, 1).
    o = np.array([[0, 0, 0, 1, 0, 1, -1], [0, 1, -1, -1, 0, 1, -1]])
    w = episode_rewards(o, 4, "waiting", eta=0.1)
    np.testing.assert_allclose(w[0], [0.1 + 0.25 * (7 / 4) ** 2, 0.1 + 0.25 * (7 / 2) ** 2, 0])
    rare = episode_rewards(o, 4, "worst-side", eta=0.1)
    np.testing.assert_allclose(rare, [[0.1, 1.1, 0], [0.6, 0.6, 0]])


def test_readout_freezes_hidden_features_and_other_actions():
    from copy import deepcopy

    from distill import prediction
    from readout import fit_readout

    torch.manual_seed(139)
    actor = DiffusionPolicy(hidden=32)
    teacher = deepcopy(actor)
    with torch.no_grad():
        teacher.head[4].bias[:2] += torch.tensor([0.4, -0.3])
    x = torch.randn(96, actor.encoded_dim)
    target = prediction(teacher, x).detach()
    old = deepcopy(actor.state_dict())
    before = (prediction(actor, x)[:, :2] - target[:, :2]).square().mean().item()
    fit_readout(actor, x, target, "irls")
    after = (prediction(actor, x)[:, :2] - target[:, :2]).square().mean().item()
    assert after < before * 0.01
    for key, t in actor.state_dict().items():
        if key in ("head.4.weight", "head.4.bias"):
            torch.testing.assert_close(t[2:], old[key][2:], rtol=0, atol=0)
        else:
            torch.testing.assert_close(t, old[key], rtol=0, atol=0)


def test_native_calibration_folds_into_existing_weights(tmp_path):
    from core import save_actor
    from native_calibrate import adjusted

    torch.manual_seed(143)
    actor = DiffusionPolicy(hidden=32)
    path = tmp_path / "actor.pt"
    save_actor(path, actor)
    rel, suction, gain = 0.7, 0.15, 1.1
    mod = adjusted(path, (rel, suction, gain))
    x = torch.randn(19, actor.head[0].in_features)
    transformed = x.clone()
    red = x[:, 1] + x[:, 3] / 2
    transformed[:, 0] = red + rel * (x[:, 0] - red)
    transformed[:, 15] *= rel
    expected = actor.head(transformed).detach()
    expected[:, ::2] *= gain
    expected[:, 1::2] += suction
    torch.testing.assert_close(mod.head(x), expected, rtol=2e-6, atol=2e-6)


def test_branch_coverage_and_truncated_wait():
    from operational import from_outcomes

    balanced = from_outcomes(np.array([[0, 1]]), enumerated=True)
    np.testing.assert_allclose(balanced["requested_side_in_8"], 1 - 0.5**8)
    np.testing.assert_allclose(balanced["waiting_capped_at_16"], 2 * (1 - 0.5**16))
    fixed = from_outcomes(np.array([[1, 1]]), enumerated=True)
    np.testing.assert_allclose(fixed["requested_side_in_8"], 0.5)
    np.testing.assert_allclose(fixed["waiting_capped_at_16"], 8.5)


def test_simultaneous_bound_inverts_exact_binomial_tail():
    from exhaustive_native import simultaneous_absolute_bound

    upper = simultaneous_absolute_bound(np.array([[0, 1, -1, -1]]))
    np.testing.assert_allclose(upper, np.sqrt(0.975) - 0.5, atol=1e-10)


def test_surface_estimator_uses_measured_labels_for_periodic_and_unknown_cells():
    from fit_surface import fit

    col, row = np.indices((30, 32))
    truth = (col + row) % 2
    n = np.zeros(960, int)
    n[np.random.default_rng(22).choice(960, 192, replace=False)] = 8
    prediction, detail = fit(truth.ravel() * n, n, conservative=True)
    assert detail["spatial_model"].startswith("alternating-tiles")
    assert np.max(np.abs(prediction - truth.ravel())) < 0.002
