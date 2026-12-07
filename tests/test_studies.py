from pathlib import Path

import numpy as np
import torch

from plunger_bc.analysis import verify
from plunger_bc.datasets import make_views
from plunger_bc.evaluation import scene_metrics
from plunger_bc.policy import DiffusionPolicy, load_policy
from plunger_bc.training import fit_checkpoints

ROOT = Path(__file__).resolve().parents[1]


def test_all_expert_views_and_saved_panels():
    verify(ROOT)
    s, p = make_views()
    assert len(s) == 6
    assert p["episode_ids"].shape == (14, 960, 50)
    assert np.all(p["right_counts"].sum((1, 2)) == 24000)


def test_report_placement_success_even_when_direction_is_undefined():
    o = np.array([[-1, -1], [0, 0]])
    r = scene_metrics(o, np.array([0.5, 0]))
    assert r["valid_scenes"] == 1 and r["success"] == 0.5
    assert r["noise_corrected_scene_rmse"] == 0 and r["joint_rmse"] > 0


def test_checkpoint_can_be_loaded_and_sampled(tmp_path):
    for width, params in ((32, 3368), (128, 25736), (384, 175496)):
        model = DiffusionPolicy(hidden=width)
        assert sum(p.numel() for p in model.parameters()) == params
        path = tmp_path / f"{width}.pt"
        torch.save(dict(actor_config=model.cfg, actor=model.state_dict()), path)
        actor = load_policy(path)
        encoded = actor.encode(np.zeros(26), np.zeros(23))
        assert (encoded[:, -4:] == 0).all()
        a = actor.sample(encoded, generator=torch.Generator().manual_seed(19))
        assert a.shape == (1, 4, 2) and a.abs().max() <= 1


def test_resumed_training_matches_continuous_updates():
    rng = np.random.default_rng(18)
    data = dict(
        duration=np.array([3, 4]),
        obs=rng.random((7, 26), dtype=np.float32),
        actions=rng.random((7, 2), dtype=np.float32),
        episode_start=rng.random((2, 23), dtype=np.float32),
    )
    import copy

    state = {}

    def save(step, model, opt, generator):
        state.update(
            actor_config=model.cfg,
            actor=copy.deepcopy(model.state_dict()),
            optimizer=copy.deepcopy(opt.state_dict()),
            sampler_rng=generator.bit_generator.state,
            torch_rng=torch.get_rng_state(),
            updates=step,
        )

    ids = np.arange(2)
    list(fit_checkpoints(data, ids, [2], hidden=32, denoising_seed=31, save_state=save))
    _, resume = next(fit_checkpoints(data, ids, [4], hidden=32, denoising_seed=31, resume=state))
    _, control = next(fit_checkpoints(data, ids, [4], hidden=32, denoising_seed=31))
    assert all(torch.equal(p, control.state_dict()[k]) for k, p in resume.state_dict().items())
