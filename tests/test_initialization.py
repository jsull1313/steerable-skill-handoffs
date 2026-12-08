import numpy as np
import pytest
import torch

from plunger_bc.files import digest, record
from studies.atlas_bc.fair import train_upsampling_control
from studies.atlas_bc.fair_training import train as train_handoff
from studies.policy_adaptation.run import ROOT


@pytest.mark.parametrize("train", [train_handoff, train_upsampling_control])
def test_warm_start_uses_checkpoint_and_keeps_paired_draws_on_resume(tmp_path, train):
    cache = tmp_path / "cache"
    cache.mkdir()
    rng = np.random.default_rng(5)
    for name, array in dict(
        obs=rng.normal(size=(12, 33)),
        actions=rng.normal(size=(12, 2)),
        episode_start=rng.normal(size=(2, 30)),
    ).items():
        np.save(cache / (name + ".npy"), array.astype(np.float32))
    np.save(cache / "duration.npy", [5, 7])
    metadata = {"bank": "test"}
    if train is train_handoff:
        focus = cache / "learned-focus.npz"
        np.savez(focus, anchors=[0, 5], chunk=4)
        metadata["focus_sha256"] = digest(focus)
    else:
        np.save(cache / "anchor.npy", [0, 5])
    record(cache / "ready.json", metadata)
    for rep in ("paired", "continuous"):
        spec = tmp_path / rep / "banks/test"
        spec.mkdir(parents=True)
        np.savez(spec / "view.npz", ids=[0, 1], episode_weight=[0.2, 0.8])
        record(spec / "ready.json", dict(cache_id="test", view_sha256=digest(spec / "view.npz")))
    checkpoint = ROOT / "models/clearance-right90-plain.pt"
    source = torch.load(checkpoint, weights_only=True)["actor"]
    torch.set_num_threads(1)
    paired = tmp_path / "paired"
    fresh = train(paired, cache, "test", 7, 1)
    warm = train(paired, cache, "test", 7, 1, initial_policy=checkpoint)
    assert fresh != warm
    initial = torch.load(warm / "resume.pt", weights_only=True)
    scratch = torch.load(fresh / "resume.pt", weights_only=True)
    assert initial["rng"] == scratch["rng"]
    assert torch.equal(initial["torch_rng"], scratch["torch_rng"])
    # The first Adam update can move a scalar weight by at most the learning rate.
    for key in source:
        torch.testing.assert_close(initial["raw"][key], source[key], rtol=0, atol=0.000301)
    assert any(not torch.equal(scratch["raw"][key], initial["raw"][key]) for key in source)
    train(paired, cache, "test", 7, 3, initial_policy=checkpoint)
    continuous = train(tmp_path / "continuous", cache, "test", 7, 3, initial_policy=checkpoint)
    a, b = (
        torch.load(folder / "ema-3.pt", weights_only=True)["actor"] for folder in (warm, continuous)
    )
    for key in a:
        torch.testing.assert_close(a[key], b[key], atol=0, rtol=0)
