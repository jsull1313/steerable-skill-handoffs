"""Export deterministic SAC means for replay on CPU workers without the training library."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import SAC


def export(weights, destination):
    destination.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(7831400)
    features = rng.uniform(-4, 4, (4096, 13)).astype("float32")
    report = {}
    for task in ("B", "C"):
        path = weights / f"skill-{task}.zip"
        model = SAC.load(path, device="cpu")
        assert model.delivery_task == task and model.reflect_delivery
        assert np.all(model.action_space.low == -1) and np.all(model.action_space.high == 1)
        net = torch.nn.Sequential(model.actor.latent_pi, model.actor.mu, torch.nn.Tanh()).eval()
        portable = torch.jit.trace(net, torch.from_numpy(features[:16]))
        out = destination / f"skill-{task}.pt"
        portable.save(str(out))
        with torch.no_grad():
            scaled = torch.jit.load(str(out))(torch.from_numpy(features)).numpy()
        actions = model.policy.unscale_action(scaled)
        error = float(np.max(np.abs(actions - model.predict(features, deterministic=True)[0])))
        assert error < 1e-6
        report[task] = dict(
            original_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            exported_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),
            max_abs_action_error=error,
            checked_actions=len(features),
        )
    (destination / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("weights", type=Path)
    p.add_argument("destination", type=Path)
    torch.set_num_threads(1)
    export(**vars(p.parse_args()))
