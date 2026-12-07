"""Deploy a fine-tuned motor in the public scalar environment, one episode per call."""

import argparse
from pathlib import Path

import numpy as np
import torch

from plunger_bc.environment import PlungerEnv, Scene
from plunger_bc.policy import DiffusionPolicy


class PreparedMotor:
    def __init__(self, path):
        s = torch.load(path, map_location="cpu", weights_only=True)
        self.actor = DiffusionPolicy(**s["actor_config"])
        self.actor.load_state_dict(s["actor"])
        self.actor.eval()
        self.decoder = s.get("decoder", "stochastic")
        self.condition = s.get("condition", False)
        self.stride = s.get("stride", 4)

    def reset_code(self, right_probability, rng):
        if not 0 <= right_probability <= 1:
            raise ValueError("Right probability must be between zero and one")
        return 1 if rng.random() < right_probability else -1

    @torch.inference_mode()
    def chunk(self, observations, starts, codes, generator=None):
        if self.decoder in ("mirror", "mirror-compact", "mirror-minimal"):
            from frames import action_frame, canonical

            masking = (
                "minimal" if self.decoder == "mirror-minimal" else self.decoder == "mirror-compact"
            )
            encoded = canonical(self.actor, observations, starts, codes, masking)
            step = torch.full((len(encoded),), self.actor.denoise - 1, dtype=torch.long)
            clean = self.actor.clean(encoded, encoded.new_zeros(len(encoded), self.actor.dim), step)
            return action_frame(clean.reshape(-1, self.actor.chunk, 2).numpy(), codes)
        encoded = self.actor.encode(observations, starts)
        if self.condition:
            encoded[:, -1] = torch.as_tensor(codes, dtype=encoded.dtype).reshape(-1)
        if self.decoder == "direct":
            step = torch.full((len(encoded),), self.actor.denoise - 1, dtype=torch.long)
            x = self.actor.clean(encoded, encoded.new_zeros(len(encoded), self.actor.dim), step)
            return x.reshape(-1, self.actor.chunk, 2).numpy()
        return self.actor.sample(
            encoded, deterministic=self.decoder == "mean", generator=generator
        ).numpy()

    def run(self, scene, right_probability, seed):
        rng = np.random.default_rng(seed)
        gen = torch.Generator().manual_seed(seed + 1)
        if self.condition:
            code = self.reset_code(right_probability, rng)
        else:
            if right_probability != 0.5:
                raise ValueError(
                    "The ordinary diffusion checkpoint has a fixed outcome distribution"
                )
            code = 0
        with PlungerEnv() as env:
            obs, _ = env.reset(options={"scene": scene})
            start = env.descriptor()
            while True:
                for action in self.chunk(obs, start, [code], gen)[0, : self.stride]:
                    obs, _, done, trunc, info = env.step(action)
                    if done or trunc:
                        outcome = env.red_clear_side() if info["success"] else "failure"
                        result = {"outcome": outcome, "steps": env.steps}
                        if self.condition:
                            result["side_drawn"] = "right" if code > 0 else "left"
                        return result


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--purple", type=float, default=0.32)
    p.add_argument("--plunger", type=float, default=-0.93)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--right-probability", type=float, default=0.5)
    group.add_argument("--target", help="Named benchmark grid or continuous target")
    group.add_argument(
        "--target-grid",
        type=Path,
        help="960 probabilities in a .npy or .npz with key probabilities",
    )
    group.add_argument("--fitted-gate", type=Path, help="Fitted binomial gate .npz")
    p.add_argument("--seed", type=int, default=123)
    a = p.parse_args()
    torch.set_num_threads(1)
    prob = a.right_probability
    if a.target:
        from targets import probability

        prob = float(probability(a.target, a.purple, a.plunger))
    if a.fitted_gate:
        from targets import design, sigmoid

        with np.load(a.fitted_gate) as fitted:
            prob = float(sigmoid(design(a.purple, a.plunger) @ fitted["coefficients"])[0])
    if a.target_grid:
        from targets import probability

        loaded = np.load(a.target_grid, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded as archive:
                grid = archive["probabilities"]
        else:
            grid = loaded
        if (
            grid.shape not in ((30, 32), (960,))
            or not np.isfinite(grid).all()
            or not ((0 <= grid) & (grid <= 1)).all()
        ):
            raise ValueError("Expected 30 by 32 or 960 finite right probabilities in [0,1]")
        prob = float(probability("custom", a.purple, a.plunger, grid))
    print(PreparedMotor(a.checkpoint).run(Scene(a.purple, a.plunger), prob, a.seed))
