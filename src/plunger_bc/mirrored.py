"""Mirrored tabletop with a red clearing task and two possible handoffs."""

from dataclasses import dataclass

import numpy as np

from .environment import UNIT, PlungerEnv, Scene, State


@dataclass(frozen=True)
class MirroredScene:
    """Signed blue-cube and plunger centers on the normalized stage."""

    blue: float
    plunger: float

    def __post_init__(self):
        Scene(self.blue, self.plunger)  # Both versions use the same feasible bands.

    @classmethod
    def sample_uniform(cls, rng: np.random.Generator):
        """Draw blue uniformly across its two bands and the plunger independently."""
        blue = rng.choice((-1, 1)) * rng.uniform(0.32, 0.95)
        return cls(float(blue), float(rng.uniform(-0.93, 0.93)))

    @property
    def yellow(self):
        return -self.blue


@dataclass(kw_only=True)
class MirroredState(State):
    yellow_x: float

    # Share the benchmark's reference-box storage while exposing its new color by name.
    @property
    def blue_x(self):
        return self.purple_x

    @blue_x.setter
    def blue_x(self, value):
        self.purple_x = value


class MirroredPlungerEnv(PlungerEnv):
    """Clear red in Task A, then place blue (B) or yellow (C) on the green target."""

    scene_type = MirroredScene
    reference_box = "blue"
    target_color = "#63b978"
    sizes = {
        "red": PlungerEnv.sizes["red"],
        "blue": PlungerEnv.sizes["purple"],
        "yellow": PlungerEnv.sizes["purple"],
    }
    observation_size = 33
    task = "A"

    def _initial_state(self, scene):
        self.task = "A"
        self.active_box = "red"
        base = super()._initial_state(Scene(scene.blue, scene.plunger))
        yellow_x = round((1 + scene.yellow) * UNIT - self.sizes["yellow"][0] / 2, 12)
        return MirroredState(**vars(base), yellow_x=yellow_x)

    def raw_observation(self):
        base = super().raw_observation()
        extra = np.array(
            [
                *self.box("yellow"),
                self.state.holding == "yellow",
                self.task == "B",
                self.task == "C",
            ],
            dtype=np.float32,
        )
        return np.concatenate((base, extra))

    def features(self):
        features = super().features()
        features[26:30] /= self.width
        return features

    def begin_handoff(self, task):
        """Start the requested successor from the actual, completed Task A state."""
        if task not in ("B", "C"):
            raise ValueError("Choose task B (blue) or C (yellow)")
        if self.state is None or self.task != "A" or not self._episode_done or not self.success():
            raise RuntimeError("A handoff requires a successful Task A episode")
        self.task = task
        self.active_box = "blue" if task == "B" else "yellow"
        self.steps = 0
        self.event = "handoff"
        self._episode_done = False
        return self.features(), self.info()

    def success(self):
        if self.task == "A":
            return super().success()
        x, _, w, _ = self.box(self.active_box)
        left, right = self.target
        return (
            self.state.phase == "idle"
            and self.state.holding is None
            and left - 1e-9 <= x
            and x + w <= right + 1e-9
        )

    def info(self):
        return {**super().info(), "task": self.task}
