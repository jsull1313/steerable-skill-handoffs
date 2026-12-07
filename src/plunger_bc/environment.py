"""Timed suction-plunger task with the geometry and observations used for cloning."""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

UNIT = 0.8  # Half-table width in simulator coordinates.


@dataclass(frozen=True)
class Scene:
    """Horizontal centers in stage coordinates, where the walls are -1 and +1."""

    purple: float
    plunger: float

    @classmethod
    def sample_uniform(cls, rng):
        return cls(
            float(rng.choice((-1, 1)) * rng.uniform(0.32, 0.95)), float(rng.uniform(-0.93, 0.93))
        )

    def __post_init__(self):
        if not 0.32 <= abs(self.purple) <= 0.95 or not -0.93 <= self.plunger <= 0.93:
            raise ValueError("Scene centers must be inside the supported experiment bands.")


@dataclass
class State:
    plunger_x: float
    red_x: float
    purple_x: float
    target_x: float
    plunger_y: float
    holding: str | None = None
    phase: str = "idle"
    phase_step: int = 0
    operation: str = "none"
    contact_y: float = 0.2


class PlungerEnv(gym.Env):
    """Clear the central target with a left or right red-box placement."""

    scene_type = Scene
    reference_box = "purple"
    active_box = "red"
    target_color = "#d8b6ef"
    observation_size = 26

    metadata = {"render_modes": ["rgb_array"], "render_fps": 12}
    width = 1.6
    ceiling = 0.44
    table_y = 0.1
    target_width = 0.25 * UNIT
    carry_y = table_y + 0.30 * UNIT
    sizes = {"red": (0.10 * UNIT, 0.25 * UNIT), "purple": (0.10 * UNIT, 0.10 * UNIT)}
    cup_radius = 0.0375 * UNIT
    probe_half_width = 0.015  # Width of the collision probe is independent of the support check.
    max_dx = 0.025
    max_steps = 200
    cycle_steps = 2
    red_target_clearance = 0.0

    def __init__(self, render_mode="rgb_array"):
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Supported render mode: rgb_array")
        self.render_mode = render_mode
        self.action_space = gym.spaces.Box(-1.0, 1.0, (2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(
            -8.0, 8.0, (self.observation_size,), dtype=np.float32
        )
        self.state = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options is not None and set(options) - {"scene"}:
            raise ValueError("Supported reset option: scene")
        scene = (options or {}).get("scene")
        if scene is None:
            scene = self.scene_type.sample_uniform(self.np_random)
        if not isinstance(scene, self.scene_type):
            raise TypeError(f"Expected a {self.scene_type.__name__}")
        self.state = self._initial_state(scene)
        self.steps = 0
        self.event = "reset"
        self._episode_done = False
        return self.features(), self.info()

    def _initial_state(self, scene):
        return State(
            (1 + scene.plunger) * UNIT,
            0.95 * UNIT,
            round((1 + scene.purple - 0.05) * UNIT, 12),
            0.875 * UNIT,
            self.carry_y,
        )

    @property
    def target(self):
        return self.state.target_x, self.state.target_x + self.target_width

    def raw_observation(self):
        s = self.state
        return np.array(
            [
                s.plunger_x,
                *self.box("red"),
                *self.box(self.reference_box),
                float(s.holding == "red"),
                float(s.holding == self.reference_box),
                self.carry_y,
                self.ceiling,
                *self.target,
                s.plunger_y,
                float(s.phase == "idle"),
                float(s.phase == "down"),
                float(s.phase == "up"),
                float(s.operation == "pick"),
                float(s.operation == "drop"),
                s.phase_step / self.cycle_steps,
                s.contact_y,
            ],
            dtype=np.float32,
        )

    def descriptor(self):
        """Normalized physical descriptor, typically recorded at the beginning of a task."""
        return self.raw_observation() / np.float32(2)

    def features(self):
        raw = self.raw_observation()
        goal = (raw[13] + raw[14]) / 2
        center = raw[1] + raw[3] / 2
        features = np.empty(self.observation_size, np.float32)
        features[:15] = raw[:15]
        features[:9] /= 1.6
        features[11:15] /= 1.6
        features[15:18] = (
            (raw[0] - center) * 4,
            (center - goal) * 4,
            1 - self.steps / self.max_steps,
        )
        features[18:] = raw[15:]
        return features

    def success(self):
        return (
            self.state.phase == "idle"
            and self.state.holding is None
            and self.red_clear_side() in ("left", "right")
        )

    def info(self):
        return {
            "success": self.success(),
            "event": self.event,
            "holding": self.state.holding or "none",
            "phase": self.state.phase,
            "episode_done": self._episode_done,
            "horizon_reached": self.steps >= self.max_steps and not self.success(),
        }

    def render(self):
        from .rendering import render_scene

        return render_scene(self)

    @staticmethod
    def overlaps(a, b):
        x, y, w, h = a
        u, v, p, q = b
        # Touching surfaces are allowed; positive-area penetration is not.
        return x < u + p - 1e-10 and u < x + w - 1e-10 and y < v + q - 1e-10 and v < y + h - 1e-10

    def _inside(self, box):
        x, y, w, h = box
        return x >= 0 and x + w <= self.width and y >= self.table_y and y + h <= self.ceiling

    def red_clear_side(self, state=None):
        """Return the parking side if red clears the target with the native margin."""
        s = self.state if state is None else state
        if s.red_x + self.sizes["red"][0] <= s.target_x - self.red_target_clearance + 1e-9:
            return "left"
        if s.red_x >= s.target_x + self.target_width + self.red_target_clearance - 1e-9:
            return "right"
        return "overlap_or_margin"

    def cup_fits(self, center, box_left, box_width):
        """Both edges of the suction cup must be supported at pickup."""
        tol = 1e-10  # Match the overlap check's tolerance for flush contact.
        return (
            box_left - tol <= center - self.cup_radius
            and center + self.cup_radius <= box_left + box_width + tol
        )

    def _move(self, dx):
        s = self.state
        new_x = s.plunger_x + dx
        if not self.probe_half_width <= new_x <= self.width - self.probe_half_width:
            self.event = "wall_blocked"
            return
        if s.holding:
            x, y, w, h = self.box(s.holding)
            # Bounding rectangle equals the exact swept volume of translation.
            swept = (min(x, x + dx), y, w + abs(dx), h)
            if not self._inside(swept) or any(
                self.overlaps(swept, self.box(other)) for other in self.sizes if other != s.holding
            ):
                self.event = "transport_blocked"
                return
            setattr(s, s.holding + "_x", x + dx)
        s.plunger_x = new_x
        self.event = "moved" if dx else "idle"

    def box(self, name, state=None):
        s = self.state if state is None else state
        w, h = self.sizes[name]
        y = max(self.table_y, s.plunger_y - h) if s.holding == name else self.table_y
        return (getattr(s, name + "_x"), y, w, h)

    def _move_horizontal(self, dx):
        s = self.state
        tip = (
            min(s.plunger_x, s.plunger_x + dx) - self.probe_half_width,
            s.plunger_y,
            abs(dx) + 2 * self.probe_half_width,
            0.018,
        )
        for name in self.sizes:
            if name != s.holding and self.overlaps(tip, self.box(name)):
                self.event = "plunger_horizontal_blocked"
                return
        self._move(dx)

    def _vertical(self, new_y):
        s = self.state
        lo = min(s.plunger_y, new_y)
        hi = max(s.plunger_y, new_y)
        sweeps = [
            (s.plunger_x - self.probe_half_width, lo, 2 * self.probe_half_width, hi - lo + 0.018)
        ]
        if s.holding:
            w, h = self.sizes[s.holding]
            sweeps.append((getattr(s, s.holding + "_x"), max(self.table_y, lo - h), w, hi - lo + h))
        for rect in sweeps:
            if not self._inside(rect):
                return False
            for name in self.sizes:
                if name != s.holding and self.overlaps(rect, self.box(name)):
                    return False
        s.plunger_y = float(new_y)
        return True

    def step(self, action):
        a = np.asarray(action, dtype=np.float32)
        if not self.action_space.contains(a):
            raise ValueError("Expected two finite values in [-1,1]")
        if self.state is None or self._episode_done:
            raise RuntimeError("Reset before stepping")
        s = self.state
        self._move_horizontal(float(a[0]) * self.max_dx)
        movement_event = self.event
        if s.phase == "idle":
            if a[1] > 0 and s.holding is None:
                self._begin_cycle("pick")
            elif a[1] < 0 and s.holding:
                self._begin_cycle("drop")
        if s.phase != "idle":
            self._advance_cycle()
        self.steps += 1
        done = self.success()
        trunc = self.steps >= self.max_steps and not done
        self._episode_done = bool(done or trunc)
        info = dict(self.info(), movement_event=movement_event)
        return self.features(), float(done), bool(done or trunc), False, info

    def _begin_cycle(self, operation):
        s = self.state
        s.operation = operation
        s.phase = "down"
        s.phase_step = 0
        s.contact_y = self.table_y + self.sizes[self.active_box][1]

    def _advance_cycle(self):
        s = self.state
        delta = (self.carry_y - s.contact_y) / self.cycle_steps
        descending = s.phase == "down"
        next_y = (
            max(s.contact_y, s.plunger_y - delta)
            if descending
            else min(self.carry_y, s.plunger_y + delta)
        )
        if not self._vertical(next_y):
            self.event = "vertical_blocked"
            if descending:
                s.phase = "up"
                s.phase_step = 0
            return
        self.event = "descending" if descending else "ascending"
        s.phase_step += 1
        if s.phase_step < self.cycle_steps:
            return
        s.phase_step = 0
        if descending:
            s.phase = "up"
            if s.operation == "drop":
                s.holding = None
                self.event = "released"
            else:
                width, height = self.sizes[self.active_box]
                contact = abs(s.plunger_y - (self.table_y + height)) < 1e-8
                if contact and self.cup_fits(
                    s.plunger_x, getattr(s, self.active_box + "_x"), width
                ):
                    s.holding = self.active_box
                    self.event = "picked_up"
                else:
                    self.event = "pickup_missed"
        else:
            s.plunger_y = self.carry_y
            s.phase = "idle"
            s.operation = "none"
            self.event = "cycle_complete"
