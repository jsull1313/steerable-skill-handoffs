"""Top-down disk handoffs in a configurable radial junction."""

from dataclasses import dataclass

import gymnasium as gym
import numpy as np

from .radial_geometry import RadialGeometry, circle_hit

EPS = 1e-9
FOUR_NAMES = ("up", "right", "down", "left")


def delivery_label(i):
    return chr(ord("B") + i) if i < 25 else f"D{i + 1}"


@dataclass(frozen=True)
class FourWayScene:
    """End-disk distance, claw center, and clockwise rotation in hallway increments."""

    radius: float
    claw: tuple[float, float]
    quarter_turns: int = 0

    @classmethod
    def sample_uniform(cls, rng, geometry=None):
        geometry = geometry or RadialGeometry(4)
        return cls(
            float(rng.uniform(0.42, 0.90)),
            tuple(rng.uniform(-1, 1, size=2)),
            int(rng.integers(geometry.n)),
        )


class FourWayPlungerEnv(gym.Env):
    """A velocity-controlled disk claw. The default junction has four hallways."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 12}
    max_steps = 200
    step_size = 0.05

    def __init__(self, render_mode="rgb_array", *, hallways=4):
        if render_mode not in (None, "rgb_array"):
            raise ValueError("Supported render mode: rgb_array")
        self.render_mode = render_mode
        self.geometry = RadialGeometry(hallways)
        self.directions = (
            FOUR_NAMES if hallways == 4 else tuple(str(i + 1) for i in range(hallways))
        )
        names = ["blue", "yellow", "purple", "orange"][:hallways]
        names.extend(f"disk-{i + 1}" for i in range(4, hallways))
        self.task_box = {"A": "red", **{delivery_label(i): name for i, name in enumerate(names)}}
        self.action_space = gym.spaces.Box(
            np.array([-1, -1, 0], np.float32), np.ones(3, np.float32)
        )
        self.observation_space = gym.spaces.Box(-1, 1, (3 * hallways + 8,), dtype=np.float32)
        self.task = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and options.keys() - {"scene"}:
            raise ValueError("Supported reset option: scene")
        scene = (options or {}).get("scene")
        g = self.geometry
        if scene is None:
            scene = FourWayScene.sample_uniform(self.np_random, g)
        if not isinstance(scene, FourWayScene):
            raise TypeError("Expected a FourWayScene")
        claw = np.asarray(scene.claw, dtype=float)
        if claw.shape != (2,) or not np.isfinite(claw).all() or np.any(abs(claw) > 1):
            raise ValueError("Cursor coordinates must be in [-1, 1]")
        if (
            not 0.42 <= scene.radius <= 0.90
            or not isinstance(scene.quarter_turns, (int, np.integer))
            or scene.quarter_turns not in range(g.n)
        ):
            raise ValueError("Invalid end-disk distance or layout rotation")
        self.claw = claw.copy()
        self.boxes = {"red": np.zeros(2)}
        arms = (1, 3, 0, 2) if g.n == 4 else range(g.n)
        for name, arm in zip(list(self.task_box.values())[1:], arms, strict=True):
            self.boxes[name] = scene.radius * g.axes[(arm + scene.quarter_turns) % g.n]
        self.holding = None
        self.grab = False
        return self._start_task("A")

    def _start_task(self, task):
        self.task = task
        self.steps = 0
        self.episode_done = False
        return self.features(), self.info("reset" if task == "A" else "handoff")

    def begin_handoff(self, task):
        if task == "A" or task not in self.task_box:
            raise ValueError("Choose a delivery disk from this layout")
        if self.task != "A" or not self.episode_done or not self.success():
            raise RuntimeError("A handoff requires a successful Task A episode")
        return self._start_task(task)

    def descriptor(self):
        """Claw center followed by disk centers in task order."""
        return np.asarray((self.claw, *self.boxes.values()), dtype=np.float32).flatten()

    def features(self):
        return np.array(
            [
                *self.descriptor(),
                self.grab,
                self.holding is not None,
                *(self.task == t for t in self.task_box),
                1 - self.steps / self.max_steps,
            ],
            dtype=np.float32,
        )

    def red_clear_side(self):
        """Name the arm occupied by a released red disk fully clear of the junction."""
        if self.holding == "red":
            return None
        g = self.geometry
        projections = g.axes @ self.boxes["red"]
        arm = int(np.argmax(projections))
        return self.directions[arm] if projections[arm] >= g.apothem + g.radius - EPS else None

    def success(self):
        if self.task == "A":
            return self.red_clear_side() is not None
        g = self.geometry
        return self.holding is None and bool(
            max(g.axes @ self.boxes[self.task_box[self.task]]) + g.radius <= g.apothem + EPS
        )

    def info(self, event):
        return {
            "task": self.task,
            "success": self.success(),
            "clear_direction": self.red_clear_side(),
            "holding": self.holding or "none",
            "event": event,
            "episode_done": self.episode_done,
            "horizon_reached": self.steps >= self.max_steps and not self.success(),
        }

    def _button(self, pressed):
        event = "idle"
        if pressed and not self.grab:
            box = self.task_box[self.task]
            gap = np.linalg.norm(self.claw - self.boxes[box])
            if gap + self.geometry.cup <= self.geometry.radius + EPS:
                self.holding = box
                event = "picked_up"
            else:
                event = "pickup_missed"
        elif not pressed and self.holding is not None:
            self.holding = None
            event = "released"
        self.grab = bool(pressed)
        return event

    def _move(self, velocity):
        speed = np.linalg.norm(velocity)
        if speed == 0:
            return "idle"
        delta = velocity * (self.step_size / max(1, speed))
        g = self.geometry
        # Only the outer board limits the cursor. Keep the displacement straight
        # and apply the same fraction to an attached disk.
        moving = delta != 0
        limits = (np.sign(delta[moving]) - self.claw[moving]) / delta[moving]
        fraction = float(np.clip(limits.min(), 0, 1))
        obstruction = "wall_blocked"
        if self.holding is not None:
            center = self.boxes[self.holding]
            fraction = min(fraction, g.wall_hit(center, delta, g.radius))
            others = np.array([p for name, p in self.boxes.items() if name != self.holding])
            hit = circle_hit(center, delta, others, 2 * g.radius)
            if hit < fraction:
                fraction, obstruction = hit, "transport_blocked"
            self.boxes[self.holding] = center + fraction * delta
        self.claw = np.clip(self.claw + fraction * delta, -1, 1)
        return obstruction if fraction < 1 - 1e-9 else "moved"

    def step(self, action):
        if self.task is None or self.episode_done:
            raise RuntimeError("Reset or begin a handoff before stepping")
        a = np.asarray(action, dtype=float)
        if (
            a.shape != (3,)
            or not np.isfinite(a).all()
            or np.any(abs(a[:2]) > 1)
            or not 0 <= a[2] <= 1
        ):
            raise ValueError("Expected [vx, vy, grab] in [-1,1], [-1,1], [0,1]")
        event = self._button(a[2] >= 0.5)
        movement = self._move(a[:2])
        self.steps += 1
        success = self.success()
        timeout = self.steps >= self.max_steps and not success
        self.episode_done = success or timeout
        info = self.info(movement if event == "idle" else event)
        info["movement_event"] = movement
        return self.features(), float(success), success, timeout, info

    def render(self):
        from .four_way_rendering import render_cross

        if self.task is None:
            raise RuntimeError("Reset before rendering")
        return render_cross(self)
