"""Regular hub, attached rectangular hallways, and swept disk collision queries."""

import numpy as np


def circle_hit(start, delta, centers, radius):
    """Earliest impact fraction against equal disks. Tangent motion is allowed."""
    offset = start - centers
    speed2 = delta @ delta
    approach = -(offset @ delta)
    gap = np.einsum("ij,ij->i", offset, offset) - radius**2
    disc = approach**2 - speed2 * gap
    valid = (approach > 0) & (disc > 1e-14 * speed2 * radius**2)
    if not np.any(valid):
        return 1.0
    # Rationalized quadratic root stays accurate for nearly touching disks.
    times = gap[valid] / (approach[valid] + np.sqrt(disc[valid]))
    return float(np.clip(times.min(), 0, 1))


class RadialGeometry:
    def __init__(self, n):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < 3:
            raise ValueError("Choose an integer hallway count of at least 3")
        self.n = int(n)
        angle = 2 * np.pi * np.arange(n) / n
        self.axes = np.column_stack((np.sin(angle), np.cos(angle)))
        sideways = np.column_stack((self.axes[:, 1], -self.axes[:, 0]))
        self.apothem = 0.095 if n == 3 else 0.115
        self.half_width = self.apothem * np.tan(np.pi / n)
        self.radius = min(0.65 * self.half_width, 0.97 * self.apothem)
        self.cup = self.radius * 0.37
        half_side = self.half_width * sideways
        self.hub = self.apothem * self.axes - half_side
        # Walk clockwise: polygon vertex, outer left corner, outer right corner.
        self.wall = np.stack(
            (self.hub, self.axes - half_side, self.axes + half_side), axis=1
        ).reshape(-1, 2)
        edges = np.roll(self.wall, -1, axis=0) - self.wall
        self.length = np.linalg.norm(edges, axis=1)
        self.tangent = edges / self.length[:, None]
        self.inward = np.column_stack((self.tangent[:, 1], -self.tangent[:, 0]))

    def fits(self, point, radius):
        proj = self.axes @ point
        arm = np.argmax(proj)
        lateral = point - proj[arm] * self.axes[arm]
        if proj[arm] > self.apothem and (
            proj[arm] > 1 or np.linalg.norm(lateral) > self.half_width
        ):
            return False
        offset = point - self.wall
        along = np.clip(np.sum(offset * self.tangent, axis=1), 0, self.length)
        return (
            np.min(np.linalg.norm(offset - along[:, None] * self.tangent, axis=1)) >= radius - 1e-12
        )

    def wall_hit(self, start, delta, radius):
        """Sweep against offset wall faces and rounded vertex caps."""
        offset = start - self.wall
        speed = self.inward @ delta
        dist = np.sum(offset * self.inward, axis=1)
        times = np.full(len(speed), np.inf)
        np.divide(radius - dist, speed, out=times, where=speed < -1e-14)
        valid = (times >= -1e-10) & (times < 1)
        first = circle_hit(start, delta, self.wall, radius)
        if np.any(valid):
            along = np.sum(offset[valid] * self.tangent[valid], axis=1) + times[valid] * (
                self.tangent[valid] @ delta
            )
            on_face = (along >= 0) & (along <= self.length[valid])
            first = min(first, float(np.min(times[valid][on_face], initial=1.0)))
        return max(0.0, first)
