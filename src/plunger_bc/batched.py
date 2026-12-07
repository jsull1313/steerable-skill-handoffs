"""Batched implementation of the published swept-rectangle environment for evaluation."""

import numpy as np

from plunger_bc import MirroredPlungerEnv, MirroredScene, Scene
from plunger_bc.environment import UNIT
from plunger_bc.environment import PlungerEnv as E

RW, RH = E.sizes["red"]
PW, PH = E.sizes["purple"]
T = 0.875 * UNIT
H = E.probe_half_width


def overlaps(a, b):
    x, y, w, h = a
    u, v, p, q = b
    return (x < u + p - 1e-10) & (u < x + w - 1e-10) & (y < v + q - 1e-10) & (v < y + h - 1e-10)


def inside(a):
    x, y, w, h = a
    return (x >= 0) & (x + w <= E.width) & (y >= E.table_y) & (y + h <= E.ceiling)


class Batch:
    def __init__(self, scenes, repeats):
        def values(fn):
            return np.repeat([fn(s) for s in scenes], repeats)

        self.x = values(lambda s: (1 + s.plunger) * UNIT)
        self.purple = values(lambda s: round((1 + s.purple - 0.05) * UNIT, 12))
        self.obstacles = [(self.purple, E.table_y, PW, PH)]
        n = len(self.x)
        self.red = np.full(n, 0.95 * UNIT)
        self.y = np.full(n, E.carry_y)
        self.contact = np.full(n, 0.2)
        self.phase = np.zeros(n, "int8")
        self.op = np.zeros(n, "int8")
        self.sub = np.zeros(n, "int8")
        self.hold = np.zeros(n, bool)
        self.done = np.zeros(n, bool)
        self.outcome = np.full(n, -1, "int8")
        self.steps = np.zeros(n, "int32")

    def hits_obstacle(self, rect):
        hit = overlaps(rect, self.obstacles[0])
        for obstacle in self.obstacles[1:]:
            hit |= overlaps(rect, obstacle)
        return hit

    def red_y(self):
        return np.where(self.hold, np.maximum(E.table_y, self.y - RH), E.table_y)

    def raw(self):
        r = np.empty((len(self.x), 23), "float32")
        for j, v in enumerate(
            (
                self.x,
                self.red,
                self.red_y(),
                RW,
                RH,
                self.purple,
                E.table_y,
                PW,
                PH,
                self.hold,
                0.0,
                E.carry_y,
                E.ceiling,
                T,
                T + E.target_width,
                self.y,
                self.phase == 0,
                self.phase == 1,
                self.phase == 2,
                self.op == 1,
                self.op == 2,
                self.sub / 2,
                self.contact,
            )
        ):
            r[:, j] = v
        return r

    def features(self):
        r = self.raw()
        o = np.empty((len(r), 26), "float32")
        o[:, :15] = r[:, :15]
        o[:, :9] /= 1.6
        o[:, 11:15] /= 1.6
        center = r[:, 1] + r[:, 3] / 2
        o[:, 15] = (r[:, 0] - center) * 4
        o[:, 16] = (center - (r[:, 13] + r[:, 14]) / 2) * 4
        o[:, 17] = 1 - self.steps / E.max_steps
        o[:, 18:] = r[:, 15:23]
        return o

    def step(self, a):
        live = ~self.done
        dx = a[:, 0].astype("float64") * E.max_dx
        new = self.x + dx
        red = (self.red, self.red_y(), RW, RH)
        tip = (np.minimum(self.x, new) - H, self.y, abs(dx) + 2 * H, 0.018)
        swept = (np.minimum(self.red, self.red + dx), red[1], RW + abs(dx), RH)
        move = (
            live
            & (new >= H)
            & (new <= E.width - H)
            & ~self.hits_obstacle(tip)
            & (self.hold | ~overlaps(tip, red))
            & (~self.hold | (inside(swept) & ~self.hits_obstacle(swept)))
        )
        self.red += np.where(move & self.hold, dx, 0.0)
        self.x = np.where(move, new, self.x)
        idle = live & (self.phase == 0)
        pick = idle & (a[:, 1] > 0) & ~self.hold
        drop = idle & (a[:, 1] < 0) & self.hold
        begin = pick | drop
        self.phase[begin] = 1
        self.sub[begin] = 0
        self.op[pick] = 1
        self.op[drop] = 2
        self.contact[begin] = E.table_y + RH
        active = live & (self.phase != 0)
        down = self.phase == 1
        delta = (E.carry_y - self.contact) / 2
        ny = np.where(
            down, np.maximum(self.contact, self.y - delta), np.minimum(E.carry_y, self.y + delta)
        )
        lo = np.minimum(ny, self.y)
        hi = np.maximum(ny, self.y)
        tip = (self.x - H, lo, 2 * H, hi - lo + 0.018)
        red = (self.red, self.red_y(), RW, RH)
        carried = (self.red, np.maximum(E.table_y, lo - RH), RW, hi - lo + RH)
        ok = (
            active
            & inside(tip)
            & ~self.hits_obstacle(tip)
            & (self.hold | ~overlaps(tip, red))
            & (~self.hold | (inside(carried) & ~self.hits_obstacle(carried)))
        )
        blocked = active & down & ~ok
        self.phase[blocked] = 2
        self.sub[blocked] = 0
        self.y = np.where(ok, ny, self.y)
        self.sub[ok] += 1
        end = ok & (self.sub == 2)
        self.sub[end] = 0
        bottom = end & down
        top = end & ~down
        grab = (
            bottom
            & (self.op == 1)
            & (np.abs(self.y - (E.table_y + RH)) < 1e-8)
            & (self.red - 1e-10 <= self.x - E.cup_radius)
            & (self.x + E.cup_radius <= self.red + RW + 1e-10)
        )
        self.hold[grab] = True
        self.hold[bottom & (self.op == 2)] = False
        self.phase[bottom] = 2
        self.phase[top] = 0
        self.op[top] = 0
        self.y[top] = E.carry_y
        self.steps[live] += 1
        cleared = live & (self.phase == 0) & ~self.hold
        left = cleared & (self.red + RW <= T + 1e-9)
        right = cleared & (self.red >= T + E.target_width - 1e-9)
        self.outcome[left] = 0
        self.outcome[right] = 1
        self.done |= left | right | (self.steps >= E.max_steps)


class MirroredBatch(Batch):
    """Task A swept-rectangle dynamics with both solid obstacles and the 33-field observation."""

    def __init__(self, coords):
        super().__init__([Scene(float(b), float(p)) for b, p in coords], 1)
        w, h = MirroredPlungerEnv.sizes["yellow"]
        yx = np.array([round((1 - float(b)) * UNIT - w / 2, 12) for b in coords[:, 0]])
        self.obstacles.append((yx, MirroredPlungerEnv.table_y, w, h))
        self.extra = np.zeros((len(coords), 7), np.float32)
        self.extra[:, 0] = yx
        self.extra[:, 1:4] = [MirroredPlungerEnv.table_y, w, h]

    def raw(self):
        return np.column_stack((super().raw(), self.extra))

    def features(self):
        extra = self.extra.copy()
        extra[:, :4] /= MirroredPlungerEnv.width
        return np.column_stack((super().features(), extra))


def verify_native(scene, actions, final, ending):
    with MirroredPlungerEnv() as env:
        env.reset(options={"scene": MirroredScene(*scene)})
        for a in actions:
            state, _, done, _, info = env.step(a)
        assert done and (int(env.red_clear_side() == "right") if info["success"] else -1) == ending
        np.testing.assert_array_equal(final, state)
