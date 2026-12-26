"""Road-aligned coordinates, lane lattice and Q-guided A*. Pure numpy, no CARLA.

s: metres ahead of the ego car along the lane. d: metres to the RIGHT of the
target lane centre. Lanes: -1 = left, 0 = target lane, 1 = right.
"""
import heapq
import math
from dataclasses import dataclass

import numpy as np

EGO_LENGTH, EGO_WIDTH = 4.7, 1.9
LANES = (-2, -1, 0, 1, 2)
FIRST_GOAL = 4                       # goals are at least 4 stations ahead


class Frame:
    """Converts between world x,y and road s,d using a centre-line polyline."""

    def __init__(self, points, ego_xy):
        p = np.asarray(points, float)
        keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 0.05]
        self.p = p[keep]
        seg = np.diff(self.p, axis=0)
        self.length = np.linalg.norm(seg, axis=1)
        self.unit = seg / self.length[:, None]
        self.cum = np.r_[0.0, np.cumsum(self.length)]
        self.s0 = 0.0
        self.s0 = self.to_sd(*ego_xy)[0]

    def to_sd(self, x, y):
        rel = np.array([x, y]) - self.p[:-1]
        along = (rel * self.unit).sum(1)
        t = np.clip(along, 0, self.length)
        i = int(np.argmin(np.linalg.norm(rel - t[:, None] * self.unit, axis=1)))
        u = self.unit[i]
        s = self.cum[i] + along[i] - self.s0
        return float(s), float(u[0] * rel[i, 1] - u[1] * rel[i, 0])

    def to_sd_many(self, xy):
        """to_sd for (N,2) points at once: (s, d, road direction) arrays."""
        rel = xy[:, None, :] - self.p[None, :-1, :]
        along = (rel * self.unit).sum(2)
        t = np.clip(along, 0, self.length)
        i = np.argmin(np.linalg.norm(rel - t[..., None] * self.unit, axis=2), axis=1)
        k, u = np.arange(len(xy)), self.unit[i]
        v = rel[k, i]
        return (self.cum[i] + along[k, i] - self.s0,
                u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0], u)

    def direction(self, s):
        i = int(np.clip(np.searchsorted(self.cum, s + self.s0, "right") - 1,
                        0, len(self.length) - 1))
        return i, self.unit[i]

    def from_sd(self, s, d):
        i, u = self.direction(s)
        p = self.p[i] + u * (s + self.s0 - self.cum[i])
        return float(p[0] - u[1] * d), float(p[1] + u[0] * d)


@dataclass
class Car:
    s: float
    d: float
    vs: float
    vd: float = 0.0
    length: float = 4.7
    width: float = 1.9
    mapped: bool = False      # map geometry: contact is judged by the collision sensor

    def at(self, t):
        return self.s + self.vs * t, self.d + self.vd * min(t, 1.5)


class Lattice:
    def __init__(self, cfg, lane_width, available, ego_d, speed, cars, fallback=None):
        """available[i] = lanes that exist at station i. fallback[i] = those that are
        a shoulder or an opposite-direction lane: used only if there is no other way."""
        self.fallback = fallback or [set() for _ in available]
        self.cfg, self.w, self.available = cfg, lane_width, available
        self.ego_d, self.v, self.cars = ego_d, max(speed, 8.0), cars
        self.ego_lane = int(np.clip(round(ego_d / lane_width), -2, 2))
        self.change = int(math.ceil(max(15.0, self.v * cfg.lane_change_s) / cfg.station_m))
        self.change = min(self.change, cfg.stations)
        table = np.array([(c.s, c.d, c.vs, c.vd, c.length, c.width) for c in cars],
                         float).reshape(-1, 6)
        self.cs, self.cd, self.cvs, self.cvd, self.cl, self.cwid = table.T
        self._build(with_fallback=False)
        self.detour = self._ego_lane_blocked() and not self._other_normal_goals()
        if self.detour:
            self._build(with_fallback=True)

    def _build(self, with_fallback):
        self.nodes = [(i, l) for i in range(self.cfg.stations + 1) for l in LANES
                      if l in self.available[i]
                      and (with_fallback or l == self.ego_lane or l not in self.fallback[i])]
        self.edges = self._edges()

    def _ego_lane_blocked(self):
        return any(c.s > 0 and abs(c.d - self.ego_lane * self.w) < 2.0 and c.vs < self.v - 3
                   for c in self.cars)

    def _other_normal_goals(self):
        return {(i, l) for i, l in self.reachable()
                if i == self.cfg.stations       # must lead all the way through
                and l != self.ego_lane and l not in self.fallback[i]}

    def goals(self):
        """Nodes the DQN may choose. Off the normal lanes, returning comes first."""
        nodes = {n for n in self.reachable() if n[0] >= FIRST_GOAL}
        if self.ego_lane in self.fallback[0]:
            back = self._other_normal_goals()
            return back or nodes
        if self.detour:
            escape = {n for n in nodes if n[1] in self.fallback[n[0]]}
            if escape:
                return escape
            # otherwise move one step toward the side that has a shoulder / free road
            sides = {l for i, l in self.nodes if l in self.fallback[i] and l != self.ego_lane}
            if sides:
                toward = 1 if max(sides) > self.ego_lane else -1
                reach = self.reachable()
                step = {n for n in reach if n[1] == self.ego_lane + toward}
                if step:
                    return step
        return nodes

    def position(self, node):
        i, lane = node
        return i * self.cfg.station_m, self.ego_d if i == 0 else lane * self.w

    def _at(self, t):
        """(s, d) of every obstacle at times t; t may be an array (one row each)."""
        t = np.asarray(t, float)[..., None]
        return self.cs + self.cvs * t, self.cd + self.cvd * np.minimum(t, 1.5)

    def _hits(self, s, d, t):
        s, d = np.asarray(s, float)[..., None], np.asarray(d, float)[..., None]
        cs, cd = self._at(t)
        gap = 3.0 + 0.5 * np.maximum(0.0, np.where(cs < s, self.cvs - self.v,
                                                   self.v - self.cvs))
        return ((np.abs(s - cs) < (EGO_LENGTH + self.cl) / 2 + gap)
                & (np.abs(d - cd) < (EGO_WIDTH + self.cwid) / 2 + 0.4))

    def blocked(self, s, d, t):
        return bool(self._hits(s, d, t).any())

    def _edge_free(self, a, b):
        (s0, d0), (s1, d1) = self.position(a), self.position(b)
        k = np.linspace(0, 1, max(4, int((s1 - s0) / 3)))
        s = s0 + k * (s1 - s0)
        d = d0 + (d1 - d0) * k * k * (3 - 2 * k)
        side = np.abs(d - d0) > 0.6     # only check once the car moves sideways
        return not (side.any() and self._hits(s[side], d[side], s[side] / self.v).any())

    def _risk(self, b):
        """Soft cost for staying behind a slower car (the safety layer brakes)."""
        s, d = self.position(b)
        near = ((self.cs > 0) & (np.abs(self._at(1.0)[1] - d) < 2.0) & (self.cvs < self.v)
                & (s > self._at(s / self.v)[0] - 15))
        return float(np.sum(20.0 * (self.v - self.cvs[near]) / self.v))

    def _edges(self):
        exists, edges = set(self.nodes), {n: [] for n in self.nodes}
        for i, lane in self.nodes:
            a = (i, lane)
            options = [(i + 1, lane)]
            options += [(i + self.change, lane + side) for side in (-1, 1)]
            for b in options:
                if b not in exists:
                    continue
                changing = b[1] != lane
                if i == 0 and not changing and lane != self.ego_lane:
                    continue
                if changing and not self._edge_free(a, b):
                    continue
                if not changing and lane != self.ego_lane:
                    s, d = self.position(b)
                    if self.blocked(s, d, s / self.v):
                        continue
                length = math.hypot(*np.subtract(self.position(b), self.position(a)))
                penalty = 200.0 if b[1] in self.fallback[b[0]] else 0.0
                edges[a].append((b, length + self._risk(b) + penalty
                                 + (3.0 if changing else 0.0)))
        return edges

    @property
    def start(self):
        return (0, self.ego_lane)

    def reachable(self):
        seen, todo = {self.start}, [self.start]
        while todo:
            for nxt, _ in self.edges.get(todo.pop(), []):
                if nxt not in seen:
                    seen.add(nxt)
                    todo.append(nxt)
        return seen

    def features(self, node, imitation=None):
        """8 numbers describing one node. imitation: (N,2) x forward, y left."""
        s, d = self.position(node)
        t = s / self.v
        gap, rel = 100.0, 0.0
        cs, cd = self._at(t)
        ahead = cs - s
        near = np.flatnonzero((np.abs(cd - d) < 2.0) & (ahead > -EGO_LENGTH) & (ahead < gap))
        if len(near):
            i = near[np.argmin(ahead[near])]
            gap, rel = float(ahead[i]), float(self.cvs[i] - self.v)
        distance = 0.0
        if imitation is not None:
            point = np.array([s, -(d - self.ego_d)])
            distance = float(np.min(np.linalg.norm(imitation - point, axis=1))) / 20
        return np.array([s / 120, node[1], (d - self.ego_d) / 7, np.clip(gap / 50, -1, 2),
                         np.clip(rel / 30, -1, 1), float(self.blocked(s, d, t)),
                         min(distance, 3.0), 1.0 if node[1] == self.ego_lane else 0.0],
                        np.float32)

    def astar(self, goal, q):
        """Decision 2: expansion priority = g + h - beta * normalised Q(node)."""
        values = np.array([q[n] for n in self.nodes])
        low, span = values.min(), max(float(values.max() - values.min()), 1e-6)

        def h(n):
            return math.hypot(*np.subtract(self.position(goal), self.position(n)))

        heap, g, came, closed = [(h(self.start), 0, self.start)], {self.start: 0.0}, {}, set()
        count = 0
        while heap:
            _, _, node = heapq.heappop(heap)
            if node == goal:
                path = [node]
                while path[-1] in came:
                    path.append(came[path[-1]])
                return path[::-1], len(closed)
            if node in closed:
                continue
            closed.add(node)
            for nxt, cost in self.edges[node]:
                if nxt not in closed and g[node] + cost < g.get(nxt, 1e18):
                    g[nxt], came[nxt] = g[node] + cost, node
                    count += 1
                    bonus = self.cfg.beta_q_astar * (q[nxt] - low) / span
                    heapq.heappush(heap, (g[nxt] + h(nxt) - bonus, count, nxt))
        return None, len(closed)


def action_count(cfg):
    return (cfg.stations - FIRST_GOAL + 1) * len(LANES)


def action_index(node):
    return (node[0] - FIRST_GOAL) * len(LANES) + node[1] + 2


def action_node(index):
    return FIRST_GOAL + index // len(LANES), index % len(LANES) - 2
