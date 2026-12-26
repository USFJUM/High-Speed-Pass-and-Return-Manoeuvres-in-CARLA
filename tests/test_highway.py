"""Highway logic without CARLA or torch: python tests/test_highway.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from planner import safety
from planner.config import Config
from planner.obstacles import tiles
from planner.road import Car, Frame, Lattice

road = Frame([(x, 0.002 * x * x) for x in range(-50, 300, 5)], (0, 0))
points = np.random.default_rng(1).uniform(-20, 100, (200, 2))
s, d, _ = road.to_sd_many(points)
assert np.allclose(np.c_[s, d], [road.to_sd(*p) for p in points])

assert len(tiles(0, 0, 0, 10, 0.2)) == 5

cfg = Config()
cfg.cruise_kmh, cfg.stations = 150.0, 28
lanes = [{-1, 0, 1} for _ in range(29)]
free = safety.allowed_speed(cfg, 0.0, 30.0, [])
assert free == 150 / 3.6
assert safety.allowed_speed(cfg, 0.0, 30.0, [Car(60, 0, 0)]) < 25
assert safety.allowed_speed(cfg, 0.0, 15.0, [Car(30, -8, 0, 6.0)]) < free   # crossing car
assert not safety.overlap(0.0, [Car(0, 0, 0, mapped=True)])
truck = Car(50, 2.5, 0, width=3.0)
assert not safety.lane_change_safe(cfg, 0.0, 20.0, [truck])
lattice = Lattice(cfg, 3.5, lanes, 0.0, 25.0, [Car(60, 0, 0)])
assert lattice.blocked(60, 0, 0.0) and not lattice.blocked(60, 7, 0.0)
assert any(node[1] != 0 for node in lattice.goals())
assert Lattice(cfg, 3.5, lanes, 0.0, 25.0, []).goals()
print("highway tests passed")
