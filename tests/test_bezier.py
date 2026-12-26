"""python tests/test_bezier.py  (no CARLA needed)"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from planner import bezier
from planner.config import Config
from planner.road import Car

cfg = Config()
for curve in bezier.candidates(-3.5, 0.0, 30.0):
    assert abs(curve.d[0] + 3.5) < 1e-9 and abs(curve.d[-1]) < 1e-9
    assert abs(curve.slope[0]) < 0.01 and abs(curve.slope[-1]) < 0.01
    assert curve.d.max() < 1e-6 and curve.d.min() > -3.5 - 1e-6     # no overshoot
slow = bezier.Curve(-3.5, 0.0, 40.0, 4.0)
assert bezier.legal(slow, 40.0, 0.0, cfg, 0.0, [])
assert not bezier.legal(slow, 40.0, 0.0, cfg, 0.0, [Car(40, 0, 20)])
assert bezier.steer_command(0.01, 150, 1.22, [(0, 1.0), (120, 0.7)]) > \
       bezier.steer_command(0.01, 0, 1.22, [(0, 1.0), (120, 0.7)]) > 0
print("All Bezier tests passed.")
