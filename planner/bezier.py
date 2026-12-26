"""Quintic Bezier manoeuvre curves and the path tracker. Pure numpy, no CARLA.

The curve gives the lateral position d (metres RIGHT of the target lane centre)
against the distance x travelled. It starts at the car's present offset and
direction and ends on the lane centre, with zero curvature at both ends.
"""
import math

import numpy as np

DURATIONS = (2.0, 2.5, 3.0, 4.0, 5.0)                  # seconds
SHAPES = ((0.2, 0.2), (0.3, 0.15), (0.15, 0.3))        # start / end handle lengths
CANDIDATES = [(t, a, b) for t in DURATIONS for a, b in SHAPES]
DEFAULT = CANDIDATES.index((2.5, 0.2, 0.2))
FEATURES = 9
FAST = 115 / 3.6                  # m/s: above this only long, gentle curves
FAST_SECONDS = 3.0


def default_index(speed):
    return CANDIDATES.index((FAST_SECONDS, 0.2, 0.2)) if speed > FAST else DEFAULT


def long_enough(curve, speed):
    return speed <= FAST or curve.duration >= FAST_SECONDS
WHEELBASE = 2.9


class Curve:
    def __init__(self, d0, slope, speed, duration, a=0.2, b=0.2):
        self.duration = duration
        self.length = length = max(15.0, speed * duration)
        x = np.array([0, a, 2 * a, 1 - 2 * b, 1 - b, 1]) * length
        y = np.array([d0, d0 + slope * a * length, d0 + 2 * slope * a * length, 0, 0, 0])
        u = np.linspace(0, 1, 101)
        basis = np.stack([math.comb(5, i) * u ** i * (1 - u) ** (5 - i) for i in range(6)], 1)
        self.x, self.d = basis @ x, basis @ y
        self.slope = np.gradient(self.d, self.x)
        self.bend = np.gradient(self.slope, self.x)     # d'' = curvature added to the road's

    def at(self, x):
        """(d, d', d'') at distance x; the lane centre after the end."""
        if x >= self.length:
            return 0.0, 0.0, 0.0
        return tuple(float(np.interp(x, self.x, v)) for v in (self.d, self.slope, self.bend))


def candidates(d0, slope, speed):
    return [Curve(d0, slope, speed, *c) for c in CANDIDATES]


def features(curve, speed, road_kappa, cfg):
    """(FEATURES,) description of one candidate."""
    v = max(speed, 8.0)
    lat = v * v * (curve.bend + road_kappa)
    jerk = np.diff(lat) / np.maximum(np.diff(curve.x) / v, 1e-3)
    return np.array([v / 42, curve.at(0)[0] / 3.5, curve.at(0)[1] * 10,
                     road_kappa * v * v / cfg.max_lat_accel, curve.duration / 5,
                     np.abs(lat).max() / cfg.max_lat_accel,
                     min(np.abs(jerk).max() / 10, 3.0),
                     np.abs(curve.bend).max() * v * v / cfg.max_lat_accel,
                     curve.bend[5] * v * v / cfg.max_lat_accel], np.float32)


def legal(curve, speed, road_kappa, cfg, target_d, cars):
    """Hard filter the network cannot override: lateral limit and collision.
    target_d is unused for d (already relative); cars use the same frame."""
    v = max(speed, 8.0)
    if np.abs(v * v * (curve.bend + road_kappa)).max() > cfg.max_lat_accel:
        return False
    for x, d in zip(curve.x[::5], curve.d[::5]):
        t = x / v
        for car in cars:
            s, cd = car.at(t)
            if (abs(x - s) < (4.7 + car.length) / 2 + 1.0
                    and abs(d - cd) < (1.9 + car.width) / 2 + 0.2
                    and abs(d - target_d) < abs(curve.d[0] - target_d) - 0.3):
                return False
    return True


def track(speed, d, heading, ref, road_kappa, cfg):
    """Curvature command (+ = right): curve and road feed-forward plus feedback.
    heading: rad relative to the road, + = right. ref = (d, d', d'')."""
    look = max(8.0, cfg.track_look_s * speed)
    ref_d, ref_slope, ref_bend = ref
    kappa = (road_kappa + ref_bend - (d - ref_d) / look ** 2
             - 2.0 * (heading - math.atan(ref_slope)) / look)
    limit = cfg.track_lat_accel / max(speed, 5.0) ** 2
    return max(-limit, min(limit, kappa))


def respond(kappa, yaw_rate, speed, cfg):
    """Faster steering: push harder by the difference between the wanted curvature and
    the curvature the car really drives (yaw_rate / speed, + = right)."""
    v = max(speed, 5.0)
    kappa += cfg.steer_boost * (kappa - yaw_rate / v)
    limit = cfg.track_lat_accel / v ** 2
    return max(-limit, min(limit, kappa))


def steer_command(kappa, speed_kmh, max_angle, steering_curve):
    """CARLA steer in -1..1. CARLA reduces the wheel angle as speed rises
    (steering_curve: [(km/h, factor)]), so the command is scaled back up."""
    factor = float(np.interp(speed_kmh, *zip(*steering_curve))) if steering_curve else 1.0
    return max(-1.0, min(1.0, math.atan(WHEELBASE * kappa) / (max_angle * max(factor, 0.1))))


def cost(errors, lat_accels, seconds, dt, cfg):
    """Reward of one driven manoeuvre (<= 0): stable and not needlessly slow."""
    errors, lat = np.asarray(errors), np.asarray(lat_accels)
    jerk = np.abs(np.diff(lat)) / dt if len(lat) > 1 else np.zeros(1)
    return -float(1.0 * min(np.sqrt(np.mean(errors ** 2)), 3.0)
                  + 0.5 * np.abs(lat).max() / cfg.max_lat_accel
                  + 0.3 * min(np.percentile(jerk, 95) / 10, 3.0)
                  + 0.12 * seconds)
