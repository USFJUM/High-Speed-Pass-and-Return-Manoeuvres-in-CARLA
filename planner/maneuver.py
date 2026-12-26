"""Glue between the Bezier curves and CARLA objects."""
import math

import numpy as np

from . import bezier
from .geometry import angle_difference, yaw_rad


def road_kappa(road, s, span=15.0):
    """Road curvature ahead of s (+ = bends right)."""
    a, b = road.direction(s)[1], road.direction(s + span)[1]
    return angle_difference(math.atan2(b[1], b[0]), math.atan2(a[1], a[0])) / span


def heading_error(transform, road, s):
    u = road.direction(s)[1]
    return angle_difference(yaw_rad(transform), math.atan2(u[1], u[0]))


def curve_speed(cfg, road, here):
    """Highest speed (m/s) that still allows slowing down for every bend in sight."""
    limit = cfg.cruise_kmh / 3.6
    for ahead in np.arange(0.0, cfg.stations * cfg.station_m, 10.0):
        kappa = abs(road_kappa(road, here + ahead))
        if kappa > 1e-4:
            limit = min(limit, math.sqrt(0.85 * cfg.max_lat_accel / kappa + 2 * 3.0 * ahead))
    return limit


def steering_setup(ego):
    """(max wheel angle in rad, speed-dependent steering curve) of this vehicle."""
    physics = ego.get_physics_control()
    return (math.radians(physics.wheels[0].max_steer_angle),
            [(p.x, p.y) for p in physics.steering_curve])


class Maneuver:
    def __init__(self, curve, agent, feature):
        self.curve, self.agent, self.feature = curve, agent, feature
        self.progress, self.after = 0.0, 0.0
        self.errors, self.lat, self.closed = [], [], False

    @classmethod
    def start(cls, env, road, agent, cfg, training, previous=None, aborted=False):
        """Called right after env switched its target lane; road is the new frame."""
        if previous is not None:
            previous.close(cfg, training, penalty=1.0 if aborted else 0.0)
        tf, speed = env.ego_state()
        loc = tf.location
        here, d = road.to_sd(loc.x, loc.y)
        heading = heading_error(tf, road, here)
        slope = math.tan(max(-0.2, min(0.2, heading)))
        kappa = road_kappa(road, here, span=max(15.0, 2 * speed))
        curves = bezier.candidates(d, slope, speed)
        if agent is None:                # off-road fix only: one fixed smooth curve
            return cls(curves[bezier.default_index(speed)], None, None)
        cars = env.cars(road)
        feats = np.stack([bezier.features(c, speed, kappa, cfg) for c in curves])
        mask = np.array([bezier.long_enough(c, speed)
                         and bezier.legal(c, speed, kappa, cfg, 0.0, cars) for c in curves])
        i = agent.choose(feats, mask, 0.1 if training else 0.0)
        if not mask.any():               # nothing passes the checks
            i = bezier.default_index(speed)
        return cls(curves[i], agent, feats[i] if mask[i] else None)

    @property
    def changing(self):
        return self.progress < self.curve.length

    @property
    def finished(self):
        return self.after >= 1.0          # include 1 s of settling in the score

    def reference(self):
        return self.curve.at(self.progress)

    def record(self, env, road, speed, cfg):
        self.progress += speed * cfg.fixed_delta
        if not self.changing:
            self.after += cfg.fixed_delta
        loc = env.ego.get_location()
        self.errors.append(road.to_sd(loc.x, loc.y)[1] - self.reference()[0])
        self.lat.append(speed * math.radians(env.ego.get_angular_velocity().z))

    def close(self, cfg, training, penalty=0.0, failed=False):
        if self.closed or not training or self.feature is None or not self.errors:
            return
        self.closed = True
        reward = bezier.cost(self.errors, self.lat, self.curve.duration, cfg.fixed_delta, cfg)
        self.agent.remember(self.feature, reward - penalty - (10.0 if failed else 0.0))
        self.agent.learn()

    def locations(self, env, road, z):
        import carla
        loc = env.ego.get_location()
        here = road.to_sd(loc.x, loc.y)[0]
        points = []
        for x, d in zip(self.curve.x[::4], self.curve.d[::4]):
            if x >= self.progress:
                px, py = road.from_sd(here + x - self.progress, d)
                points.append(carla.Location(x=px, y=py, z=z + 0.2))
        return points
