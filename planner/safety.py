"""Hard rules that no network output can override. Pure Python."""
import math

from .road import EGO_LENGTH, EGO_WIDTH


def in_corridor(car, lane_d):
    return abs(car.at(0.8)[1] - lane_d) < (EGO_WIDTH + car.width) / 2 + 0.3 or \
        abs(car.d - lane_d) < (EGO_WIDTH + car.width) / 2 + 0.3


def crosses(car, lane_d, speed):
    """Will a car moving sideways be in our path when we arrive (up to 3 s)?"""
    if abs(car.vd) < 2.0:
        return False
    t = min(3.0, car.s / max(speed, 5.0))
    half = (EGO_WIDTH + car.width) / 2 + 0.5
    return any(abs(car.d + car.vd * t * k / 6 - lane_d) < half for k in range(7))


def allowed_speed(cfg, ego_d, speed, cars):
    """Highest speed (m/s) from which the car can still stop behind every car ahead."""
    limit = cfg.cruise_kmh / 3.6
    for car in cars:
        # both where the car is now and the lane it is moving to
        crossing = car.s > 0 and crosses(car, ego_d, speed)
        if car.s <= 0 or not (crossing or in_corridor(car, ego_d) or in_corridor(car, 0.0)):
            continue
        lead = 0.0 if crossing else max(0.0, car.vs)
        stopped = lead < 3.0
        # stay far enough behind a standing car to still be able to steer around it,
        # and start slowing for it early
        room = cfg.stop_room_m if stopped else cfg.follow_room_m
        decel = cfg.max_brake_decel * (cfg.stop_decel_share if stopped else 1.0)
        gap = car.s - (EGO_LENGTH + car.length) / 2 - room - speed * cfg.reaction_s
        limit = min(limit, math.sqrt(max(0.0, lead ** 2 + 2 * decel * gap)))
    return limit


def lane_change_safe(cfg, lane_d, speed, cars):
    """Front and rear gap in the new lane must hold for the whole manoeuvre."""
    for car in cars:
        reach = max(2.2, (EGO_WIDTH + car.width) / 2 + 0.35)     # wide trucks
        if (car.vs < 0 and car.s > 0 and abs(car.d - lane_d) < reach
                and car.s < (speed - car.vs) * 6.0):     # oncoming: need 6 s of room
            return False
        for k in range(6):
            t = cfg.lane_change_s * k / 5
            s, d = car.at(t)
            if abs(d - lane_d) > reach:
                continue
            rel = s - speed * t
            front = (EGO_LENGTH + car.length) / 2 + 4.0 + max(0.0, speed - car.vs) * (
                cfg.lane_change_s - t) * 0.5
            rear = (EGO_LENGTH + car.length) / 2 + 4.0 + max(0.0, car.vs - speed) * 1.5
            if -rear < rel < front:
                return False
    return True


def min_ttc(ego_d, speed, cars):
    best = 10.0
    for car in cars:
        if car.s > 0 and abs(car.d - ego_d) < 2.0 and speed > car.vs:
            gap = max(0.0, car.s - (EGO_LENGTH + car.length) / 2)
            best = min(best, gap / (speed - car.vs))
    return best


def overlap(ego_d, cars):
    return any(abs(c.s) < (EGO_LENGTH + c.length) / 2 - 0.2 and
               abs(c.d - ego_d) < (EGO_WIDTH + c.width) / 2 - 0.1 for c in cars if not c.mapped)


def pedals(cfg, speed, limit):
    """(throttle, brake) toward the allowed speed."""
    error = limit - speed
    if error >= -0.3:
        return min(0.85, max(0.0, 0.35 + 0.2 * error)) if limit > 0.5 else 0.0, \
            0.0 if limit > 0.5 else 0.5
    return 0.0, min(1.0, 0.1 - error * 0.25)


def steering(cfg, speed, ego_d, heading_error_point):
    """Pure pursuit to (x forward, y right), limited by lateral acceleration."""
    x, y = heading_error_point
    kappa = 2 * y / max(1.0, x * x + y * y)
    limit = cfg.max_lat_accel / max(speed, 5.0) ** 2
    kappa = max(-limit, min(limit, kappa))
    return max(-1.0, min(1.0, math.atan(2.9 * kappa) / 1.22))
