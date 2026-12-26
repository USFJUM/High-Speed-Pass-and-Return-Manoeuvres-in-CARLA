"""Model predictive steering: the teacher of the neural driver."""
import math

import numpy as np

from . import bezier
from .maneuver import Maneuver

DT, HORIZON = 0.1, 20          # MPC looks 2 s ahead
STEER_LAG = 0.2                # s, assumed delay of the steering
W = (3.0, 3.0, 0.1, 0.3)   # offset, heading, curvature, smoothness


_installed = None


class MPC:
    """Lateral model predictive control. State: offset d, heading, curvature.
    Input: curvature command, limited by the allowed lateral acceleration."""

    def __init__(self):
        self.move, self.kappa = None, 0.0

    def __call__(self, speed, d, heading, ref, road_kappa, cfg):
        v = max(speed, 5.0)
        move = self.move
        # preview the Bezier curve being driven; otherwise hold the given reference
        if move is not None and np.allclose(move.curve.at(move.progress), ref):
            refs = [move.curve.at(move.progress + v * DT * i) for i in range(1, HORIZON + 1)]
        else:
            refs = [ref] * HORIZON
        d_ref, slope, bend = map(np.array, zip(*refs))
        move_bend = ref[2]                  # curvature of the curve right now

        a = 1.0 - math.exp(-DT / STEER_LAG)
        A = np.array([[1, v * DT, 0.5 * (v * DT) ** 2], [0, 1, v * DT], [0, 0, 1 - a]])
        B = np.array([0, 0, a])
        road = np.array([-0.5 * (v * DT) ** 2, -v * DT, 0]) * road_kappa

        # states over the horizon = free response + G @ commands
        x, gain = np.array([d, heading, self.kappa]), np.zeros((3, HORIZON))
        free, G = np.zeros((HORIZON, 3)), np.zeros((HORIZON, 3, HORIZON))
        for i in range(HORIZON):
            x = A @ x + road
            gain = A @ gain
            gain[:, i] += B
            free[i], G[i] = x, gain

        step = np.eye(HORIZON) - np.eye(HORIZON, k=-1)        # change between commands
        first = np.zeros(HORIZON)
        first[0] = self.kappa
        rows = [(G[:, 0], d_ref - free[:, 0], W[0]),
                (G[:, 1], np.arctan(slope) - free[:, 1], W[1]),
                (np.eye(HORIZON), road_kappa + np.r_[move_bend, bend[:-1]], W[2] * v * v),
                (step, first, W[3] * v * v)]
        M = np.vstack([w * m for m, _, w in rows])
        t = np.concatenate([w * y for _, y, w in rows])
        H, g = M.T @ M, M.T @ t

        limit = cfg.track_lat_accel / v ** 2
        u = np.clip(np.linalg.solve(H, g), -limit, limit)
        z, momentum, rate = u.copy(), 1.0, 1.0 / np.linalg.eigvalsh(H)[-1]
        for _ in range(80):                  # projected gradient keeps the limits
            new = np.clip(z - rate * (H @ z - g), -limit, limit)
            nxt = (1 + math.sqrt(1 + 4 * momentum ** 2)) / 2
            z, u, momentum = new + (momentum - 1) / nxt * (new - u), new, nxt
        # estimate of the real curvature one simulation step later
        self.kappa += (u[0] - self.kappa) * (1 - math.exp(-cfg.fixed_delta / STEER_LAG))
        return float(u[0])


def install_mpc():
    """Use the MPC in place of the simple tracker (safe to call twice)."""
    global _installed
    if _installed:
        return _installed
    mpc, reference = MPC(), Maneuver.reference

    def remember(move):
        mpc.move = move
        return reference(move)

    Maneuver.reference = remember
    bezier.track = mpc
    _installed = mpc
    return mpc
