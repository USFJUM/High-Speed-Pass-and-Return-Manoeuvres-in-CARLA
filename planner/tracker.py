"""Adaptive path tracker for high speed. Pure numpy, no CARLA.

1. Delay compensation: steer for where the car WILL be after the steering delay.
2. Adaptive gain: measure how strongly the car really turns for a command (grip,
   understeer) and command more when it turns too little.
3. A small integral term removes the error that stays on long bends.
"""
import math


class AdaptiveTracker:
    def __init__(self):
        self.gain = 1.0           # achieved curvature / commanded curvature (kept between runs)
        self.reset()

    def reset(self):
        """New episode: forget the recent commands, keep what was learned about the car."""
        self.delayed, self.integral = 0.0, 0.0

    def __call__(self, speed, d, heading, yaw_rate, curve, progress, road_kappa, cfg):
        """Curvature command (+ = right). curve: the manoeuvre, or None = lane centre."""
        v, dt = max(speed, 5.0), cfg.fixed_delta
        achieved = yaw_rate / v
        if abs(self.delayed) > 3e-4:
            error = achieved - self.gain * self.delayed
            self.gain += cfg.adapt_rate * dt * error * self.delayed / (self.delayed ** 2 + 2e-6)
            self.gain = max(0.6, min(1.3, self.gain))

        tau = cfg.steer_delay_s                          # 1. state after the delay
        d_next = d + v * math.sin(heading) * tau
        heading_next = heading + (yaw_rate - v * road_kappa) * tau
        here, ahead = progress + v * tau, progress + v * (tau + cfg.track_preview_s)
        ref_d, ref_slope, _ = curve.at(here) if curve else (0.0, 0.0, 0.0)
        bend = curve.at(ahead)[2] if curve else 0.0

        look = max(8.0, cfg.adapt_look_s * speed)
        lateral = d_next - ref_d
        self.integral = max(-1.0, min(1.0, self.integral + lateral * dt))
        kappa = (road_kappa + bend - lateral / look ** 2
                 - 2.0 * (heading_next - math.atan(ref_slope)) / look
                 - cfg.track_integral * self.integral / look ** 2)

        limit = cfg.track_lat_accel / v ** 2
        command = max(-limit, min(limit, kappa / self.gain))       # 2. adaptive gain
        self.delayed += (command - self.delayed) * min(1.0, dt / max(tau, dt))
        return command
