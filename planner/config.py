import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Config:
    # set the CARLA_EXE environment variable to your CarlaUE4.exe, or edit this line
    carla_exe: str = os.environ.get("CARLA_EXE", r"Y:\CARLA\CarlaUE4.exe")
    host: str = "localhost"
    port: int = 2000
    timeout: float = 90.0
    role_name: str = "hero"
    town: str = "Town04_Opt"          # highway loop
    fixed_delta: float = 0.05
    realtime_factor: float = 1.0      # limits CPU load; 0 = unlimited

    # speeds
    cruise_kmh: float = 150.0         # ego target speed, constant during an episode
    speeds: tuple = (120, 130, 150)   # one is picked at random each episode
    random_speed: bool = True
    levels: tuple = tuple(range(20, 151, 10))   # training speed levels and menu choices
    front_share: float = 0.6                    # front car speed = this share of ego speed
    safety: bool = False              # True = brake for cars/bends, block risky lane changes
    max_brake_decel: float = 6.0      # m/s^2 assumed by the safety layer
    reaction_s: float = 0.2
    # safety brake distance (smaller room / larger share = car gets closer, brakes later)
    stop_room_m: float = 10.0         # gap kept behind a standing obstacle (was 18)
    stop_decel_share: float = 0.75    # share of max_brake_decel used for it (was 0.6)
    follow_room_m: float = 4.0        # gap behind a moving car
    max_lat_accel: float = 4.0        # comfort level used to choose curves
    track_lat_accel: float = 9.5      # steering limit used to FOLLOW the curve
    track_look_s: float = 0.35        # smaller = returns to the path faster
    track_preview_s: float = 0.15     # steer this early into a bend
    steer_boost: float = 1.0          # extra steering while the car has not turned enough

    # road lattice
    station_m: float = 10.0
    stations: int = 28                # 280 m horizon (enough to stop from 150)
    lane_change_s: float = 2.5

    # perception
    use_camera: bool = True
    image_w: int = 160
    image_h: int = 96
    camera_fov: float = 50.0
    random_weather: bool = True       # new weather every episode

    # normal cars driving in front of the ego car (besides the hazard cars)
    front_cars: int = 0
    # pass-and-return manoeuvre
    rule_pass: bool = True            # a rule says WHEN to pass/return; Bezier DQN picks the curve
    brake_chance: float = 0.0         # share of episodes where the front car brakes hard
    tm_port: int = 8000

    bev: int = 64
    lidar_channels: int = 32
    lidar_points: int = 60000
    lidar_range: float = 100.0

    # Double DQN
    gamma: float = 0.99
    lr: float = 1e-4
    batch_size: int = 32
    replay_capacity: int = 20000
    learning_starts: int = 500
    train_every: int = 4
    target_update: int = 500
    eps_start: float = 0.5
    eps_end: float = 0.05
    eps_steps: int = 15000
    beta_q_astar: float = 3.0
    decision_ticks: int = 2           # plan every 0.1 s

    episodes: int = 2000
    episode_s: float = 20.0

    # adaptive path tracker (planner/tracker.py)
    adaptive_tracker: bool = True     # used by main.py and continue_training.py (not with MPC)
    steer_delay_s: float = 0.1        # steering delay of the car
    adapt_rate: float = 3.0           # how fast it learns the car's real turning
    track_integral: float = 0.3
    adapt_look_s: float = 0.3

    convoy: tuple = (3, 4)            # slow cars ahead: smallest, largest number
    stagger_jitter: float = 8.0       # random extra metres between them

    def stagger_gap(self):
        """Metres along the road between two cars (they are in alternating lanes):
        enough to finish one swerve before starting the next."""
        v = self.cruise_kmh / 3.6
        early = 3.0 if self.cruise_kmh > 115 else 2.2
        return max(30.0, max(18.0, early * v * (1 - self.front_share) + 10.0) + 15.0)

    def pass_seconds(self):
        """Time needed to pass the front car and return (long at low speed)."""
        v = self.cruise_kmh / 3.6
        metres = max(30.0, 1.8 * v) + 20.0 + (max(self.convoy) - 1) * (self.stagger_gap() + self.stagger_jitter)
        return max(self.episode_s, metres / (v * (1 - self.front_share)) + 8.0)
    device: str = "auto"              # auto / cpu / cuda
    gpu_fraction: float = 0.12        # PyTorch allocator cap (share of 6 GB)
    gpu_limit_mb: int = 3500          # warning level for CARLA + PyTorch
    seed: int = 7
