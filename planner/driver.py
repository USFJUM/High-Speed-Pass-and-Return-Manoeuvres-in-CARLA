"""Neural driver: a network outputs steering and pedals.

Training is DAgger imitation: the controller (MPC + safety pedals) is the teacher.
It drives at first; the network takes over step by step, and the teacher's action
is always the label. Samples live on disk (memory-mapped), so training can stop
at any time and continue the next day.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from . import safety
from .maneuver import curve_speed, road_kappa
from .models import CAM_DIM, EGO_DIM, conv_stack

STATE = 17
STEER_SCALE = 0.05          # steering commands at high speed are very small
EMB = CAM_DIM + EGO_DIM


def observation(cfg, road, here, ego_d, speed, heading, move, cars, steer, pedal):
    """What the driver sees besides camera features and LiDAR (STATE numbers).

    The planned curve and road bend come from the map and the planner; the car
    ahead comes from the simulator (ground truth), like the rest of the project."""
    v = max(speed, 5.0)
    ref, slope, bend = move.reference() if move else (0.0, 0.0, 0.0)
    preview = [(move.curve.at(move.progress + v * t)[0] if move else 0.0) - ego_d
               for t in (0.3, 0.7, 1.5)]
    bends = [road_kappa(road, here + v * t) * v * v / cfg.max_lat_accel for t in (0.3, 1.0, 2.5)]
    gap, closing = 150.0, 0.0
    for car in cars:
        if car.s > 0 and safety.in_corridor(car, ego_d) and car.s < gap:
            gap, closing = car.s, speed - car.vs
    return np.array([speed / 42, (ego_d - ref) / 2, slope * 10, bend * v * v / cfg.max_lat_accel,
                     heading * 10, *[p / 3.5 for p in preview], *bends,
                     steer / STEER_SCALE, pedal, gap / 150, closing / 30,
                     curve_speed(cfg, road, here) / 42, cfg.cruise_kmh / 150], np.float32)


class DriverNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.lidar = conv_stack(2, 64)
        self.body = nn.Sequential(nn.Linear(EMB + 64 + STATE, 256), nn.SiLU(),
                                  nn.Linear(256, 128), nn.SiLU())
        self.direct = nn.Sequential(nn.Linear(STATE, 64), nn.SiLU())   # fast control path
        self.head = nn.Linear(128 + 64, 2)

    def forward(self, emb, bev, state):
        z = self.body(torch.cat([emb, self.lidar(bev), state], 1))
        return self.head(torch.cat([z, self.direct(state)], 1))      # steer/scale, pedal


class Buffer:
    """Ring buffer in files, so it survives a restart and uses little RAM."""
    SHAPES = {"emb": (np.float16, (EMB,)), "bev": (np.uint8, None),
              "state": (np.float32, (STATE,)), "action": (np.float32, (2,))}

    def __init__(self, folder, capacity, bev):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        meta = self.folder / "shape.json"
        if meta.exists():                      # keep the size the buffer was made with
            saved = json.loads(meta.read_text())
            capacity, bev = saved["capacity"], saved["bev"]
        self.capacity, self.size, self.pos = capacity, 0, 0
        self.data = {}
        for name, (kind, shape) in self.SHAPES.items():
            shape = (capacity, *(shape or (2, bev, bev)))
            path = self.folder / f"{name}.dat"
            self.data[name] = np.memmap(path, kind, "r+" if path.exists() else "w+", shape=shape)
        meta.write_text(json.dumps({"capacity": capacity, "bev": bev}))

    def add(self, **row):
        for name, value in row.items():
            self.data[name][self.pos] = value
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n, rng, device):
        idx = np.sort(rng.integers(0, self.size, n))
        return {k: torch.from_numpy(np.array(v[idx])).to(device) for k, v in self.data.items()}

    def flush(self):
        for array in self.data.values():
            array.flush()


class NeuralDriver:
    TAKEOVER_M = 1.2        # teacher takes the wheel back beyond this error while training

    def __init__(self, cfg, device, folder, training, fresh=False, capacity=150000,
                 beta_episodes=150, lr=3e-4):
        self.cfg, self.device, self.training = cfg, device, training
        self.folder = Path(folder)
        self.path = self.folder / "driver_latest.pt"
        self.net = DriverNet().to(device)
        self.optimizer = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=1e-4)
        self.episodes, self.updates, self.loss = 0, 0, 0.0
        self.beta_episodes = beta_episodes
        self.encoder_state, self.pretrained = None, False
        self.rng = np.random.default_rng()
        saved = None
        if self.path.exists() and not fresh:
            saved = torch.load(self.path, map_location=device)
            if saved["use_camera"] != cfg.use_camera:
                raise RuntimeError("The driver was trained with the camera "
                                   f"{'on' if saved['use_camera'] else 'off'}. Use the same "
                                   "setting (--no-camera) or start again with --fresh.")
            self.net.load_state_dict(saved["net"])
            self.optimizer.load_state_dict(saved["optimizer"])
            self.episodes, self.updates = saved["episodes"], saved["updates"]
            self.loss = saved["loss"]
            self.encoder_state, self.pretrained = saved["encoder"], saved["pretrained"]
        elif not training:
            raise RuntimeError("No trained driver yet. Run:  python drive.py train")
        self.buffer = None
        if training:
            buffer_dir = self.folder / "driver_buffer"
            if fresh and buffer_dir.exists():
                for file in buffer_dir.iterdir():
                    file.unlink()
            self.buffer = Buffer(buffer_dir, capacity, cfg.bev)
            if saved:
                self.buffer.size, self.buffer.pos = saved["size"], saved["pos"]

    def beta(self):
        """Share of control steps driven by the teacher: 1 -> 0 over beta_episodes."""
        if self.episodes < 10:
            return 1.0
        return max(0.0, 1.0 - (self.episodes - 10) / max(1, self.beta_episodes))

    @torch.no_grad()
    def act(self, emb, bev, state):
        t = lambda a: torch.from_numpy(a).to(self.device).float()[None]
        steer, pedal = self.net(t(emb), t(bev) / 255, t(state))[0].tolist()
        steer = max(-1.0, min(1.0, steer * STEER_SCALE))
        return steer, max(-1.0, min(1.0, pedal))

    def remember(self, emb, bev, state, steer, pedal):
        label = np.array([max(-4.0, min(4.0, steer / STEER_SCALE)), pedal], np.float32)
        self.buffer.add(emb=emb, bev=bev, state=state, action=label)

    def learn(self, batches, batch_size):
        if self.buffer is None or self.buffer.size < batch_size:
            return
        self.net.train()
        total = 0.0
        for _ in range(batches):
            b = self.buffer.sample(batch_size, self.rng, self.device)
            out = self.net(b["emb"].float(), b["bev"].float() / 255, b["state"])
            error = nn.functional.smooth_l1_loss(out, b["action"], reduction="none", beta=0.1)
            # braking is rare but matters most
            weight = 1.0 + 3.0 * (b["action"][:, 1] < 0).float()
            loss = (error * torch.stack([torch.ones_like(weight), weight], 1)).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 5.0)
            self.optimizer.step()
            total += loss.item()
            self.updates += 1
        self.loss = total / max(1, batches)
        self.net.eval()

    def save(self, encoder, pretrained):
        """Atomic, so stopping during a save cannot destroy the last checkpoint."""
        self.folder.mkdir(parents=True, exist_ok=True)
        self.buffer.flush()
        data = {"net": self.net.state_dict(), "optimizer": self.optimizer.state_dict(),
                "episodes": self.episodes, "updates": self.updates, "loss": self.loss,
                "size": self.buffer.size, "pos": self.buffer.pos,
                "encoder": encoder.state_dict(), "pretrained": pretrained,
                "use_camera": self.cfg.use_camera}
        temporary = self.path.with_suffix(".tmp")
        torch.save(data, temporary)
        temporary.replace(self.path)
        if self.episodes and self.episodes % 100 == 0:
            torch.save(data, self.folder / f"driver_ep{self.episodes}.pt")


def pedals_of(throttle, brake):
    return throttle - brake


def split_pedal(pedal):
    return (max(0.0, pedal), max(0.0, -pedal))


def rule_goal(lattice, features, mask, action_node):
    """Simple goal choice for use before the goal DQN is trained: far, free, few changes."""
    best, best_score = None, -1e9
    for i in np.flatnonzero(mask):
        node = action_node(int(i))
        f = features[node]
        s, d = lattice.position(node)
        score = f[0] + 0.6 * f[3] - 1.5 * f[5] - 0.15 * abs(node[1] - lattice.ego_lane)
        # a slower car in that lane before the goal: the lane does not really lead there
        for car in lattice.cars:
            if 0 < car.s < s and abs(car.d - d) < 2.0 and car.vs < lattice.v - 3:
                score -= 2.0 - min(car.s, 300.0) / 300
                break
        if score > best_score:
            best, best_score = int(i), score
    return best
