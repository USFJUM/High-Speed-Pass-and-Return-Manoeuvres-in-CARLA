"""Double DQN with a compact replay buffer in CPU memory."""
import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .models import CAM_DIM, EGO_DIM, NODE_FEATURES, SCALARS, QNetwork


class Replay:
    def __init__(self, capacity, actions, bev):
        shapes = {"emb": (CAM_DIM + EGO_DIM,), "bev": (2, bev, bev), "scalars": (SCALARS,),
                  "nodes": (actions, NODE_FEATURES)}
        self.data = {}
        for name, shape in shapes.items():
            kind = np.uint8 if name == "bev" else np.float32
            for key in (name, "next_" + name):
                self.data[key] = np.zeros((capacity, *shape), kind)
        self.data["action"] = np.zeros(capacity, np.int64)
        self.data["reward"] = np.zeros(capacity, np.float32)
        self.data["done"] = np.zeros(capacity, np.float32)
        self.data["next_mask"] = np.zeros((capacity, actions), bool)
        self.capacity, self.size, self.pos = capacity, 0, 0

    def add(self, state, action, reward, nxt, done):
        i = self.pos
        for key in ("emb", "bev", "scalars", "nodes"):
            self.data[key][i] = state[key]
            self.data["next_" + key][i] = nxt[key]
        self.data["next_mask"][i] = nxt["mask"]
        self.data["action"][i], self.data["reward"][i] = action, reward
        self.data["done"][i] = done
        self.pos = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n, device):
        idx = np.random.randint(0, self.size, n)
        return {k: torch.from_numpy(v[idx]).to(device) for k, v in self.data.items()}


class DoubleDQN:
    def __init__(self, cfg, actions, device):
        self.cfg, self.device = cfg, device
        self.online = QNetwork().to(device)
        self.target = copy.deepcopy(self.online).eval().requires_grad_(False)
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=cfg.lr)
        self.actions = actions
        self.replay = None
        self.steps, self.updates, self.loss = 0, 0, 0.0

    def epsilon(self):
        frac = min(1.0, self.steps / self.cfg.eps_steps)
        return self.cfg.eps_start + frac * (self.cfg.eps_end - self.cfg.eps_start)

    @torch.no_grad()
    def scores(self, emb, bev, scalars, nodes):
        t = lambda a: torch.from_numpy(a).to(self.device)[None]
        return self.online(t(emb), t(bev).float() / 255, t(scalars), t(nodes))[0].cpu().numpy()

    def choose(self, q, mask, training):
        valid = np.flatnonzero(mask)
        if training:
            self.steps += 1
            if np.random.random() < self.epsilon():
                return int(np.random.choice(valid))
        return int(valid[np.argmax(q[valid])])

    def remember(self, *transition):
        if self.replay is None:
            self.replay = Replay(self.cfg.replay_capacity, self.actions, self.cfg.bev)
        self.replay.add(*transition)

    def learn(self):
        cfg = self.cfg
        if (self.replay is None or self.replay.size < max(cfg.batch_size, cfg.learning_starts)
                or self.steps % cfg.train_every):
            return
        b = self.replay.sample(cfg.batch_size, self.device)
        q = self.online(b["emb"], b["bev"].float() / 255, b["scalars"], b["nodes"])
        q = q.gather(1, b["action"][:, None])[:, 0]
        with torch.no_grad():
            nxt = (b["next_emb"], b["next_bev"].float() / 255, b["next_scalars"], b["next_nodes"])
            # Double DQN: online network selects, target network evaluates.
            valid_next = b["next_mask"].any(dim=1)
            next_online = self.online(*nxt).masked_fill(~b["next_mask"], -1e9)
            best = next_online.argmax(1, keepdim=True)
            value = self.target(*nxt).gather(1, best)[:, 0]
            # A terminal transition or a state with no legal action must not bootstrap.
            bootstrap = (1.0 - b["done"]) * valid_next.float()
            goal = b["reward"] + cfg.gamma * bootstrap * value
        loss = nn.functional.smooth_l1_loss(q, goal)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 5.0)
        self.optimizer.step()
        self.updates += 1
        self.loss = loss.item()
        if self.updates % cfg.target_update == 0:
            self.target.load_state_dict(self.online.state_dict())

    def save(self, path):
        """Write atomically so an interrupted save cannot destroy the last checkpoint."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        torch.save({"checkpoint_version": 2,
                    "online": self.online.state_dict(),
                    "target": self.target.state_dict(),
                    "optimizer": self.optimizer.state_dict(),
                    "steps": self.steps, "updates": self.updates,
                    "loss": self.loss}, temporary)
        temporary.replace(path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device)
        self.online.load_state_dict(ck["online"])
        self.target.load_state_dict(ck["target"])
        self.target.eval().requires_grad_(False)
        if "optimizer" in ck:
            self.optimizer.load_state_dict(ck["optimizer"])
        self.steps = int(ck.get("steps", 0))
        self.updates = int(ck.get("updates", 0))
        self.loss = float(ck.get("loss", 0.0))
        # Replay contents are intentionally not serialized: the current replay buffer
        # can exceed hundreds of MB. A resumed run rebuilds it before learning restarts.
