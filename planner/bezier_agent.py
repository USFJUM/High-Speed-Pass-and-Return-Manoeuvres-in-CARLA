"""Small DQN that scores Bezier candidates. One manoeuvre is one episode
(terminal transition), so the target is simply the manoeuvre's reward."""
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .bezier import DEFAULT, FEATURES


class BezierDQN:
    def __init__(self, seed=7):
        torch.manual_seed(seed)
        self.net = nn.Sequential(nn.Linear(FEATURES, 64), nn.SiLU(),
                                 nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 1))
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=1e-3)
        self.memory = deque(maxlen=20000)
        self.rng = np.random.default_rng(seed)

    def choose(self, feats, mask, epsilon=0.0):
        valid = np.flatnonzero(mask)
        if not len(valid):                 # nothing legal: the default gentle curve
            return DEFAULT
        if self.rng.random() < epsilon:
            return int(self.rng.choice(valid))
        with torch.no_grad():
            q = self.net(torch.from_numpy(feats[valid]))[:, 0]
        return int(valid[int(q.argmax())])

    def remember(self, feature, reward):
        self.memory.append((feature, reward))

    def learn(self, batch=64):
        if len(self.memory) < batch:
            return
        rows = [self.memory[i] for i in self.rng.integers(len(self.memory), size=batch)]
        x = torch.from_numpy(np.stack([r[0] for r in rows]))
        y = torch.tensor([r[1] for r in rows], dtype=torch.float32)
        loss = nn.functional.smooth_l1_loss(self.net(x)[:, 0], y)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        torch.save({"net": self.net.state_dict(), "optimizer": self.optimizer.state_dict()}, tmp)
        tmp.replace(path)

    def load(self, path):
        # full training state holds numpy data; only load files you trust
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.net.load_state_dict(ck["net"])
        self.optimizer.load_state_dict(ck["optimizer"])
