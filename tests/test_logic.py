"""Checks that need no CARLA: python tests/test_logic.py"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from planner import safety
from planner.agent import DoubleDQN
from planner.config import Config
from planner.models import Encoder
from planner.road import Car, Frame, Lattice, action_count, action_node
from planner.evaluation import scenario_goal_met

cfg = Config()
n = cfg.stations + 1


def lanes(*ids):
    return [set(ids) for _ in range(n)]


frame = Frame([(x, 0.0) for x in range(-50, 200, 5)], (0.0, 0.0))
assert np.allclose(frame.to_sd(10, 2), (10, 2)) and np.allclose(frame.from_sd(10, 2), (10, 2))

lead = [Car(60, 0, 10)]
lat = Lattice(cfg, 3.5, lanes(-1, 0, 1), 0.0, 25.0, lead)
q = {node: 0.0 for node in lat.nodes}
path, _ = lat.astar((cfg.stations, 0), q)
assert any(lane != 0 for _, lane in path) or path[-1] == (cfg.stations, 0)

# shoulder is ignored while a normal lane is free
lat = Lattice(cfg, 3.5, lanes(-1, 0, 1), 0.0, 25.0, lead, lanes(1))
assert all(lane != 1 for _, lane in lat.nodes)
# every normal lane blocked: the shoulder becomes usable
jam = [Car(100, 0, 0), Car(100, -3.5, 0)]
lat = Lattice(cfg, 3.5, lanes(-1, 0, 1), 0.0, 25.0, jam, lanes(1))
assert any(lane == 1 for _, lane in lat.goals())
# already on the shoulder with a free lane: go back
lat = Lattice(cfg, 3.5, lanes(-1, 0), 0.0, 20.0, [], lanes(0))
assert {lane for _, lane in lat.goals()} == {-1}

assert safety.allowed_speed(cfg, 0, 30, [Car(20, 0, 0)]) < 10
assert not safety.lane_change_safe(cfg, -3.5, 25, [Car(-10, -3.5, 35)])
assert not safety.lane_change_safe(cfg, -3.5, 25, [Car(120, -3.5, -25)])   # oncoming
assert safety.lane_change_safe(cfg, -3.5, 25, [])

encoder = Encoder()
emb, trajectory = encoder(torch.zeros(1, 3, 96, 160), torch.zeros(1, 96), torch.tensor([1]))
assert trajectory.shape == (1, 20, 2)
cfg.learning_starts, cfg.train_every, cfg.target_update, cfg.replay_capacity = 40, 1, 2, 64
agent = DoubleDQN(cfg, action_count(cfg), torch.device("cpu"))
state = {"emb": emb[0].detach().numpy(), "bev": np.zeros((2, 64, 64), np.uint8),
         "scalars": np.zeros(6, np.float32), "mask": np.ones(action_count(cfg), bool),
         "nodes": np.zeros((action_count(cfg), 8), np.float32)}
for i in range(80):
    agent.steps += 1
    agent.remember(state, i % action_count(cfg), 1.0, state, 0.0)
    agent.learn()
assert agent.updates > 0 and np.isfinite(agent.loss)

# A next state with no legal action must not produce NaN/invalid bootstrapping.
empty_next = dict(state)
empty_next["mask"] = np.zeros(action_count(cfg), bool)
agent.remember(state, 0, -1.0, empty_next, 0.0)
agent.steps += 1
agent.learn()
assert np.isfinite(agent.loss)

class FakeNPC:
    def __init__(self, passed=False, active=False, hazard=True, stationary=True, reached=False):
        self.passed, self.active, self.hazard = passed, active, hazard
        self.stationary, self.reached = stationary, reached

assert not scenario_goal_met("pass_return", [FakeNPC()], 1)
assert scenario_goal_met("pass_return", [FakeNPC(True), FakeNPC(hazard=False)], 1)

assert action_node(0) == (4, -2) and action_node(action_count(cfg) - 1) == (cfg.stations, 2)
print("All logic tests passed.")
