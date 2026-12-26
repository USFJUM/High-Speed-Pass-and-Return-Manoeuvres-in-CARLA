"""Train the Bezier model on the pass-and-return manoeuvre WITHOUT CARLA.

An abstract road: a slower car in your lane (it sometimes brakes hard). The ego car
keeps a constant speed, curves around it and returns to its lane.

    python train_pass.py              continue checkpoints/bezier_dqn.pt (new if none)
    python train_pass.py --fresh      start again (old file is backed up)

It asks before training starts. --yes skips the question.
"""
import argparse
import math
import random
import shutil
import time

import numpy as np
import torch

from planner import bezier
from planner.bezier_agent import BezierDQN
from planner.config import Config
from planner.curriculum import Curriculum
from planner.passing import should_pass, should_return
from planner.road import Car
from train_bezier import CHECKPOINT, MAX_ANGLE, STEER_CURVE, load, save

DT, LANE = 0.05, 3.5


def episode(agent, cfg, rng, epsilon=0.0, learn=False, kmh=None):
    """One run. Returns (result, success); result is "time", "back" or "collision"."""
    cfg.cruise_kmh = float(kmh or rng.choice(cfg.levels))
    v = cfg.cruise_kmh / 3.6
    kr = rng.uniform(-1, 1) * min(1 / 435, 2.5 / v ** 2)        # road curvature
    lag, grip = rng.uniform(0.1, 0.35), rng.uniform(0.85, 1.1)  # steering delay, tyres
    front_s, front_v = max(30.0, 1.8 * v), cfg.front_share * v
    will_brake, braking = rng.random() < cfg.brake_chance, False
    side = -1                                        # pass on the left
    count = int(rng.integers(cfg.convoy[0], cfg.convoy[1] + 1))
    line, at = [], 0.0                        # (metres behind front_s, lane) of each car
    for i in range(count):
        line.append((at, side if i % 2 else 0))
        at += cfg.stagger_gap() + rng.uniform(0, cfg.stagger_jitter)
    x = d = psi = 0.0                    # d: metres right of the original lane
    angle = math.atan(2.9 * kr)
    lane, passed, move = 0, False, None

    def finish(failed=False):
        if learn and move and move["feature"] is not None and move["errors"]:
            reward = bezier.cost(move["errors"], move["lat"], move["curve"].duration, DT, cfg)
            agent.remember(move["feature"], reward - (10.0 if failed else 0.0))
            agent.learn()

    def start(target):
        offset = d - target * LANE
        curves = bezier.candidates(offset, math.tan(max(-0.2, min(0.2, psi))), v)
        cars = [Car(front_s + o - x, (k - target) * LANE, front_v) for o, k in line]
        feats = np.stack([bezier.features(c, v, kr, cfg) for c in curves])
        mask = np.array([bezier.long_enough(c, v) and bezier.legal(c, v, kr, cfg, 0.0, cars)
                         for c in curves])
        i = agent.choose(feats, mask, epsilon)
        if not mask.any():
            i = bezier.default_index(v)
        return {"curve": curves[i], "feature": feats[i] if mask[i] else None,
                "progress": 0.0, "errors": [], "lat": []}

    for _ in range(int(cfg.pass_seconds() / DT)):
        closing = v - front_v
        changing = move is not None and move["progress"] < move["curve"].length
        if not changing:
            other = side - lane
            gaps = [(front_s + o - x, k) for o, k in line]
            if any(k == lane and should_pass(s, closing, v) for s, k in gaps):
                if not any(k == other and -6.0 < s < 8.0 for s, k in gaps):
                    finish()
                    lane, move = other, start(other)
            elif lane != 0 and all(should_return(s, closing) for s, _ in gaps):
                finish()
                lane, move = 0, start(0)
            passed = lane == 0 and all(should_return(s, closing) for s, _ in gaps)
        offset = d - lane * LANE
        ref = (0.0, 0.0, 0.0)
        if move:
            here = move["curve"].at(move["progress"])
            ref = (here[0], here[1], move["curve"].at(move["progress"] + cfg.track_preview_s * v)[2])
        kappa = bezier.track(v, offset, psi, ref, kr, cfg)
        kappa = bezier.respond(kappa, v * math.tan(angle) / 2.9, v, cfg)
        steer = bezier.steer_command(kappa, v * 3.6, MAX_ANGLE, STEER_CURVE)
        factor = np.interp(v * 3.6, *zip(*STEER_CURVE))
        angle += (steer * MAX_ANGLE * factor * grip - angle) * DT / lag
        yaw_rate = v * math.tan(angle) / 2.9
        psi += (yaw_rate - v * kr) * DT
        d += v * math.sin(psi) * DT
        x += v * math.cos(psi) * DT
        if will_brake and front_s - x < 1.2 * v:
            braking = True
        if braking:
            front_v = max(0.0, front_v - 7.0 * DT)
        front_s += front_v * DT
        if move:
            move["progress"] += v * DT
            move["errors"].append(d - lane * LANE - move["curve"].at(move["progress"])[0])
            move["lat"].append(v * yaw_rate)
        if any(abs(front_s + o - x) < 4.7 and abs(d - k * LANE) < 1.9 for o, k in line):
            finish(failed=True)
            return "collision", False
        if passed and move and move["progress"] >= move["curve"].length + v:      # 1 s settled
            finish()
            return "back", abs(d) < 1.0
    finish()
    return "time", False


def evaluate(agent, cfg, n=200):
    rng = np.random.default_rng(123)
    rows = [episode(agent, cfg, rng) for _ in range(n)]
    return (f"success {100 * sum(ok for _, ok in rows) / n:.0f}%  "
            f"collision {100 * sum(r == 'collision' for r, _ in rows) / n:.0f}%")


def main(episodes=6000, fresh=False, yes=False, seed=1):
    exists = CHECKPOINT.exists()
    print(f"Pass-and-return training without CARLA: {episodes} episodes, "
          f"{'CONTINUE' if exists and not fresh else 'NEW'} {CHECKPOINT}")
    if not yes and input("Start now? [y/N] ").strip().lower() != "y":
        print("Not started.")
        return
    random.seed(seed)
    torch.set_num_threads(1)
    cfg, agent, rng, done = Config(), BezierDQN(), np.random.default_rng(seed), 0
    if exists:
        backup = CHECKPOINT.with_name(f"bezier_dqn_backup_{int(time.time())}.pt")
        shutil.copy2(CHECKPOINT, backup)
        print("Old checkpoint copied to", backup.name)
        if not fresh:
            done = load(agent, rng)
    curriculum = Curriculum(cfg, "curriculum_pass", fresh)
    for n in range(1, episodes + 1):
        result, ok = episode(agent, cfg, rng, max(0.1, 1 - n / (0.5 * episodes)), learn=True,
                             kmh=curriculum.level)
        line = curriculum.record(result, ok)
        if n % 25 == 0:
            print(line)
        done += 2                          # pass + return
        if n % 500 == 0 or n == episodes:
            save(agent, rng, done)
            print(n, evaluate(agent, cfg))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--episodes", type=int, default=6000)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--seed", type=int, default=1)
    main(**vars(p.parse_args()))
