"""Pretrain the Bezier DQN on a simple car model (no CARLA, a few minutes on CPU).

    python train_bezier.py            continue bezier_dqn.pt (new if there is none)
    python train_bezier.py --fresh    start again (the old file is backed up)

It asks before training starts. --yes skips the question.
"""
import argparse
import math
import shutil
import time

import numpy as np
import torch

from planner import bezier
from planner.bezier_agent import BezierDQN
from planner.config import ROOT, Config

DT = 0.05
STEER_CURVE = [(0, 1.0), (20, 0.9), (60, 0.8), (120, 0.7), (200, 0.6)]
MAX_ANGLE = 1.22


def sample(rng):
    """speed m/s, start offset m, slope, road curvature, steering lag s, grip error."""
    v = rng.uniform(16, 42)
    d0 = rng.choice([-1, 1]) * rng.uniform(1.0, 3.8)
    return (v, d0, rng.uniform(-0.03, 0.03), rng.uniform(-1, 1) * min(1 / 435, 2.5 / v ** 2),
            rng.uniform(0.1, 0.35), rng.uniform(0.85, 1.1))


def drive(curve, case, cfg):
    """Kinematic bicycle with steering lag. Returns (reward, final offset, peak lat)."""
    v, d, slope, kr, lag, grip = case
    psi, angle, x, t = math.atan(slope), math.atan(2.9 * kr), 0.0, 0.0
    errors, lat = [], []
    while t < curve.duration + 1.0:
        ref = curve.at(x)
        kappa = bezier.track(v, d, psi, ref, kr, cfg)
        steer = bezier.steer_command(kappa, v * 3.6, MAX_ANGLE, STEER_CURVE)
        factor = np.interp(v * 3.6, *zip(*STEER_CURVE))
        angle += (steer * MAX_ANGLE * factor * grip - angle) * DT / lag
        yaw_rate = v * math.tan(angle) / 2.9
        psi += (yaw_rate - v * kr) * DT
        d += v * math.sin(psi) * DT
        x += v * math.cos(psi) * DT
        t += DT
        errors.append(d - curve.at(x)[0])
        lat.append(v * yaw_rate)
    return bezier.cost(errors, lat, curve.duration, DT, cfg), d, max(map(abs, lat))


def options(case, cfg):
    v, d0, slope, kr = case[:4]
    curves = bezier.candidates(d0, slope, v)
    feats = np.stack([bezier.features(c, v, kr, cfg) for c in curves])
    mask = np.array([bezier.legal(c, v, kr, cfg, 0.0, []) for c in curves])
    return curves, feats, mask


def evaluate(agent, cfg, n=300):
    rng = np.random.default_rng(123)
    rows = []
    for _ in range(n):
        case = sample(rng)
        curves, feats, mask = options(case, cfg)
        if not mask.any():
            continue
        picks = {"dqn": agent.choose(feats, mask), "fixed_2.5s": bezier.DEFAULT,
                 "random": int(rng.choice(np.flatnonzero(mask)))}
        rows.append({k: drive(curves[i], case, cfg)[0] for k, i in picks.items()})
    return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in rows[0]}


CHECKPOINT = ROOT / "checkpoints" / "bezier_dqn.pt"


def save(agent, rng, done):
    """Model, optimizer, replay memory and random states, written atomically."""
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    tmp = CHECKPOINT.with_suffix(".tmp")
    torch.save({"net": agent.net.state_dict(), "optimizer": agent.optimizer.state_dict(),
                "memory": list(agent.memory), "agent_rng_state": agent.rng.bit_generator.state,
                "training_rng_state": rng.bit_generator.state,
                "completed_manoeuvres": done}, tmp)
    tmp.replace(CHECKPOINT)


def load(agent, rng):
    ck = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)  # your own file
    agent.net.load_state_dict(ck["net"])
    agent.optimizer.load_state_dict(ck["optimizer"])
    agent.memory.extend(ck.get("memory", []))
    if "agent_rng_state" in ck:
        agent.rng.bit_generator.state = ck["agent_rng_state"]
    if "training_rng_state" in ck:
        rng.bit_generator.state = ck["training_rng_state"]
    return int(ck.get("completed_manoeuvres", 0))


def main(manoeuvres=12000, fresh=False, yes=False, save_every=1000, eval_every=3000, seed=1):
    exists = CHECKPOINT.exists()
    mode = "CONTINUE" if exists and not fresh else "NEW"
    print(f"Bezier pretraining: {mode}, {manoeuvres} manoeuvres, file {CHECKPOINT}")
    if (CHECKPOINT.parent / "bezier_dqn_carla.pt").exists():
        print("NOTE: CARLA runs use bezier_dqn_carla.pt, so this training will not "
              "change them.")
    if not yes:
        try:
            answer = input("Start now? [y/N] ")
        except EOFError:
            answer = ""
        if answer.strip().lower() != "y":
            print("Not started.")
            return
    torch.set_num_threads(1)
    cfg, agent, rng, done = Config(), BezierDQN(), np.random.default_rng(seed), 0
    if exists and fresh:
        backup = CHECKPOINT.with_name(f"bezier_dqn_backup_{int(time.time())}.pt")
        shutil.copy2(CHECKPOINT, backup)
        print("Old checkpoint copied to", backup.name)
    elif exists:
        done = load(agent, rng)
    for n in range(1, manoeuvres + 1):
        case = sample(rng)
        curves, feats, mask = options(case, cfg)
        if not mask.any():
            continue
        i = agent.choose(feats, mask, max(0.1, 1 - n / (0.5 * manoeuvres)))
        agent.remember(feats[i], drive(curves[i], case, cfg)[0])
        agent.learn()
        done += 1
        if save_every > 0 and done % save_every == 0:
            save(agent, rng, done)
        if eval_every > 0 and n % eval_every == 0:
            print(n, "mean reward on 300 test cases (higher is better):", evaluate(agent, cfg))
    save(agent, rng, done)
    print(f"Finished. Total manoeuvres in the checkpoint: {done}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manoeuvres", type=int, default=12000)
    p.add_argument("--fresh", action="store_true")
    p.add_argument("--yes", action="store_true")
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--eval-every", type=int, default=3000)
    p.add_argument("--seed", type=int, default=1)
    main(**vars(p.parse_args()))
