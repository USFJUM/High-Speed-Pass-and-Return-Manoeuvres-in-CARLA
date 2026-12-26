import argparse
import csv
import math
import random
import subprocess
import time

import carla
import numpy as np
import torch

from . import bezier, safety
from .bezier_agent import BezierDQN
from .maneuver import Maneuver, curve_speed, heading_error, road_kappa, steering_setup
from .agent import DoubleDQN
from .carla_utils import connect, load_town, stop_server
from .config import ROOT, Config
from .driver import (NeuralDriver, observation, pedals_of, rule_goal,
                     split_pedal)
from .env import SCENARIOS, HighwayEnv
from .evaluation import scenario_goal_met
from .models import NODE_FEATURES, Encoder
from .passing import lane_to_take
from .curriculum import Curriculum
from .tracker import AdaptiveTracker
from .report import FIELDS, print_report
from .road import Lattice, action_count, action_node

CHECKPOINTS = ROOT / "checkpoints"


def gpu_memory_stats(device):
    """Return total device memory and this process' PyTorch allocator usage.

    -1 means unavailable/not applicable; it is deliberately not reported as 0 MB.
    """
    total_mb = allocated_mb = reserved_mb = -1
    status = "unavailable"
    if torch.cuda.is_available() and getattr(device, "type", str(device)) == "cuda":
        try:
            torch.cuda.synchronize(device)
            allocated_mb = int(torch.cuda.memory_allocated(device) / (1024 ** 2))
            reserved_mb = int(torch.cuda.memory_reserved(device) / (1024 ** 2))
            status = "torch_ok"
        except (RuntimeError, AssertionError):
            status = "torch_query_failed"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL, timeout=3)
        first = out.decode("utf-8", errors="replace").strip().splitlines()[0]
        total_mb = int(first.split()[0])
        status = "ok" if status in ("torch_ok", "unavailable") else status
    except (OSError, ValueError, IndexError, subprocess.CalledProcessError,
            subprocess.TimeoutExpired):
        if status == "torch_ok":
            status = "nvidia_smi_unavailable"
    return total_mb, allocated_mb, reserved_mb, status


class Planner:
    bezier = None               # BezierDQN when --bezier is given
    trace = None                # csv writer when --trace is given
    driver = None               # NeuralDriver when --driver is train or use
    mpc = None                  # teacher steering when the driver is on
    rule_goals = False          # choose goals by rule instead of the goal DQN
    safety_on = True
    batches, batch_size = 100, 128

    def __init__(self, cfg, device, encoder, pretrained, agent):
        self.cfg, self.device, self.pretrained, self.agent = cfg, device, pretrained, agent
        self.encoder = encoder.eval().requires_grad_(False)

    def observe(self, env, last):
        cfg = self.cfg
        road, available, fallback = env.road()
        loc = env.ego.get_location()
        ego_d = road.to_sd(loc.x, loc.y)[1]
        tf, speed = env.ego_state()
        cars = env.cars(road)
        image, bev = env.rig.read(env.frame)
        history = torch.from_numpy(env.history_features()).to(self.device)[None]
        with torch.no_grad():
            tensor = None
            if image is not None:
                tensor = torch.from_numpy(image).to(self.device)[None].float() / 255
            intent = torch.tensor([1], device=self.device)      # go straight
            emb, trajectory = self.encoder(tensor, history, intent)
        lattice = Lattice(cfg, env.ref.width, available, ego_d, speed, cars, fallback)
        imitation = trajectory[0].cpu().numpy() if self.pretrained else None
        features = {n: lattice.features(n, imitation) for n in lattice.nodes}
        nodes = np.zeros((action_count(cfg), NODE_FEATURES), np.float32)
        mask = np.zeros(action_count(cfg), bool)
        reachable = lattice.goals()
        for i in range(len(mask)):
            node = action_node(i)
            if node in reachable:
                nodes[i], mask[i] = features[node], True
        scalars = np.array([speed / 33, ego_d / 4, env.ref.width / 4,
                            float(last["changing"]), last["throttle"], last["steer"]],
                           np.float32)
        state = {"emb": emb[0].cpu().numpy(), "bev": bev, "scalars": scalars,
                 "nodes": nodes, "mask": mask}
        return state, lattice, features, road, cars, ego_d, speed

    def plan(self, state, lattice, features, training):
        """Decision 1: Double DQN picks the goal. Decision 2: the same Q guides A*."""
        if not state["mask"].any():
            return None, None, 0
        if self.rule_goals:
            action = rule_goal(lattice, features, state["mask"], action_node)
            path, expanded = lattice.astar(action_node(action), {n: 0.0 for n in lattice.nodes})
            return action, path, expanded
        stacked = np.stack([features[n] for n in lattice.nodes])
        values = self.agent.scores(state["emb"], state["bev"], state["scalars"], stacked)
        q = dict(zip(lattice.nodes, values))
        action = self.agent.choose(
            np.array([q.get(action_node(i), -1e9) for i in range(len(state["mask"]))]),
            state["mask"], training)
        path, expanded = lattice.astar(action_node(action), q)
        return action, path, expanded


def path_locations(road, lattice, path, z):
    points = []
    for a, b in zip(path, path[1:]):
        (s0, d0), (s1, d1) = lattice.position(a), lattice.position(b)
        for k in np.linspace(0, 1, 6):
            x, y = road.from_sd(s0 + k * (s1 - s0), d0 + (d1 - d0) * k * k * (3 - 2 * k))
            points.append(carla.Location(x=x, y=y, z=z + 0.2))
    return points


def followed_path(env, road, move, reach=80.0):
    """The line the car follows, for drawing: the rest of the Bezier curve, then the
    lane centre ahead. It stops behind a car that is still in the way."""
    loc = env.ego.get_location()
    here, d = road.to_sd(loc.x, loc.y)
    cars = [c for c in env.cars(road) if not c.mapped and c.s > 0]
    curve = move.curve if move and move.changing else None
    speed = max(env.ego_state()[1], 8.0)
    start = curve.at(move.progress)[0] if curve else 0.0
    points = []
    for ahead in np.arange(0.0, reach + 1.0, 2.0):
        ref = curve.at(move.progress + ahead)[0] if curve else 0.0
        offset = ref + (d - start) * max(0.0, 1.0 - ahead / 15.0)   # begin at the car
        # a car in the lane we drive to: where it is now; a car we are leaving: where
        # it will be when we get there
        if any(abs(ahead - (c.s if abs(c.d) < 1.75 else c.s + c.vs * ahead / speed))
               < (4.7 + c.length) / 2 + 1.0
               and abs(offset - c.d) < (1.9 + c.width) / 2 for c in cars):
            break
        x, y = road.from_sd(here + ahead, offset)
        points.append(carla.Location(x=x, y=y, z=loc.z + 0.2))
    return points


def run_episode(number, scenario, env, planner, cfg, training, view_class=None, label="",
                curriculum=None):
    if curriculum:
        cfg.cruise_kmh = float(curriculum.level)
    elif cfg.random_speed:
        cfg.cruise_kmh = float(random.choice(cfg.speeds))
    env.reset(scenario)
    planner.tracker.reset()
    agent, view = planner.agent, None
    if env.spawned_npcs != env.expected_npcs:
        gpu, torch_allocated, torch_reserved, gpu_status = gpu_memory_stats(planner.device)
        return dict(zip(FIELDS, [
            number, scenario, "setup_failed", 0, 0.0, 0.0, 0.0, 0.0, 0, 0,
            0.0, 0.0, 0.0, 0.0, 0.0,
            agent.epsilon() if training else 0.0, agent.loss, gpu,
            torch_allocated, torch_reserved, gpu_status, 0.0, 0.0, 0.0]))
    last = {"changing": False, "throttle": 0.0, "steer": 0.0}
    previous, result, total = None, "time", 0.0
    lane_changes, passed, brakes = 0, 0, 0
    speeds, ttcs, lat_accs, plan_ms, expansions = [], [], [], [], []
    other_road, offroad_ticks = 0, 0
    driver = planner.driver
    model_ticks, overrides, pedal = 0, 0, 0.0
    road = lattice = path = None
    move = None                 # the Bezier manoeuvre being driven
    max_angle, steer_curve = steering_setup(env.ego)
    try:
        if view_class:
            view = view_class(env.world, env.ego)
            view.title = (f"SCENARIO: {scenario.upper()}  (episode {number}, "
                          f"{cfg.cruise_kmh:.0f} km/h)")
            if curriculum:
                view.title = f"{curriculum.status()}  (episode {number})"
            print(view.title)
        ticks = int(cfg.pass_seconds() / cfg.fixed_delta)
        done, reward, decision = False, 0.0, 0
        for tick in range(ticks + 1):
            start = time.perf_counter()
            now = tick * cfg.fixed_delta
            finished = done or tick == ticks
            if tick % cfg.decision_ticks == 0 or finished:
                last["changing"] = move is not None and move.changing
                state, lattice, features, road, cars, ego_d, speed = planner.observe(env, last)
                if previous is not None:
                    count = sum(n.passed for n in env.npcs)
                    reward += 3.0 * (count - passed)    # manoeuvre completed
                    passed = count
                    total += reward
                    if training and not cfg.rule_pass:   # goal DQN decides nothing then
                        agent.remember(*previous, reward, state, float(done))
                        agent.learn()
                reward = 0.0
                if finished:
                    break
                t0 = time.perf_counter()
                action, path, expanded = planner.plan(state, lattice, features, training)
                plan_ms.append((time.perf_counter() - t0) * 1000)
                expansions.append(expanded)
                previous = None if action is None else (state, action)
                width = lattice.w
                if cfg.rule_pass:
                    side = 0 if last["changing"] else lane_to_take(cfg, env, road, cars,
                                                                   speed, width)
                    if side and env.switch_lane(side):
                        lane_changes += 1
                        road = env.road()[0]
                        move = Maneuver.start(env, road, planner.bezier, cfg, training, move)
                elif path and len(path) > 1 and not last["changing"]:
                    side = int(np.sign(path[1][1] or action_node(action)[1]))
                    exists = any(b[1] == side for b, _ in lattice.edges[lattice.start])
                    # independent gap check: the network cannot override it
                    if (side and exists and (not cfg.safety or safety.lane_change_safe(cfg, side * width, speed, cars))
                            and env.switch_lane(side)):
                        lane_changes += 1
                        reward -= 0.5
                        road = env.road()[0]
                        move = Maneuver.start(env, road, planner.bezier, cfg, training, move)
                elif (cfg.safety and last["changing"] and abs(ego_d) > width / 2
                      and not safety.lane_change_safe(cfg, 0.0, speed, cars)):
                    back = 1 if ego_d > 0 else -1
                    if env.switch_lane(back):               # abort: return to the old lane
                        road = env.road()[0]
                        move = Maneuver.start(env, road, planner.bezier, cfg, training, move,
                                              aborted=True)
                decision += 1

            # control and safety run on every simulation step
            tf, speed = env.ego_state()
            here, ego_d = road.to_sd(tf.location.x, tf.location.y)
            cars = env.cars(road)
            limit = cfg.cruise_kmh / 3.6            # constant speed
            if cfg.safety:
                limit = min(safety.allowed_speed(cfg, ego_d, speed, cars),
                            curve_speed(cfg, road, here))
            throttle, brake = safety.pedals(cfg, speed, limit)
            ref = move.reference() if move else (0.0, 0.0, 0.0)
            if move and planner.mpc is None:    # steer a little early into the bend
                ref = (ref[0], ref[1], move.curve.at(move.progress + cfg.track_preview_s * speed)[2])
            heading = heading_error(tf, road, here)
            kappa_road = road_kappa(road, here + 0.3 * speed)    # 0.3 s preview
            if planner.mpc is not None:   # start the teacher from the real curvature
                yaw_rate = math.radians(env.ego.get_angular_velocity().z)
                planner.mpc.kappa = yaw_rate / max(speed, 5.0)
            kappa = bezier.track(speed, ego_d, heading, ref, kappa_road, cfg)
            if planner.mpc is None:
                kappa = bezier.respond(kappa, math.radians(env.ego.get_angular_velocity().z),
                                       speed, cfg)
            if planner.mpc is None and cfg.adaptive_tracker:
                kappa = planner.tracker(speed, ego_d, heading,
                                math.radians(env.ego.get_angular_velocity().z),
                                move.curve if move else None,
                                move.progress if move else 0.0, kappa_road, cfg)
            steer = bezier.steer_command(kappa, speed * 3.6, max_angle, steer_curve)
            used_model, override = False, False
            if driver:
                obs = observation(cfg, road, here, ego_d, speed, heading, move, cars,
                                  last["steer"], pedal)
                expert = (steer, pedals_of(throttle, brake))
                if driver.training and tick % 2 == 0:
                    driver.remember(state["emb"], state["bev"], obs, *expert)
                off_curve = abs(ego_d - ref[0]) > driver.TAKEOVER_M
                teach = driver.training and (driver.rng.random() < driver.beta() or off_curve)
                if teach:
                    pedal = expert[1]
                else:
                    steer, pedal = driver.act(state["emb"], state["bev"], obs)
                    throttle, brake = split_pedal(pedal)
                    used_model = True
                    if not cfg.safety:      # network steers, speed stays constant
                        throttle, brake = safety.pedals(cfg, speed, limit)
                        pedal = pedals_of(throttle, brake)
                    # safety backup: brakes only, never steers
                    if planner.safety_on and speed > limit + 1.5:
                        throttle, brake = 0.0, max(brake, safety.pedals(cfg, speed, limit)[1])
                        pedal, override = -brake, True
                model_ticks += used_model
                overrides += override
            last.update(throttle=throttle, steer=steer)
            ttc = safety.min_ttc(ego_d, speed, cars)
            lat = abs(speed * math.radians(env.ego.get_angular_velocity().z))
            intervened = limit < speed - 2.0
            other_road += env.ref.fallback
            brakes += intervened
            speeds.append(speed * 3.6)
            ttcs.append(ttc)
            lat_accs.append(lat)
            # progress, minus risk, safety interventions and discomfort (per decision)
            reward += (0.3 * min(speed * 3.6, cfg.cruise_kmh) / cfg.cruise_kmh
                       - 0.3 * max(0.0, 2.0 - ttc) / 2 - 0.3 * intervened
                       - 0.05 * min(lat / cfg.max_lat_accel, 2.0)) / cfg.decision_ticks

            if planner.trace:
                wp = env.map.get_waypoint(env.ego.get_location())
                planner.trace.writerow([number, scenario, round(now, 2), speed * 3.6, ego_d,
                                        ref[0], math.degrees(heading), kappa_road, steer,
                                        wp.road_id, wp.lane_id, str(wp.lane_type)])
            env.tick(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))
            offroad_ticks += env.offroad()       # allowed: the episode goes on
            if move:
                move.record(env, road, speed, cfg)
                if move.finished:
                    move.close(cfg, training)
                    move = None
            if env.rig.collided or safety.overlap(road.to_sd(
                    env.ego.get_location().x, env.ego.get_location().y)[1], env.cars(road)):
                done, result, reward = True, "collision", reward - 100.0

            if view is not None:
                z = env.ego.get_location().z
                if cfg.rule_pass:       # one continuous line: what the car follows
                    drawn = followed_path(env, road, move)
                elif move:
                    drawn = move.locations(env, road, z)
                else:
                    drawn = path_locations(road, lattice, path, z) if path else []
                if driver:
                    who = "SAFETY BRAKE" if override else "NEURAL NET" if used_model else "TEACHER"
                    info = f"{who}   steer {steer:+.3f}   pedal {pedal:+.2f}"
                else:
                    info = "SAFETY BRAKE" if intervened else "driving"
                view.render(env.frame, drawn, [
                    f"{label}   scenario: {scenario}",
                    f"speed {speed * 3.6:.0f} km/h   {info}",
                    f"time {now:.0f} s   time-to-collision {ttc:.1f} s"])
            if cfg.realtime_factor > 0:
                time.sleep(max(0.0, cfg.fixed_delta / cfg.realtime_factor
                               - (time.perf_counter() - start)))
        if move:
            move.close(cfg, training, failed=result == "collision")
    finally:
        if view is not None:
            view.close()
    goal_met = scenario_goal_met(scenario, env.npcs, env.expected_npcs)
    if cfg.rule_pass:
        goal_met = goal_met and env.offset == 0      # must be back in its own lane
    success = result == "time" and goal_met
    gpu, torch_allocated, torch_reserved, gpu_status = gpu_memory_stats(planner.device)
    return dict(zip(FIELDS, [
        number, scenario, result, int(success), round(len(speeds) * cfg.fixed_delta, 2),
        float(np.mean(speeds)) if speeds else 0.0,
        float(max(speeds)) if speeds else 0.0,
        float(min(ttcs)) if ttcs else 0.0, passed, lane_changes,
        100 * brakes / max(1, len(speeds)), max(lat_accs) if lat_accs else 0.0,
        float(np.mean(plan_ms)) if plan_ms else 0.0,
        float(np.mean(expansions)) if expansions else 0.0,
        total, agent.epsilon() if training else 0.0, agent.loss, gpu,
        torch_allocated, torch_reserved, gpu_status,
        other_road * cfg.fixed_delta,
        100 * model_ticks / max(1, len(speeds)), 100 * overrides / max(1, len(speeds)),
        offroad_ticks * cfg.fixed_delta, round(cfg.cruise_kmh, 1)]))


def parse(argv=None):
    cfg = Config()
    p = argparse.ArgumentParser()
    p.add_argument("--scenario", default="all", choices=["all", *SCENARIOS])
    p.add_argument("--driver", default="off", choices=["off", "train", "use"],
                   help="neural network steering and pedals")
    p.add_argument("--goal", default="dqn", choices=["dqn", "rule"])
    p.add_argument("--batches", type=int, default=100, help="driver updates per episode")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--sim-speed", type=float, default=cfg.realtime_factor,
                   help="1 = real time (low CPU), 2 = twice, 0 = as fast as possible")
    p.add_argument("--no-safety", action="store_true", help="no safety brake backup")
    p.add_argument("--fresh", action="store_true", help="forget the trained driver")
    p.add_argument("--episodes", type=int, default=cfg.episodes)
    p.add_argument("--town", default=cfg.town)
    p.add_argument("--no-camera", action="store_true", help="saves GPU memory")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--eval", action="store_true")
    p.add_argument("--view", action="store_true")
    p.add_argument("--carla-exe", default=cfg.carla_exe)
    p.add_argument("--speed", type=int, default=0, choices=[0, *cfg.levels],
                   help="ego km/h; 0 = training: speed levels 20..150; --eval: random 120/130/150")
    p.add_argument("--front-cars", type=int, default=cfg.front_cars,
                   help="normal cars driving in front of the ego car")
    p.add_argument("--bezier", action="store_true", help="DQN selects the Bezier curve")
    p.add_argument("--trace", action="store_true", help="log every step (off-road debugging)")
    p.add_argument("--finetune", action="store_true")
    p.add_argument("--seed", type=int, help="repeatable seed, also weather and traffic")
    args = p.parse_args(argv)
    args.resume = args.resume or args.finetune
    cfg.random_speed = args.speed == 0
    cfg.cruise_kmh = float(args.speed or max(cfg.speeds))
    cfg.front_cars = max(0, args.front_cars)
    cfg.town, cfg.carla_exe, cfg.use_camera = args.town, args.carla_exe, not args.no_camera
    cfg.realtime_factor = args.sim_speed
    if args.seed is not None:
        cfg.seed = args.seed
    if args.driver != "off":
        cfg.episode_s = 30.0
    return cfg, args


def build_planner(cfg, args):
    name = cfg.device
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if name == "cuda":
        torch.cuda.set_per_process_memory_fraction(cfg.gpu_fraction)
    torch.set_num_threads(1)
    agent = DoubleDQN(cfg, action_count(cfg), device)
    encoder = Encoder().to(device)
    q_path, e_path = CHECKPOINTS / "carla_dqn.pt", CHECKPOINTS / "carla_encoder.pt"
    # Prefer the best validation model; "latest" can be overfitted.
    waymo_latest = CHECKPOINTS / "waymo_imitation_latest.pt"
    waymo_best = CHECKPOINTS / "waymo_imitation.pt"
    waymo = waymo_best if waymo_best.exists() else waymo_latest
    if args.goal == "rule":
        if not args.eval:
            raise SystemExit("--goal rule trains no DQN: add --eval.")
        source = e_path if e_path.exists() else waymo
        if source.exists():
            saved = torch.load(source, map_location=device)
            encoder.load_state_dict(saved["model"])
            pretrained = saved.get("pretrained", True)
        else:
            pretrained = False
    elif args.resume or args.eval:
        if not q_path.exists():
            raise RuntimeError("No trained CARLA model yet. Run main.py first.")
        agent.load(q_path)
        saved = torch.load(e_path, map_location=device)
        encoder.load_state_dict(saved["model"])
        pretrained = saved["pretrained"]
    else:
        pretrained = waymo.exists()
        if pretrained:
            checkpoint = torch.load(waymo, map_location=device)
            encoder.load_state_dict(checkpoint["model"])
            print(f"Loaded Waymo imitation encoder: {waymo.name}")
        else:
            print("WARNING: no Waymo checkpoint found. Continuing with a randomly "
                  "initialized encoder; train with train_waymo.py when ready.")
        if q_path.exists():
            q_path.replace(CHECKPOINTS / f"carla_dqn_backup_{int(time.time())}.pt")
            if e_path.exists():
                e_path.replace(CHECKPOINTS / f"carla_encoder_backup_{int(time.time())}.pt")
    if args.finetune:
        import shutil
        shutil.copy2(q_path, CHECKPOINTS / f"carla_dqn_before_finetune_{int(time.time())}.pt")
        for group in agent.optimizer.param_groups:
            group["lr"] = 3e-5                        # normal training uses 1e-4
        agent.steps = int(cfg.eps_steps * 0.78)       # about 15% random actions      
    planner = Planner(cfg, device, encoder, pretrained, agent)
    planner.rule_goals = args.goal == "rule"
    planner.tracker = AdaptiveTracker()
    if args.driver != "off":
        add_driver(planner, cfg, args)
    return planner, q_path, e_path


def add_driver(planner, cfg, args):
    from .mpc import install_mpc
    driver = NeuralDriver(cfg, planner.device, CHECKPOINTS, args.driver == "train", args.fresh)
    if driver.encoder_state is not None:      # same camera features as in its training
        planner.encoder.load_state_dict(driver.encoder_state)
        planner.pretrained = driver.pretrained
    if not planner.pretrained:
        print("WARNING: the camera encoder is NOT pretrained on Waymo.")
    planner.driver, planner.mpc = driver, install_mpc()
    planner.safety_on = cfg.safety and not args.no_safety
    planner.batches, planner.batch_size = args.batches, args.batch_size
    print(f"Neural driver: {driver.episodes} episodes trained, "
          f"{driver.updates} updates, loss {driver.loss:.4f}")


def main(argv=None, view_class=None, teacher_only=False):
    cfg, args = parse(argv)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if teacher_only:               # measure the teacher: no DQN or driver files needed
        args.driver, args.goal = "off", "rule"
    planner, q_path, e_path = build_planner(cfg, args)
    training = not args.eval
    if args.view:
        from .visual import ThirdPersonView
        view_class = ThirdPersonView
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    bezier_path = CHECKPOINTS / "bezier_dqn_carla.pt"
    if args.bezier:
        source = bezier_path if bezier_path.exists() else CHECKPOINTS / "bezier_dqn.pt"
        if not source.exists():
            raise RuntimeError("Run  python train_bezier.py  first.")
        planner.bezier = BezierDQN(cfg.seed)
        planner.bezier.load(source)
    trace_file = None
    if args.trace:
        (out / "traces").mkdir(exist_ok=True)
        trace_file = (out / "traces" / f"trace_{time.strftime('%Y%m%d_%H%M%S')}.csv").open(
            "w", newline="", encoding="utf-8")
        planner.trace = csv.writer(trace_file)
        planner.trace.writerow(["episode", "scenario", "t", "kmh", "d", "ref_d", "heading_deg",
                                "road_kappa", "steer", "road_id", "lane_id", "lane_type"])
    csv_path = out / f"{'eval' if args.eval else 'train'}_{time.strftime('%Y%m%d_%H%M%S')}.csv"
    completed = True
    client, process = connect(cfg, False)
    world = original = None
    try:
        world = load_town(client, cfg)
        original = world.get_settings()
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.fixed_delta
        settings.no_rendering_mode = not (cfg.use_camera or args.view)
        world.apply_settings(settings)
        env = HighwayEnv(world, cfg)
        if args.seed is not None:
            from . import weather
            weather._rng.seed(args.seed)
        extra = {}
        names = list(SCENARIOS) if args.scenario == "all" else [args.scenario]
        curriculum = None
        if training and cfg.random_speed:
            curriculum = Curriculum(cfg, "curriculum_carla")
            extra["curriculum"] = curriculum
            print("Speed levels:", curriculum.status())
        with csv_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, FIELDS)
            writer.writeheader()
            try:
                for number in range(1, args.episodes + 1):
                    scenario = names[(number - 1) % len(names)]
                    row = run_episode(number, scenario, env, planner, cfg, training,
                                      view_class, "trained model" if args.eval else "training",
                                      **extra)
                    writer.writerow(row)
                    f.flush()
                    if curriculum and row["result"] != "setup_failed":
                        print(curriculum.record(row["result"], row["success"]))
                    driver = planner.driver
                    if driver and driver.training and row["result"] != "setup_failed":
                        driver.episodes += 1
                        driver.learn(planner.batches, planner.batch_size)  # world is paused
                        driver.save(planner.encoder, planner.pretrained)
                        print(f"     driver: episode {driver.episodes}  loss {driver.loss:.4f}  "
                              f"network drove {row['model_pct']:.0f}%  "
                              f"teacher share next {100 * driver.beta():.0f}%")
                    if not args.view:
                        gpu_text = (f"{row['gpu_mb']} MB" if row["gpu_mb"] >= 0
                                    else f"n/a ({row['gpu_status']})")
                        torch_text = (f"torch={row['torch_allocated_mb']}/"
                                      f"{row['torch_reserved_mb']} MB")
                        print(f"{number:4d} {scenario:12s} {row['result']:12s} "
                              f"success={row['success']} {row['mean_kmh']:5.0f} km/h "
                              f"reward={row['reward']:7.1f} gpu={gpu_text} {torch_text}")
                    if row["gpu_mb"] >= 0 and row["gpu_mb"] > cfg.gpu_limit_mb:
                        print(f"WARNING: GPU uses {row['gpu_mb']} MB (limit {cfg.gpu_limit_mb}). "
                              "Try --no-camera.")
                    if training and (number % 5 == 0 or number == args.episodes):
                        save(planner, q_path, e_path)
                        if planner.bezier:
                            planner.bezier.save(bezier_path)
            finally:
                env.close()
                if planner.driver and planner.driver.training:
                    planner.driver.save(planner.encoder, planner.pretrained)
                if training and planner.agent.steps:
                    save(planner, q_path, e_path)
                    if planner.bezier:
                        planner.bezier.save(bezier_path)
                if trace_file:
                    trace_file.close()
    except KeyboardInterrupt:
        completed = False
        print("Stopped by user.")
    finally:
        try:
            if original is not None:
                world.apply_settings(original)
        finally:
            stop_server(process)
    if csv_path.exists() and not args.view:
        print_report(csv_path)
    return completed


def save(planner, q_path, e_path):
    planner.agent.save(q_path)
    temporary = e_path.with_suffix(e_path.suffix + ".tmp")
    torch.save({"model": planner.encoder.state_dict(), "pretrained": planner.pretrained}, temporary)
    temporary.replace(e_path)