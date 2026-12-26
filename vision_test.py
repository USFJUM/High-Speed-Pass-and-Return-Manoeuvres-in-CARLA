"""Continuous pass-and-return test on the highway (20-150 km/h). One window, one endless drive. No training.

Pick the options in the menu, then drive. A collision, off-road or stuck car only
shows a warning: the simulation keeps running until YOU press R.

R reset car   M menu   S next scenario   N time of day   T weather
C camera      + / -  slower / faster trajectory updates   ESC quit
"""
import math
import queue
import random
import time

import carla
import numpy as np
import pygame

from planner import bezier, mpc, runner, safety
from planner.bezier_agent import BezierDQN
from planner.carla_utils import connect, load_town, stop_server
from planner.recorder import Recorder
from planner.driver import observation, pedals_of, split_pedal
from planner.env import SCENARIOS, HighwayEnv
from planner.passing import lane_to_take
from planner.maneuver import Maneuver, curve_speed, heading_error, road_kappa, steering_setup
from planner.road import action_node
from planner.visual import ThirdPersonView

WIDTH, HEIGHT = ThirdPersonView.WIDTH, ThirdPersonView.HEIGHT
STEPS = [round(0.1 * i, 1) for i in range(1, 21)]          # 0.1 .. 2.0 s
SUN = {"day": (30, 75), "dawn_dusk": (2, 10), "before_sunset": (10, 20)}
FRONT = [0, 2, 4, 6, 8, 10, 12]
TOUR = list(SCENARIOS)
SCRIPT_EVERY_S = 30.0         # repeat (or change) the hazard this often

# (name, label, choices, default)
MENU = [
    ("controller", "Controller", ["neural driver", "MPC", "simple tracker", "adaptive tracker"],
     "simple tracker"),
    ("scenario", "Scenario", [*SCENARIOS, "tour (all)"], "tour (all)"),
    ("town", "Map", ["Town04_Opt", "Town06_Opt"], "Town04_Opt"),
    ("speed", "Speed km/h", ["random", *range(20, 151, 10)], "random"),
    ("day", "Time of day", ["day", "before_sunset", "dawn_dusk", "random"], "day"),
    ("sky", "Weather", ["sunny", "fog", "random"], "sunny"),
    ("front", "Cars in front", FRONT, 0),
    ("low", "Trajectory update MIN s", STEPS, 0.1),
    ("high", "Trajectory update MAX s", STEPS, 0.1),
]

# install_mpc() replaces these two, so keep the originals for "simple tracker"
ORIGINAL_TRACK, ORIGINAL_REFERENCE = bezier.track, Maneuver.reference


class Window(ThirdPersonView):
    """One pygame window for the whole session; only the camera is re-attached."""

    def __init__(self):
        pygame.init()
        self.pygame = pygame
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Continuous vision test")
        self.font = pygame.font.Font(None, 28)
        self.big = pygame.font.Font(None, 44)
        self.focal = WIDTH / (2 * math.tan(math.radians(self.FOV) / 2))
        self.index, self.camera, self.world, self.ego = 0, None, None, None
        self.picture = None

    def attach(self, world, ego):
        self.world, self.ego = world, ego
        self._attach()

    def detach(self):
        if self.camera is not None:
            self._detach()
            self.camera = None

    def next_view(self):
        self.detach()
        self.index = (self.index + 1) % len(self.VIEWS)
        self._attach()

    def text(self, value, x, y, color=(255, 255, 0), font=None, center=False):
        surface = (font or self.font).render(value, True, color, (0, 0, 0))
        self.screen.blit(surface, (x - surface.get_width() // 2 if center else x, y))

    def message(self, value):
        """Text over the last picture, so the screen never goes blank."""
        pygame.event.pump()
        self.text(value, WIDTH // 2, HEIGHT // 2, font=self.big, center=True)
        pygame.display.flip()

    def draw(self, frame, path, title, lines, warning):
        try:
            image = self.images.get(timeout=2.0)
            while image.frame < frame:
                image = self.images.get(timeout=2.0)
            pixels = np.frombuffer(image.raw_data, np.uint8).reshape(
                (HEIGHT, WIDTH, 4))[:, :, 2::-1]
            self.picture = (pygame.surfarray.make_surface(pixels.swapaxes(0, 1)),
                            np.array(image.transform.get_inverse_matrix()))
        except queue.Empty:
            pass                      # keep the previous picture
        if self.picture:
            surface, matrix = self.picture
            self.screen.blit(surface, (0, 0))
            for a, b in zip(path, path[1:]):
                pa, pb = self._project(matrix, a), self._project(matrix, b)
                if pa and pb:
                    pygame.draw.line(self.screen, (0, 255, 0), pa, pb, 5)
        self.text(title, WIDTH // 2, 8, (255, 255, 255), self.big, center=True)
        for i, line in enumerate(lines):
            self.text(line, 10, 48 + 26 * i)
        if warning:
            self.text(warning, WIDTH // 2, HEIGHT - 76, (255, 80, 80), self.big, center=True)
        self.text("R reset  M menu  S scenario  N time  T weather  C camera  +/- update  ESC quit",
                  WIDTH // 2, HEIGHT - 28, (200, 200, 200), center=True)
        pygame.display.flip()


def menu(window, values, error=""):
    """Arrows or mouse (left/right click) to change, ENTER to start. None = quit."""
    row = 0
    clock = pygame.time.Clock()

    def change(i, step):
        name, _, choices, _ = MENU[i]
        values[name] = choices[(choices.index(values[name]) + step) % len(choices)]
        if name == "low":
            values["high"] = max(values["high"], values["low"])
        if name == "high":
            values["low"] = min(values["low"], values["high"])

    while True:
        window.screen.fill((20, 24, 32))
        window.text("CONTINUOUS VISION TEST", WIDTH // 2, 16, (255, 255, 255),
                    window.big, center=True)
        boxes = []
        for i, (name, label, _, _) in enumerate(MENU):
            y = 66 + 36 * i
            color = (255, 255, 0) if i == row else (190, 190, 190)
            window.text(label, 200, y, color)
            window.text(f"<  {values[name]}  >", 520, y, color)
            boxes.append(pygame.Rect(180, y - 6, 600, 34))
        window.text("UP/DOWN select   LEFT/RIGHT change   ENTER start   ESC quit",
                    WIDTH // 2, HEIGHT - 64, (200, 200, 200), center=True)
        window.text(error[:90], WIDTH // 2, HEIGHT - 34, (255, 80, 80), center=True)
        pygame.display.flip()
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return None
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return None
                if event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
                    return values
                if event.key in (pygame.K_UP, pygame.K_DOWN):
                    row = (row + (1 if event.key == pygame.K_DOWN else -1)) % len(MENU)
                if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                    change(row, 1 if event.key == pygame.K_RIGHT else -1)
            if event.type == pygame.MOUSEBUTTONDOWN and event.button in (1, 3):
                for i, box in enumerate(boxes):
                    if box.collidepoint(event.pos):
                        row = i
                        change(i, 1 if event.button == 1 else -1)
        clock.tick(30)


def build(values):
    """Load the models for the selected controller. Returns (cfg, planner)."""
    bezier.track, Maneuver.reference = ORIGINAL_TRACK, ORIGINAL_REFERENCE
    mpc._installed = None
    speed = 0 if values["speed"] == "random" else values["speed"]
    argv = ["--eval", "--view", "--bezier", "--speed", str(speed),
            "--front-cars", str(values["front"]), "--town", values["town"]]
    neural = values["controller"] == "neural driver"
    if neural:
        goal = "dqn" if (runner.CHECKPOINTS / "goal_dqn_ready").exists() else "rule"
        argv += ["--driver", "use", "--goal", goal]
    cfg, args = runner.parse(argv)
    cfg.random_weather = False                 # the menu sets the weather
    planner, _, _ = runner.build_planner(cfg, args)
    source = runner.CHECKPOINTS / "bezier_dqn_carla.pt"
    if not source.exists():
        source = runner.CHECKPOINTS / "bezier_dqn.pt"
    planner.bezier = BezierDQN(cfg.seed)
    planner.bezier.load(source)
    cfg.adaptive_tracker = values["controller"] == "adaptive tracker"
    if values["controller"] == "MPC":
        planner.mpc = mpc.install_mpc()
    return cfg, planner


class Drive:
    def __init__(self, window, env, planner, cfg, values):
        self.window, self.env, self.planner, self.cfg, self.v = window, env, planner, cfg, values
        self.collisions = self.resets = 0

    # ---------- world ----------
    def set_weather(self):
        day = random.choice(list(SUN)) if self.v["day"] == "random" else self.v["day"]
        sky = random.choice(["sunny", "fog"]) if self.v["sky"] == "random" \
            else self.v["sky"]
        self.env.world.set_weather(carla.WeatherParameters(
            sun_altitude_angle=random.uniform(*SUN[day]),
            sun_azimuth_angle=random.uniform(0, 360),
            cloudiness=10.0,
            precipitation=0.0,
            precipitation_deposits=0.0,
            wetness=0.0,
            fog_density=35.0 if sky == "fog" else 0.0,
            fog_distance=10.0))
        self.sky = f"{day}, {sky}"
        self.lights = carla.VehicleLightState.NONE
        if day != "day" or sky != "sunny":
            self.lights = carla.VehicleLightState(carla.VehicleLightState.Position
                                                  | carla.VehicleLightState.LowBeam)
        for actor in [self.env.ego, *(n.actor for n in self.env.npcs)]:
            actor.set_light_state(carla.VehicleLightState(self.lights))

    def reset(self):
        """New car at a new place. The window stays open."""
        self.window.message("Resetting...")
        self.window.detach()
        name = self.v["scenario"]
        self.tour = 0
        self.scenario = TOUR[0] if name == "tour (all)" else name
        if self.cfg.random_speed:
            self.cfg.cruise_kmh = float(random.choice(self.cfg.speeds))
        self.env.reset(self.scenario)
        self.planner.tracker.reset()
        self.error, self.worst = 0.0, 0.0
        self.set_weather()
        self.window.attach(self.env.world, self.env.ego)
        self.max_angle, self.steer_curve = steering_setup(self.env.ego)
        if self.planner.mpc is not None:
            self.planner.mpc.move, self.planner.mpc.kappa = None, 0.0
        self.last = {"changing": False, "throttle": 0.0, "steer": 0.0}
        self.move, self.state, self.path, self.pending = None, None, [], []
        self.road = None
        self.pedal, self.tick_no, self.next_plan, self.interval = 0.0, 0, 0, self.v["low"]
        self.failure, self.still, self.metres, self.script_time = "", 0.0, 0.0, 0.0
        self.speed, self.who = 0.0, self.v["controller"]

    def next_scenario(self):
        if self.v["scenario"] == "tour (all)":
            self.tour = (self.tour + 1) % len(TOUR)
            self.scenario = TOUR[self.tour]
        else:
            self.scenario = self.v["scenario"] = TOUR[(TOUR.index(self.scenario) + 1)
                                                      % len(TOUR)]
        self.spawn_script()

    def spawn_script(self):
        """Replace the cars with a new hazard ahead, without a reset."""
        self.script_time = 0.0
        for npc in self.env.npcs:
            npc.actor.destroy()
        self.env.npcs, self.env._cache, self.env.offset = [], None, 0
        self.pending = self.env.spawn_scenario(self.scenario)
        for npc in self.pending:     # they join after the next tick, when they have a position
            npc.actor.set_light_state(carla.VehicleLightState(self.lights))

    # ---------- driving ----------
    def replan(self, lattice, features, road, cars, ego_d, speed):
        """New goal and trajectory; starts a lane change if it is safe."""
        env, cfg = self.env, self.cfg
        action, path, _ = self.planner.plan(self.state, lattice, features, False)
        z = env.ego.get_location().z
        self.path = runner.path_locations(road, lattice, path, z) if path else []
        if cfg.rule_pass:
            side = 0 if self.last["changing"] else lane_to_take(cfg, env, road, cars,
                                                                speed, lattice.w)
            if side and env.switch_lane(side):
                road = env.road()[0]
                self.move = Maneuver.start(env, road, self.planner.bezier, cfg, False, self.move)
            return road
        if not path or len(path) < 2 or self.last["changing"]:
            return road
        lane = path[1][1] or action_node(action)[1]
        if not lane:
            return road
        side = 1 if lane > 0 else -1
        exists = any(b[1] == side for b, _ in lattice.edges[lattice.start])
        if (exists and (not cfg.safety or safety.lane_change_safe(cfg, side * lattice.w, speed, cars))
                and env.switch_lane(side)):
            road = env.road()[0]
            self.move = Maneuver.start(env, road, self.planner.bezier, cfg, False, self.move)
        return road

    def step(self):
        """One 0.05 s simulation step. Returns the picture's frame number."""
        env, cfg, planner, last = self.env, self.cfg, self.planner, self.last
        if self.tick_no % cfg.decision_ticks == 0:       # sense at full rate
            last["changing"] = self.move is not None and self.move.changing
            self.state, lattice, features, road, cars, ego_d, speed = planner.observe(env, last)
            self.road, self.width = road, lattice.w
            if (cfg.safety and last["changing"] and abs(ego_d) > lattice.w / 2
                    and not safety.lane_change_safe(cfg, 0.0, speed, cars)):
                back = 1 if ego_d > 0 else -1
                if env.switch_lane(back):
                    self.road = env.road()[0]
                    self.move = Maneuver.start(env, self.road, planner.bezier, cfg, False,
                                               self.move, aborted=True)
            elif self.tick_no >= self.next_plan:         # trajectory update
                self.road = self.replan(lattice, features, road, cars, ego_d, speed)
                self.interval = random.uniform(self.v["low"], self.v["high"])
                self.next_plan = self.tick_no + max(2, round(self.interval / cfg.fixed_delta))

        road, move = self.road, self.move
        tf, speed = env.ego_state()
        here, ego_d = road.to_sd(tf.location.x, tf.location.y)
        cars = env.cars(road)
        limit = cfg.cruise_kmh / 3.6            # constant speed
        if cfg.safety:
            limit = min(safety.allowed_speed(cfg, ego_d, speed, cars),
                        curve_speed(cfg, road, here))
        throttle, brake = safety.pedals(cfg, speed, limit)
        ref = move.reference() if move else (0.0, 0.0, 0.0)
        self.error = ego_d - (move.reference()[0] if move else 0.0)
        self.worst = max(self.worst, abs(self.error))
        if move and planner.mpc is None:    # steer a little early into the bend
            ref = (ref[0], ref[1], move.curve.at(move.progress + cfg.track_preview_s * speed)[2])
        heading = heading_error(tf, road, here)
        kappa_road = road_kappa(road, here + 0.3 * speed)
        if planner.mpc is not None:
            yaw_rate = math.radians(env.ego.get_angular_velocity().z)
            planner.mpc.kappa = yaw_rate / max(speed, 5.0)
        kappa = bezier.track(speed, ego_d, heading, ref, kappa_road, cfg)
        if planner.mpc is None:
            kappa = bezier.respond(kappa, math.radians(env.ego.get_angular_velocity().z),
                                   speed, cfg)
        if planner.mpc is None and cfg.adaptive_tracker:
            kappa = self.planner.tracker(speed, ego_d, heading,
                            math.radians(env.ego.get_angular_velocity().z),
                            move.curve if move else None,
                            move.progress if move else 0.0, kappa_road, cfg)
        steer = bezier.steer_command(kappa, speed * 3.6, self.max_angle, self.steer_curve)
        self.who = self.v["controller"]
        if planner.driver:
            obs = observation(cfg, road, here, ego_d, speed, heading, move, cars,
                              last["steer"], self.pedal)
            steer, self.pedal = planner.driver.act(self.state["emb"], self.state["bev"], obs)
            throttle, brake = split_pedal(self.pedal)
            if not cfg.safety:
                throttle, brake = safety.pedals(cfg, speed, limit)
                self.pedal = pedals_of(throttle, brake)
            if planner.safety_on and speed > limit + 1.5:
                throttle, brake = 0.0, max(brake, safety.pedals(cfg, speed, limit)[1])
                self.pedal, self.who = pedals_of(throttle, brake), "SAFETY BRAKE"
        last.update(throttle=throttle, steer=steer)

        env.tick(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))
        self.tick_no += 1
        for npc in self.pending:
            npc.location = npc.actor.get_location()
            npc.launch()
            env.npcs.append(npc)
        self.pending = []
        if move:
            move.record(env, road, speed, cfg)
            if move.finished:
                self.move = None
        self.check_failure(road, speed)
        self.metres += speed * cfg.fixed_delta
        self.script_time += cfg.fixed_delta
        if self.script_time >= max(SCRIPT_EVERY_S, self.cfg.pass_seconds() + 5.0):
            if self.v["scenario"] == "tour (all)":
                self.next_scenario()
            else:
                self.spawn_script()
        env._cache = None
        self.speed = speed
        return env.frame

    def check_failure(self, road, speed):
        """Only reports. The car keeps driving until R is pressed."""
        env = self.env
        d = road.to_sd(env.ego.get_location().x, env.ego.get_location().y)[1]
        self.still = self.still + self.cfg.fixed_delta if speed < 0.5 else 0.0
        found = ""
        if env.rig.collided or safety.overlap(d, env.cars(road)):
            found, env.rig.collided = "COLLISION", False
        elif self.still > 10.0:
            found = "STUCK"
        if found and not self.failure:
            self.failure = found
            self.collisions += found == "COLLISION"
            print(f"{found} in scenario {self.scenario} after {self.metres:.0f} m")

    # ---------- loop ----------
    def key(self, key):
        """Handle a key. Returns 'menu' or 'quit' when the drive must end."""
        if key == pygame.K_ESCAPE:
            return "quit"
        if key == pygame.K_p:           # record the window; messages in the terminal only
            self.recorder.start(self.window.screen.get_size(), self.cfg.cruise_kmh)
        elif key == pygame.K_o:
            self.recorder.save()
        if key == pygame.K_m:
            return "menu"
        if key == pygame.K_r:
            self.resets += 1
            self.reset()
        elif key == pygame.K_c:
            self.window.next_view()
        elif key == pygame.K_s:
            self.next_scenario()
        elif key in (pygame.K_n, pygame.K_t):
            name = "day" if key == pygame.K_n else "sky"
            choices = next(m[2] for m in MENU if m[0] == name)
            self.v[name] = choices[(choices.index(self.v[name]) + 1) % len(choices)]
            self.set_weather()
        elif key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS,
                     pygame.K_MINUS, pygame.K_KP_MINUS):
            step = -1 if key in (pygame.K_MINUS, pygame.K_KP_MINUS) else 1
            for name in ("low", "high"):
                i = max(0, min(len(STEPS) - 1, STEPS.index(self.v[name]) + step))
                self.v[name] = STEPS[i]
            self.next_plan = self.tick_no
        return None

    def run(self):
        # one video frame per simulation step: the video plays at simulation speed
        self.recorder = Recorder(round(1 / self.cfg.fixed_delta))
        try:
            return self.drive()
        finally:                        # menu, quit or Ctrl+C: keep the video
            self.recorder.save()

    def drive(self):
        self.reset()
        while True:
            start = time.perf_counter()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return "quit"
                if event.type == pygame.KEYDOWN:
                    action = self.key(event.key)
                    if action:
                        return action
            try:
                frame = self.step()
            except (RuntimeError, ValueError, IndexError, KeyError) as error:
                # e.g. the car left every mapped road: keep simulating, wait for R
                if not self.failure.startswith("PLANNER"):
                    print(f"Planner error: {error}")
                self.failure = "PLANNER LOST THE ROAD"
                self.env.ego.apply_control(carla.VehicleControl(brake=1.0))
                frame = self.env.frame = self.env.world.tick()
                self.env.rig.drain()
                self.speed = self.env.ego_state()[1]
            low, high = self.v["low"], self.v["high"]
            every = f"{low:.1f} s" if low == high else \
                f"{low:.1f}-{high:.1f} s (now {self.interval:.1f})"
            path = self.path                    # A* path
            if self.cfg.rule_pass:              # one continuous line: what the car follows
                path = (runner.followed_path(self.env, self.road, self.move)
                        if self.road and not self.failure.startswith("PLANNER") else [])
            self.window.draw(frame, path, f"SCENARIO: {self.scenario.upper()}", [
                f"{self.who}   {self.speed * 3.6:.0f} km/h   {self.sky}",
                f"trajectory update: {every}   target {self.cfg.cruise_kmh:.0f} km/h",
                f"distance {self.metres:.0f} m   collisions {self.collisions}   "
                f"resets {self.resets}",
                f"path error {self.error:+.2f} m   worst {self.worst:.2f} m"],
                f"{self.failure} - press R to reset" if self.failure else "")
            if self.recorder.writer is not None:
                self.recorder.add(pygame.image.tostring(self.window.screen, "RGB"))
            if self.cfg.realtime_factor > 0:
                time.sleep(max(0.0, self.cfg.fixed_delta / self.cfg.realtime_factor
                               - (time.perf_counter() - start)))


def main():
    window = Window()
    values = {name: default for name, _, _, default in MENU}
    client = process = world = original = env = None
    error = ""
    try:
        while menu(window, values, error):
            error = ""
            try:
                window.screen.fill((20, 24, 32))
                window.message("Loading models and map...")
                cfg, planner = build(values)
                if client is None:
                    client, process = connect(cfg, False)
                if env is not None:
                    env.close()
                    env = None
                new_world = load_town(client, cfg)
                if world is None or new_world.id != world.id:
                    world, original = new_world, new_world.get_settings()
                settings = world.get_settings()
                settings.synchronous_mode = True
                settings.fixed_delta_seconds = cfg.fixed_delta
                settings.no_rendering_mode = False
                world.apply_settings(settings)
                env = HighwayEnv(world, cfg)
                drive = Drive(window, env, planner, cfg, values)
                if drive.run() == "quit":
                    break
            except (Exception, SystemExit) as problem:     # show it in the menu
                import traceback
                traceback.print_exc()
                error = str(problem)
            window.detach()
            window.picture = None
    except KeyboardInterrupt:
        print("Stopped by user.")
    finally:
        try:
            window.detach()
            if env is not None:
                env.close()
            if original is not None:
                world.apply_settings(original)
        finally:
            pygame.quit()
            stop_server(process)


if __name__ == "__main__":
    main()