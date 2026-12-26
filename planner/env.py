"""CARLA highway world: ego car, lane tracking, dangerous high-speed manoeuvres."""
import math
import random
from collections import deque

import carla
import numpy as np

from .weather import random_weather
from .bezier import steer_command
from .maneuver import steering_setup
from .models import PAST, ego_features
from .obstacles import StaticMap
from .road import Car, Frame
from .sensors import SensorRig

# Dangerous highway manoeuvres. Distances are in SECONDS at the ego target speed, so
# they grow with speed. Each row: (lane, seconds ahead, speed share of ego, event,
# trigger seconds). lane: 0 = ego lane, 1 = a neighbour lane.
SCENARIOS = {
    "pass_return": [(0, 1.8, 0.6, None, 1.2)],   # slower car ahead: pass it, come back
}


def heading(yaw_degrees):
    yaw = math.radians(yaw_degrees)
    return math.cos(yaw), math.sin(yaw)


class Lane:
    """A lane seen in OUR travel direction. anchor is always a driving waypoint.

    flipped: driving against that lane (opposite direction).
    shoulder: -1/1 when we are on the shoulder left/right of the anchor.
    Sidewalks, medians and every other lane type are never returned."""

    def __init__(self, anchor, flipped=False, shoulder=0):
        self.anchor, self.flipped, self.shoulder = anchor, flipped, shoulder

    def _raw(self, side):
        left = (side < 0) != self.flipped
        return self.anchor.get_left_lane() if left else self.anchor.get_right_lane()

    def _shoulder_wp(self):
        other = self._raw(self.shoulder)
        ok = other is not None and other.lane_type == carla.LaneType.Shoulder
        return other if ok else None

    @property
    def wp(self):
        return (self._shoulder_wp() if self.shoulder else None) or self.anchor

    @property
    def exists(self):
        return not self.shoulder or self._shoulder_wp() is not None

    @property
    def fallback(self):
        return bool(self.shoulder) or self.flipped

    @property
    def location(self):
        return self.wp.transform.location

    @property
    def width(self):
        return self.wp.lane_width

    def forward(self):
        x, y = heading(self.anchor.transform.rotation.yaw)
        return (-x, -y) if self.flipped else (x, y)

    def step(self, distance, backwards=False):
        """Further along, going straight on; None at the end."""
        use_previous = self.flipped != backwards
        options = (self.anchor.previous(distance) if use_previous
                   else self.anchor.next(distance))
        if not options:
            return None
        fx, fy = heading(self.anchor.transform.rotation.yaw)
        best = max(options, key=lambda o: heading(o.transform.rotation.yaw)[0] * fx
                   + heading(o.transform.rotation.yaw)[1] * fy)
        return Lane(best, self.flipped, self.shoulder)

    def side(self, side):
        """Lane to the left (-1) or right (+1), or None."""
        if self.shoulder:
            return Lane(self.anchor, self.flipped) if side == -self.shoulder else None
        other = self._raw(side)
        if other is None:
            return None
        if other.lane_type == carla.LaneType.Driving:
            flipped = self.flipped != (other.lane_id * self.anchor.lane_id < 0)
            lane = Lane(other, flipped)
        elif other.lane_type == carla.LaneType.Shoulder and other.lane_width >= 2.6:
            lane = Lane(self.anchor, self.flipped, side)
        else:
            return None
        return None if lane.fallback and self.anchor.is_junction else lane

    def normal_side(self, side):
        lane = self.side(side)
        return lane if lane is not None and not lane.fallback else None


class Npc:
    """Car with real vehicle physics, driven by a small pure-pursuit controller.

    hazard: part of the dangerous scenario (False = normal car driving in front)."""

    def __init__(self, actor, wp, speed, event, side, trigger=0.0, hazard=True):
        self.actor, self.wp, self.speed, self.event, self.side = actor, wp, speed, event, side
        self.trigger, self.hazard, self.target = trigger, hazard, None
        self.stationary, self.cruise = speed == 0.0, speed
        self.lateral, self.active = 0.0, False
        self.was_ahead, self.passed = True, False
        self.max_angle, self.curve = steering_setup(actor)
        self.location = wp.location

    def launch(self):
        """Give the car its start speed (call once it stands on the road)."""
        fx, fy = self.wp.forward()
        self.actor.set_target_velocity(carla.Vector3D(fx * self.speed, fy * self.speed, 0.0))

    def tick(self, gap, dt):
        if self.event and not self.active and gap > 0:
            if self.event == "cut_out":      # leaves the lane just before the stopped car
                gap = self.location.distance(self.target.location) if self.target else gap
            self.active = gap < self.trigger
        if self.active and self.event == "brake":
            self.speed = max(0.0, self.speed - 7.0 * dt)
        if self.active and self.event in ("cut_in", "cut_out"):
            # cut_in: from the side lane into the ego lane; cut_out: out of it
            goal = self.side * self.wp.width * (-1 if self.event == "cut_in" else 1)
            self.lateral += max(-2.8 * dt, min(2.8 * dt, goal - self.lateral))
            if self.event == "cut_in" and abs(goal - self.lateral) < 0.5:
                self.speed = max(0.6 * self.cruise, self.speed - 4.0 * dt)    # then brakes
        tf = self.actor.get_transform()
        self.location = tf.location
        vel = self.actor.get_velocity()
        v = math.hypot(vel.x, vel.y)
        fx, fy = self.wp.forward()
        along = (tf.location.x - self.wp.location.x) * fx + (tf.location.y - self.wp.location.y) * fy
        if along > 1.0:
            self.wp = self.wp.step(along) or self.wp
        ahead = self.wp.step(max(8.0, 0.8 * v)) or self.wp
        fx, fy = ahead.forward()
        dx = ahead.location.x - fy * self.lateral - tf.location.x
        dy = ahead.location.y + fx * self.lateral - tf.location.y
        cx, cy = heading(tf.rotation.yaw)
        x, y = cx * dx + cy * dy, -cy * dx + cx * dy      # y to the right
        steer = steer_command(2 * y / max(1.0, x * x + y * y), v * 3.6, self.max_angle, self.curve)
        error = self.speed - v
        throttle = max(0.0, min(1.0, 0.35 + 0.25 * error))
        brake = min(1.0, -0.25 * error) if error < -0.5 else 0.0
        if self.speed < 0.3:
            throttle, brake = 0.0, 1.0
        elif brake:
            throttle = 0.0
        self.actor.apply_control(carla.VehicleControl(throttle=throttle, brake=brake, steer=steer))


class HighwayEnv:
    def __init__(self, world, cfg):
        self.world, self.cfg, self.map = world, cfg, world.get_map()
        for metres in (400, 200, 60):               # prefer long highway stretches
            self.spawns = [p for p in self.map.get_spawn_points() if self._is_open(p, metres)]
            if len(self.spawns) >= 5:
                break
        if not self.spawns:
            raise RuntimeError("No highway spawn point found. Use Town04_Opt.")
        self.ego, self.rig, self.npcs = None, None, []
        self._cache = None
        self.static = StaticMap(world, self.map)
        for light in world.get_actors().filter("traffic.traffic_light*"):
            light.set_state(carla.TrafficLightState.Green)    # lights are out of scope
            light.freeze(True)

    def _lane_at(self, lane, ahead):
        """Normal lane `lane` (-2..2) from the ego lane, `ahead` metres away."""
        start = self.ref
        for _ in range(abs(lane)):
            start = start.normal_side(1 if lane > 0 else -1) if start else None
        return start.step(abs(ahead), backwards=ahead < 0) if start and ahead else start

    def _model(self):
        library = self.world.get_blueprint_library()
        return (library.filter("vehicle.*model3*") or library.filter("vehicle.*"))[0]

    def _spawn_npc(self, blueprint, wp, speed, event, side, trigger=0.0, hazard=True):
        tf = carla.Transform(wp.location + carla.Location(z=0.5), wp.anchor.transform.rotation)
        actor = self.world.try_spawn_actor(blueprint, tf)
        if actor is None:
            return None
        return Npc(actor, wp, speed, event, side, trigger, hazard)

    def spawn_scenario(self, scenario):
        """Hazard cars plus normal cars in front, ahead of the ego lane.

        Sets expected_npcs / spawned_npcs (hazards only) and returns the new cars."""
        base = self.ref
        if base.shoulder:
            base = Lane(base.anchor, base.flipped)
        v = self.cfg.cruise_kmh / 3.6
        side = 1 if base.normal_side(1) else -1
        lanes = {0: base}
        for k in (-1, 1):
            lanes[k] = base.normal_side(k)
            lanes[2 * k] = lanes[k].normal_side(k) if lanes[k] else None
        lanes = {k: lane for k, lane in lanes.items() if lane is not None}

        cars, expected, floor = [], 0, {k: 25.0 for k in lanes}
        rows = [(row, 0.0, None) for row in SCENARIOS[scenario]]
        brake = False
        self.pass_side = -1 if base.normal_side(-1) else 1
        if scenario == "pass_return":   # 3-4 slow cars, in two lanes in turn
            rows, extra = [], 0.0
            for i in range(random.randint(*self.cfg.convoy)):
                rows.append((SCENARIOS[scenario][0], extra, self.pass_side if i % 2 else 0))
                extra += self.cfg.stagger_gap() + random.uniform(0, self.cfg.stagger_jitter)
            brake = random.random() < self.cfg.brake_chance      # the dangerous version
        for (lane, seconds, share, event, trigger), extra, fixed in rows:
            for k in [lane * side if fixed is None else fixed]:
                expected += 1
                ahead = seconds * v
                if scenario == "pass_return":
                    ahead, share = max(30.0, ahead) + extra, self.cfg.front_share
                    event = "brake" if brake else None
                floor[k] = max(floor.get(k, 25.0), ahead + 30.0)
                wp = lanes[k].step(ahead) if k in lanes else None
                if wp is None:
                    continue
                move_side = side if event == "cut_out" else k
                npc = self._spawn_npc(self._model(), wp, share * v, event, move_side,
                                      trigger * v)
                if npc is not None:
                    if event == "cut_out":
                        npc.target = next((c for c in cars if c.stationary), None)
                        if side in floor:      # keep free the lane it moves into
                            floor[side] = max(floor[side], floor[0])
                    cars.append(npc)
        self.expected_npcs, self.spawned_npcs = expected, len(cars)

        # normal cars driving in front: one speed per lane, behind no standing car
        library = self.world.get_blueprint_library()
        models = [b for b in library.filter("vehicle.*")
                  if int(b.get_attribute("number_of_wheels")) == 4]
        speeds = {k: v * random.uniform(0.85, 0.95) for k in lanes}
        slots = [(k, floor[k] + 35.0 * i) for k in lanes for i in range(6)]
        added = 0
        for k, ahead in random.sample(slots, len(slots)):
            if added >= self.cfg.front_cars:
                break
            wp = lanes[k].step(ahead)
            if wp is None:
                continue
            npc = self._spawn_npc(random.choice(models), wp, speeds[k], None, k, hazard=False)
            if npc is not None:
                cars.append(npc)
                added += 1
        return cars

    def _is_open(self, point, metres):
        """Highway start: 2+ lanes and no junction for the first `metres`."""
        wp = Lane(self.map.get_waypoint(point.location))
        for _ in range(int(metres / 10)):
            if wp is None or wp.anchor.is_junction or not (wp.normal_side(-1)
                                                           or wp.normal_side(1)):
                return False
            wp = wp.step(10.0)
        return True

    def reset(self, scenario):
        self.close()
        cfg = self.cfg
        model = self._model()
        model.set_attribute("role_name", cfg.role_name)
        for point in random.sample(self.spawns, len(self.spawns)):
            self.ego = self.world.try_spawn_actor(model, point)
            if self.ego is not None:
                break
        if self.ego is None:
            raise RuntimeError("No free spawn point.")
        self.ref = Lane(self.map.get_waypoint(point.location))
        self.offset = 0                     # lanes away from the original lane
        self.npcs = self.spawn_scenario(scenario)
        if self.spawned_npcs != self.expected_npcs:
            print(f"WARNING: scenario {scenario}: spawned {self.spawned_npcs}/"
                  f"{self.expected_npcs} hazard cars; this episode cannot be a success.")
        if cfg.random_weather:
            random_weather(self.world, [self.ego, *(n.actor for n in self.npcs)])
        self.rig = SensorRig(self.world, self.ego, cfg)
        for _ in range(10):
            self.world.tick()
        fx, fy = heading(self.ego.get_transform().rotation.yaw)
        v = cfg.cruise_kmh / 3.6                    # start already at highway speed
        self.ego.set_target_velocity(carla.Vector3D(fx * v, fy * v, 0.0))
        for npc in self.npcs:
            npc.launch()
        self.frame = self.world.tick()
        for npc in self.npcs:           # real positions for the first observation
            npc.location = npc.actor.get_location()
        loc = self.ego.get_location()
        self.ticks = 0
        self.history = deque(  # pretend the car already drove at this speed for 4 s
            [((loc.x - fx * v * k / 4, loc.y - fy * v * k / 4), (fx * v, fy * v), (0.0, 0.0))
             for k in range(PAST - 1, 0, -1)], maxlen=PAST - 1)

    def ego_state(self):
        tf, vel = self.ego.get_transform(), self.ego.get_velocity()
        return tf, math.hypot(vel.x, vel.y)

    def tick(self, control):
        dt = self.cfg.fixed_delta
        self.ego.apply_control(control)
        ego = self.ego.get_location()
        if any(n.active and n.event == "brake" for n in self.npcs):
            for n in self.npcs:            # the whole line brakes together
                n.active = n.active or n.event == "brake"
        for npc in self.npcs:
            fx, fy = self.ref.forward()
            npc.tick((npc.location.x - ego.x) * fx + (npc.location.y - ego.y) * fy, dt)
        self.frame = self.world.tick()
        self.rig.drain()
        self.ticks += 1
        ego = self.ego.get_location()
        fx, fy = self.ref.forward()
        here = self.ref.location
        offset = (ego.x - here.x) * fx + (ego.y - here.y) * fy
        if offset > 1.0:
            self.ref = self.ref.step(offset) or self.ref
        if self.ticks % 5 == 0:     # 4 Hz history, like Waymo
            v, a = self.ego.get_velocity(), self.ego.get_acceleration()
            self.history.append(((ego.x, ego.y), (v.x, v.y), (a.x, a.y)))

    def switch_lane(self, side):
        other = self.ref.side(side)
        if other is not None:
            self.ref = other
            self.offset += side
        return other is not None

    def road(self):
        """(Frame of the target lane, lanes per station, fallback lanes per station)."""
        behind, wp = [], self.ref
        for _ in range(12):
            wp = wp.step(5.0, backwards=True)
            if wp is None:
                break
            behind.append(wp)
        ahead = [self.ref]
        for _ in range(2 * self.cfg.stations + 4):
            nxt = ahead[-1].step(5.0)
            if nxt is None:
                break
            ahead.append(nxt)
        points = [(w.location.x, w.location.y) for w in behind[::-1] + ahead]
        loc = self.ego.get_location()
        available, fallback = [], []
        for i in range(self.cfg.stations + 1):
            lanes = {}
            if 2 * i < len(ahead):
                wp = ahead[2 * i]
                lanes = {0: wp if wp.exists else None, -1: wp.side(-1), 1: wp.side(1)}
                for k in (-1, 1):     # two lanes away, only across a normal lane
                    near = lanes[k]
                    lanes[2 * k] = near.side(k) if near and not near.fallback else None
            available.append({k for k, v in lanes.items() if v is not None})
            fallback.append({k for k, v in lanes.items() if v is not None and v.fallback})
        return Frame(points, (loc.x, loc.y)), available, fallback

    def cars(self, road):
        """Cars and guard rails / walls in road coordinates, relative to the ego car."""
        if self._cache and self._cache[0] == self.frame and self._cache[1] is road:
            return self._cache[2]
        tf = self.ego.get_transform()
        loc = tf.location
        here = road.to_sd(loc.x, loc.y)[0]
        far = max(150.0, self.cfg.stations * self.cfg.station_m + 30)
        cars = []
        actors = [(n, n.actor, n.location) for n in self.npcs]
        for npc, actor, at in actors:
            s, d = road.to_sd(at.x, at.y)
            s -= here
            _, u = road.direction(s + here)
            if -60 < s < far and abs(d) < 20 and abs(at.z - loc.z) < 4:
                velocity = actor.get_velocity()
                vx, vy = velocity.x, velocity.y
                yaw = math.radians(actor.get_transform().rotation.yaw)
                cos = abs(math.cos(yaw) * u[0] + math.sin(yaw) * u[1])
                sin = math.sqrt(max(0.0, 1 - cos * cos))
                e = actor.bounding_box.extent          # real size: trucks are long
                cars.append(Car(s, d, vx * u[0] + vy * u[1], u[0] * vy - u[1] * vx,
                                2 * (e.x * cos + e.y * sin), 2 * (e.x * sin + e.y * cos)))
            if npc.was_ahead and s < -8:
                npc.was_ahead, npc.passed = False, True
        fx, fy = heading(tf.rotation.yaw)
        rows = self.static.near(loc.x, loc.y, loc.z, fx, fy, far)
        if len(rows):
            s, d, u = road.to_sd_many(rows[:, :2])
            s = s - here
            cos = np.abs(np.cos(rows[:, 2]) * u[:, 0] + np.sin(rows[:, 2]) * u[:, 1])
            sin = np.sqrt(np.clip(1 - cos * cos, 0, 1))
            length = rows[:, 3] * cos + rows[:, 4] * sin
            width = rows[:, 3] * sin + rows[:, 4] * cos
            for i in np.flatnonzero((s > -20) & (s < far) & (np.abs(d) < 9)):
                cars.append(Car(float(s[i]), float(d[i]), 0.0, 0.0, float(length[i]),
                                float(width[i]), True))
        self._cache = (self.frame, road, cars)
        return cars

    def history_features(self):
        tf = self.ego.get_transform()
        v, a = self.ego.get_velocity(), self.ego.get_acceleration()
        now = ((tf.location.x, tf.location.y), (v.x, v.y), (a.x, a.y))
        items = np.array(list(self.history) + [now], np.float32)   # (16, 3, 2)
        fx, fy = heading(tf.rotation.yaw)
        rotate = np.array([[fx, fy], [fy, -fx]], np.float32)       # x forward, y LEFT
        items[:, 0] -= items[-1, 0].copy()
        out = items @ rotate.T
        return ego_features(out[:, 0], out[:, 1], out[:, 2])

    def offroad(self):
        return self.map.get_waypoint(self.ego.get_location(), project_to_road=False,
                                     lane_type=carla.LaneType.Driving
                                     | carla.LaneType.Shoulder
                                     | carla.LaneType.Parking) is None

    def close(self):
        if self.rig is not None:
            self.rig.destroy()
        for npc in self.npcs:
            npc.actor.destroy()
        self._cache = None
        if self.ego is not None:
            self.ego.destroy()
        self.ego, self.rig, self.npcs = None, None, []
