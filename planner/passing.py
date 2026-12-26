"""When to leave the lane to pass the car in front, and when to come back."""
from . import safety
from .bezier import FAST


def should_pass(gap, closing, speed):
    """gap: metres to the car ahead; closing: m/s we are faster than it; speed: ours."""
    early = 3.0 if speed > FAST else 2.2          # start sooner at high speed
    return 0 < gap < max(18.0, early * closing + 10.0)


def should_return(s, closing):
    """s: position of the passed car relative to us (negative = behind)."""
    return s < -(12.0 + 0.3 * max(0.0, closing))


def lane_to_take(cfg, env, road, cars, speed, width):
    """-1 / +1 = start a lane change to that side now, 0 = stay.

    The slow cars stand in two lanes in turn (own lane and env.pass_side), so the car
    swerves out, back, out ... and finishes in its own lane."""
    loc = env.ego.get_location()
    here = road.to_sd(loc.x, loc.y)[0]
    hazards = []               # (metres ahead, metres right of our target lane, speed)
    for npc in env.npcs:
        if npc.hazard:
            s, d = road.to_sd(npc.location.x, npc.location.y)
            v = npc.actor.get_velocity()
            u = road.direction(s)[1]
            hazards.append((s - here, d, v.x * u[0] + v.y * u[1]))
    other = env.pass_side if env.offset == 0 else -env.offset     # the lane we would take
    blocked = any(abs(d) < width / 2 and should_pass(s, speed - v, speed)
                  for s, d, v in hazards)
    if blocked:
        beside = any(abs(d - other * width) < width / 2 and -6.0 < s < 8.0
                     for s, d, _ in hazards)
        return 0 if beside else other
    if env.offset != 0 and all(should_return(s, speed - v) for s, _, v in hazards):
        return other                                   # all passed: back to own lane
    return 0
