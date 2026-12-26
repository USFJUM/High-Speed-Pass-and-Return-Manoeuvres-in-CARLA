"""Random weather like the Waymo labels: day / dawn-dusk / before sunset, always sunny (no rain)."""
import random

import carla

SUN = {"day": (30.0, 75.0), "dawn_dusk": (0.0, 10.0), "before_sunset": (10.0, 20.0)}
_rng = random.Random()        # separate, so spawn points are chosen as before


def random_weather(world, vehicles):
    time_of_day = _rng.choice(list(SUN))
    world.set_weather(carla.WeatherParameters(
        sun_altitude_angle=_rng.uniform(*SUN[time_of_day]),
        sun_azimuth_angle=_rng.uniform(0.0, 360.0),
        cloudiness=_rng.uniform(0, 30),
        precipitation=0.0,
        precipitation_deposits=0.0,
        wetness=0.0,
        fog_density=0.0))
    lights = carla.VehicleLightState.NONE
    if time_of_day == "dawn_dusk":
        lights = carla.VehicleLightState(carla.VehicleLightState.Position
                                         | carla.VehicleLightState.LowBeam)
    for vehicle in vehicles:
        vehicle.set_light_state(carla.VehicleLightState(lights))
    print(f"     weather: {time_of_day}, sunny")
