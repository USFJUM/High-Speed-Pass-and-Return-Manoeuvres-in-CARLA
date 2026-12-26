"""Static obstacles (guard rails, walls): walls, poles, fences and buildings of the map (ground truth)."""
import math

import numpy as np

TILE = 4.0                  # large boxes are cut into pieces no longer than this
THIN = ("Poles", "TrafficLight", "TrafficSigns")    # arms overhang: keep the post only
SOLID = ("Walls", "Fences", "GuardRail", "Buildings", "Static")


def tiles(x, y, yaw, ex, ey):
    """Cut a box (centre, yaw in rad, half sizes) into (x, y, yaw, length, width)."""
    nx, ny = max(1, math.ceil(2 * ex / TILE)), max(1, math.ceil(2 * ey / TILE))
    length, width = 2 * ex / nx, 2 * ey / ny
    c, s = math.cos(yaw), math.sin(yaw)
    out = []
    for i in range(nx):
        for j in range(ny):
            u, v = -ex + (i + 0.5) * length, -ey + (j + 0.5) * width
            out.append((x + c * u - s * v, y + s * u + c * v, yaw, length, width))
    return out


class StaticMap:
    """Read once per town. Rows: x, y, yaw, length, width, z_low, z_high."""

    def __init__(self, world, carla_map):
        import carla
        rows = []
        for name in THIN + SOLID:
            label = getattr(carla.CityObjectLabel, name, None)   # differs by version
            if label is None:
                continue
            for obj in world.get_environment_objects(label):
                box = obj.bounding_box
                c, e = box.location, box.extent
                low, high = c.z - e.z, c.z + e.z
                if name in THIN:
                    p = obj.transform.location
                    if abs(p.x) + abs(p.y) < 0.1:
                        p = c
                    parts = [(p.x, p.y, 0.0, 0.6, 0.6)]
                elif max(e.x, e.y) > 75:          # one mesh for a whole district
                    continue
                else:
                    parts = tiles(c.x, c.y, math.radians(box.rotation.yaw), e.x, e.y)
                for part in parts:
                    # map geometry never stands in a driving lane; drop false boxes
                    spot = carla.Location(x=part[0], y=part[1], z=low)
                    if carla_map.get_waypoint(spot, project_to_road=False,
                                              lane_type=carla.LaneType.Driving) is None:
                        rows.append((*part, low, high))
        self.rows = np.array(rows, float).reshape(-1, 7)
        print(f"Static map obstacles: {len(rows)}")

    def near(self, x, y, z, fx, fy, reach):
        """Pieces at car height, within reach and not far behind."""
        r = self.rows
        dx, dy = r[:, 0] - x, r[:, 1] - y
        keep = ((dx * dx + dy * dy < reach * reach) & (dx * fx + dy * fy > -30)
                & (r[:, 5] < z + 1.8) & (r[:, 6] > z + 0.3))
        return r[keep]
