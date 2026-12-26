import queue

import carla
import numpy as np


def lidar_bev(points, size):
    """(N,3) lidar points (x forward, y right, z up) -> 2 x size x size uint8."""
    x, y, z = points[:, 0], points[:, 1], points[:, 2]
    keep = ((x >= -28) & (x < 100) & (y >= -16) & (y < 16) & (z > -2.1) & (z < 1.0)
            & ~((np.abs(x) < 2.6) & (np.abs(y) < 1.2)))
    i = ((x[keep] + 28) / 128 * size).astype(int)
    j = ((y[keep] + 16) / 32 * size).astype(int)
    bev = np.zeros((2, size, size), np.float32)
    np.add.at(bev[0], (i, j), 1.0)
    np.maximum.at(bev[1], (i, j), z[keep] + 2.4)
    bev[0] = np.clip(np.log1p(bev[0]) / 3, 0, 1)
    bev[1] = np.clip(bev[1] / 3, 0, 1)
    return (bev * 255).astype(np.uint8)


class SensorRig:
    """Front camera (optional), top LiDAR and collision sensor on the ego car."""

    def __init__(self, world, ego, cfg):
        self.cfg, self.collided, self.actors, self.queues = cfg, False, [], {}
        library = world.get_blueprint_library()
        lidar = library.find("sensor.lidar.ray_cast")
        for key, value in (("channels", cfg.lidar_channels), ("range", cfg.lidar_range),
                           ("points_per_second", cfg.lidar_points),
                           ("rotation_frequency", 1.0 / cfg.fixed_delta),
                           ("upper_fov", 2.0), ("lower_fov", -22.0)):
            lidar.set_attribute(key, str(value))
        self._add(world, ego, "lidar", lidar, carla.Location(z=2.4))
        if cfg.use_camera:
            camera = library.find("sensor.camera.rgb")
            for key, value in (("image_size_x", cfg.image_w), ("image_size_y", cfg.image_h),
                               ("fov", cfg.camera_fov)):
                camera.set_attribute(key, str(value))
            self._add(world, ego, "camera", camera, carla.Location(x=1.5, z=1.6))
        sensor = world.spawn_actor(library.find("sensor.other.collision"),
                                   carla.Transform(), attach_to=ego)
        sensor.listen(self._hit)
        self.actors.append(sensor)

    def _hit(self, event):
        self.collided = True

    def _add(self, world, ego, name, blueprint, location):
        sensor = world.spawn_actor(blueprint, carla.Transform(location), attach_to=ego)
        self.queues[name] = queue.Queue()
        sensor.listen(self.queues[name].put)
        self.actors.append(sensor)

    def _get(self, name, frame):
        data = self.queues[name].get(timeout=10.0)
        while data.frame < frame:
            data = self.queues[name].get(timeout=10.0)
        return data

    def drain(self):
        for q in self.queues.values():
            while q.qsize() > 1:
                q.get()

    def read(self, frame):
        """(image uint8 (3,H,W) or None, lidar BEV)."""
        raw = np.frombuffer(self._get("lidar", frame).raw_data, np.float32).reshape(-1, 4)
        image = None
        if "camera" in self.queues:
            data = self._get("camera", frame)
            image = np.frombuffer(data.raw_data, np.uint8).reshape(
                self.cfg.image_h, self.cfg.image_w, 4)[:, :, 2::-1].transpose(2, 0, 1).copy()
        return image, lidar_bev(raw, self.cfg.bev)

    def destroy(self):
        for actor in self.actors:
            actor.stop()
            actor.destroy()
