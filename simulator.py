"""Kinematic UAV for a dedicated CARLA world, using paired RGB/depth sensors."""
from contextlib import contextmanager, ExitStack
import math
import queue

import numpy as np

from config import IMAGE_SIZE, SPEED
from geometry import Frame, Pose, azimuth, circle_view, decode_depth
from search_engine import BudgetEnd


def raw_pixels(image):
    return np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)


def sensor_frame(inbox, number, budget):
    while True:
        try:
            image = inbox.get(timeout=budget.remaining())
        except queue.Empty as exc:
            raise BudgetEnd("time_limit") from exc
        if image.frame == number:
            return image
        if image.frame > number:
            raise RuntimeError("Missed a synchronous CARLA frame")


class Flight:
    def __init__(self, cfg, pose, world, carla, cleanup):
        self.cfg = cfg
        self.pose = pose
        self.world = world
        self.carla = carla
        self.trajectory = [pose.xyz]
        self.sensors = []
        self.latest = None
        for kind in ("rgb", "depth"):
            bp = world.get_blueprint_library().find("sensor.camera." + kind)
            bp.set_attribute("image_size_x", str(IMAGE_SIZE[0]))
            bp.set_attribute("image_size_y", str(IMAGE_SIZE[1]))
            bp.set_attribute("fov", str(cfg.fov_deg))
            sensor = world.spawn_actor(bp, self._transform(pose))
            cleanup.callback(sensor.destroy)
            inbox = queue.Queue()
            sensor.listen(inbox.put)
            cleanup.callback(sensor.stop)
            self.sensors.append((sensor, inbox))

    def _transform(self, pose):
        loc = self.carla.Location(*map(float, pose.xyz))
        rot = self.carla.Rotation(yaw=float(pose.yaw), pitch=float(pose.pitch))
        return self.carla.Transform(loc, rot)

    def _tick(self, pose, budget):
        budget.remaining()
        tf = self._transform(pose)
        for sensor, _ in self.sensors:
            sensor.set_transform(tf)
        number = self.world.tick(budget.remaining())
        rgb, depth = [sensor_frame(q, number, budget) for _, q in self.sensors]
        actual = rgb.transform
        loc = actual.location
        self.pose = Pose((loc.x, loc.y, loc.z), actual.rotation.yaw, actual.rotation.pitch)
        if self.pose.xyz != self.trajectory[-1]:
            self.trajectory.append(self.pose.xyz)
        self.latest = Frame(raw_pixels(rgb)[:, :, 2::-1].copy(),
                            decode_depth(raw_pixels(depth)), self.pose)
        return self.latest

    def capture(self, budget):
        if self.latest is None:
            self._tick(self.pose, budget)
        return self.latest

    def advance(self, waypoint, budget):
        # One decision step before the next detector/field update.
        start = np.asarray(self.pose.xyz)
        delta = np.asarray(waypoint.xyz) - start
        distance = np.linalg.norm(delta)
        travel = SPEED * self.cfg.step_s
        if distance > travel:
            delta *= travel / distance
        self._tick(Pose(tuple(start + delta), waypoint.yaw, waypoint.pitch), budget)

    def orbit_view(self, viewpoint, center, index, budget):
        cfg = self.cfg
        travel = SPEED * cfg.step_s
        if index == 0:
            start = np.asarray(self.pose.xyz)
            delta = np.asarray(viewpoint.xyz) - start
            steps = max(1, math.ceil(np.linalg.norm(delta) / travel))
            for step in range(1, steps):
                xyz = tuple(start + delta * (step / steps))
                offset = np.asarray(center) - xyz
                pitch = math.degrees(math.atan2(offset[2], np.linalg.norm(offset[:2])))
                self._tick(Pose(xyz, math.degrees(azimuth(xyz, center)), pitch), budget)
        else:
            arc = math.tau / cfg.n_orbit
            steps = max(1, math.ceil(arc * cfg.R_orbit / travel))
            end = azimuth(center, viewpoint.xyz)
            for step in range(1, steps):
                frame_pose = circle_view(center, end - arc * (1 - step / steps),
                                         cfg.R_orbit, cfg.orbit_height_m)
                self._tick(frame_pose, budget)
        return self._tick(viewpoint, budget)


@contextmanager
def simulator(host, port, town, weather, start, cfg, budget):
    import carla

    preset = getattr(carla.WeatherParameters, weather.replace(" ", ""), None)
    if not isinstance(preset, carla.WeatherParameters):
        raise ValueError("Unknown CARLA weather preset")
    client = carla.Client(host, port)
    client.set_timeout(budget.remaining())
    world = client.get_world()
    if world.get_map().name.split("/")[-1] != town:
        world = client.load_world(town)
    with ExitStack() as cleanup:
        cleanup.callback(world.apply_settings, world.get_settings())
        cleanup.callback(world.set_weather, world.get_weather())
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = cfg.step_s
        settings.no_rendering_mode = False
        if settings.substepping:
            required = math.ceil(cfg.step_s / settings.max_substep_delta_time)
            settings.max_substeps = max(settings.max_substeps, required)
        world.apply_settings(settings)
        world.set_weather(preset)
        yield Flight(cfg, start, world, carla, cleanup)
