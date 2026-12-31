"""CARLA coordinates: X forward, Y right, Z up. Angles in degrees."""
from dataclasses import dataclass
import math

import numpy as np

from config import IMAGE_SIZE


@dataclass(frozen=True)
class Pose:
    xyz: tuple
    yaw: float
    pitch: float

    def rotation(self):
        y, p = map(math.radians, (self.yaw, self.pitch))
        cy, sy, cp, sp = math.cos(y), math.sin(y), math.cos(p), math.sin(p)
        return np.array([[cy * cp, -sy, -cy * sp],
                         [sy * cp, cy, -sy * sp],
                         [sp, 0, cp]])


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    pose: Pose

    def snapshot(self):
        return Frame(self.rgb.copy(), self.depth.copy(), self.pose)


def focal_length(fov_deg):
    return IMAGE_SIZE[0] / (2 * math.tan(math.radians(fov_deg) / 2))


def decode_depth(raw_bgra):
    b, g, r = raw_bgra[:, :, :3].astype(np.float32).transpose(2, 0, 1)
    return (r + g * 256 + b * 256 ** 2) * (1000.0 / (256 ** 3 - 1))


def backproject(frame, mask, cfg):
    """Use the capture's co-located RGB/depth camera and its radial depth."""
    width, height = IMAGE_SIZE
    if mask.shape != (height, width) or mask.shape != frame.depth.shape:
        raise ValueError("Unaligned SAM mask and depth")
    v, u = np.nonzero(mask & (frame.depth > cfg.near_m) & (frame.depth < cfg.far_m))
    focal = focal_length(cfg.fov_deg)
    rays = np.column_stack((np.ones(len(u)), (u - width / 2) / focal,
                            -(v - height / 2) / focal))
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    camera = rays * frame.depth[v, u, None]
    return camera @ frame.pose.rotation().T + frame.pose.xyz


def visible(points, pose, cfg, depth=None):
    """Sample the horizontal field on its ground plane. Depth clips real views."""
    width, height = IMAGE_SIZE
    camera = (points - pose.xyz) @ pose.rotation()
    distance = np.linalg.norm(camera, axis=1)
    front = (camera[:, 0] > 0) & (distance > cfg.near_m) & (distance < cfg.far_m)
    idx = np.flatnonzero(front)
    scale = focal_length(cfg.fov_deg) / camera[idx, 0]
    u = np.floor(width / 2 + camera[idx, 1] * scale).astype(int)
    v = np.floor(height / 2 - camera[idx, 2] * scale).astype(int)
    inside = (u >= 0) & (v >= 0) & (u < width) & (v < height)
    chosen = idx[inside]
    result = np.zeros(len(points), dtype=bool)
    if depth is None:
        result[chosen] = True
    else:
        # A cell may contain the observed surface within its own footprint.
        result[chosen] = distance[chosen] <= depth[v[inside], u[inside]] + cfg.voxel_m / 2
    return result


def keyframe_due(previous, pose, cfg):
    if previous is None:
        return True
    distance = math.dist(previous.xyz, pose.xyz)
    yaw_change = abs((pose.yaw - previous.yaw + 180) % 360 - 180)
    return (distance >= cfg.keyframe_m or yaw_change >= cfg.keyframe_deg
            or abs(pose.pitch - previous.pitch) >= cfg.keyframe_deg)


def circle_view(center, angle, radius, height):
    pos = (center[0] + radius * math.cos(angle),
           center[1] + radius * math.sin(angle), center[2] + height)
    return Pose(pos, math.degrees(angle + math.pi) % 360,
                -math.degrees(math.atan2(height, radius)))


def azimuth(origin, point):
    return math.atan2(point[1] - origin[1], point[0] - origin[0])


def orbit(center, start, cfg):
    phase = azimuth(center, start.xyz)
    for i in range(cfg.n_orbit):
        yield circle_view(center, phase + math.tau * i / cfg.n_orbit,
                          cfg.R_orbit, cfg.orbit_height_m)
