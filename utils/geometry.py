import numpy as np
from typing import Tuple, List


def world_to_grid(
    x: float,
    y: float,
    z: float,
    bounds: Tuple[float, float, float, float, float, float],
    resolution: float,
) -> Tuple[int, int, int]:
    x_min, _, y_min, _, z_min, _ = bounds
    i = int((x - x_min) / resolution)
    j = int((y - y_min) / resolution)
    k = int((z - z_min) / resolution)
    return i, j, k


def grid_to_world(
    i: int,
    j: int,
    k: int,
    bounds: Tuple[float, float, float, float, float, float],
    resolution: float,
) -> Tuple[float, float, float]:
    x_min, _, y_min, _, z_min, _ = bounds
    x = x_min + (i + 0.5) * resolution
    y = y_min + (j + 0.5) * resolution
    z = z_min + (k + 0.5) * resolution
    return x, y, z


def project_depth_to_world(
    u: int, v: int, depth: float, K: np.ndarray, pose: np.ndarray
) -> Tuple[float, float, float]:
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]

    x_cam = (u - cx) * depth / fx
    y_cam = (v - cy) * depth / fy
    z_cam = depth

    point_cam = np.array([x_cam, y_cam, z_cam, 1.0])
    point_world = pose @ point_cam

    return float(point_world[0]), float(point_world[1]), float(point_world[2])


def compute_distance(
    pos1: Tuple[float, float, float], pos2: Tuple[float, float, float]
) -> float:
    return float(np.sqrt(sum((a - b) ** 2 for a, b in zip(pos1, pos2))))


def get_visible_cells(
    agent_pos: Tuple[float, float, float],
    agent_yaw: float,
    fov: float,
    view_range: float,
    bounds: Tuple[float, float, float, float, float, float],
    resolution: float,
) -> List[Tuple[int, int, int]]:
    visible = []
    agent_grid = world_to_grid(*agent_pos, bounds, resolution)

    max_offset = int(view_range / resolution) + 1

    for di in range(-max_offset, max_offset + 1):
        for dj in range(-max_offset, max_offset + 1):
            for dk in range(-max_offset, max_offset + 1):
                cell = (agent_grid[0] + di, agent_grid[1] + dj, agent_grid[2] + dk)
                cell_pos = grid_to_world(*cell, bounds, resolution)

                dist = compute_distance(agent_pos, cell_pos)
                if dist <= view_range:
                    visible.append(cell)

    return visible


def compute_yaw_difference(current_yaw: float, target_yaw: float) -> float:
    diff = (target_yaw - current_yaw + 180) % 360 - 180
    return diff
