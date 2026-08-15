from typing import Dict, Tuple, Optional, List
import numpy as np
from collections import defaultdict
import config
from utils.geometry import world_to_grid, grid_to_world, compute_distance


class Grid3D:
    def __init__(
        self,
        bounds: Tuple[float, float, float, float, float, float] = config.WORLD_BOUNDS,
        resolution: float = config.GRID_RESOLUTION,
    ):
        self.bounds = bounds
        self.resolution = resolution
        self.data: Dict[Tuple[int, int, int], any] = {}

    def get(self, i: int, j: int, k: int, default=None):
        return self.data.get((i, j, k), default)

    def set(self, i: int, j: int, k: int, value):
        self.data[(i, j, k)] = value

    def world_to_grid(self, x: float, y: float, z: float) -> Tuple[int, int, int]:
        return world_to_grid(x, y, z, self.bounds, self.resolution)

    def grid_to_world(self, i: int, j: int, k: int) -> Tuple[float, float, float]:
        return grid_to_world(i, j, k, self.bounds, self.resolution)

    def get_all_cells(self) -> List[Tuple[int, int, int]]:
        return list(self.data.keys())

    def clear(self):
        self.data.clear()


class SemanticMap(Grid3D):
    def update_from_detections(self, detections: List[dict], step: int):
        for det in detections:
            x, y, z = det["world_pos"]
            label = det["label"]

            grid = self.world_to_grid(x, y, z)

            if grid not in self.data:
                self.data[grid] = {
                    "label": label,
                    "count": defaultdict(int),
                    "conf_max": defaultdict(float),
                    "conf": 0.0,
                    "last_seen": step,
                }

            conf = float(det.get("confidence", 1.0))
            self.data[grid]["count"][label] += conf
            if conf > self.data[grid]["conf_max"][label]:
                self.data[grid]["conf_max"][label] = conf
            self.data[grid]["last_seen"] = step

            counts = self.data[grid]["count"]
            self.data[grid]["label"] = max(counts, key=counts.get)
            self.data[grid]["conf"] = float(
                self.data[grid]["conf_max"][self.data[grid]["label"]]
            )

    def get_label(self, i: int, j: int, k: int) -> Optional[str]:
        cell = self.get(i, j, k)
        return cell["label"] if cell else None

    def get_objects_in_region(
        self, center: Tuple[float, float, float], radius: float
    ) -> Dict[str, int]:
        objects = defaultdict(int)

        for grid, data in self.data.items():
            grid_pos = self.grid_to_world(*grid)
            if compute_distance(center, grid_pos) <= radius:
                objects[data["label"]] += 1

        return dict(objects)

    def get_unique_labels(self) -> List[str]:
        labels = set()
        for grid_data in self.data.values():
            labels.add(grid_data["label"])
        return list(labels)


class CognitiveMap(Grid3D):
    def update_from_semantic(
        self, semantic_map: SemanticMap, attraction_func: callable
    ):
        for grid in semantic_map.get_all_cells():
            label = semantic_map.get_label(*grid)

            if grid not in self.data:
                self.data[grid] = {"attraction": 0.0, "confirmed": False}

            if not self.data[grid]["confirmed"]:
                self.data[grid]["attraction"] = attraction_func(label)

    def update_attraction(self, pos: Tuple[float, float, float], attraction: float):
        grid = self.world_to_grid(*pos)

        if grid not in self.data:
            self.data[grid] = {"attraction": 0.0, "confirmed": False}

        if not self.data[grid]["confirmed"]:
            self.data[grid]["attraction"] = max(
                self.data[grid]["attraction"], attraction
            )

    def get_attraction(self, i: int, j: int, k: int) -> float:
        cell = self.get(i, j, k)
        return cell["attraction"] if cell else 0.0

    def denoise(self, confirmed_non_targets: List[Tuple[int, int, int]]):
        for grid in confirmed_non_targets:
            if grid in self.data:
                self.data[grid]["attraction"] = 0.0
                self.data[grid]["confirmed"] = True

    def get_max_attraction_position(self) -> Optional[Tuple[float, float, float]]:
        if not self.data:
            return None

        max_grid = max(self.data.items(), key=lambda x: x[1]["attraction"])[0]

        return self.grid_to_world(*max_grid)

    def get_high_attraction_cells(
        self, threshold: float = 0.7
    ) -> List[Tuple[int, int, int]]:
        high_cells = [
            grid
            for grid, data in self.data.items()
            if data["attraction"] >= threshold and not data["confirmed"]
        ]
        return high_cells


class UncertaintyMap(Grid3D):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.alpha = config.UNCERTAINTY_DECAY_ALPHA

    def initialize_region(
        self,
        center: Tuple[float, float, float],
        radius: float,
        initial_value: float = 1.0,
    ):
        center_grid = self.world_to_grid(*center)
        max_offset = int(radius / self.resolution) + 1

        for di in range(-max_offset, max_offset + 1):
            for dj in range(-max_offset, max_offset + 1):
                for dk in range(-max_offset, max_offset + 1):
                    grid = (
                        center_grid[0] + di,
                        center_grid[1] + dj,
                        center_grid[2] + dk,
                    )

                    grid_pos = self.grid_to_world(*grid)
                    if compute_distance(center, grid_pos) <= radius:
                        self.set(*grid, initial_value)

    def update_from_observation(
        self,
        agent_pos: Tuple[float, float, float],
        visible_cells: List[Tuple[int, int, int]],
    ):
        for cell in visible_cells:
            cell_pos = self.grid_to_world(*cell)
            distance = compute_distance(agent_pos, cell_pos)

            decay = np.exp(-self.alpha * distance)

            old_uncertainty = self.get(*cell, default=1.0)
            new_uncertainty = old_uncertainty * decay
            self.set(*cell, new_uncertainty)

    def compute_exploration_reward(
        self, candidate_pos: Tuple[float, float, float], view_range: float
    ) -> float:
        candidate_grid = self.world_to_grid(*candidate_pos)
        max_offset = int(view_range / self.resolution) + 1

        total_reward = 0.0

        for di in range(-max_offset, max_offset + 1):
            for dj in range(-max_offset, max_offset + 1):
                for dk in range(-max_offset, max_offset + 1):
                    grid = (
                        candidate_grid[0] + di,
                        candidate_grid[1] + dj,
                        candidate_grid[2] + dk,
                    )

                    grid_pos = self.grid_to_world(*grid)
                    distance = compute_distance(candidate_pos, grid_pos)

                    if distance <= view_range:
                        old_u = self.get(*grid, default=1.0)
                        decay = np.exp(-self.alpha * distance)
                        new_u = old_u * decay
                        reward = old_u - new_u
                        total_reward += reward

        return total_reward

    def get_most_uncertain_region(self) -> Optional[Tuple[float, float, float]]:
        if not self.data:
            return None

        max_grid = max(self.data.items(), key=lambda x: x[1])[0]
        return self.grid_to_world(*max_grid)

    def get_average_uncertainty(self) -> float:
        if not self.data:
            return 1.0

        return float(np.mean(list(self.data.values())))
