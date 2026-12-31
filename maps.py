"""EVAIS §4.2–4.3. All state belongs to one search task."""
from dataclasses import dataclass
from itertools import product
import math

import numpy as np

from geometry import Pose, azimuth, circle_view, visible


@dataclass(frozen=True)
class Candidate:
    center: tuple
    utility: float


class Fields:
    def __init__(self, cfg, start):
        self.cfg = cfg
        self.side = 2 * cfg.map_half_cells + 1
        self.origin = np.array([*start.xyz[:2], cfg.ground_z], dtype=float)
        self.origin[:2] -= self.side * cfg.voxel_m / 2
        self.evidence = {}  # IEF: sparse (i,j,k) -> E
        self.phi = np.ones((self.side, self.side))  # ROF
        self.rejections = []
        self.offsets = [d for d in product((-1, 0, 1), repeat=3)
                        if any(d) and sum(map(abs, d)) <= {6: 1, 18: 2, 26: 3}[cfg.connectivity]]

    def center(self, cell):
        return self.origin + (np.asarray(cell) + 0.5) * self.cfg.voxel_m

    def writable(self, point):
        return all(math.dist(point, b) > radius for b, radius in self.rejections)

    def reject(self, center):
        # Equations (7)–(8) use the same closed 3D ball for clearing and blocking.
        self.rejections.append((tuple(center), self.cfg.r_H))
        for cell in list(self.evidence):
            if not self.writable(self.center(cell)):
                del self.evidence[cell]

    def write(self, points, score):
        """One mask contributes once per voxel, regardless of pixel multiplicity."""
        if not 0 <= score <= 1:
            raise ValueError("Evidence must be in [0,1]")
        cells = np.floor((points - self.origin) / self.cfg.voxel_m).astype(int)
        for cell in map(tuple, np.unique(cells, axis=0)):
            i, j, _ = cell
            if not (0 <= i < self.side and 0 <= j < self.side):
                continue
            if self.writable(self.center(cell)):
                old = self.evidence.get(cell, 0.0)
                self.evidence[cell] = min(1.0, old + score * (1 - old) ** self.cfg.rho)

    def _drop(self, pose, depth):
        """Estimate coverage by uniform subcell centers for actual and proposed views."""
        cfg = self.cfg
        xy = (np.asarray(pose.xyz[:2]) - self.origin[:2]) / cfg.voxel_m
        radius = cfg.far_m / cfg.voxel_m
        lo = np.clip(np.floor(xy - radius).astype(int), 0, self.side)
        hi = np.clip(np.ceil(xy + radius).astype(int), 0, self.side)
        i, j = np.mgrid[lo[0]:hi[0], lo[1]:hi[1]].reshape(2, -1)
        x = self.origin[0] + i * cfg.voxel_m
        y = self.origin[1] + j * cfg.voxel_m
        offsets = (np.arange(cfg.coverage_samples) + 0.5) * cfg.voxel_m / cfg.coverage_samples
        covered = np.zeros(len(i))
        for dx, dy in product(offsets, repeat=2):
            points = np.column_stack((x + dx, y + dy, np.full(len(i), cfg.ground_z)))
            covered += visible(points, pose, cfg, depth)
        fraction = covered / cfg.coverage_samples ** 2
        delta = np.minimum(self.phi[i, j], cfg.coverage_drop * fraction)
        return (i, j), delta

    def observe(self, frame):
        indices, delta = self._drop(frame.pose, frame.depth)
        self.phi[indices] -= delta

    def gain(self, waypoint):
        remaining = np.count_nonzero(self.phi > 0)
        if not remaining:
            return 0.0
        _, delta = self._drop(waypoint, None)
        return float(delta.sum() / remaining)

    def candidates(self):
        cfg = self.cfg
        active = {cell for cell, e in self.evidence.items() if e > cfg.tau_E}
        for seed in sorted(active):
            if seed not in active:
                continue
            active.remove(seed)
            group = [seed]
            for i, j, z in group:
                for di, dj, dz in self.offsets:
                    neighbor = (i + di, j + dj, z + dz)
                    if neighbor in active:
                        active.remove(neighbor)
                        group.append(neighbor)
            weights = np.array([self.evidence[g] for g in group])
            centers = self.center(group)
            center = np.average(centers, axis=0, weights=weights)
            q = weights * np.array([self.phi[g[:2]] for g in group]) ** cfg.k
            utility = cfg.alpha * q.max() + cfg.beta * q.mean()
            yield Candidate(tuple(center), float(utility))

    def tracking_candidate(self):
        best = max(self.candidates(), key=lambda c: c.utility, default=None)
        if best is not None and best.utility >= self.cfg.tau_U:
            return best
        return None

    def waypoint(self, pose, candidate):
        cfg = self.cfg
        if candidate is not None:
            return circle_view(candidate.center, azimuth(candidate.center, pose.xyz),
                               cfg.standoff_m, cfg.track_height_m)
        # Aim along each proposed motion. Clip to the horizontal search domain.
        views = []
        for index in range(cfg.headings):
            yaw = pose.yaw + 360 * index / cfg.headings
            angle = math.radians(yaw)
            step = np.array([math.cos(angle), math.sin(angle)]) * cfg.explore_m
            lower = self.origin[:2] + cfg.voxel_m / 2
            upper = self.origin[:2] + (self.side - 0.5) * cfg.voxel_m
            xy = np.clip(pose.xyz[:2] + step, lower, upper)
            views.append(Pose((*xy, cfg.cruise_z), yaw % 360, cfg.pitch_deg))
        return max(views, key=self.gain)
