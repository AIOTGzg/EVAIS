"""Public protocol constants and required, private search parameters."""
from dataclasses import dataclass, fields
import json
import math
from pathlib import Path

IMAGE_SIZE = (1280, 720)
TIME_LIMIT = 300.0
CALL_LIMIT = 30
SPEED = 12.0
VLM_MODEL = "qwen3-vl-plus"


@dataclass(frozen=True)
class Parameters:
    rho: float
    k: float
    alpha: float
    beta: float
    tau_E: float
    tau_U: float
    tau_V: float
    tau_f: float
    R_orbit: float
    n_orbit: int
    n_min: int
    r_H: float
    temperature: float
    phrase_tokens: int
    locate_tokens: int
    verify_tokens: int
    box_threshold: float
    text_threshold: float
    keyframe_m: float
    keyframe_deg: float
    center_fraction: float
    voxel_m: float
    map_half_cells: int
    connectivity: int
    ground_z: float
    coverage_samples: int
    coverage_drop: float
    near_m: float
    far_m: float
    fov_deg: float
    pitch_deg: float
    cruise_z: float
    explore_m: float
    headings: int
    standoff_m: float
    track_height_m: float
    orbit_height_m: float
    step_s: float

    def __post_init__(self):
        for item in fields(self):
            value = getattr(self, item.name)
            types = (int,) if item.type is int else (int, float)
            if type(value) not in types or not math.isfinite(value):
                raise ValueError("Invalid numeric parameter: " + item.name)
        for name in ("alpha", "beta", "tau_E", "tau_U", "tau_V", "tau_f",
                     "box_threshold", "text_threshold", "center_fraction", "coverage_drop"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(name + " must be in [0,1]")
        if self.tau_E >= 1 or not math.isclose(self.alpha + self.beta, 1):
            raise ValueError("Require tau_E < 1 and alpha + beta = 1")
        for name in ("rho", "k", "R_orbit", "r_H", "keyframe_m", "keyframe_deg",
                     "voxel_m", "map_half_cells", "coverage_samples", "coverage_drop",
                     "center_fraction", "explore_m", "headings", "standoff_m",
                     "track_height_m", "orbit_height_m", "step_s",
                     "phrase_tokens", "locate_tokens", "verify_tokens"):
            if getattr(self, name) <= 0:
                raise ValueError(name + " must be positive")
        if self.temperature < 0:
            raise ValueError("Temperature must be nonnegative")
        if not 1 <= self.n_min <= self.n_orbit:
            raise ValueError("Require 1 <= n_min <= n_orbit")
        if not 0 <= self.near_m < self.far_m:
            raise ValueError("Invalid depth interval")
        if not 0 < self.fov_deg < 180 or not -90 <= self.pitch_deg <= 90:
            raise ValueError("Invalid camera angles")
        if self.connectivity not in (6, 18, 26):
            raise ValueError("Use face, edge or corner voxel adjacency (6, 18 or 26)")
        if self.cruise_z <= self.ground_z:
            raise ValueError("Cruise altitude must exceed ground elevation")


def load_config(path):
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    names = {f.name for f in fields(Parameters)} | {"delta"}
    missing = {name for name in names if data.get(name) is None}
    if missing:
        raise ValueError("Required parameters: " + ", ".join(sorted(missing)))
    if set(data) != names:
        raise ValueError("Unrecognized configuration fields")
    delta = data.pop("delta")
    if type(delta) not in (float, int) or not math.isfinite(delta) or delta < 0:
        raise ValueError("Invalid horizontal tolerance")
    return Parameters(**data), delta
