"""CW-AVIS tasks and evaluator. The search policy only receives Reference and sensors."""
from collections import defaultdict
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import re

import numpy as np
from PIL import Image

from config import IMAGE_SIZE, TIME_LIMIT, CALL_LIMIT
from geometry import Pose


DIFFICULTIES = ("easy", "medium", "hard")
WEATHERS = ("Clear Noon", "Wet Night", "Hard Rain Sunset")


@dataclass(frozen=True)
class Reference:
    name: str
    hint: str
    images: tuple


@dataclass(frozen=True)
class Instance:
    town: str
    target: str
    weather: str
    paths: tuple
    meta: dict

    def reference(self):
        images = []
        for path in self.paths:
            with Image.open(path) as image:
                if image.size != IMAGE_SIZE:
                    raise ValueError("Expected 1280 x 720 reference image")
                images.append(np.array(image.convert("RGB")))
        return Reference(self.meta["target_name"], self.meta["scene_hint"], tuple(images))

    def start(self, difficulty, cfg):
        p = self.meta["initial_poses"][difficulty]
        return Pose(tuple(float(p[k]) for k in ("x", "y", "z")), float(p["yaw"]),
                    float(p.get("pitch", cfg.pitch_deg)))


def _natural_key(path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", path.name)]


def dataset(root):
    items = []
    for path in sorted(Path(root).glob("targets_Town*/*/target.json")):
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        town = path.parent.parent.name.split("_", 1)[1]
        if set(meta["initial_poses"]) != set(DIFFICULTIES):
            raise ValueError("Incomplete initial poses for " + path.parent.name)
        for weather, count in sorted(meta["ref_counts_by_weather"].items()):
            folder = path.parent / ("ref_" + weather)
            paths = tuple(sorted((p for p in folder.iterdir() if p.is_file() and
                                  p.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}),
                                 key=_natural_key))
            if len(paths) != count or not paths:
                raise ValueError("Reference count mismatch for " + folder.name)
            items.append(Instance(town, str(meta["id"]), weather, paths, meta))
    if not items:
        raise ValueError("Expected CW-AVIS/targets_Town*/*/target.json")
    return items


def plan(items, protocol, seed=None, weather=None):
    """Sample configurations before expanding to difficulties and execution weather."""
    if protocol == "comparison":
        if seed is None:
            raise ValueError("Supply --seed to reproduce sampling")
        items = random.Random(seed).sample(items, 500)
        conditions = ("Clear Noon",)
    elif protocol == "weather":
        items = [item for item in items if item.weather in WEATHERS]
        conditions = WEATHERS
    elif protocol == "search" and weather:
        conditions = (weather,)
    else:
        raise ValueError("Supply --search-weather for search")
    return [(item, difficulty, condition) for item in items
            for difficulty in DIFFICULTIES for condition in conditions]


def evaluate(result, target_xy, delta):
    """Stop submission is independent of the flight endpoint. Eqs. (1), (9)–(12)."""
    path = result.trajectory
    baseline = math.dist(path[0][:2], target_xy)
    length = sum(math.dist(a, b) for a, b in zip(path, path[1:]))
    submitted = (result.reason == "Stop" and result.position is not None
                 and result.elapsed <= TIME_LIMIT and result.calls <= CALL_LIMIT)
    success = int(submitted and math.dist(result.position[:2], target_xy) <= delta)
    spl = success if length <= baseline else success * baseline / length
    return {"SR": success, "SPL": spl, "ST": result.elapsed,
            "AUC": success * (1 - result.elapsed / TIME_LIMIT),
            "length_m": length, "reason": result.reason, "calls": result.calls,
            "submitted_xyz": result.position, "final_xyz": path[-1]}


def averages(rows):
    if not rows:
        raise ValueError("Empty evaluation")
    return {name: math.fsum(row[name] for row in rows) / len(rows)
            for name in ("SR", "SPL", "ST", "AUC")}


def summary(rows):
    difficulty, weather = defaultdict(list), defaultdict(list)
    for row in rows:
        difficulty[row["difficulty"]].append(row)
        weather[(row["reference_weather"], row["search_weather"])].append(row)
    groups = {key: averages(values) for key, values in difficulty.items()}
    return {"tasks": len(rows), "difficulty": groups,
            "overall": averages(list(groups.values())),
            "weather_SR": [{"reference_weather": wr, "search_weather": ws,
                            "SR": averages(group)["SR"], "tasks": len(group)}
                           for (wr, ws), group in sorted(weather.items())]}


def cumulative_success(rows):
    """Right-continuous F(t). Count ties together and failures in the denominator."""
    if not rows:
        raise ValueError("Empty evaluation")
    jumps = defaultdict(int)
    jumps[0.0] = jumps[TIME_LIMIT] = 0
    for row in rows:
        if row["SR"]:
            jumps[row["ST"]] += 1
    successes = 0
    for t, change in sorted(jumps.items()):
        successes += change
        yield t, successes / len(rows)
