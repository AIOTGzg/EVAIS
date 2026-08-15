from __future__ import annotations

import contextlib
import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np


DEFAULT_VLM_PARAMS = {
    "vlm_final_score_thr": 0.80,
    "vlm_verify_min_hits": 3,
    "vlm_verify_cluster_radius_m": 25.0,
    "vlm_final_reach_radius_m": 12.0,
    "candidate_cluster_attr_thr": 0.85,
    "candidate_cluster_min_count": 3,
}


DEFAULT_UAV_PITCH = 0.0
DEFAULT_UAV_ROLL = 0.0


_DIFFICULTY_RANK = {"easy": 0, "medium": 1, "hard": 2}


REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_ROOT = Path(__file__).resolve().parent
CW_AVIS_DIR = Path(
    os.getenv("REF_AVS_DATASET_DIR", str(REPO_ROOT / "data" / "CW-AVIS"))
).expanduser()


def _difficulty_sort_key(difficulty: str):
    name = str(difficulty or "")
    return (_DIFFICULTY_RANK.get(name.lower(), len(_DIFFICULTY_RANK)), name.lower())


def _retain_shared_gsam(shared_gsam, test):
    detector = getattr(test, "_gsam_detector", None) if test is not None else None
    return detector if detector is not None else shared_gsam


def _build_weather_map():
    try:
        import carla

        return {
            "Clear Noon": carla.WeatherParameters.ClearNoon,
            "Clear Sunset": carla.WeatherParameters.ClearSunset,
            "Clear Night": carla.WeatherParameters.ClearNight,
            "Cloudy Noon": carla.WeatherParameters.CloudyNoon,
            "Cloudy Sunset": carla.WeatherParameters.CloudySunset,
            "Cloudy Night": carla.WeatherParameters.CloudyNight,
            "Wet Noon": carla.WeatherParameters.WetNoon,
            "Wet Sunset": carla.WeatherParameters.WetSunset,
            "Wet Night": carla.WeatherParameters.WetNight,
            "Wet Cloudy Noon": carla.WeatherParameters.WetCloudyNoon,
            "Wet Cloudy Sunset": carla.WeatherParameters.WetCloudySunset,
            "Wet Cloudy Night": carla.WeatherParameters.WetCloudyNight,
            "Mid Rainy Noon": carla.WeatherParameters.MidRainyNoon,
            "Mid Rain Sunset": carla.WeatherParameters.MidRainSunset,
            "Mid Rainy Night": carla.WeatherParameters.MidRainyNight,
            "Hard Rain Noon": carla.WeatherParameters.HardRainNoon,
            "Hard Rain Sunset": carla.WeatherParameters.HardRainSunset,
            "Hard Rain Night": carla.WeatherParameters.HardRainNight,
            "Soft Rain Noon": carla.WeatherParameters.SoftRainNoon,
            "Soft Rain Sunset": carla.WeatherParameters.SoftRainSunset,
            "Soft Rain Night": carla.WeatherParameters.SoftRainNight,
            "Dust Storm": carla.WeatherParameters.DustStorm,
            "Default": carla.WeatherParameters.Default,
        }
    except Exception:
        return {}


_carla_weather_map = None


def _get_carla_weather(weather_name: str):
    global _carla_weather_map
    if _carla_weather_map is None:
        _carla_weather_map = _build_weather_map()
    return _carla_weather_map.get(weather_name)


def _set_carla_weather(world, weather_name: str):
    wp = _get_carla_weather(weather_name)
    if wp is not None:
        world.set_weather(wp)
        return True
    return False


def _load_carla_world(
    town_name: str, host="localhost", port=2000, timeout=30.0, wait_s=10.0
):
    import carla

    print(f"\n[MAP] 切换地图 → {town_name} (等待 {wait_s:.0f}s 加载...)")
    client = carla.Client(host, port)
    client.set_timeout(timeout)
    try:
        client.load_world(town_name)
    except Exception as e:
        print(f"  [WARN] load_world 异常: {e}，继续等待...")
    time.sleep(wait_s)

    try:
        world = client.get_world()
        _ = world.get_map().name
        print(f"  [MAP] 地图就绪: {town_name}")
    except Exception as e:
        print(f"  [WARN] 地图 {town_name} 可能未完全加载: {e}")
        time.sleep(5)


def _format_duration(seconds: float) -> str:
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def _render_progress(
    current: int,
    total: int,
    start_time: float,
    task_label: str = "",
    bar_width: int = 30,
) -> str:
    pct = current / max(total, 1)
    filled = int(bar_width * pct)
    bar = "█" * filled + "░" * (bar_width - filled)
    elapsed = time.time() - start_time
    eta_str = ""
    if current > 0 and pct > 0:
        eta_s = elapsed / pct - elapsed
        eta_str = f"ETA {_format_duration(eta_s)}"
    elapsed_str = _format_duration(elapsed)
    line = (
        f"\r[{bar}] {current}/{total} ({pct*100:.0f}%) "
        f"| {elapsed_str}<{eta_str} | {task_label}"
    )

    return line.ljust(150)[:200]


def _load_engine(main_root: Path):
    engine_path = (main_root / "search_engine.py").resolve()
    for module_dir in (str(REPO_ROOT), str(main_root)):
        if module_dir not in sys.path:
            sys.path.insert(0, module_dir)
    spec = importlib.util.spec_from_file_location(
        "ref_avs_search_engine", str(engine_path)
    )
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load engine: {engine_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _natural_key(path: Path):
    return [int(s) if s.isdigit() else s.lower() for s in re.split(r"(\d+)", path.name)]


def _discover_reference_images(target_dir: Path, weather: str = None):
    exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

    if weather:
        refs_dir = target_dir / f"ref_{weather}"
        if refs_dir.is_dir():
            return [
                str(p.resolve())
                for p in sorted(
                    (
                        p
                        for p in refs_dir.iterdir()
                        if p.is_file() and p.suffix.lower() in exts
                    ),
                    key=_natural_key,
                )
            ]

    refs_dir = target_dir / "refs"
    if refs_dir.is_dir():
        return [
            str(p.resolve())
            for p in sorted(
                (
                    p
                    for p in refs_dir.iterdir()
                    if p.is_file() and p.suffix.lower() in exts
                ),
                key=_natural_key,
            )
        ]
    return []


def _extract_town_name(target_dir: Path) -> str:
    for part in target_dir.parts:
        if part.startswith("targets_Town"):
            return part.replace("targets_", "")
    return "Unknown"


def _load_target_cfg(target_json: Path):
    with target_json.open("r", encoding="utf-8-sig") as f:
        cfg = json.load(f)

    required = ("target_name", "scene_hint", "target_final_xy")
    for k in required:
        if k not in cfg:
            raise ValueError(f"{target_json} missing field: {k}")

    target_xy = cfg["target_final_xy"]
    if not isinstance(target_xy, list) or len(target_xy) != 2:
        raise ValueError(f"{target_json} target_final_xy must be [x, y]")

    params = cfg.get("params") or {}
    if not isinstance(params, dict):
        raise ValueError(f"{target_json} params must be an object")

    return cfg, params


def _expand_tasks(target_json: Path) -> list[dict]:
    cfg, params = _load_target_cfg(target_json)
    target_dir = target_json.parent
    town = _extract_town_name(target_dir)

    target_id = str(cfg.get("id", target_dir.name))
    target_name = str(cfg["target_name"])
    scene_hint = str(cfg["scene_hint"])
    target_xy = [float(cfg["target_final_xy"][0]), float(cfg["target_final_xy"][1])]
    verify_radius = float(cfg.get("verify_radius_m", 50.0))

    initial_poses = cfg.get("initial_poses")
    if initial_poses and isinstance(initial_poses, dict):
        pose_map = {}
        for difficulty, pose in initial_poses.items():
            if not isinstance(pose, dict):
                continue
            pose_map[difficulty] = {
                "x": float(pose["x"]),
                "y": float(pose["y"]),
                "z": float(pose["z"]),
                "pitch": float(pose.get("pitch", DEFAULT_UAV_PITCH)),
                "yaw": float(pose["yaw"]),
                "roll": float(pose.get("roll", DEFAULT_UAV_ROLL)),
            }
    else:
        old_pose = cfg.get("initial_uav_pose")
        if old_pose and isinstance(old_pose, dict):
            pose_map = {
                "default": {
                    "x": float(old_pose["x"]),
                    "y": float(old_pose["y"]),
                    "z": float(old_pose["z"]),
                    "pitch": float(old_pose.get("pitch", DEFAULT_UAV_PITCH)),
                    "yaw": float(old_pose["yaw"]),
                    "roll": float(old_pose.get("roll", DEFAULT_UAV_ROLL)),
                }
            }
        else:
            raise ValueError(f"{target_json} 缺少 initial_poses 或 initial_uav_pose")

    weather_refs = cfg.get("ref_counts_by_weather")
    if weather_refs and isinstance(weather_refs, dict):
        weather_list = list(weather_refs.keys())
    else:
        weather_list = [None]

    tasks = []
    for weather in weather_list:
        ref_images = _discover_reference_images(target_dir, weather)
        if not ref_images:
            print(f"  [WARN] target={target_id} weather={weather} 无参考图片，跳过")
            continue

        ref_images_clear_noon = []
        if weather and "night" in str(weather).lower():
            ref_images_clear_noon = _discover_reference_images(target_dir, "Clear Noon")
        for difficulty, pose in pose_map.items():
            tasks.append(
                {
                    "town": town,
                    "target_id": str(target_id),
                    "target_name": target_name,
                    "scene_hint": scene_hint,
                    "weather": weather,
                    "difficulty": difficulty,
                    "reference_images": ref_images,
                    "reference_images_clear_noon": ref_images_clear_noon,
                    "target_final_xy": target_xy,
                    "initial_pose": dict(pose),
                    "verify_radius_m": verify_radius,
                    "params": params,
                    "_raw": cfg,
                    "_path": str(target_json),
                    "_target_dir": str(target_dir),
                }
            )
    return tasks


def _list_target_jsons(targets_dir: Path) -> list[Path]:
    if not targets_dir.exists():
        return []

    town_dirs = sorted(
        [
            d
            for d in targets_dir.iterdir()
            if d.is_dir() and d.name.startswith("targets_Town")
        ],
        key=_natural_key,
    )
    items = []
    if town_dirs:
        for town_dir in town_dirs:
            for target_dir in sorted(town_dir.iterdir(), key=_natural_key):
                if target_dir.is_dir() and (target_dir / "target.json").exists():
                    items.append(target_dir / "target.json")
    else:
        for d in sorted(targets_dir.iterdir(), key=_natural_key):
            if d.is_dir() and (d / "target.json").exists():
                items.append(d / "target.json")
    return items


def _list_all_tasks(targets_dir: Path) -> list[dict]:
    target_jsons = _list_target_jsons(targets_dir)
    all_tasks = []
    for tj in target_jsons:
        try:
            tasks = _expand_tasks(tj)
            all_tasks.extend(tasks)
        except Exception as e:
            print(f"[WARN] 跳过 {tj}: {e}")

    all_tasks.sort(
        key=lambda task: (
            0 if task["town"] == "Town10HD" else 1,
            str(task["town"]),
            str(task.get("weather", "") or ""),
            _difficulty_sort_key(task["difficulty"]),
            str(task["target_id"]),
        )
    )
    return all_tasks


def _slice_tasks_from_index(tasks, start_index):
    try:
        start_index = int(start_index)
    except (TypeError, ValueError):
        raise ValueError("--start-index 必须是整数")
    total = len(tasks)
    if not 1 <= start_index <= total:
        raise ValueError(f"--start-index 必须在 1..{total} 范围内，当前为 {start_index}")
    return list(tasks[start_index - 1 :])


def _apply_target_globals(engine, task: dict):
    p = task["params"]
    engine.TARGET_NAME = task["target_name"]
    engine.TARGET_SCENE_HINT = task["scene_hint"]
    engine.TARGET_DESCRIPTION = (
        f"TARGET: {task['target_name']}. TARGET_SCENE_HINT: {task['scene_hint']}"
    )
    engine.TARGET_IMAGE_FILES = tuple(task["reference_images"])
    engine.TARGET_IMAGE_FILES_AUX = tuple(task.get("reference_images_clear_noon", []))
    engine.INITIAL_UAV_POSE = dict(task["initial_pose"])
    engine.TARGET_FINAL_XY = tuple(float(value) for value in task["target_final_xy"])
    engine.VERIFY_RADIUS_M = float(task["verify_radius_m"])
    engine.VLM_FINAL_SCORE_THR = float(
        p.get("vlm_final_score_thr", DEFAULT_VLM_PARAMS["vlm_final_score_thr"])
    )
    engine.VLM_VERIFY_MIN_HITS = int(
        p.get("vlm_verify_min_hits", DEFAULT_VLM_PARAMS["vlm_verify_min_hits"])
    )
    engine.VLM_VERIFY_CLUSTER_RADIUS_M = float(
        p.get(
            "vlm_verify_cluster_radius_m",
            DEFAULT_VLM_PARAMS["vlm_verify_cluster_radius_m"],
        )
    )
    engine.VLM_FINAL_REACH_RADIUS_M = float(
        p.get(
            "vlm_final_reach_radius_m", DEFAULT_VLM_PARAMS["vlm_final_reach_radius_m"]
        )
    )
    engine.CANDIDATE_CLUSTER_ATTR_THR = float(
        p.get(
            "candidate_cluster_attr_thr",
            DEFAULT_VLM_PARAMS["candidate_cluster_attr_thr"],
        )
    )
    engine.CANDIDATE_CLUSTER_MIN_COUNT = int(
        p.get(
            "candidate_cluster_min_count",
            DEFAULT_VLM_PARAMS["candidate_cluster_min_count"],
        )
    )
    if "candidate_cluster_radius_m" in p:
        engine.CANDIDATE_CLUSTER_RADIUS_M = float(p["candidate_cluster_radius_m"])


def _save_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def _save_trajectory_csv(path: Path, traj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write("step,x,y,z\n")
        for i, (x, y, z) in enumerate(traj):
            f.write(f"{i},{x:.4f},{y:.4f},{z:.4f}\n")


def _clean_metric_value(v):
    if isinstance(v, float):
        return "" if math.isnan(v) or math.isinf(v) else f"{v:.6g}"
    if v is None:
        return ""
    return str(v)


def _save_metrics_csv(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "town",
        "target_id",
        "weather",
        "difficulty",
        "run_id",
        "status",
        "search_success",
        "SR",
        "OSR",
        "SPL",
        "DTG_m",
        "FT_s",
        "FD_m",
        "straight_line_distance_m",
        "PE",
        "trajectory_points",
        "VLM_calls",
        "wall_elapsed_s",
        "fail_reason",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        f.write(",".join(fields) + "\n")
        for row in rows:
            f.write(",".join(_clean_metric_value(row.get(k)) for k in fields) + "\n")


def _rel(run_dir: Path, path: Path):
    return str(path.relative_to(run_dir)).replace("\\", "/")


def _is_vlm_image(path: Path):
    return path.suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _save_final_maps(maps_dir: Path, test, pygame_mod):
    maps_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "semantic_final.png": getattr(test, "_last_semantic_panel", None),
        "attraction_final.png": getattr(test, "_last_attraction_panel", None),
        "uncertainty_final.png": getattr(test, "_last_uncertainty_panel", None),
    }
    saved = []
    for name, panel in outputs.items():
        if panel is None:
            continue
        pygame_mod.image.save(panel, str(maps_dir / name))
        saved.append(f"maps/{name}")
    return saved


def _calc_distances(traj):
    if len(traj) < 2:
        return 0.0, 0.0
    x0, y0, z0 = traj[0]
    x1, y1, z1 = traj[-1]
    straight = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
    flight = 0.0
    for i in range(1, len(traj)):
        xa, ya, za = traj[i - 1]
        xb, yb, zb = traj[i]
        flight += math.sqrt((xb - xa) ** 2 + (yb - ya) ** 2 + (zb - za) ** 2)
    return float(straight), float(flight)


def _active_elapsed_s(test, fallback_s=None):
    if test is None:
        return float(fallback_s or 0.0)
    val = getattr(test, "mission_elapsed_s", None)
    if isinstance(val, (int, float)) and val >= 0:
        return float(val)
    getter = getattr(test, "get_mission_elapsed_s", None)
    if callable(getter):
        return float(getter())
    return float(fallback_s or 0.0)


def _round_or_none(v, ndigits=3):
    if v is None:
        return None
    try:
        return round(float(v), ndigits)
    except Exception:
        return None


def _navigation_metrics(task, trajectory, flight_m, dtg_m, success_radius_m=20.0):
    gx, gy = map(float, task["target_final_xy"])
    pose = task["initial_pose"]
    shortest = math.hypot(float(pose["x"]) - gx, float(pose["y"]) - gy)
    min_path_dtg = min(
        (
            math.hypot(float(point[0]) - gx, float(point[1]) - gy)
            for point in trajectory
        ),
        default=float("inf"),
    )
    sr = float(dtg_m is not None and float(dtg_m) <= float(success_radius_m))
    osr = float(min_path_dtg <= float(success_radius_m))
    spl = sr * shortest / max(shortest, float(flight_m), 1e-9)
    ne = shortest / max(shortest, float(flight_m), 1e-9)
    mss = 0.5 * (sr + osr)
    return {
        "SR": sr,
        "OSR": osr,
        "SPL": float(spl),
        "MSS": float(mss),
        "NE": float(ne),
        "shortest_path_m": float(shortest),
        "min_trajectory_DTG_m": None
        if math.isinf(min_path_dtg)
        else float(min_path_dtg),
        "success_radius_m": float(success_radius_m),
    }


def _build_metrics(
    summary,
    test,
    straight_m,
    flight_m,
    active_elapsed_s,
    wall_elapsed_s,
    task=None,
    trajectory=None,
    success_radius_m=20.0,
):
    success = bool(summary.get("search_success"))
    dtg_m = _round_or_none(summary.get("search_end_dist_m"), 3)
    pe = (
        round(float(straight_m) / float(flight_m), 6)
        if float(flight_m or 0.0) > 1e-6
        else 0.0
    )
    metrics = {
        "town": summary.get("town"),
        "target_id": summary.get("target_id"),
        "weather": summary.get("weather"),
        "difficulty": summary.get("difficulty"),
        "run_id": summary.get("run_id"),
        "status": summary.get("status"),
        "search_success": success,
        "SR": 1.0 if success else 0.0,
        "DTG_m": dtg_m,
        "DTS_m": dtg_m,
        "FT_s": round(float(active_elapsed_s), 3),
        "FD_m": round(float(flight_m), 3),
        "straight_line_distance_m": round(float(straight_m), 3),
        "PE": pe,
        "trajectory_points": int(summary.get("trajectory_points") or 0),
        "VLM_calls": int(getattr(test, "vlm_call_count", 0)) if test is not None else 0,
        "wall_elapsed_s": round(float(wall_elapsed_s), 3),
        "fail_reason": summary.get("fail_reason"),
        "time_origin": "first_uav_movement",
        "耗时(s)": round(float(active_elapsed_s), 3),
        "DTG(m)": dtg_m,
        "FT(s)": round(float(active_elapsed_s), 3),
        "FD(m)": round(float(flight_m), 3),
        "直线距离(m)": round(float(straight_m), 3),
        "飞行距离(m)": round(float(flight_m), 3),
        "耗时_s": round(float(active_elapsed_s), 3),
        "直线距离_m": round(float(straight_m), 3),
        "飞行距离_m": round(float(flight_m), 3),
        "轨迹点": int(summary.get("trajectory_points") or 0),
        "VLM调用次数": int(getattr(test, "vlm_call_count", 0)) if test is not None else 0,
    }
    if task is not None:
        metrics.update(
            _navigation_metrics(
                task,
                trajectory or [],
                flight_m,
                dtg_m,
                success_radius_m=success_radius_m,
            )
        )
    return metrics


def _build_run_dir(results_dir: Path, task: dict, run_id: str) -> Path:
    weather_slug = task["weather"].replace(" ", "_") if task["weather"] else "default"
    difficulty_slug = task["difficulty"]
    group_name = f"{task['target_id']}_{weather_slug}_{difficulty_slug}"
    return results_dir / task["town"] / group_name / run_id


def main(
    targets_dir=None,
    skip_night=False,
    night_only=False,
    town=None,
    start_index=1,
    results_dir=None,
    engine_loader=None,
    engine_overrides=None,
):
    main_root = MAIN_ROOT

    if targets_dir is None:
        targets_dir = CW_AVIS_DIR
    targets_dir = Path(targets_dir)
    if not targets_dir.exists():
        print(f"[BATCH] 靶场目录不存在: {targets_dir}")
        print(f"  固定数据集目录应为: {CW_AVIS_DIR}")
        return

    results_dir = (
        Path(results_dir) if results_dir is not None else main_root / "results"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    engine_overrides = dict(engine_overrides or {})

    all_tasks = _list_all_tasks(targets_dir)
    if not all_tasks:
        print(f"[BATCH] 未找到任何任务: {targets_dir}")
        return

    if town:

        def _norm_town(name: str) -> str:
            s = str(name or "").strip().lower()
            return s if s.startswith("town") else f"town{s}"

        want = _norm_town(town)
        available = sorted(set(t["town"] for t in all_tasks))
        before = len(all_tasks)
        all_tasks = [t for t in all_tasks if _norm_town(t["town"]) == want]
        if not all_tasks:
            print(f"[BATCH] --town={town}: 未匹配到任何任务。可用 Town: {', '.join(available)}")
            return
        print(f"[BATCH] --town={town}: 保留 {len(all_tasks)}/{before} 个任务")

    if skip_night:
        before = len(all_tasks)
        all_tasks = [
            t
            for t in all_tasks
            if t.get("weather") and "night" not in str(t["weather"]).lower()
        ]
        skipped = before - len(all_tasks)
        print(f"[BATCH] --skip-night: 跳过 {skipped} 个 Night 天气任务，剩余 {len(all_tasks)} 个")
        if not all_tasks:
            print("[BATCH] 所有任务均为 Night 天气，已全部跳过")
            return

    if night_only:
        before = len(all_tasks)
        all_tasks = [
            t
            for t in all_tasks
            if t.get("weather") and "night" in str(t["weather"]).lower()
        ]
        skipped = before - len(all_tasks)
        print(
            f"[BATCH] --night-only: 过滤后保留 {len(all_tasks)} 个 Night 天气任务（跳过 {skipped} 个非 Night 任务）"
        )
        if not all_tasks:
            print("[BATCH] 没有 Night 天气任务可运行")
            return

    full_total = len(all_tasks)
    start_index = int(start_index)
    all_tasks = _slice_tasks_from_index(all_tasks, start_index)
    if start_index > 1:
        first_task = all_tasks[0]
        print(
            f"[BATCH] --start-index={start_index}: 跳过前 {start_index - 1} 项，"
            f"本次运行 {len(all_tasks)} 项；首项="
            f"{first_task['town']}/{first_task['target_id']}/"
            f"{first_task['weather']}/{first_task['difficulty']}"
        )

    towns = sorted(set(t["town"] for t in all_tasks))
    run_total = len(all_tasks)
    print(
        f"[BATCH] 本次运行 {run_total}/{full_total} 个任务 ({len(towns)} 个 Town)，"
        f"执行顺序: 同Town内按 天气→难度(easy→medium→hard)→目标"
    )
    for town in towns:
        town_tasks = [t for t in all_tasks if t["town"] == town]
        target_ids = sorted(set(t["target_id"] for t in town_tasks))
        weathers = sorted(set(t["weather"] for t in town_tasks if t["weather"]))
        difficulties = sorted(
            set(t["difficulty"] for t in town_tasks), key=_difficulty_sort_key
        )
        print(
            f"  {town}: {len(weathers)} weathers × {len(difficulties)} difficulties "
            f"× {len(target_ids)} targets = {len(town_tasks)} tasks"
        )
        for w in weathers:
            w_tasks = [t for t in town_tasks if t["weather"] == w]
            diff_brief = " ".join(
                f"{d}:{sum(1 for t in w_tasks if t['difficulty'] == d)}"
                for d in difficulties
                if any(t["difficulty"] == d for t in w_tasks)
            )
            print(f"    {w}: {len(w_tasks)} tasks ({diff_brief})")
    print()

    engine = (
        engine_loader(main_root) if callable(engine_loader) else _load_engine(main_root)
    )
    for name, value in engine_overrides.items():
        if not hasattr(engine, name):
            raise AttributeError(f"搜索引擎不存在受控参数: {name}")
        setattr(engine, name, value)
    shared_gsam = None
    batch_abort = False
    current_town = None
    batch_start_time = time.time()
    success_count = 0
    fail_count = 0
    batch_metric_rows = []

    for idx, task in enumerate(all_tasks, start=start_index):
        run_id = time.strftime("%y%m%d_%H%M")
        run_dir = _build_run_dir(results_dir, task, run_id)

        task_label = (
            f"{task['town']}/{task['target_id']}/"
            f"{task['weather']}/{task['difficulty']}"
        )
        progress_line = _render_progress(idx, full_total, batch_start_time, task_label)
        sys.stderr.write(progress_line)
        sys.stderr.flush()

        if task["town"] != current_town:
            _load_carla_world(task["town"])
            current_town = task["town"]

        summary = {
            "town": task["town"],
            "target_id": task["target_id"],
            "target_name": task["target_name"],
            "weather": task["weather"],
            "difficulty": task["difficulty"],
            "target_json": task["_path"],
            "run_id": run_id,
            "status": "running",
            "search_success": None,
            "search_end_dist_m": None,
            "straight_line_distance_m": None,
            "flight_distance_m": None,
            "elapsed_s": None,
            "wall_elapsed_s": None,
            "time_origin": "first_uav_movement",
            "SR": None,
            "DTG_m": None,
            "DTS_m": None,
            "FT_s": None,
            "FD_m": None,
            "PE": None,
            "VLM_calls": None,
            "metrics": None,
            "trajectory_points": 0,
            "timeout_limit_s": float(getattr(engine, "ENGINE_MAX_RUNTIME_S", 900.0)),
            "is_timeout": False,
            "fail_reason": None,
            "candidate_cluster_confirm": None,
            "saved_files": [],
        }

        _save_json(
            run_dir / "task.json",
            {
                "town": task["town"],
                "target_id": task["target_id"],
                "weather": task["weather"],
                "difficulty": task["difficulty"],
                "target_json": task["_path"],
                "initial_pose": task["initial_pose"],
                "reference_images": task["reference_images"],
            },
        )
        _save_json(run_dir / "target_raw.json", task["_raw"])
        _save_json(
            run_dir / "run.json",
            {
                "target_json": task["_path"],
                "run_id": run_id,
                "index": idx,
                "total": full_total,
                "engine_overrides": engine_overrides,
            },
        )
        summary["saved_files"].extend(["task.json", "target_raw.json", "run.json"])

        t0 = time.time()
        test = None
        traj = []
        straight_m = 0.0
        flight_m = 0.0

        weather_label = task["weather"] or "default"
        print(
            f"\n[BATCH] ({idx}/{full_total}) "
            f"town={task['town']} target={task['target_id']} "
            f"weather={weather_label} difficulty={task['difficulty']} start"
        )
        try:
            _apply_target_globals(engine, task)
            for name, value in engine_overrides.items():
                setattr(engine, name, value)
            test = engine.ReFAVS()

            if shared_gsam is not None:
                test._gsam_detector = shared_gsam

            engine_cap = float(getattr(engine, "ENGINE_MAX_RUNTIME_S", 900.0))
            cfg_runtime = float(task["params"].get("max_runtime_s", engine_cap))
            test.auto_exit_on_found = True
            test.auto_exit_hold_s = 1.0
            test.max_runtime_s = min(cfg_runtime, engine_cap)
            test.auto_cleanup = False
            test.preserve_gsam_on_cleanup = True

            if hasattr(test, "set_run_log_dir"):
                test.set_run_log_dir(run_dir / "vlm")

            test.setup()

            if task["weather"] and test.world is not None:
                ok = _set_carla_weather(test.world, task["weather"])
                if ok:
                    print(f"  [WEATHER] 已设置仿真天气: {task['weather']}")

            shared_gsam = test._gsam_detector
            test.run()

            user_abort = bool(getattr(test, "user_abort", False))
            user_skip = bool(getattr(test, "user_skip", False))
            target_found = bool(getattr(test, "target_found", False))
            result_pos = getattr(test, "_search_result_pos", None)
            if target_found and result_pos is not None:
                gx, gy = map(float, task["target_final_xy"])
                result_dist = float(
                    np.hypot(float(result_pos[0]) - gx, float(result_pos[1]) - gy)
                )
                summary["search_end_dist_m"] = result_dist
                summary["search_success"] = result_dist <= float(
                    task["verify_radius_m"]
                )
                test.search_end_dist_m = result_dist
                test.search_success = summary["search_success"]
            else:
                summary["search_success"] = False
                summary["search_end_dist_m"] = None
            summary["candidate_cluster_confirm"] = getattr(
                test, "_candidate_cluster_confirm_info", None
            )
            traj = list(getattr(test, "uav_trajectory", []))
            _save_trajectory_csv(run_dir / "trajectory.csv", traj)
            summary["trajectory_points"] = len(traj)
            summary["saved_files"].append("trajectory.csv")

            straight_m, flight_m = _calc_distances(traj)
            summary["straight_line_distance_m"] = round(straight_m, 3)
            summary["flight_distance_m"] = round(flight_m, 3)
            summary["saved_files"].extend(
                _save_final_maps(run_dir / "maps", test, engine.pygame)
            )

            for extra_name in ("run.log", "vlm_dialog.jsonl"):
                p = run_dir / "vlm" / extra_name
                if p.exists():
                    summary["saved_files"].append(_rel(run_dir, p))
            for sub_dir in ("vlm_prior", "vlm_search", "vlm_orbit_final"):
                sd = run_dir / "vlm" / sub_dir
                if sd.exists():
                    for f in sorted(sd.glob("*")):
                        if f.is_file() and not _is_vlm_image(f):
                            summary["saved_files"].append(_rel(run_dir, f))

            if user_abort:
                summary["status"] = "aborted"
                summary["search_success"] = False
                summary["fail_reason"] = "user_abort"
            elif user_skip:
                summary["status"] = "skipped"
                summary["search_success"] = False
                summary["fail_reason"] = "user_skip"
            elif target_found:
                output_reason = str(getattr(test, "search_fail_reason", "") or "")
                terminal_output = (
                    output_reason.startswith(("timeout", "vlm_call_limit"))
                    or output_reason == "coverage_complete"
                )
                if terminal_output:
                    summary["status"] = (
                        "completed" if summary["search_success"] else "failed"
                    )
                    if not summary["search_success"]:
                        summary["fail_reason"] = output_reason
                else:
                    summary["status"] = (
                        "completed" if summary["search_success"] else "false_confirm"
                    )
                    if not summary["search_success"]:
                        summary["fail_reason"] = output_reason or "false_confirm"
            else:
                summary["status"] = "failed"
                summary["search_success"] = False
                summary["fail_reason"] = str(
                    getattr(test, "search_fail_reason", "") or "timeout_or_not_found"
                )

        except KeyboardInterrupt:
            summary["status"] = "aborted"
            summary["search_success"] = False
            summary["fail_reason"] = "user_interrupt"
            batch_abort = True
            print("[BATCH] 用户中断，停止后续任务")
        except Exception as e:
            summary["status"] = "failed"
            summary["search_success"] = False
            summary["error"] = str(e)
            summary["traceback"] = traceback.format_exc()
            print(summary["traceback"])
        finally:
            if test is not None:
                shared_gsam = _retain_shared_gsam(shared_gsam, test)
                with contextlib.suppress(Exception):
                    test.cleanup()
                if bool(getattr(test, "user_abort", False)):
                    batch_abort = True

            try:
                import torch

                torch.cuda.empty_cache()
            except Exception:
                pass

            wall_elapsed_s = time.time() - t0
            active_elapsed_s = _active_elapsed_s(test, fallback_s=wall_elapsed_s)
            summary["elapsed_s"] = round(active_elapsed_s, 3)
            summary["wall_elapsed_s"] = round(wall_elapsed_s, 3)
            summary["vlm_call_count"] = (
                int(getattr(test, "vlm_call_count", 0)) if test is not None else 0
            )
            summary["mission_start_ts"] = (
                getattr(test, "mission_start_ts", None) if test is not None else None
            )
            summary["mission_end_ts"] = (
                getattr(test, "mission_end_ts", None) if test is not None else None
            )
            summary["mission_start_pos"] = (
                getattr(test, "mission_start_pos", None) if test is not None else None
            )

            success_radius_m = float(task.get("verify_radius_m", 20.0))
            metrics = _build_metrics(
                summary,
                test,
                straight_m,
                flight_m,
                active_elapsed_s,
                wall_elapsed_s,
                task=task,
                trajectory=traj,
                success_radius_m=success_radius_m,
            )
            batch_metric_rows.append(dict(metrics))
            summary["metrics"] = metrics
            summary["SR"] = metrics["SR"]
            summary["OSR"] = metrics.get("OSR")
            summary["SPL"] = metrics.get("SPL")
            summary["DTG_m"] = metrics["DTG_m"]
            summary["DTS_m"] = metrics["DTS_m"]
            summary["FT_s"] = metrics["FT_s"]
            summary["FD_m"] = metrics["FD_m"]
            summary["PE"] = metrics["PE"]
            summary["VLM_calls"] = metrics["VLM_calls"]
            for alias in (
                "耗时(s)",
                "DTG(m)",
                "FT(s)",
                "FD(m)",
                "直线距离(m)",
                "飞行距离(m)",
                "轨迹点",
                "VLM调用次数",
            ):
                summary[alias] = metrics.get(alias)
            summary["is_timeout"] = bool(
                (
                    str(summary.get("fail_reason", "")).startswith(
                        ("timeout", "vlm_call_limit")
                    )
                    or summary.get("fail_reason") == "timeout_or_not_found"
                )
                and float(summary["elapsed_s"])
                >= (float(summary["timeout_limit_s"]) - 1.0)
            )
            _save_metrics_csv(run_dir / "batch_metrics.csv", [metrics])
            _save_json(run_dir / "batch_metrics.json", [metrics])
            summary["saved_files"].extend(["batch_metrics.csv", "batch_metrics.json"])
            summary["saved_files"].append("summary.json")
            _save_json(run_dir / "summary.json", summary)

            success_flag = "t" if summary["search_success"] else "f"
            elapsed_int = int(round(summary["elapsed_s"]))
            new_run_id = f"{run_id}_{success_flag}_{elapsed_int}s"
            new_run_dir = run_dir.parent / new_run_id
            try:
                run_dir.rename(new_run_dir)
                run_dir = new_run_dir
                summary["run_id"] = new_run_id

                summary["saved_files"] = [
                    f for f in summary["saved_files"] if f != "summary.json"
                ]
                summary["saved_files"].append("summary.json")
                _save_json(run_dir / "summary.json", summary)
            except OSError as e:
                print(f"  [BATCH] 目录重命名失败: {e}")

            if summary["search_success"]:
                success_count += 1
            else:
                fail_count += 1
            result_icon = "✓" if summary["search_success"] else "✗"
            print(
                f"[BATCH] {result_icon} town={task['town']} target={task['target_id']} "
                f"weather={weather_label} diff={task['difficulty']} "
                f"status={summary['status']} "
                f"FT={summary['FT_s']}s DTG={summary['DTG_m']}m "
                f"FD={summary['FD_m']}m VLM={summary['VLM_calls']}"
            )

        if batch_abort:
            print("\n[BATCH] user abort, stop remaining tasks")
            break

    sys.stderr.write("\r" + " " * 150 + "\r")
    sys.stderr.flush()

    if shared_gsam is not None:
        try:
            close_fn = getattr(shared_gsam, "close", None)
            if callable(close_fn):
                close_fn()
        except Exception:
            pass
        shared_gsam = None

    total_elapsed = time.time() - batch_start_time
    print(f"\n{'=' * 60}")
    print(f"[BATCH] 全部任务完成")
    print(f"  本次任务数: {run_total}（原任务范围 {start_index}/{full_total} 起）")
    print(f"  成功: {success_count}  |  失败: {fail_count}")
    print(
        f"  成功率: {success_count/run_total*100:.1f}%" if run_total > 0 else "  成功率: N/A"
    )
    print(f"  总耗时: {_format_duration(total_elapsed)}")
    if batch_metric_rows:

        def _metric_mean(name):
            values = [
                float(row[name])
                for row in batch_metric_rows
                if isinstance(row.get(name), (int, float))
            ]
            return sum(values) / len(values) if values else float("nan")

        print("  统一指标（本次实际完成任务的宏平均）:")
        print(
            f"    SR={_metric_mean('SR') * 100:.2f}%  "
            f"MSS={_metric_mean('MSS') * 100:.2f}%  "
            f"SPL={_metric_mean('SPL') * 100:.2f}%  "
            f"NE={_metric_mean('NE') * 100:.2f}%  "
            f"OSR↑={_metric_mean('OSR') * 100:.2f}%  "
            f"DTG={_metric_mean('DTG_m'):.2f}m"
        )
    if all_tasks:
        avg_s = total_elapsed / len(all_tasks)
        print(f"  平均每任务: {avg_s:.1f}s")
    print(f"  结果目录: {results_dir}")
    print(f"{'=' * 60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run ReF-AVS on a CW-AVIS dataset.")
    parser.add_argument("--dataset", type=Path, default=CW_AVIS_DIR)
    parser.add_argument("--results", type=Path, default=REPO_ROOT / "results")
    parser.add_argument("--town")
    parser.add_argument("--start-index", type=int, default=1)
    parser.add_argument("--skip-night", action="store_true")
    parser.add_argument("--night-only", action="store_true")
    args = parser.parse_args()
    main(
        targets_dir=args.dataset,
        results_dir=args.results,
        town=args.town,
        start_index=args.start_index,
        skip_night=args.skip_night,
        night_only=args.night_only,
    )
