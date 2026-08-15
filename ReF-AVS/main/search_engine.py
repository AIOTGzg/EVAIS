import sys
import os
import base64
import io


os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

import time
import json
import ast
import re
import hashlib
import threading
from collections import defaultdict, deque
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import carla
import pygame
import cv2
import torch
import numpy as np
from PIL import Image

from core.maps import SemanticMap, CognitiveMap, UncertaintyMap
from map_utils import get_map_bounds_and_resolution, get_label_color


GSAM_DEVICE_ID = 0
_visible_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
print(
    f"  [GPU] CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES','?')}"
    f" → {_visible_gpus} GPUs 可见"
)
print(f"  [GPU] GSAM → cuda:{GSAM_DEVICE_ID} (物理GPU2)  |  VLM → 百炼 API")

VLM_API_BASE_URL = os.getenv(
    "VLM_API_BASE_URL",
    "https://dashscope.aliyuncs.com/compatible-mode/v1",
)
VLM_API_MODEL = os.getenv("VLM_API_MODEL", "qwen3-vl-plus")
VLM_API_TIMEOUT = int(os.getenv("VLM_API_TIMEOUT", "120"))
VLM_API_MAX_RETRIES = int(os.getenv("VLM_API_MAX_RETRIES", "3"))


class GenerationConfig:
    def __init__(self, max_new_tokens=256, temperature=0.35):
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature


def _vlm_api_key():
    return os.getenv("DASHSCOPE_API_KEY") or os.getenv("VLM_API_KEY") or ""


def _pil_to_data_url(image):
    buf = io.BytesIO()
    image.save(buf, format="PNG")
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _build_vlm_messages(prompt, image):
    content = [{"type": "text", "text": prompt}]
    images = image if isinstance(image, list) else [image]
    for item in images:
        if item is not None:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": _pil_to_data_url(item)},
                }
            )
    return [{"role": "user", "content": content}]


def _normalize_vlm_content(content):
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        return "\n".join(
            item["text"]
            for item in content
            if isinstance(item, dict) and isinstance(item.get("text"), str)
        ).strip()
    return str(content).strip()


FPS = 10


MAP_UPDATE_INTERVAL = 5
UAV_SPEED = 12.0
UAV_YAW_SPEED = 320.0
EXPLORE_YAW_SPEED = 90.0
MISSION_START_MOVE_EPS_M = 0.20
MISSION_START_YAW_EPS_DEG = 1.0


GSAM_BOX_THRESHOLD = 0.50
GSAM_TEXT_THRESHOLD = 0.20


BG_GSAM_CLASSES = [
    "tree",
    "road",
    "building",
    "car",
    "fence",
    "sign",
    "wall",
    "window",
    "door",
    "grass",
    "pole",
    "streetlight",
    "bench",
    "sidewalk",
    "vehicle",
    "truck",
    "bush",
    "roof",
    "gate",
    "pedestrian",
    "bridge",
    "railing",
    "lamp",
]
BG_GSAM_INTERVAL_S = 1.0
VLM_TRIGGER_MOVE_M = 48.0
VLM_TRIGGER_YAW_DEG = 45.0
VLM_TRIGGER_COMBINED_SCORE = 1.3
VLM_CAPTURE_HOLD_S = 0.12
DEPTH_WINDOW = 5
DEPTH_MIN_M = 0.5


DEPTH_MAX_M = 100.0
MAP_RES_XY = 4.0
MAP_RES_Z = 2.0
Z_MIN_M = 0.0
Z_MAX_M = 50.0
MAP_MARGIN_M = 50.0
FLIGHT_FENCE_INSET_M = 25.0


SEMANTIC_WRITE_MARGIN_M = MAP_MARGIN_M
SEMANTIC_IMAGE_RADIUS_PX = 56
SEMANTIC_IMAGE_SAMPLE_STRIDE = 4
SEMANTIC_WORLD_FALLBACK_RADIUS_M = 8.0
SEMANTIC_WORLD_FALLBACK_Z_M = 4.0
VIEW_AZIMUTH_DEG = 60.0
VIEW_ELEVATION_DEG = 65.0
FOV_DEG = 90.0
UNCERTAINTY_VIEW_RANGE = 90.0
UNCERTAINTY_UPDATE_INTERVAL_S = 1.0
UNCERTAINTY_DROP_PER_SEC = 0.15
GRID_STEP = 50.0
UAV_ARROW_LEN = 10.0
UAV_POINT_RADIUS = 5
UAV_TRAJ_WIDTH = 2
SEMANTIC_POINT_RADIUS = 3
UNCERTAINTY_POINT_RADIUS = 2
UNC_COLOR_LIGHT = (80, 220, 80)
UNC_COLOR_DARK = (0, 120, 0)
UAV_TRAJ_COLOR = (255, 80, 80)
SEMANTIC_ALPHA_BASE = 140
SEMANTIC_ALPHA_GAIN = 115
TITLE_FONT_SIZE = 24
TITLE_COLOR = (0, 0, 0)
PANEL_W = 640
PANEL_H = 360
CAM_W = 1280
CAM_H = 720
WINDOW_W = 1920
WINDOW_H = 760


EXPLOIT_TOP_K = 4
ATTRACT_EXPLOIT_THR = 0.45
CONFIRM_RADIUS = 12.0
DENOISE_RADIUS = 15.0
DENOISE_TIMEOUT = 5.0
EXPLORE_RADIUS = 45.0
EXPLORE_CHECK_R = 3
EXPLORE_UNKNOWN_W = 1.90
EXPLORE_LOWOBS_W = 1.55
EXPLORE_LOWOBS_THR = 0.35
EXPLOIT_UNC_POWER = 10.0

EXPLORE_ADAPTIVE_BONUS_MAX = 0.40
EXPLORE_ADAPTIVE_U_THRESHOLD = 0.85
EXPLOIT_FINAL_THR = 0.12
AUTO_DEFAULT = True
TARGET_NAME = ""
TARGET_SCENE_HINT = ""
TARGET_DESCRIPTION = ""
TARGET_IMAGE_FILES = ()
TARGET_IMAGE_FILES_AUX = ()
INITIAL_UAV_POSE = {
    "x": -130.0,
    "y": 135.0,
    "z": 20.0,
    "pitch": 0.0,
    "yaw": 0.0,
    "roll": 0.0,
}
UNCERTAINTY_UPDATE_STRIDE = 2
EXPLORE_LOCK_RELEASE_DIST_M = 50.0
EXPLORE_SWITCH_ANGLE_DEG = 70.0
EXPLORE_SWITCH_MARGIN_ABS = 10.0
EXPLORE_SWITCH_MARGIN_RATIO = 0.18
EXPLORE_SWITCH_KEEP_DIST_M = 25.0
EXPLORE_FUSE_UNC_W = 1.8
EXPLORE_ADVICE_THR = 0.20

EXPLOIT_CLUSTER_THR = 0.50
EXPLOIT_CLUSTER_W1 = 0.65
EXPLOIT_CLUSTER_W2 = 0.35
EXPLOIT_MIN_EFFECTIVE_SCORE = 0.15
EXPLOIT_UNC_MOD = 0.5
EXPLOIT_UNC_SOFT = 0.8


EXPLOIT_OBSERVED_PENALTY = 0.65

GATE_T_HIGH = 0.50
GATE_MARGIN = 0.20
GATE_STUCK_K = 5
STUCK_MOVE_EPS = 0.8
EXPLORE_REWARD_THR = 1.0

VLM_CONFIRM_SCORE_THR = 0.70
VLM_CONFIRM_LOCK_STEPS = 8
VLM_CONFIRM_DROP_DELTA = 0.20

DENOISE_NEG_FRAMES = 4
DENOISE_MIN_VIEWS = 2
DENOISE_VIEW_BIN_DEG = 45.0
DENOISE_CENTER_NORM = 0.20

EXPLOIT_COMMIT_REPEAT = 1
EXPLOIT_COMMIT_SEC = 10.0
EXPLOIT_STRONGER_MARGIN = 0.22

EXPLORE_BOUNDARY_MARGIN_RATIO = 0.12
EXPLORE_BOUNDARY_LAMBDA = 0.30
EXPLORE_EDGE_REJECT_RATIO = 0.50

ORBIT_CONFIRM_ENABLE = True
ORBIT_START_ATTR_THR = 0.85
ORBIT_START_REACH_R = 40.0
ORBIT_RADIUS_M = 40.0
ORBIT_STEP_DEG = 45.0
ORBIT_REACH_R = 8.0
ORBIT_ALTITUDE_M = 38.0
ORBIT_COOLDOWN_S = 18.0
ORBIT_PREEMPT_SCORE_MARGIN = 0.08
ORBIT_PREEMPT_MIN_DIST_M = 25.0

ORBIT_STEP_HARD_TIMEOUT_S = 8.0
ORBIT_FAIL_COOLDOWN_S = 45.0
ORBIT_FORCE_EXPLORE_S = 10.0
ORBIT_FAIL_ATTR_DECAY_RADIUS_M = 35.0
ORBIT_FAIL_ATTR_DECAY_FACTOR = 0.45
ORBIT_REJECT_BLOCK_RADIUS_M = 35.0
TARGET_MARKER_COLOR = (0, 220, 255)
DECISION_MARKER_COLOR = (0, 140, 140)
ORBIT_FACE_YAW_SPEED = 720.0
ORBIT_SPEED = 60.0


ORBIT_ANGLE_OFFSETS = (0.0, 45.0, 90.0, 135.0, 180.0, 225.0, 270.0, 315.0)
INITIAL_SCAN_ENABLE = True

INITIAL_SCAN_YAW_OFFSETS = (0.0, 90.0, 180.0, 270.0)
INITIAL_SCAN_ALTITUDE_M = 50.0
INITIAL_SCAN_YAW_SPEED = 720.0


REPEAT_EXPLOIT_UNCONFIRMED_S = 15.0
REPEAT_EXPLOIT_PENALTY_S = 15.0
EXPLOIT_LOCK_SWITCH_DIST_M = 30.0
EXPLOIT_ANCHOR_BLOCK_RADIUS_M = 32.0

_PALETTE = [
    (255, 140, 0),
    (255, 215, 0),
    (50, 205, 50),
    (0, 191, 255),
    (255, 69, 0),
    (138, 43, 226),
    (0, 255, 127),
    (255, 105, 180),
    (160, 82, 45),
    (169, 169, 169),
    (0, 128, 128),
    (220, 20, 60),
    (100, 149, 237),
    (255, 255, 0),
    (50, 50, 255),
    (255, 165, 0),
]

VLM_PALETTE = [(50, 100, 255), (160, 80, 255), (80, 150, 255), (200, 60, 200)]
VLM_MAX_BOXES = 4

STATUS_COLORS = {
    "EXPLORE": (0, 100, 200),
    "EXPLOIT": (200, 100, 0),
    "CONFIRM": (200, 0, 0),
    "SCAN": (120, 0, 180),
    "ORBIT": (200, 0, 160),
    "FUSED": (0, 140, 140),
    "FOUND": (0, 180, 0),
    "MANUAL": (100, 100, 100),
}

VLM_BOX_COLOR = (255, 0, 200)
VLM_MIN_SCORE = 0.35
SEMANTIC_DIST_MIN_M = 4.0
SEMANTIC_DIST_MAX_M = 60.0
VLM_DEBUG_PRINT = True
VLM_BOX_HOLD_S = 2.0
VLM_CALL_LIMIT = 30

ENGINE_MAX_RUNTIME_S = 600.0

VLM_CONTEXT_SCORE_MAX = 0.55
VLM_LABEL_PREFIX = "vlm:"

VLM_DEFAULT_PRIOR_SCORE = 0.90
SENSOR_SYNC_MAX_DT_S = 0.06


VLM_FINAL_SCORE_THR = 0.80
VLM_FINAL_REACH_RADIUS_M = 12.0
VLM_VERIFY_MIN_HITS = 3


VLM_CONFIRM_RANGE_RADIUS_M = 50.0
CANDIDATE_CLUSTER_CONFIRM_ENABLE = True
CANDIDATE_CLUSTER_MIN_COUNT = 2
CANDIDATE_CLUSTER_ATTR_THR = 0.85
CANDIDATE_SINGLE_ATTR_THR = 0.80
CANDIDATE_CLUSTER_RADIUS_M = 12.0
CANDIDATE_CLUSTER_LARGE_SIZE = 6
CANDIDATE_CLUSTER_MIN_VLM_CELLS = 3
CANDIDATE_CLUSTER_MIN_MEAN_SCORE = 0.75
ORBIT_FINAL_VIEW_COUNT = 8
ORBIT_FINAL_CONFIRM_CONF_THR = 0.50
ORBIT_FINAL_MIN_CENTER_VIEWS = 2
EXPLOIT_NEAR_STALL_M = 2.0


GSAM_PRIOR_FALLBACK = 0.0

GSAM_ATTR_GAIN = 1.35

VLM_ATTR_GAIN = 1.5


VLM_CUMULATIVE_DAMPING_POWER = 2.0

ATTR_DECAY_PER_FRAME = 0.0


EXPLOIT_DIR_WEIGHT = 0.58
EXPLORE_DIR_WEIGHT = 0.42

EXPLOIT_DOMINANT_THR = 0.82
EXPLOIT_DIRECT_DIST_M = 14.0

EXPLORE_MULTI_RADII = (55.0, 110.0, 175.0)

UNCERTAINTY_UNSEEN_VAL = 1.0

EXPLORE_GAIN_MIN_DIST_M = 4.0
NAV_STANDOFF_M = 35.0
NAV_ALTITUDE_ABOVE_TARGET_M = 20.0
NAV_MIN_ALTITUDE_M = 38.0


def _strip_think_tags(text: str) -> str:
    return re.sub(r"<think>[\s\S]*?</think>", "", text).strip()


class _TeeStream:
    def __init__(self, primary, secondary):
        self._primary = primary
        self._secondary = secondary

    def write(self, data):
        try:
            if self._primary is not None:
                self._primary.write(data)
        except Exception:
            pass
        try:
            if self._secondary is not None:
                self._secondary.write(data)
        except Exception:
            pass

    def flush(self):
        for stream in (self._primary, self._secondary):
            try:
                if stream is not None:
                    stream.flush()
            except Exception:
                pass

    def isatty(self):
        try:
            return bool(self._primary.isatty())
        except Exception:
            return False


def _extract_json(text: str) -> str:
    text = _strip_think_tags(text)
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return text


class ReFAVS:
    def __init__(self):
        self.client = None
        self.world = None
        self.vehicle = None
        self.camera_rgb = None
        self.camera_depth = None
        self.current_image = None
        self.current_depth = None
        self.current_cam_tf = None
        self.current_image_frame = -1
        self.current_depth_frame = -1
        self.current_tf_frame = -1
        self.current_sync_ts = -1.0
        self._sensor_lock = threading.Lock()
        self._image_cache = {}
        self._image_tf_cache = {}
        self._depth_cache = {}
        self._depth_tf_cache = {}
        self._image_ts_cache = {}
        self._depth_ts_cache = {}
        self._sync_cache_keep = 8

        self._gsam_detector = None
        self._bg_gsam_last_ts = 0.0
        self._vlm_history = []

        self.semantic_map = None
        self.cognitive_map = None
        self.uncertainty_map = None
        self.map_bounds_scaled = None
        self.map_bounds_real = None
        self.flight_bounds_real = None
        self.last_map_update_frame = -1
        self._last_uncertainty_update_ts = 0.0

        self.min_depth_m = DEPTH_MIN_M
        self.max_depth_m = DEPTH_MAX_M
        self.depth_window = DEPTH_WINDOW
        self.view_azimuth_deg = VIEW_AZIMUTH_DEG
        self.view_elevation_deg = VIEW_ELEVATION_DEG
        self.grid_res_xy = MAP_RES_XY
        self.grid_res_z = MAP_RES_Z
        self.z_scale = max(MAP_RES_XY / MAP_RES_Z, 1e-6)

        self.target_images = []
        self.target_images_aux = []
        self.target_description = ""
        self.gsam_classes = []
        self.label_colors = {}
        self.vlm_label_colors = {}
        self.initial_attraction_scores = {}
        self.last_gsam_attraction_scores = {}

        self._vlm_queue = []
        self._vlm_queue_results = []
        self._vlm_queue_wakeup = threading.Event()
        self._vlm_queue_worker = None
        self._vlm_queue_shutdown = False
        self._vlm_queue_lock = threading.Lock()
        self._vlm_status = "IDLE"
        self.vlm_call_count = 0
        self._vlm_call_limit_reached = False
        self.last_vlm_time = 0.0
        self._last_vlm_elapsed_ms = 0
        self.vlm_region_hits = []
        self.current_vlm_boxes = []
        self.current_vlm_boxes_time = 0.0

        self._vlm_last_trigger_pos = None
        self._vlm_last_trigger_yaw = None
        self._vlm_last_trigger_reason = ""
        self._vlm_motion_ready_pending = False
        self._vlm_motion_pending_reason = ""

        self.auto_mode = AUTO_DEFAULT
        self.auto_status = "EXPLORE"
        self._confirmed_target_pos = None
        self.confirmed_wrong = set()
        self._denoise_arrive_time = None
        self._explore_lock_target = None
        self._explore_lock_time = 0.0
        self._explore_lock_score = 0.0
        self._explore_last_angle = None
        self._latest_exploit_anchor_grid = None
        self._confirm_lock_target = None
        self._confirm_lock_steps = 0
        self._confirm_lock_score = 0.0
        self._vlm_final_target = None
        self._candidate_cluster_confirmed_pos = None
        self._candidate_cluster_confirm_info = None
        self._vlm_verify_anchor = None
        self._vlm_verify_samples = deque()
        self.search_success = None
        self.search_end_dist_m = None
        self._search_result_pos = None
        self.search_fail_reason = None
        self._perception_stopped = False
        self._stuck_steps = 0
        self._last_uav_pos = None
        self._exploit_commit_count = 0
        self._exploit_commit_anchor = None
        self._exploit_lock_until = 0.0
        self._exploit_lock_target = None
        self._exploit_lock_score = 0.0
        self._last_exploit_target = None
        self._last_exploit_score = 0.0
        self._last_exploit_u_avg = 1.0
        self._last_explore_target = None
        self._last_explore_reward = 0.0
        self._last_progress_print_time = 0.0
        self._last_progress_status = ""

        self._repeat_anchor_grid = None
        self._repeat_anchor_seen_since = 0.0
        self._exploit_anchor_blocklist = {}
        self._orbit_active = False
        self._orbit_center = None
        self._orbit_idx = 0
        self._orbit_total = 0
        self._orbit_base_angle = 0.0
        self._orbit_last_anchor = None
        self._orbit_last_time = 0.0
        self._orbit_anchor_key = None
        self._orbit_score = 0.0
        self._orbit_wp_start_ts = 0.0
        self._orbit_timeout_count = 0
        self._orbit_anchor_cooldown_until = {}
        self._orbit_rejected_regions = []
        self._orbit_view_images = []
        self._orbit_view_meta = []
        self._orbit_view_indices = set()
        self._orbit_final_pending = False
        self._orbit_final_result = None
        self._orbit_first_wp = None
        self._orbit_return_wp = None
        self._force_explore_until = 0.0
        self._initial_scan_pending = bool(INITIAL_SCAN_ENABLE)
        self._initial_scan_active = False
        self._initial_scan_base_yaw = 0.0
        self._initial_scan_idx = 0
        self._initial_scan_total = 0
        self._initial_scan_waiting_vlm = False
        self._initial_scan_reached_frame = None
        self._scan_view_results = []

        self._scan_capture_done = False
        self._scan_vlm_pending = False
        self._scan_views_sent = 0
        self._vlm_capture_pending = False
        self._vlm_capture_deadline = 0.0
        self._vlm_capture_count = 0
        self._vlm_capture_last_frame = -1
        self._vlm_capture_snapshot = None
        self._denoise_track_grid = None
        self._denoise_neg_frames = 0
        self._denoise_view_bins = set()

        self._last_planned_target = None
        self._vlm_search_image_saved = False
        self.target_found = False
        self.found_time = None
        self.user_abort = False
        self.user_skip = False
        self.auto_exit_on_found = False
        self.auto_exit_hold_s = 1.0
        self.max_runtime_s = ENGINE_MAX_RUNTIME_S
        self.auto_cleanup = True
        self.uav_trajectory = []
        self.mission_start_ts = None
        self.mission_end_ts = None
        self.mission_elapsed_s = 0.0
        self.mission_start_pos = None
        self._mission_last_pos = None
        self._mission_last_yaw = None
        self._last_semantic_panel = None
        self._last_attraction_panel = None
        self._last_uncertainty_panel = None
        self._last_gsam_overlay = None
        self._last_sam_visual_lock = threading.Lock()
        self._last_sam_source = ""
        self._last_sam_detection_count = 0
        self._last_sam_detection_info = []

        self.preserve_gsam_on_cleanup = False
        self._maps_saved = False

        run_id = time.strftime("%Y%m%d_%H%M%S")
        self.vlm_dump_root = Path(__file__).resolve().parent / "vlm_dump" / run_id
        self._dump_lock = threading.Lock()
        self._point_dump_idx = 0
        self.dump_min_score = float(VLM_MIN_SCORE)

        self._run_log_dir = None
        self._run_log_handle = None
        self._run_log_tee = None
        self._stdout_origin = None
        self._stderr_origin = None
        self._vlm_dialog_path = None
        self._vlm_dialog_lock = threading.Lock()

        self.display = None
        self.clock = None
        self.font_title = None
        self.font_legend = None

    def set_run_log_dir(self, log_dir):
        if log_dir is None:
            self._run_log_dir = None
            return
        p = Path(log_dir)
        p.mkdir(parents=True, exist_ok=True)
        self._run_log_dir = p
        self._vlm_dialog_path = p / "vlm_dialog.jsonl"

    def _start_stdout_capture(self):
        if self._run_log_dir is None or self._run_log_tee is not None:
            return
        try:
            log_path = self._run_log_dir / "run.log"
            self._run_log_handle = open(log_path, "a", encoding="utf-8", buffering=1)
            self._run_log_handle.write(
                f"\n===== run start: {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
            )
            self._stdout_origin = sys.stdout
            self._stderr_origin = sys.stderr
            self._run_log_tee = _TeeStream(self._stdout_origin, self._run_log_handle)
            sys.stdout = self._run_log_tee
            sys.stderr = _TeeStream(self._stderr_origin, self._run_log_handle)
        except Exception as e:
            print(f"[LOG] 日志捕获启动失败: {e}")
            self._run_log_handle = None
            self._run_log_tee = None

    def _stop_stdout_capture(self):
        try:
            if self._stdout_origin is not None:
                sys.stdout = self._stdout_origin
            if self._stderr_origin is not None:
                sys.stderr = self._stderr_origin
        finally:
            self._stdout_origin = None
            self._stderr_origin = None
            self._run_log_tee = None
            if self._run_log_handle is not None:
                try:
                    self._run_log_handle.write(
                        f"===== run end:   {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n"
                    )
                    self._run_log_handle.flush()
                    self._run_log_handle.close()
                except Exception:
                    pass
                self._run_log_handle = None

    def _append_vlm_dialog(self, stage: str, prompt: str, response: str, extra=None):
        if self._vlm_dialog_path is None:
            return
        record = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "call_idx": int(self.vlm_call_count),
            "stage": str(stage),
            "prompt": str(prompt),
            "response": str(response),
        }
        if isinstance(extra, dict):
            for k, v in extra.items():
                if k not in record:
                    record[k] = v
        try:
            with self._vlm_dialog_lock:
                with open(self._vlm_dialog_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
        except Exception as e:
            print(f"[LOG] VLM 对话写入失败: {e}")

    def _result_relative_path(self, path):
        if self._run_log_dir is None or path is None:
            return None
        try:
            return str(
                Path(path).resolve().relative_to(self._run_log_dir.resolve())
            ).replace("\\", "/")
        except Exception:
            return str(path)

    def _save_prior_artifact(self, name: str, data):
        if self._run_log_dir is None:
            return None
        if isinstance(data, Image.Image):
            return None
        out_dir = self._run_log_dir / "vlm_prior"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / name
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return self._result_relative_path(path)
        except Exception as e:
            print(f"[LOG] VLM 先验产物保存失败: {e}")
            return None

    def _save_vlm_search_image(self, name: str, image: Image.Image):
        return None

    def _save_vlm_search_artifact(self, name: str, data):
        if self._run_log_dir is None or isinstance(data, Image.Image):
            return None
        out_dir = self._run_log_dir / "vlm_search"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / name
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return self._result_relative_path(path)
        except Exception as e:
            print(f"[LOG] VLM 搜索产物保存失败: {e}")
            return None

    def _save_orbit_final_artifact(self, name: str, data):
        if isinstance(data, Image.Image):
            return None
        if self._run_log_dir is None:
            return None
        out_dir = self._run_log_dir / "vlm_orbit_final"
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / name
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return self._result_relative_path(path)
        except Exception as e:
            print(f"[LOG] VLM 环视最终判定产物保存失败: {e}")
            return None

    @staticmethod
    def _clip01(value, default=0.0):
        try:
            return max(0.0, min(1.0, float(value)))
        except (TypeError, ValueError):
            return float(default)

    def _fuse_attraction(self, old_val, new_val):
        old_v = self._clip01(old_val, default=0.0)
        new_v = self._clip01(new_val, default=0.0)
        return 1.0 - (1.0 - old_v) * (1.0 - new_v)

    def _fuse_attraction_cumulative(self, old_val, new_score):
        old_v = self._clip01(old_val, default=0.0)
        s = self._clip01(new_score, default=0.0)
        p = float(VLM_CUMULATIVE_DAMPING_POWER)
        return self._clip01(old_v + s * (1.0 - old_v) ** p)

    def _vlm_label_text(self, label):
        text = " ".join(str(label).strip().lower().split())
        if not text:
            text = str(TARGET_NAME).strip().lower() or "target"
        if text.startswith(VLM_LABEL_PREFIX):
            return text
        return f"{VLM_LABEL_PREFIX}{text}"

    def _uncertainty_key(self, grid):
        try:
            return int(grid[0]), int(grid[1])
        except (TypeError, ValueError, IndexError):
            return None

    def _is_uncertainty_key_in_bounds(self, key):
        if key is None:
            return False
        return self._is_grid_in_bounds((int(key[0]), int(key[1]), 0))

    def _uncertainty_key_to_world(self, key):
        x_min, _, y_min, _, _, _ = self.map_bounds_scaled
        x = x_min + (int(key[0]) + 0.5) * self.grid_res_xy
        y = y_min + (int(key[1]) + 0.5) * self.grid_res_xy
        return x, y, Z_MIN_M

    def _get_uncertainty(self, grid):
        key = self._uncertainty_key(grid)
        if key is None:
            return float(UNCERTAINTY_UNSEEN_VAL)
        return self._clip01(
            self.uncertainty_map.data.get(key, UNCERTAINTY_UNSEEN_VAL),
            default=UNCERTAINTY_UNSEEN_VAL,
        )

    def _predict_uncertainty_after_observation(
        self, old_u, elapsed_s=UNCERTAINTY_UPDATE_INTERVAL_S
    ):
        old_val = self._clip01(old_u, default=UNCERTAINTY_UNSEEN_VAL)
        drop = max(0.0, float(elapsed_s)) * float(UNCERTAINTY_DROP_PER_SEC)
        return max(0.0, old_val - drop)

    def _is_world_pos_in_bounds(self, pos):
        x, y, z = pos
        x_min, x_max, y_min, y_max, z_min, z_max = self.map_bounds_real
        return (x_min <= x <= x_max) and (y_min <= y <= y_max) and (z_min <= z <= z_max)

    def _is_world_pos_writable(self, pos, margin: float = SEMANTIC_WRITE_MARGIN_M):
        x, y, z = pos
        x_min, x_max, y_min, y_max, z_min, z_max = self.map_bounds_real
        m = float(margin)
        return (
            (x_min + m) <= x <= (x_max - m)
            and (y_min + m) <= y <= (y_max - m)
            and z_min <= z <= z_max
        )

    def _image_circle_grids(
        self, depth_map, cam_tf, center_px, radius_px=SEMANTIC_IMAGE_RADIUS_PX
    ):
        if depth_map is None or cam_tf is None or center_px is None:
            return []
        h, w = depth_map.shape[:2]
        cx_img, cy_img = int(center_px[0]), int(center_px[1])
        radius_px = max(1, int(radius_px))
        K = self._build_camera_k(w, h, FOV_DEG)
        pose = self._transform_to_matrix(cam_tf)
        grids = set()
        for py in range(
            cy_img - radius_px, cy_img + radius_px + 1, SEMANTIC_IMAGE_SAMPLE_STRIDE
        ):
            if py < 0 or py >= h:
                continue
            for px in range(
                cx_img - radius_px, cx_img + radius_px + 1, SEMANTIC_IMAGE_SAMPLE_STRIDE
            ):
                if px < 0 or px >= w:
                    continue
                if (px - cx_img) ** 2 + (py - cy_img) ** 2 > radius_px**2:
                    continue
                depth = float(depth_map[py, px])
                if depth < self.min_depth_m or depth > self.max_depth_m:
                    continue
                wx, wy, wz = self._project_depth_to_world_carla(px, py, depth, K, pose)
                world_pos = (wx, wy, max(Z_MIN_M, min(Z_MAX_M, wz)))
                if not self._is_world_pos_writable(world_pos):
                    continue
                grid = self._world_to_grid(*world_pos)
                if self._is_grid_in_bounds(grid):
                    grids.add(grid)
        return list(grids)

    def _world_radius_grids(
        self,
        center_pos,
        radius_m=SEMANTIC_WORLD_FALLBACK_RADIUS_M,
        z_radius_m=SEMANTIC_WORLD_FALLBACK_Z_M,
    ):
        if center_pos is None:
            return []
        cx, cy, cz = center_pos
        if not self._is_world_pos_writable((cx, cy, cz)):
            return []
        center_grid = self._world_to_grid(cx, cy, cz)
        if not self._is_grid_in_bounds(center_grid):
            return []
        r_xy = max(1, int(np.ceil(float(radius_m) / max(self.grid_res_xy, 1e-6))))
        r_z = max(0, int(np.ceil(float(z_radius_m) / max(self.grid_res_z, 1e-6))))
        grids = set()
        ci, cj, ck = center_grid
        for di in range(-r_xy, r_xy + 1):
            for dj in range(-r_xy, r_xy + 1):
                for dk in range(-r_z, r_z + 1):
                    grid = (ci + di, cj + dj, ck + dk)
                    if not self._is_grid_in_bounds(grid):
                        continue
                    wx, wy, wz = self._grid_to_world(*grid)
                    if float(np.hypot(wx - cx, wy - cy)) <= float(radius_m) and abs(
                        float(wz) - float(cz)
                    ) <= float(z_radius_m):
                        grids.add(grid)
        return list(grids)

    def _mask_to_world_grids(self, mask, depth_map, cam_tf, stride=4):
        if mask is None or not np.any(mask):
            return []
        h, w = depth_map.shape[:2]
        if mask.shape[:2] != (h, w):
            mask = cv2.resize(
                mask.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST
            ).astype(bool)
            if not np.any(mask):
                return []
        K = self._build_camera_k(w, h, FOV_DEG)
        pose = self._transform_to_matrix(cam_tf)
        grids = set()
        ys, xs = np.where(mask)

        for idx in range(0, len(ys), stride):
            py, px = ys[idx], xs[idx]
            d = depth_map[py, px]
            if not (self.min_depth_m < d < self.max_depth_m):
                continue
            wx, wy, wz = self._project_depth_to_world_carla(px, py, float(d), K, pose)
            if not self._is_world_pos_in_bounds((wx, wy, wz)):
                continue
            grid = self._world_to_grid(wx, wy, max(Z_MIN_M, min(Z_MAX_M, wz)))
            grids.add(grid)
        return list(grids)

    def _overlay_vlm_masks(self, image, vlm_hits):
        vis = image.copy()
        mask_overlay = np.zeros_like(image, dtype=np.uint8)
        for i, hit in enumerate(vlm_hits or []):
            mask = hit.get("mask")
            bbox = hit.get("bbox")
            if mask is None or bbox is None:
                continue
            color = VLM_PALETTE[i % len(VLM_PALETTE)]
            cx1, cy1, cx2, cy2 = hit.get("mask_bbox") or bbox
            ch, cw = cy2 - cy1, cx2 - cx1
            if ch <= 0 or cw <= 0:
                continue

            mask_full = np.zeros(image.shape[:2], dtype=bool)
            try:
                resized = (
                    cv2.resize(
                        mask.astype(np.float32),
                        (cw, ch),
                        interpolation=cv2.INTER_LINEAR,
                    )
                    > 0.5
                )
                mask_full[cy1:cy2, cx1:cx2] = resized
            except Exception:
                continue
            mask_overlay[mask_full] = color

            cv2.rectangle(
                vis,
                (cx1, cy1),
                (cx2, cy2),
                (int(color[2]), int(color[1]), int(color[0])),
                3,
            )
        if np.any(mask_overlay):
            vis = cv2.addWeighted(vis, 0.6, mask_overlay, 0.4, 0)
        return vis

    def _write_cognitive_grids(self, grids, attraction, source=None, fusion_mode="or"):
        written = 0
        attr = self._clip01(attraction, default=0.0)
        fuse_fn = (
            self._fuse_attraction_cumulative
            if fusion_mode == "cumulative"
            else self._fuse_attraction
        )
        for grid in grids or ():
            if self._is_attraction_grid_blocked(grid):
                continue
            cell = self.cognitive_map.data.setdefault(grid, {"attraction": 0.0})
            cell["attraction"] = fuse_fn(float(cell.get("attraction", 0.0)), attr)
            if source:
                cell["attraction_source"] = str(source)
            written += 1
        return written

    def _write_gsam_cognitive_grids(self, grids, attraction):
        written = 0
        attr = self._clip01(attraction, default=0.0)
        for grid in grids or ():
            if self._is_attraction_grid_blocked(grid):
                continue
            cell = self.cognitive_map.data.setdefault(grid, {"attraction": 0.0})
            old_attr = self._clip01(cell.get("attraction", 0.0), default=0.0)
            old_source = str(cell.get("attraction_source", "")).lower()
            if old_source in {"vlm", "final"} and old_attr > attr:
                written += 1
                continue
            cell["attraction"] = attr
            cell["attraction_source"] = "gsam"
            written += 1
        return written

    def _write_semantic_grids(self, grids, label, conf, step=None):
        written = 0
        label = str(label).strip()
        conf = self._clip01(conf, default=0.0)
        for grid in grids or ():
            if self.cognitive_map is not None:
                self.cognitive_map.data.setdefault(
                    grid, {"attraction": 0.0, "attraction_source": "semantic"}
                )
            cell = self.semantic_map.data.setdefault(grid, {})
            if step is None:
                cell["label"] = label
                cell["conf"] = max(float(cell.get("conf", 0.0)), conf)
            else:
                cell.setdefault("count", defaultdict(int))
                cell.setdefault("conf_max", defaultdict(float))
                cell.setdefault("conf", 0.0)
                cell.setdefault("last_seen", step)
                cell["count"][label] += conf
                if conf > cell["conf_max"][label]:
                    cell["conf_max"][label] = conf
                cell["last_seen"] = step
                best = max(cell["count"], key=cell["count"].get)
                cell["label"] = best
                cell["conf"] = float(cell["conf_max"][best])
            written += 1
        return written

    def _boundary_safe_margin(self):
        x_min, x_max, y_min, y_max, _, _ = self.map_bounds_real
        span = max(1e-6, min(x_max - x_min, y_max - y_min))
        return span * EXPLORE_BOUNDARY_MARGIN_RATIO

    def _distance_to_boundary_xy(self, pos):
        x, y = pos[0], pos[1]
        x_min, x_max, y_min, y_max, _, _ = self.map_bounds_real
        return max(0.0, min(x - x_min, x_max - x, y - y_min, y_max - y))

    @staticmethod
    def _angle_delta_deg(a, b):
        return abs((float(a) - float(b) + 180.0) % 360.0 - 180.0)

    def _vlm_motion_trigger(self, uav_pos, uav_yaw):
        if self._vlm_last_trigger_pos is None or self._vlm_last_trigger_yaw is None:
            return True, "initial"
        dx = float(uav_pos[0]) - float(self._vlm_last_trigger_pos[0])
        dy = float(uav_pos[1]) - float(self._vlm_last_trigger_pos[1])
        moved = float(np.hypot(dx, dy))
        yaw_delta = self._angle_delta_deg(uav_yaw, self._vlm_last_trigger_yaw)
        move_score = moved / max(float(VLM_TRIGGER_MOVE_M), 1e-6)
        yaw_score = yaw_delta / max(float(VLM_TRIGGER_YAW_DEG), 1e-6)
        combined = float(np.hypot(move_score, yaw_score))
        if moved >= VLM_TRIGGER_MOVE_M:
            return True, f"move={moved:.1f}m"
        if yaw_delta >= VLM_TRIGGER_YAW_DEG:
            return True, f"yaw={yaw_delta:.1f}deg"
        if combined >= VLM_TRIGGER_COMBINED_SCORE:
            return True, f"mix={combined:.2f} move={moved:.1f}m yaw={yaw_delta:.1f}deg"
        return (
            False,
            f"wait move={moved:.1f}/{VLM_TRIGGER_MOVE_M:.0f}m yaw={yaw_delta:.1f}/{VLM_TRIGGER_YAW_DEG:.0f}deg",
        )

    def _vlm_debug(self, stage, raw_text=None, extra=None):
        if not VLM_DEBUG_PRINT:
            return
        ts = time.strftime("%H:%M:%S")
        print(f"[VLM-DEBUG][{ts}][{stage}]")
        if raw_text is not None:
            print(f"  raw: {raw_text}")
        if extra is not None:
            print(f"  info: {extra}")

    def _note_vlm_call(self):
        if VLM_CALL_LIMIT is None:
            return True
        limit = int(VLM_CALL_LIMIT)
        if self.vlm_call_count >= limit:
            self._vlm_call_limit_reached = True
            return False
        self.vlm_call_count += 1
        if self.vlm_call_count >= limit:
            self._vlm_call_limit_reached = True
            print(f"[VLM] 调用次数达到上限: {self.vlm_call_count}/{limit}")
        return True

    def _vlm_infer_raw(self, prompt: str, image, gen_cfg: GenerationConfig) -> str:
        api_key = _vlm_api_key()
        if not api_key:
            raise RuntimeError(
                "DASHSCOPE_API_KEY 未设置！\n"
                '请先设置环境变量: export DASHSCOPE_API_KEY="sk-xxxxxxxx"'
            )
        try:
            import requests
        except ImportError as e:
            raise RuntimeError("百炼 API 需要 requests，请先安装: pip install requests") from e

        max_tokens = int(getattr(gen_cfg, "max_new_tokens", 256) or 256)
        temperature = float(getattr(gen_cfg, "temperature", 0.35) or 0.35)
        payload = {
            "model": VLM_API_MODEL,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": _build_vlm_messages(prompt, image),
        }
        n_imgs = len(image) if isinstance(image, list) else 1
        t0 = time.time()
        last_error = None
        for attempt in range(max(1, VLM_API_MAX_RETRIES)):
            try:
                response = requests.post(
                    f"{VLM_API_BASE_URL}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=VLM_API_TIMEOUT,
                )
                response.raise_for_status()
                content = response.json()["choices"][0]["message"]["content"]
                text = _normalize_vlm_content(content)
                print(
                    f"  [VLM-API] model={VLM_API_MODEL} 耗时={time.time() - t0:.1f}s "
                    f"图片数={n_imgs}"
                )
                return text
            except requests.exceptions.HTTPError as e:
                last_error = e
                status = getattr(e.response, "status_code", None)
                if status is not None and 400 <= status < 500:
                    body = getattr(e.response, "text", str(e))[:500]
                    raise RuntimeError(f"百炼 API 请求失败 (HTTP {status}): {body}") from e
            except requests.exceptions.Timeout as e:
                last_error = e
            except requests.exceptions.ConnectionError as e:
                last_error = e

            if attempt < max(1, VLM_API_MAX_RETRIES) - 1:
                wait_s = 2**attempt
                print(
                    f"  [VLM-API] 请求失败，{wait_s}s 后重试 "
                    f"({attempt + 1}/{VLM_API_MAX_RETRIES}): {last_error}"
                )
                time.sleep(wait_s)
        raise RuntimeError(
            f"百炼 API 请求失败（已重试{max(1, VLM_API_MAX_RETRIES)}次）: {last_error}"
        )

    def _vlm_infer(
        self,
        prompt: str,
        image,
        gen_cfg: GenerationConfig,
        stage: str = "vlm_infer",
        extra=None,
    ):
        if not self._note_vlm_call():
            return ""
        t0 = time.time()
        try:
            text = self._vlm_infer_raw(prompt, image, gen_cfg)
        except Exception as e:
            self._append_vlm_dialog(
                stage=f"{stage}_error",
                prompt=prompt,
                response="",
                extra={
                    "error": str(e),
                    "elapsed_ms": int((time.time() - t0) * 1000),
                    "image_size": [list(im.size) for im in image]
                    if isinstance(image, list)
                    else (list(image.size) if image is not None else None),
                },
            )
            raise

        elapsed_ms = int((time.time() - t0) * 1000)
        self._last_vlm_elapsed_ms = elapsed_ms
        log_extra = {
            "elapsed_ms": elapsed_ms,
            "image_size": [list(im.size) for im in image]
            if isinstance(image, list)
            else (list(image.size) if image is not None else None),
            "max_new_tokens": int(getattr(gen_cfg, "max_new_tokens", 0) or 0),
            "temperature": float(getattr(gen_cfg, "temperature", 0.0) or 0.0),
        }
        if isinstance(extra, dict):
            for k, v in extra.items():
                if k not in log_extra:
                    log_extra[k] = v
        self._append_vlm_dialog(
            stage=stage,
            prompt=prompt,
            response=text,
            extra=log_extra,
        )

        _VLM_STAGE_SUMMARY = {
            "prior_infer": "PRIOR: ref images -> GSAM queries",
            "box_infer": "LOCATE: ref+scene -> detect boxes",
            "orbit_final_infer": "ORBIT CONFIRM: multi-view -> final",
        }
        thumb = None
        img_src = image[0] if isinstance(image, list) else image
        if isinstance(img_src, Image.Image):
            thumb = img_src.copy()

            if str(stage) == "box_infer":
                thumb = None
            else:
                thumb.thumbnail((280, 280), Image.LANCZOS)

        self._vlm_history.append(
            {
                "ts": time.strftime("%H:%M:%S"),
                "call_idx": int(self.vlm_call_count),
                "stage": str(stage),
                "stage_summary": _VLM_STAGE_SUMMARY.get(str(stage), str(stage)),
                "response_snippet": str(text)[:120],
                "elapsed_ms": int((time.time() - t0) * 1000),
                "thumb": thumb,
                "scene_thumb": None,
                "boxes": [],
            }
        )
        if len(self._vlm_history) > 4:
            self._vlm_history = self._vlm_history[-4:]
        return text

    def _start_vlm_queue_worker(self):
        if self._vlm_queue_worker is not None and self._vlm_queue_worker.is_alive():
            return
        self._vlm_queue_shutdown = False
        self._vlm_queue_worker = threading.Thread(
            target=self._vlm_queue_worker_loop, daemon=True, name="vlm-queue-worker"
        )
        self._vlm_queue_worker.start()
        print("[VLM-QUEUE] 工作线程已启动")

    def _vlm_queue_worker_loop(self):
        print(f"[VLM-QUEUE] 百炼 API worker 已就绪 model={VLM_API_MODEL}")

        while True:
            self._vlm_queue_wakeup.wait()
            self._vlm_queue_wakeup.clear()

            if self._vlm_queue_shutdown:
                break

            while True:
                with self._vlm_queue_lock:
                    if not self._vlm_queue:
                        break
                    item = self._vlm_queue.pop(0)
                    queue_remaining = len(self._vlm_queue)

                t0 = time.time()
                self._vlm_status = "INFERRING"
                item_type = item.get("type", "?")
                trigger = item.get("trigger_reason", item_type)
                if queue_remaining > 0:
                    print(
                        f"[VLM-QUEUE] 开始处理 type={item_type} trigger={trigger} "
                        f"(队列剩余 {queue_remaining})"
                    )
                try:
                    if item_type == "locate":
                        self._vlm_process_locate(item)
                    elif item_type == "orbit_final":
                        self._vlm_process_orbit_final(item)
                except Exception as e:
                    print(f"[VLM-QUEUE] 处理失败 type={item_type}: {e}")
                    import traceback

                    traceback.print_exc()

                elapsed = time.time() - t0
                print(
                    f"[VLM-QUEUE] 完成 type={item_type} trigger={trigger} "
                    f"耗时 {elapsed:.1f}s"
                )

            self._vlm_status = "IDLE"

    def _vlm_process_locate(self, item):
        hits = self._vlm_locate_boxes(
            item["img_snap"],
            item["depth_snap"],
            item["cam_tf_snap"],
            snap_frame=item.get("snap_frame", -1),
            trigger_reason=item.get("trigger_reason", ""),
        )
        if hits and not (self._orbit_active or self._orbit_final_pending):
            self._set_last_sam_visual(item.get("img_snap"), hits, "VLM")
        with self._vlm_queue_lock:
            self._vlm_queue_results.append(
                {
                    "type": "locate",
                    "hits": hits,
                    "gsam_snap": item.get("gsam_snap", []),
                    "trigger_reason": item.get("trigger_reason", ""),
                    "uav_pos": item.get("uav_pos"),
                    "uav_yaw": item.get("uav_yaw"),
                    "cam_tf": item.get("cam_tf_snap"),
                    "scan_view_idx": item.get("scan_view_idx"),
                    "ts": time.time(),
                }
            )

        if hits:
            img_snap = item.get("img_snap")
            if img_snap is not None:
                scene_pil = Image.fromarray(img_snap)
                scene_pil.thumbnail((280, 280), Image.LANCZOS)

                h_orig, w_orig = img_snap.shape[:2]
                tw, th = scene_pil.size
                scale_x, scale_y = tw / w_orig, th / h_orig
                boxes_for_thumb = []
                for hit in hits[:4]:
                    bbox = hit.get("bbox")
                    if bbox and len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        boxes_for_thumb.append(
                            {
                                "x1": int(x1 * scale_x),
                                "y1": int(y1 * scale_y),
                                "x2": int(x2 * scale_x),
                                "y2": int(y2 * scale_y),
                                "label": str(hit.get("label", "?"))[:20],
                                "score": float(hit.get("score", 0.0)),
                                "level": str(hit.get("level", "context")),
                            }
                        )

                for entry in reversed(self._vlm_history):
                    if entry.get("stage") == "box_infer":
                        entry["scene_thumb"] = scene_pil
                        entry["boxes"] = boxes_for_thumb
                        break

        if item.get("gsam_snap"):
            self._print_cycle_perception(item["gsam_snap"], hits)

    def _vlm_process_orbit_final(self, item):
        result = self._run_orbit_final_vlm(
            item["images"],
            item["image_file"],
            item["view_count"],
            item["candidate_pos"],
            item["candidate_info"],
        )
        with self._vlm_queue_lock:
            self._vlm_queue_results.append(
                {
                    "type": "orbit_final",
                    "result": result,
                    "ts": time.time(),
                }
            )

    def _enqueue_vlm(self, item):
        if self._vlm_call_limit_reached:
            return False
        with self._vlm_queue_lock:
            self._vlm_queue.append(item)
            pos = len(self._vlm_queue)
        trigger = item.get("trigger_reason", item.get("type", "?"))
        print(
            f"[VLM-QUEUE] 入队 type={item.get('type','?')} trigger={trigger} "
            f"队列深度={pos}"
        )
        self._vlm_queue_wakeup.set()
        return True

    def _enqueue_vlm_urgent(self, item):
        if self._vlm_call_limit_reached:
            return False
        item_type = item.get("type", "?")
        with self._vlm_queue_lock:
            removed = 0
            before = len(self._vlm_queue)

            self._vlm_queue = [q for q in self._vlm_queue if q.get("type") != "locate"]
            removed = before - len(self._vlm_queue)
            self._vlm_queue.insert(0, item)
        if removed > 0:
            print(
                f"[VLM-QUEUE] 紧急插队 type={item_type}: "
                f"已清空 {removed} 个待处理 locate 请求, "
                f"队列剩余 {len(self._vlm_queue) - 1}"
            )
        else:
            print(
                f"[VLM-QUEUE] 紧急插队 type={item_type}: "
                f"队列深度={len(self._vlm_queue) - 1}"
            )
        self._vlm_queue_wakeup.set()
        return True

    def _consume_vlm_queue_results(self):
        with self._vlm_queue_lock:
            results = list(self._vlm_queue_results)
            self._vlm_queue_results.clear()

        for result in results:
            if result["type"] == "locate":
                if self._orbit_active or self._orbit_final_pending:
                    if not hasattr(self, "_orbit_paused_locate_results"):
                        self._orbit_paused_locate_results = []
                    self._orbit_paused_locate_results.append(result)
                    continue
                hits = result.get("hits") or []
                scan_idx = result.get("scan_view_idx")

                self._consume_vlm_hits_from_result(hits, result)
                if scan_idx is not None:
                    self._scan_view_results.append(
                        {
                            "view_idx": int(scan_idx),
                            "trigger": str(result.get("trigger_reason", "scan")),
                            "hits": list(hits),
                            "uav_pos": result.get("uav_pos"),
                            "uav_yaw": result.get("uav_yaw"),
                            "cam_tf": result.get("cam_tf"),
                            "ts": result.get("ts", time.time()),
                        }
                    )

                    if (
                        self._scan_capture_done
                        and len(self._scan_view_results) >= self._scan_views_sent
                    ):
                        self._scan_vlm_pending = True
            elif result["type"] == "orbit_final":
                self._orbit_final_result = result.get("result")
        if self.vlm_region_hits:
            self._consume_vlm_hits()

    def _consume_vlm_hits_from_result(self, hits, result):
        if not hits:
            if time.time() - self.current_vlm_boxes_time > VLM_BOX_HOLD_S:
                self.current_vlm_boxes = []
            return

        self.vlm_region_hits.extend(list(hits))
        self.last_vlm_time = time.time()

    def _wait_vlm_queue(self, timeout=30.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._vlm_queue_lock:
                pending = len(self._vlm_queue)
                results_pending = len(self._vlm_queue_results)
            if pending == 0 and results_pending == 0 and self._vlm_status == "IDLE":
                self._consume_vlm_queue_results()
                return
            time.sleep(0.1)

        self._consume_vlm_queue_results()

    def _shutdown_vlm_queue(self):
        self._vlm_queue_shutdown = True
        self._vlm_queue_wakeup.set()
        if self._vlm_queue_worker is not None and self._vlm_queue_worker.is_alive():
            self._vlm_queue_worker.join(timeout=10.0)
        self._vlm_queue_worker = None
        with self._vlm_queue_lock:
            self._vlm_queue.clear()
            self._vlm_queue_results.clear()

    @staticmethod
    def _repair_truncated_json(text: str):
        s = str(text).strip()
        if not s:
            return s

        s = re.sub(r",\s*\d*\s*$", "", s)
        stack = []
        in_string = False
        escaped = False
        for ch in s:
            if in_string:
                if escaped:
                    escaped = False
                elif ch == "\\":
                    escaped = True
                elif ch == '"':
                    in_string = False
                continue
            if ch == '"':
                in_string = True
            elif ch in "{[":
                stack.append(ch)
            elif ch == "}" and stack and stack[-1] == "{":
                stack.pop()
            elif ch == "]" and stack and stack[-1] == "[":
                stack.pop()
        if in_string:
            s += '"'
        if stack:
            s += "".join("}" if op == "{" else "]" for op in reversed(stack))
        return s

    @staticmethod
    def _json_load_loose(text: str):
        raw = _extract_json(str(text).replace("```json", "").replace("```", "").strip())
        if not raw:
            raise ValueError("empty_json")
        candidates = [raw]
        cleaned = (
            raw.replace("“", '"')
            .replace("”", '"')
            .replace("’", "'")
            .replace("‘", "'")
            .replace("：", ":")
            .replace("，", ",")
        )
        cleaned = re.sub(r",\s*([}\]])", r"\1", cleaned)
        candidates.append(cleaned)
        candidates.append(cleaned.replace("'", '"'))

        obj_match = re.search(r"\{[^{}]*\}", cleaned)
        if obj_match and obj_match.group(0) not in candidates:
            candidates.insert(0, obj_match.group(0))
        repaired = ReFAVS._repair_truncated_json(cleaned)
        if repaired and repaired not in candidates:
            candidates.append(repaired)
        repaired_quote = repaired.replace("'", '"')
        if repaired_quote and repaired_quote not in candidates:
            candidates.append(repaired_quote)
        last_err = None
        for cand in candidates:
            try:
                return json.loads(cand)
            except Exception as e:
                last_err = e
        try:
            obj = ast.literal_eval(repaired if repaired else raw)
            if isinstance(obj, (dict, list)):
                return obj
        except Exception:
            pass
        raise last_err if last_err else ValueError("json_parse_failed")

    @staticmethod
    def _extract_priors_from_text(text: str):
        priors = {}

        pairs = re.findall(
            r'"(?:query|label)"\s*:\s*"([^"]+)"[\s\S]*?"(?:prior|score)"\s*:\s*([0-9]*\.?[0-9]+)',
            text,
            flags=re.IGNORECASE,
        )
        for label, score in pairs:
            key = " ".join(str(label).strip().lower().replace("_", " ").split())
            if key:
                try:
                    priors[key] = max(0.0, min(1.0, float(score)))
                except (TypeError, ValueError):
                    pass
        return priors

    def _normalize_priors_for_gsam(self, priors: dict):
        out = {}
        for raw_label, raw_score in priors.items():
            words = str(raw_label).strip().lower().replace("_", " ").split()
            label = " ".join(words[:3])
            if not label:
                continue
            score = self._clip01(raw_score, default=0.0)
            if score <= 0.0:
                continue
            if label in out:
                out[label] = max(out[label], score)
                continue
            if len(out) >= 12:
                break
            out[label] = score
        return out

    @staticmethod
    def _fuzzy_prior_lookup(label, prior_scores):
        label = str(label).strip().lower()
        if not label or not prior_scores:
            return None, None
        if label in prior_scores:
            return label, prior_scores[label]

        gsam_words = set(label.split())
        best_key, best_overlap = None, 0
        for pk in prior_scores:
            pk_words = set(pk.split())
            overlap = len(gsam_words & pk_words)
            if overlap > best_overlap:
                best_overlap, best_key = overlap, pk
        if best_key and best_overlap >= 1:
            return best_key, prior_scores[best_key]
        return None, None

    @staticmethod
    def _target_fallback_priors():
        name = " ".join(str(TARGET_NAME).strip().lower().replace("_", " ").split())
        hint = str(TARGET_SCENE_HINT).strip().lower()
        queries = {}

        if name:
            queries[name] = 0.90

        all_words = set(re.findall(r"[a-z]{4,}", f"{name} {hint}"))
        stop = {
            "the",
            "and",
            "its",
            "for",
            "with",
            "that",
            "this",
            "from",
            "near",
            "located",
            "around",
            "close",
            "side",
            "other",
            "small",
            "urban",
            "city",
            "signs",
            "story",
            "stories",
            "there",
            "here",
            "they",
            "them",
            "their",
        }
        content_words = sorted(all_words - stop)
        for adj in ["large", "main", "visible", "outdoor"]:
            q = f"{adj} {name}"
            if q not in queries:
                queries[q] = 0.70

        for w in content_words:
            if w not in name and w not in queries:
                queries[w] = 0.45

        for g in [
            "building",
            "fence",
            "wall",
            "gate",
            "sign",
            "door",
            "road",
            "tree",
            "vehicle",
            "window",
            "metal structure",
        ]:
            if g not in queries:
                queries[g] = 0.08
        return queries

    @staticmethod
    def _extract_points_from_text(text: str):
        pts = []
        num = r"[-+]?[0-9]*\.?[0-9]+"
        for blk in re.findall(r"\{[^{}]{0,260}\}", str(text)):
            mx = re.search(rf'"x"\s*:\s*({num})', blk, flags=re.IGNORECASE)
            my = re.search(rf'"y"\s*:\s*({num})', blk, flags=re.IGNORECASE)
            mxy = re.search(
                rf'"x"\s*:\s*({num})\s*,\s*({num})\s*,\s*"(?:score|confidence|attraction)"',
                blk,
                flags=re.IGNORECASE,
            )
            if mx is None and mxy is None:
                continue
            ms = re.search(
                rf'"(?:score|confidence|attraction)"\s*:\s*({num})',
                blk,
                flags=re.IGNORECASE,
            )
            ml = re.search(r'"label"\s*:\s*"([^"]+)"', blk, flags=re.IGNORECASE)
            mk = re.search(r'"kind"\s*:\s*"([^"]+)"', blk, flags=re.IGNORECASE)
            mr = re.search(
                r'"(?:reason|evidence|description)"\s*:\s*"([^"]*)"',
                blk,
                flags=re.IGNORECASE,
            )
            try:
                if my is not None:
                    x = float(mx.group(1))
                    y = float(my.group(1))
                elif mxy is not None:
                    x = float(mxy.group(1))
                    y = float(mxy.group(2))
                else:
                    continue
                score = float(ms.group(1)) if ms else 0.5
            except (TypeError, ValueError):
                continue
            label = ml.group(1).strip().lower() if ml else "target"
            kind = mk.group(1).strip().lower() if mk else ""
            pts.append(
                {
                    "x": x,
                    "y": y,
                    "score": score,
                    "label": label,
                    "kind": kind,
                    "reason": mr.group(1).strip() if mr else "",
                }
            )
        return pts

    @staticmethod
    def _parse_vlm_boxes_simple_format(text: str):
        boxes = []
        for line in str(text).split("\n"):
            line = line.strip().lstrip("*- ").strip()
            m = re.match(
                r"BOX\s*:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*"
                r"([-+]?[0-9]*\.?[0-9]+)\s*,\s*([^,]+?)\s*,\s*(target|possible|context)",
                line,
                flags=re.IGNORECASE,
            )
            if not m:
                continue
            try:
                x1, y1, x2, y2 = (
                    int(m.group(1)),
                    int(m.group(2)),
                    int(m.group(3)),
                    int(m.group(4)),
                )
                score = float(m.group(5))
                label = m.group(6).strip().replace("_", " ")
                kind = m.group(7).strip().lower()
            except (TypeError, ValueError):
                continue

            if not (0 <= x1 < x2 <= 1000 and 0 <= y1 < y2 <= 1000):
                continue
            if x2 - x1 < 8 or y2 - y1 < 8:
                continue
            boxes.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "score": max(0.0, min(1.0, score)),
                    "label": label,
                    "kind": kind,
                    "reason": "",
                }
            )
        return boxes

    @staticmethod
    def _extract_boxes_from_text(text: str):
        boxes = []
        num = r"[-+]?[0-9]*\.?[0-9]+"
        for blk in re.findall(r"\{[^{}]{0,800}\}", str(text)):
            m_multi = re.search(
                r'"x1"\s*:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)', blk
            )
            if m_multi:
                x1, y1, x2, y2 = (int(m_multi.group(i)) for i in range(1, 5))
            else:
                mx1 = re.search(rf'"x1"\s*:\s*({num})', blk, flags=re.IGNORECASE)
                my1 = re.search(rf'"y1"\s*:\s*({num})', blk, flags=re.IGNORECASE)
                mx2 = re.search(rf'"x2"\s*:\s*({num})', blk, flags=re.IGNORECASE)
                my2 = re.search(rf'"y2"\s*:\s*({num})', blk, flags=re.IGNORECASE)
                if not all([mx1, my1, mx2, my2]):
                    continue
                try:
                    x1, y1, x2, y2 = (
                        int(float(mx1.group(1))),
                        int(float(my1.group(1))),
                        int(float(mx2.group(1))),
                        int(float(my2.group(1))),
                    )
                except (TypeError, ValueError):
                    continue

            if not (0 <= x1 < x2 and 0 <= y1 < y2):
                continue
            if x2 > 2000 or y2 > 2000:
                continue
            ms = re.search(
                rf'"(?:score|confidence)"\s*:\s*({num})', blk, flags=re.IGNORECASE
            )
            ml = re.search(r'"label"\s*:\s*"([^"]+)"', blk, flags=re.IGNORECASE)
            mk = re.search(r'"kind"\s*:\s*"([^"]+)"', blk, flags=re.IGNORECASE)
            mr = re.search(
                r'"(?:reason|evidence)"\s*:\s*"([^"]*)"', blk, flags=re.IGNORECASE
            )
            boxes.append(
                {
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                    "score": float(ms.group(1)) if ms else 0.5,
                    "label": ml.group(1).strip().lower() if ml else "target",
                    "kind": mk.group(1).strip().lower() if mk else "",
                    "reason": mr.group(1).strip() if mr else "",
                }
            )
        return boxes

    def _analyze_target_image_priors(self) -> dict:
        ref_images = self._get_vlm_reference_images()
        n_ref = len(ref_images)

        prior_img_for_debug = self._build_prior_image()
        prior_image_file = self._save_prior_artifact(
            "prior_grid.png", prior_img_for_debug
        )

        prompt = (
            f"You are given {n_ref} reference image(s) of ONE target to find.\n"
            f"IMPORTANT: The target is the object at the CENTER of each reference image.\n"
            f"Focus on the central object — it is framed center-frame, not the surroundings.\n"
            f"Study ALL reference images carefully to understand the target.\n\n"
            f"Target: '{TARGET_NAME}' (hint only — trust what you SEE).\n"
            f"Scene: {TARGET_SCENE_HINT}\n\n"
            "List 10-13 SHORT GroundedSAM queries (1-3 words each) describing\n"
            "visible features of the CENTER TARGET:\n"
            "- The target's main body: color, shape, material (e.g. 'green court', 'red roof')\n"
            "- Distinctive parts/markings (e.g. 'white lines', 'metal fence')\n"
            "- Surrounding objects that co-occur (e.g. 'road', 'building', 'overpass')\n\n"
            "Keep queries SHORT (1-3 words). Use concrete visual words, not abstract.\n"
            "SCORE: HIGH(0.75-0.95)=distinctive target, "
            "MID(0.35-0.55)=supporting, LOW(0.05-0.25)=background\n"
            "ALWAYS output at least 10 queries.\n\n"
            "JSON only:\n"
            '{"objects":[{"query":"short phrase","score":float,"reason":"visual evidence"}]}'
        )
        gen_cfg = GenerationConfig(max_new_tokens=256, temperature=0.35)
        raw_text = ""
        try:
            self._vlm_debug("prior_call", extra=f"ref_count={n_ref}")
            raw_text = self._vlm_infer(
                prompt,
                ref_images,
                gen_cfg,
                stage="prior_infer",
                extra={"ref_count": n_ref, "image_file": prior_image_file},
            )
            if not raw_text:
                raise ValueError("empty")
            self._vlm_debug("prior_resp", raw_text=raw_text)
            priors = {}
            prior_reasons = {}
            try:
                data = self._json_load_loose(raw_text)
                objects = data.get("objects", []) if isinstance(data, dict) else []
                for item in objects:
                    label = (
                        str(item.get("query", item.get("label", ""))).strip().lower()
                    )
                    if not label:
                        continue
                    priors[label] = self._clip01(
                        item.get("score", item.get("prior", 0.0))
                    )
                    prior_reasons[label] = str(
                        item.get(
                            "reason", item.get("evidence", item.get("description", ""))
                        )
                    ).strip()
            except Exception as json_err:
                self._vlm_debug("prior_json_repair", extra=str(json_err))
            if not priors:
                priors = self._extract_priors_from_text(raw_text)
                prior_reasons = {}
            if priors:
                priors = self._normalize_priors_for_gsam(priors)
                prior_reasons = {
                    label: prior_reasons.get(label, "") for label in priors
                }
                self._save_prior_artifact(
                    "prior_dialog.json",
                    {
                        "stage": "prior_infer",
                        "image_file": prior_image_file,
                        "ref_count": n_ref,
                        "prompt": prompt,
                        "response": raw_text,
                        "priors": priors,
                        "prior_reasons": prior_reasons,
                    },
                )
                self._vlm_debug("prior_parse", extra=f"priors={len(priors)}")
                print(f"  [VLM] prior classes({len(priors)}):")
                for lbl, sc in sorted(
                    priors.items(), key=lambda kv: kv[1], reverse=True
                ):
                    print(f"    [{sc:.2f}] {lbl}")
                return priors
            raise ValueError("no_valid_priors")
        except Exception as e:
            self._save_prior_artifact(
                "prior_dialog.json",
                {
                    "stage": "prior_infer",
                    "image_file": prior_image_file,
                    "ref_count": n_ref,
                    "prompt": prompt,
                    "response": raw_text,
                    "error": str(e),
                    "priors": {},
                },
            )
            print(f"  [VLM] prior parse failed: {e}, using rich fallback")
        return self._normalize_priors_for_gsam(self._target_fallback_priors())

    @staticmethod
    def _pick_grid_layout(n: int, canvas_w: int, canvas_h: int, gap: int = 4):
        if n <= 0:
            return 1, 1
        best = None
        for cols in range(1, n + 1):
            rows = (n + cols - 1) // cols
            cell_w = (canvas_w - (cols + 1) * gap) // cols
            cell_h = (canvas_h - (rows + 1) * gap) // rows
            if cell_w <= 4 or cell_h <= 4:
                continue
            short_side = min(cell_w, cell_h)
            aspect_penalty = abs(cell_w - cell_h) * 0.25
            score = short_side - aspect_penalty
            if best is None or score > best[2]:
                best = (rows, cols, score)
        if best is None:
            return n, 1
        return best[0], best[1]

    @staticmethod
    def _build_grid_image(
        images, canvas_w: int, canvas_h: int, bg=(220, 220, 220), gap: int = 4
    ) -> Image.Image:
        canvas = Image.new("RGB", (max(1, int(canvas_w)), max(1, int(canvas_h))), bg)
        n = len(images)
        if n == 0:
            return canvas
        rows, cols = ReFAVS._pick_grid_layout(n, canvas_w, canvas_h, gap)
        cell_w = (canvas_w - (cols + 1) * gap) // cols
        cell_h = (canvas_h - (rows + 1) * gap) // rows
        if cell_w <= 0 or cell_h <= 0:
            return canvas
        for i, img in enumerate(images):
            r = i // cols
            c = i % cols
            rgb = img.convert("RGB") if img.mode != "RGB" else img
            s = min(cell_w / max(1, rgb.width), cell_h / max(1, rgb.height))
            w = max(1, int(rgb.width * s))
            h = max(1, int(rgb.height * s))
            resized = rgb.resize((w, h), Image.LANCZOS)
            x = gap + c * (cell_w + gap) + (cell_w - w) // 2
            y = gap + r * (cell_h + gap) + (cell_h - h) // 2
            canvas.paste(resized, (x, y))
        return canvas

    def _build_prior_image(self):
        targets = [t.convert("RGB") for t in self.target_images]
        return self._build_grid_image(targets, canvas_w=CAM_W, canvas_h=CAM_H, gap=6)

    def _get_vlm_reference_images(self):
        refs = [img.convert("RGB") for img in self.target_images]
        if self.target_images_aux:
            refs += [img.convert("RGB") for img in self.target_images_aux]
        return refs

    @staticmethod
    def _overlay_detections_on_image(image: np.ndarray, detections) -> np.ndarray:
        vis = image.copy()
        mask_overlay = np.zeros_like(image, dtype=np.uint8)
        for i, det in enumerate(detections):
            color = _PALETTE[i % len(_PALETTE)]
            bgr = (int(color[2]), int(color[1]), int(color[0]))
            mask = det.get("mask")
            if mask is not None:
                if mask.shape[:2] != image.shape[:2]:
                    mask = cv2.resize(
                        mask.astype(np.uint8),
                        (image.shape[1], image.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    ).astype(bool)
                mask_overlay[mask.astype(bool)] = color
            x1, y1, x2, y2 = [int(v) for v in det.get("bbox", (0, 0, 0, 0))]
            if x2 > x1 and y2 > y1:
                cv2.rectangle(vis, (x1, y1), (x2, y2), bgr, 2)
                label_text = (
                    f"{det.get('label','?')[:14]} {det.get('confidence',0):.2f}"
                )
                (tw, th), _ = cv2.getTextSize(
                    label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1
                )
                cv2.rectangle(
                    vis, (x1, max(y1 - th - 4, 0)), (x1 + tw, max(y1, th + 2)), bgr, -1
                )
                cv2.putText(
                    vis,
                    label_text,
                    (x1, max(y1 - 2, th + 2)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0, 0, 0),
                    1,
                )
        if np.any(mask_overlay):
            vis = cv2.addWeighted(vis, 0.62, mask_overlay, 0.38, 0)
        return vis

    def _set_last_sam_visual(self, image, detections, source):
        if image is None or not detections:
            return
        if str(source).lower() == "vlm":
            overlay = self._overlay_vlm_masks(image, detections)
            info = [
                (
                    str(det.get("raw_label", det.get("label", "?"))),
                    float(det.get("score", 0.0)),
                )
                for det in detections[:3]
            ]
        else:
            overlay = self._overlay_detections_on_image(image, detections)
            info = [
                (str(det.get("label", "?")), float(det.get("confidence", 0.0)))
                for det in detections[:3]
            ]
        overlay = cv2.resize(overlay, (PANEL_W, PANEL_H))
        with self._last_sam_visual_lock:
            self._last_gsam_overlay = overlay
            self._last_sam_source = str(source).upper()
            self._last_sam_detection_count = len(detections)
            self._last_sam_detection_info = info

    def _overlay_vlm_boxes_on_scene(self, scene_img, hits, cam_w, cam_h):
        vis = np.array(scene_img.convert("RGB"))
        scene_w, scene_h = scene_img.size
        scale_x = scene_w / max(1, cam_w)
        scale_y = scene_h / max(1, cam_h)
        for i, hit in enumerate(hits):
            bbox = hit.get("bbox")
            if not bbox:
                continue
            x1 = int(bbox[0] * scale_x)
            y1 = int(bbox[1] * scale_y)
            x2 = int(bbox[2] * scale_x)
            y2 = int(bbox[3] * scale_y)
            vlm_color = VLM_PALETTE[i % len(VLM_PALETTE)]
            bgr = (int(vlm_color[2]), int(vlm_color[1]), int(vlm_color[0]))
            cv2.rectangle(vis, (x1, y1), (x2, y2), bgr, 3)
            label = f"V {str(hit.get('label','?'))[:14]} {hit.get('score',0):.2f}"
            cv2.putText(
                vis,
                label,
                (x1, max(y1 - 6, 14)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                bgr,
                1,
            )
        return Image.fromarray(vis)

    def _build_vlm_pair(self, scene_rgb: np.ndarray):
        scene_img = Image.fromarray(scene_rgb).convert("RGB")
        scene_w, scene_h = scene_img.size
        ref_img = self._build_prior_image()
        ref_w, ref_h = ref_img.size

        pair_h = max(ref_h, scene_h)
        pair = Image.new("RGB", (ref_w + scene_w, pair_h))
        pair.paste(ref_img, (0, (pair_h - ref_h) // 2))
        pair.paste(scene_img, (ref_w, (pair_h - scene_h) // 2))
        return pair, ref_w, scene_w, scene_h

    def _build_orbit_grid(self, orbit_images):
        views = [img.convert("RGB") for img in orbit_images[:ORBIT_FINAL_VIEW_COUNT]]
        n = len(views)
        if n == 0:
            return Image.new("RGB", (CAM_W, CAM_H)), CAM_W, CAM_H

        COLS = 4
        ROWS = 2
        GAP = 6
        LABEL_H = 20

        cell_w = (CAM_W - (COLS + 1) * GAP) // COLS
        cell_h = (CAM_H - (ROWS + 1) * GAP) // ROWS
        if cell_w <= 0 or cell_h <= 0:
            return Image.new("RGB", (CAM_W, CAM_H)), CAM_W, CAM_H

        canvas = Image.new("RGB", (CAM_W, CAM_H), (40, 40, 40))
        try:
            from PIL import ImageDraw, ImageFont

            draw = ImageDraw.Draw(canvas)
            font = None
            for fp in [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            ]:
                if os.path.exists(fp):
                    try:
                        font = ImageFont.truetype(fp, 14)
                    except Exception:
                        pass
                    break
        except ImportError:
            draw = None
            font = None

        for i, img in enumerate(views):
            r = i // COLS
            c = i % COLS

            content_h = cell_h - LABEL_H
            s = min(cell_w / max(1, img.width), content_h / max(1, img.height))
            w = max(1, int(img.width * s))
            h = max(1, int(img.height * s))

            cell_x = GAP + c * (cell_w + GAP)
            cell_y = GAP + r * (cell_h + GAP)

            if draw is not None:
                label_bg_y = cell_y
                draw.rectangle(
                    [cell_x, label_bg_y, cell_x + cell_w, label_bg_y + LABEL_H],
                    fill=(60, 60, 60),
                )
                label_text = f"View {i}"
                if font:
                    draw.text(
                        (cell_x + 4, label_bg_y + 2),
                        label_text,
                        fill=(220, 220, 220),
                        font=font,
                    )
                else:
                    draw.text(
                        (cell_x + 4, label_bg_y + 2),
                        label_text,
                        fill=(220, 220, 220),
                    )

            img_x = cell_x + (cell_w - w) // 2
            img_y = cell_y + LABEL_H + (content_h - h) // 2
            resized = img.resize((w, h), Image.LANCZOS)
            canvas.paste(resized, (img_x, img_y))

        return canvas, CAM_W, CAM_H

    @staticmethod
    def _depth_to_vis(depth_m):
        d = np.asarray(depth_m, dtype=np.float32)
        d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
        d = np.clip(d, 0.0, max(1e-3, float(DEPTH_MAX_M)))
        gray = (255.0 * (1.0 - d / float(DEPTH_MAX_M))).astype(np.uint8)
        return np.stack([gray, gray, gray], axis=-1)

    def _save_hit_overlays(self, img_snap, depth_snap, hits, snap_frame):
        return None

    def _parse_vlm_point_item(self, item, right_w: int, right_h: int, offset_x: int):
        if not isinstance(item, dict):
            return None
        x_raw = item.get("x", item.get("u", item.get("px")))
        y_raw = item.get("y", item.get("v", item.get("py")))
        if x_raw is None or y_raw is None:
            return None
        try:
            px = float(x_raw)
            py = float(y_raw)
        except (TypeError, ValueError):
            return None
        score = self._clip01(
            item.get("score", item.get("confidence", item.get("attraction", 0.5))),
            default=0.5,
        )
        kind = str(item.get("kind", item.get("type", ""))).strip().lower()
        raw_label = (
            str(item.get("label", item.get("category", item.get("name", "target"))))
            .strip()
            .lower()
        )
        raw_label = " ".join(raw_label.split()) if raw_label else "target"
        label = raw_label
        reason = str(
            item.get("reason", item.get("evidence", item.get("description", "")))
        ).strip()

        candidates = []
        seen = set()

        def _add(cx, cy):
            ix, iy = int(round(cx)), int(round(cy))
            if 0 <= ix < right_w and 0 <= iy < right_h and (ix, iy) not in seen:
                seen.add((ix, iy))
                candidates.append((ix, iy))

        if 0.0 <= px <= 1000.0 and 0.0 <= py <= 1000.0:
            _add(px * right_w / 1000.0, py * right_h / 1000.0)

        if offset_x <= px < (offset_x + right_w) and 0.0 <= py < right_h:
            _add(px - offset_x, py)
        else:
            _add(px, py)

        if 0.0 <= px <= 1.0 and 0.0 <= py <= 1.0:
            _add(px * right_w, py * right_h)

        if 0.0 <= px <= 100.0 and 0.0 <= py <= 100.0 and (px > 1.0 or py > 1.0):
            _add(px * right_w / 100.0, py * right_h / 100.0)
        if not candidates:
            return None
        return {
            "candidates": candidates,
            "score": score,
            "label": label,
            "raw_label": raw_label,
            "kind": kind,
            "reason": reason,
        }

    @staticmethod
    def _safe_first_number(val):
        if isinstance(val, (int, float)):
            return float(val)
        if isinstance(val, str):
            parts = str(val).replace(" ", "").split(",")
            for p in parts:
                try:
                    return float(p)
                except ValueError:
                    continue
        raise ValueError(f"无法从 {val!r} 提取数值")

    def _parse_vlm_box_item(self, item, img_w: int, img_h: int):
        if not isinstance(item, dict):
            return None
        try:
            x1 = self._safe_first_number(item.get("x1", item.get("x", 0)))
            y1 = self._safe_first_number(item.get("y1", item.get("y", 0)))
            x2 = self._safe_first_number(item.get("x2", item.get("w", x1 + 100)))
            y2 = self._safe_first_number(item.get("y2", item.get("h", y1 + 100)))
        except (TypeError, ValueError):
            return None

        def _norm(val):
            if 0 <= val <= 1000:
                return val / 1000.0
            if 0 <= val <= 1.0 and (x1 > 1.0 or y1 > 1.0):
                return val
            return val / (img_w if val > 1.0 else 1.0)

        px1 = int(_norm(x1) * img_w)
        py1 = int(_norm(y1) * img_h)
        px2 = int(_norm(x2) * img_w)
        py2 = int(_norm(y2) * img_h)

        px1, px2 = sorted([max(0, min(img_w, px1)), max(0, min(img_w, px2))])
        py1, py2 = sorted([max(0, min(img_h, py1)), max(0, min(img_h, py2))])
        if px2 - px1 < 8 or py2 - py1 < 8:
            return None

        box_w, box_h = px2 - px1, py2 - py1
        if box_w > img_w * 0.95:
            return None
        if box_w > img_w * 0.8 and box_h > img_h * 0.8:
            return None
        score = self._clip01(
            item.get("score", item.get("confidence", 0.5)), default=0.5
        )
        kind = str(item.get("kind", "")).strip().lower()
        raw_label = (
            " ".join(str(item.get("label", "target")).strip().lower().split())
            or "target"
        )
        reason = str(item.get("reason", "")).strip()
        return {
            "bbox_pixel": (px1, py1, px2, py2),
            "score": score,
            "label": raw_label,
            "raw_label": raw_label,
            "kind": kind,
            "reason": reason,
        }

    @staticmethod
    def _is_direct_target_cue_label(label: str):
        text = str(label).strip().lower()
        target = str(TARGET_NAME).strip().lower()
        if target and target in text:
            return True
        ignore = {"with", "main", "near", "from", "target", "object"}
        target_words = [
            w
            for w in re.findall(r"[a-z0-9]+", target)
            if len(w) >= 5 and w not in ignore
        ]
        label_words = set(re.findall(r"[a-z0-9]+", text))
        if target_words and any(w in label_words for w in target_words):
            return True
        return False

    @staticmethod
    def _has_context_label_terms(label: str):
        words = set(re.findall(r"[a-z0-9]+", str(label).lower()))
        context_words = {
            "road",
            "roads",
            "street",
            "streets",
            "car",
            "cars",
            "vehicle",
            "vehicles",
            "building",
            "buildings",
            "fence",
            "fenced",
            "tree",
            "trees",
            "overpass",
            "sidewalk",
            "storefront",
            "storefronts",
            "nearby",
            "beside",
            "around",
            "surrounded",
            "surrounding",
            "adjacent",
            "background",
            "context",
        }
        return bool(words & context_words)

    def _calibrate_vlm_score(self, label: str, raw_score, kind: str = ""):
        score = self._clip01(raw_score, default=0.0)
        kind = str(kind).strip().lower()
        direct = self._is_direct_target_cue_label(label)
        context_like = self._has_context_label_terms(label)

        if kind in {"context", "background", "environment"} or context_like:
            return min(score, 0.54), "context"

        if direct and kind in {"target", "direct", ""}:
            if score >= 0.85:
                return score, "target"
            if score >= 0.55:
                return min(score, 0.84), "possible"

        if kind == "possible" and score >= 0.35:
            return min(score, 0.84), "possible"

        if score >= 0.55:
            return min(score, 0.84), "possible"
        return min(score, 0.54), "context"

    def _vlm_map_attraction(self, score, level):
        score = self._clip01(score, default=0.0)
        level = str(level).strip().lower()
        if level == "target":
            t = (score - 0.85) / max(1e-6, 1.0 - 0.85)
            return self._clip01(0.72 + 0.20 * t)
        if level == "possible":
            t = (score - 0.55) / max(1e-6, 0.84 - 0.55)
            return self._clip01(0.30 + 0.34 * t)
        t = (score - 0.25) / max(1e-6, 0.54 - 0.25)
        return self._clip01(0.12 + 0.20 * t)

    def _vlm_locate_boxes(
        self, img_snap, depth_snap, cam_tf_snap, snap_frame=-1, trigger_reason=""
    ):
        if (
            img_snap is None
            or depth_snap is None
            or cam_tf_snap is None
            or not self.target_images
        ):
            return []

        scene_img = Image.fromarray(img_snap).convert("RGB")
        scene_w, scene_h = scene_img.size
        cam_h, cam_w = img_snap.shape[:2]

        search_image_file = None

        ref_imgs_for_vlm = self._get_vlm_reference_images()
        num_refs = len(ref_imgs_for_vlm)
        search_idx = num_refs + 1

        prompt = (
            f"You are a precise visual object localization system. You are given {num_refs} reference "
            f"image(s) (Image 1 to Image {num_refs}) and 1 search image (Image {search_idx}).\n\n"
            f"REFERENCE IMAGES (Image 1 to Image {num_refs}):\n"
            f"These show the target object. **The target is the object at the CENTER of each "
            f"reference image** — it is framed center-frame in every reference photo.\n"
            f"Study the central object carefully: its appearance, shape, color, texture, scale,\n"
            f"and surrounding context. Ignore objects at the edges of reference images.\n\n"
            f"SEARCH IMAGE (Image {search_idx}):\n"
            f"This is a UAV aerial view. The target could appear at ANY scale — "
            f"close and large if the UAV is nearby, or small and distant if far away. "
            f"Judge purely by visual resemblance to the reference, not by size or distance.\n\n"
            f"TASK: Find the SINGLE most promising region in the SEARCH IMAGE that visually "
            f"resembles the center target from reference images.\n"
            f"Output exactly ONE box — the best candidate, even if you are not fully confident.\n"
            f"Low-confidence candidates are valuable: better to flag a potential target than miss it.\n"
            f"Match by: shape, color scheme, material texture, structural patterns, distinctive markings.\n"
            f"The reference images are the PRIMARY evidence — trust what you SEE, not names.\n\n"
            f"Auxiliary: target named '{TARGET_NAME}', scene: {TARGET_SCENE_HINT}.\n"
            "Visual appearance ALWAYS overrides the name hint.\n\n"
            "RULES:\n"
            "- Output exactly ONE bounding box — the best match in the search image.\n"
            "- Coordinates normalized to [0,1000] on the SEARCH IMAGE only.\n"
            "- x1<x2, y1<y2.\n"
            "- Score range: 0.15-1.0. Score VISUAL SIMILARITY to the reference center target:\n"
            "  · 0.70-1.00 = Strong match: colors, shape, texture and structure clearly resemble the reference.\n"
            "  · 0.40-0.70 = Moderate match: some key features align but with noticeable uncertainty or occlusion.\n"
            "  · 0.15-0.40 = Weak match: only vague resemblance, e.g. a similar color or rough outline.\n"
            "- Even if unsure, still output your best guess — do NOT return NOBOX.\n\n"
            "OUTPUT FORMAT (exactly one line, no JSON braces!):\n"
            "BOX: x1,y1,x2,y2,score,label,kind,reason\n"
            "- x1,y1,x2,y2: integers 0-1000\n"
            "- score: float 0.15-1.0 (score visual similarity, not distance)\n"
            "- label: short phrase (use underscores for spaces, e.g. green_court)\n"
            "- kind: one of [target, possible]\n"
            "  · target = this region clearly resembles the specific reference object\n"
            "  · possible = this region has partial resemblance but significant uncertainty\n"
            "- reason: brief visual evidence (no commas in reason!)\n\n"
            "Example output:\n"
            "BOX: 200,300,450,550,0.85,green_court_with_white_lines,target,matches reference green surface and rectangular court outline\n"
        )

        all_images = ref_imgs_for_vlm + [scene_img]

        gen_cfg = GenerationConfig(max_new_tokens=160, temperature=0.4)
        try:
            self._vlm_debug(
                "box_call",
                extra=f"trigger={trigger_reason}" if trigger_reason else None,
            )
            raw_text = self._vlm_infer(
                prompt,
                all_images,
                gen_cfg,
                stage="box_infer",
                extra={
                    "image_file": search_image_file,
                    "frame": int(snap_frame),
                    "ref_count": num_refs,
                    "trigger_reason": str(trigger_reason),
                },
            )
            if not raw_text:
                return []
            self._vlm_debug("box_resp", raw_text=raw_text)

            raw_boxes = self._parse_vlm_boxes_simple_format(raw_text)
            if raw_boxes:
                self._vlm_debug("box_simple_format", extra=f"parsed={len(raw_boxes)}")
            else:
                json_failed = False
                try:
                    data = self._json_load_loose(raw_text)
                except Exception as json_err:
                    self._vlm_debug("point_json_repair", extra=str(json_err))
                    data = None
                    json_failed = True

                raw_boxes = None
                if isinstance(data, dict):
                    for k in ("boxes", "box", "points", "point", "targets"):
                        if k in data:
                            raw_boxes = data[k]
                            break
                    if raw_boxes is None and any(k in data for k in ("x1", "x2")):
                        raw_boxes = [data]
                elif isinstance(data, list):
                    raw_boxes = data
                if isinstance(raw_boxes, dict):
                    raw_boxes = [raw_boxes]

                def _looks_like_box(d):
                    return isinstance(d, dict) and ("x1" in d or "x2" in d)

                need_fallback = (
                    json_failed
                    or not isinstance(raw_boxes, list)
                    or not raw_boxes
                    or not any(_looks_like_box(b) for b in raw_boxes)
                )
                if need_fallback:
                    fb = self._extract_boxes_from_text(raw_text)
                    if not fb:
                        fb = self._extract_points_from_text(raw_text)
                    if fb:
                        fb = [
                            {
                                "x1": p.get("x", 0) - 30,
                                "y1": p.get("y", 0) - 30,
                                "x2": p.get("x", 0) + 30,
                                "y2": p.get("y", 0) + 30,
                                "score": p.get("score", 0.5),
                                "label": p.get("label", "target"),
                                "kind": p.get("kind", ""),
                                "reason": p.get("reason", ""),
                            }
                            for p in fb
                        ]
                if fb:
                    self._vlm_debug("box_text_fallback", extra=f"recovered={len(fb)}")
                    raw_boxes = fb
            if not isinstance(raw_boxes, list):
                return []

            hits = []
            parsed_count = 0
            for item in raw_boxes[:VLM_MAX_BOXES]:
                parsed = self._parse_vlm_box_item(item, scene_w, scene_h)
                if parsed is None:
                    continue
                parsed_count += 1
                try:
                    bbox_right = parsed["bbox_pixel"]
                    bbox_px = (
                        int(bbox_right[0] * cam_w / scene_w),
                        int(bbox_right[1] * cam_h / scene_h),
                        int(bbox_right[2] * cam_w / scene_w),
                        int(bbox_right[3] * cam_h / scene_h),
                    )
                    score_raw = parsed["score"]
                    score, level = self._calibrate_vlm_score(
                        parsed["raw_label"], score_raw, parsed["kind"]
                    )

                    sam_mask = None
                    sam_mask_bbox = None
                    map_grids = []
                    world_pos = None
                    world_reason = "no_sam"
                    if self._gsam_detector is not None:
                        try:
                            sam_mask, crop_bbox = self._gsam_detector.segment_crop(
                                img_snap, bbox_px
                            )
                            sam_mask_bbox = tuple(int(v) for v in crop_bbox)
                            cx1, cy1, cx2, cy2 = crop_bbox
                            ch, cw = cy2 - cy1, cx2 - cx1
                            if ch > 0 and cw > 0:
                                mask_full = np.zeros((cam_h, cam_w), dtype=bool)
                                mask_full[cy1:cy2, cx1:cx2] = (
                                    cv2.resize(
                                        sam_mask.astype(np.float32),
                                        (cw, ch),
                                        interpolation=cv2.INTER_LINEAR,
                                    )
                                    > 0.5
                                )
                                map_grids = self._mask_to_world_grids(
                                    mask_full, depth_snap, cam_tf_snap
                                )
                                world_reason = (
                                    "sam_mask_cloud" if map_grids else "sam_no_depth"
                                )
                                if not map_grids:
                                    print(
                                        "  [VLM-DBG] SAM mask produced but _mask_to_world_grids returned empty (no valid depth in mask)"
                                    )
                        except Exception as e:
                            print(f"  [VLM-DBG] SAM segment_crop exception: {e}")

                    if not map_grids:
                        cx_rgb = (bbox_px[0] + bbox_px[2]) // 2
                        cy_rgb = (bbox_px[1] + bbox_px[3]) // 2
                        dep_h, dep_w = depth_snap.shape[:2]
                        scale_x = dep_w / max(1, cam_w)
                        scale_y = dep_h / max(1, cam_h)
                        cx = int(np.clip(round(cx_rgb * scale_x), 0, dep_w - 1))
                        cy = int(np.clip(round(cy_rgb * scale_y), 0, dep_h - 1))
                        K = self._build_camera_k(dep_w, dep_h, FOV_DEG)
                        pose = self._transform_to_matrix(cam_tf_snap)
                        d = self._sample_depth_center(depth_snap, cx, cy)

                        if d is None:
                            for dx, dy in [
                                (-4, 0),
                                (4, 0),
                                (0, -4),
                                (0, 4),
                                (-4, -4),
                                (4, -4),
                                (-4, 4),
                                (4, 4),
                                (-8, 0),
                                (8, 0),
                                (0, -8),
                                (0, 8),
                                (-8, -8),
                                (8, -8),
                                (-8, 8),
                                (8, 8),
                            ]:
                                d = self._sample_depth_center(
                                    depth_snap, cx + dx, cy + dy
                                )
                                if d is not None:
                                    break

                        if d is None:
                            bx1 = max(0, int(round(bbox_px[0] * scale_x)))
                            by1 = max(0, int(round(bbox_px[1] * scale_y)))
                            bx2 = min(dep_w - 1, int(round(bbox_px[2] * scale_x)))
                            by2 = min(dep_h - 1, int(round(bbox_px[3] * scale_y)))
                            roi = depth_snap[by1 : by2 + 1, bx1 : bx2 + 1]
                            roi_valid = roi[(roi > 0) & np.isfinite(roi)]
                            if len(roi_valid) > 0:
                                d = float(np.median(roi_valid))
                                print(
                                    f"  [VLM-DBG] bbox median depth={d:.2f}m from {len(roi_valid)} valid pixels"
                                )
                        if d is not None:
                            wx, wy, wz = self._project_depth_to_world_carla(
                                cx, cy, d, K, pose
                            )
                            world_pos = (wx, wy, max(Z_MIN_M, min(Z_MAX_M, wz)))
                            map_grids = self._world_radius_grids(world_pos)

                            world_reason = "center_fallback"
                        else:
                            world_pos = self._ray_ground_intersect(cx, cy, K, pose)
                            if world_pos is not None:
                                map_grids = self._world_radius_grids(world_pos)
                                world_reason = "ground_estimate"
                            else:
                                world_reason = "no_depth"
                        print(
                            f"  [VLM-DBG] bbox_rgb=({bbox_px[0]},{bbox_px[1]})-({bbox_px[2]},{bbox_px[3]}) "
                            f"center_depth=({cx},{cy}) depth={d} world_pos={world_pos} reason={world_reason}"
                        )

                    if not map_grids and world_pos is None:
                        hit = {
                            "bbox": bbox_px,
                            "mask": sam_mask,
                            "mask_bbox": sam_mask_bbox,
                            "score_raw": score_raw,
                            "score": score,
                            "label": self._vlm_label_text(parsed["label"]),
                            "raw_label": parsed["raw_label"],
                            "kind": parsed.get("kind", ""),
                            "level": level,
                            "reason": parsed.get("reason", ""),
                            "is_direct": level == "target",
                            "world_pos": None,
                            "map_grids": [],
                            "world_reason": world_reason,
                        }
                        hits.append(hit)
                        continue

                    if world_pos is None and map_grids:
                        pts = np.array(
                            [self._grid_to_world(*g) for g in map_grids],
                            dtype=np.float64,
                        )
                        if len(pts) > 0:
                            m = np.mean(pts, axis=0)
                            world_pos = (float(m[0]), float(m[1]), float(m[2]))
                    hit = {
                        "bbox": bbox_px,
                        "mask": sam_mask,
                        "mask_bbox": sam_mask_bbox,
                        "score_raw": score_raw,
                        "score": score,
                        "label": self._vlm_label_text(parsed["label"]),
                        "raw_label": parsed["raw_label"],
                        "kind": parsed.get("kind", ""),
                        "level": level,
                        "reason": parsed.get("reason", ""),
                        "is_direct": level == "target",
                        "world_pos": world_pos,
                        "map_grids": map_grids,
                        "world_reason": world_reason,
                    }
                    hits.append(hit)
                except Exception as e:
                    print(f"  [VLM-DBG] item processing exception: {e}")
                    import traceback

                    traceback.print_exc()
                    continue

            hits.sort(key=lambda h: h["score"], reverse=True)
            if hits:
                self._save_vlm_search_artifact(
                    f"hits_{self.vlm_call_count:03d}_frame_{int(snap_frame):06d}.json",
                    {
                        "stage": "box_infer",
                        "frame": int(snap_frame),
                        "hit_count": len(hits),
                        "hits": [
                            {
                                "bbox": list(h["bbox"]),
                                "score": h["score"],
                                "label": h["label"],
                                "level": h["level"],
                                "world_pos": list(h["world_pos"])
                                if h.get("world_pos")
                                else None,
                                "world_reason": h["world_reason"],
                                "grid_count": len(h.get("map_grids") or []),
                            }
                            for h in hits
                        ],
                    },
                )
            self._vlm_debug(
                "box_parse",
                extra=f"frame={snap_frame} parsed={parsed_count} kept={len(hits)}",
            )
            return hits
        except Exception as e:
            self._vlm_debug("box_error", extra=str(e))
            print(f"  [VLM] 框定位失败: {e}")
            return []

    def _update_cognitive_from_gsam(self, detections):
        self.last_gsam_attraction_scores = {}
        written = 0
        sem_written = 0
        fallback_used = 0
        skipped_wrong = 0
        skipped_oob = 0
        breakdown = []
        for det in detections:
            label = str(det.get("label", "")).strip().lower()
            prior_raw = self.initial_attraction_scores.get(label, None)
            if prior_raw is None:
                matched_key, matched_score = self._fuzzy_prior_lookup(
                    label, self.initial_attraction_scores
                )
                if matched_key is not None:
                    prior = self._clip01(matched_score)
                else:
                    prior = float(GSAM_PRIOR_FALLBACK)
                    fallback_used += 1
            else:
                prior = self._clip01(prior_raw)
            conf = self._clip01(det.get("confidence", 0.0))

            final_attr = self._clip01(prior * conf * GSAM_ATTR_GAIN)
            det["prior_attraction"] = prior
            det["attraction"] = final_attr
            old = self.last_gsam_attraction_scores.get(label, 0.0)
            self.last_gsam_attraction_scores[label] = max(old, final_attr)
            breakdown.append((label[:14], prior, conf, GSAM_ATTR_GAIN, final_attr))
            grids = det.get("map_grids") or []
            if not grids:
                skipped_oob += 1
                continue
            if all(self._is_attraction_grid_blocked(g) for g in grids):
                skipped_wrong += 1
                continue
            written += self._write_gsam_cognitive_grids(grids, final_attr)

            gsam_sem_label = f"gsam:{label}" if label else "gsam:obj"
            sem_written += self._write_semantic_grids(grids, gsam_sem_label, conf)

        if detections:
            calc_msg = ", ".join(
                f"{lb}: p={pr:.2f}*c={cf:.2f}*g={gn:.2f}->{fn:.2f}"
                for lb, pr, cf, gn, fn in breakdown[:5]
            )
            print(
                f"[CYCLE][GSAM-WRITE] det={len(detections)} cog={written} sem={sem_written} "
                f"fallback={fallback_used} wrong={skipped_wrong} oob={skipped_oob} | {calc_msg}"
            )
        return written

    def _consume_vlm_hits(self):
        if not self.vlm_region_hits:
            if time.time() - self.current_vlm_boxes_time > VLM_BOX_HOLD_S:
                self.current_vlm_boxes = []
            return
        hits = list(self.vlm_region_hits)
        self.vlm_region_hits = []
        self.current_vlm_boxes = hits
        self.current_vlm_boxes_time = time.time()
        best = None
        final_candidates = []
        cog_written = 0
        sem_written = 0
        for hit in hits:
            world_pos = hit.get("world_pos")
            map_grids = hit.get("map_grids") or []
            if world_pos is None and not map_grids:
                continue
            score = self._clip01(hit.get("score", 0.5))
            level = str(hit.get("level", "context")).strip().lower()
            is_direct = level == "target"

            map_score = self._clip01(score * VLM_ATTR_GAIN)
            if not map_grids and world_pos is not None:
                map_grids = self._world_radius_grids(world_pos)
            if not map_grids:
                continue
            cog_written += self._write_cognitive_grids(
                map_grids, map_score, source="vlm", fusion_mode="cumulative"
            )
            vlm_label = self._vlm_label_text(hit.get("label", "target"))
            sem_written += self._write_semantic_grids(map_grids, vlm_label, map_score)
            if world_pos is not None and (
                best is None
                or (is_direct and not best[3])
                or (is_direct == best[3] and score > best[0])
            ):
                best = (score, world_pos, vlm_label, is_direct)
            if score >= VLM_FINAL_SCORE_THR and world_pos is not None:
                final_candidates.append((score, world_pos, vlm_label, level, map_grids))
        if hits:
            print(
                f"[CYCLE][VLM-WRITE] hits={len(hits)} cog={cog_written} sem={sem_written} "
                f"strong_candidates={len(final_candidates)}"
            )
        if self.auto_mode:
            if best is not None:
                if best[3] and best[0] >= VLM_CONFIRM_SCORE_THR:
                    self._confirmed_target_pos = best[1]
                    self._confirm_lock_target = best[1]
                    self._confirm_lock_steps = VLM_CONFIRM_LOCK_STEPS
                    self._confirm_lock_score = best[0]
                elif self._confirm_lock_steps > 0 and best[0] < (
                    VLM_CONFIRM_SCORE_THR - VLM_CONFIRM_DROP_DELTA
                ):
                    self._confirm_lock_steps = max(0, self._confirm_lock_steps - 2)
            for score, pos, label, level, map_grids in final_candidates:
                _ = pos, map_grids
                print(
                    f"[VLM] 强定位候选: {label} "
                    f"level={level} score={score:.2f} "
                    f"(>= {VLM_FINAL_SCORE_THR:.2f}); 等待环视最终VLM判定"
                )

    def _vlm_verify_range_mask(self, idx, centers=None):
        if not self._vlm_verify_samples:
            return np.array([], dtype=bool)
        if centers is None:
            centers = np.array(
                [s["pos"] for s in self._vlm_verify_samples], dtype=np.float64
            )
        ref = self._vlm_verify_samples[idx]
        ref_grids = set(ref.get("grids") or ())
        mask = []
        for j, sample in enumerate(self._vlm_verify_samples):
            grids = set(sample.get("grids") or ())
            overlap = bool(ref_grids and grids and (ref_grids & grids))
            dxy = float(
                np.hypot(
                    centers[j, 0] - centers[idx, 0], centers[j, 1] - centers[idx, 1]
                )
            )
            mask.append(overlap or dxy <= VLM_CONFIRM_RANGE_RADIUS_M)
        return np.array(mask, dtype=bool)

    def _vlm_verify_center_from_mask(self, mask, scores):
        samples = [s for s, keep in zip(self._vlm_verify_samples, mask) if keep]
        grids = set()
        for sample in samples:
            grids.update(sample.get("grids") or ())
        if grids:
            pts = np.array([self._grid_to_world(*g) for g in grids], dtype=np.float64)
            return tuple(float(v) for v in np.mean(pts, axis=0))
        pts = np.array([s["pos"] for s in samples], dtype=np.float64)
        ws = scores[mask]
        center = np.average(pts, axis=0, weights=ws)
        return float(center[0]), float(center[1]), float(center[2])

    def _vlm_verify_progress(self):
        if not self._vlm_verify_samples:
            return {
                "total": 0,
                "best_count": 0,
                "need": int(VLM_VERIFY_MIN_HITS),
                "radius": float(VLM_CONFIRM_RANGE_RADIUS_M),
                "spread": None,
                "center": None,
                "mean_score": 0.0,
            }

        pts = np.array([s["pos"] for s in self._vlm_verify_samples], dtype=np.float64)
        scores = np.array(
            [max(1e-6, s["score"]) for s in self._vlm_verify_samples], dtype=np.float64
        )
        best_mask = None
        best_count = 0
        best_mean_score = -1.0
        for idx in range(len(pts)):
            mask = self._vlm_verify_range_mask(idx, pts)
            cnt = int(np.sum(mask))
            mean_sc = float(np.mean(scores[mask])) if cnt > 0 else 0.0
            if cnt > best_count or (cnt == best_count and mean_sc > best_mean_score):
                best_count = cnt
                best_mean_score = mean_sc
                best_mask = mask

        center = None
        spread = None
        if best_mask is not None and best_count > 0:
            center = self._vlm_verify_center_from_mask(best_mask, scores)
            in_pts = pts[best_mask]
            spread = float(
                np.max(
                    np.sqrt(
                        (in_pts[:, 0] - center[0]) ** 2
                        + (in_pts[:, 1] - center[1]) ** 2
                    )
                )
            )

        return {
            "total": int(len(self._vlm_verify_samples)),
            "best_count": int(best_count),
            "need": int(VLM_VERIFY_MIN_HITS),
            "radius": float(VLM_CONFIRM_RANGE_RADIUS_M),
            "spread": spread,
            "center": center,
            "mean_score": max(0.0, float(best_mean_score)),
        }

    def _update_vlm_verify_buffer(self, score, world_pos, map_grids=None):
        if world_pos is None:
            return None

        self._vlm_verify_samples.append(
            {
                "score": self._clip01(score, default=0.0),
                "pos": world_pos,
                "grids": list(map_grids or ()),
            }
        )
        if len(self._vlm_verify_samples) < VLM_VERIFY_MIN_HITS:
            self._vlm_verify_anchor = self._vlm_verify_samples[-1]["pos"]
            return None

        pts = np.array([s["pos"] for s in self._vlm_verify_samples], dtype=np.float64)
        ws = np.array(
            [max(1e-6, s["score"]) for s in self._vlm_verify_samples], dtype=np.float64
        )

        best_mask = None
        best_count = 0
        best_mean_score = -1.0
        for idx in range(len(pts)):
            mask = self._vlm_verify_range_mask(idx, pts)
            cnt = int(np.sum(mask))
            if cnt <= 0:
                continue
            mean_sc = float(np.mean(ws[mask]))
            if cnt > best_count or (cnt == best_count and mean_sc > best_mean_score):
                best_count = cnt
                best_mean_score = mean_sc
                best_mask = mask

        if best_mask is None or best_count < VLM_VERIFY_MIN_HITS:
            self._vlm_verify_anchor = self._vlm_verify_samples[-1]["pos"]
            return None

        inlier_mask = best_mask
        inlier_count = best_count
        in_pts = pts[inlier_mask]
        in_ws = ws[inlier_mask]
        in_center = self._vlm_verify_center_from_mask(inlier_mask, ws)
        self._vlm_verify_anchor = in_center
        in_spread = float(
            np.max(
                np.sqrt(
                    (in_pts[:, 0] - in_center[0]) ** 2
                    + (in_pts[:, 1] - in_center[1]) ** 2
                )
            )
        )
        in_score = float(
            np.average(
                np.array([s["score"] for s in self._vlm_verify_samples])[inlier_mask],
                weights=in_ws,
            )
        )
        grids = set()
        for sample, keep in zip(self._vlm_verify_samples, inlier_mask):
            if keep:
                grids.update(sample.get("grids") or ())
        return in_center, inlier_count, in_spread, in_score, list(grids)

    def _update_final_target_from_vlm(self, score, world_pos, map_grids=None):
        if score < VLM_FINAL_SCORE_THR or world_pos is None:
            return
        candidate_grid = self._world_to_grid(*world_pos)
        if self._is_attraction_grid_blocked(candidate_grid):
            print(f"[VLM] 忽略 orbit_final 已否定区域内的最终候选: grid={candidate_grid}")
            return
        verify = self._update_vlm_verify_buffer(score, world_pos, map_grids)
        if verify is None:
            progress = self._vlm_verify_progress()
            center = progress["center"]
            center_msg = ""
            if center is not None:
                center_msg = (
                    f" center=({center[0]:.1f},{center[1]:.1f},{center[2]:.1f})"
                )
            spread = progress["spread"]
            spread_msg = "n/a" if spread is None else f"{spread:.1f}m"
            print(
                f"[VLM] 验证中: score={score:.2f} "
                f"total={progress['total']} best_inliers={progress['best_count']}/{progress['need']} "
                f"radius={progress['radius']:.1f}m spread={spread_msg}{center_msg}"
            )
            return
        center_pos, inlier_count, spread, fused_score, fused_grids = verify
        fx, fy, fz = self._clamp_target_in_bounds(center_pos)
        self._vlm_final_target = (fx, fy, fz)
        self._confirmed_target_pos = self._vlm_final_target
        if fused_grids:
            self._write_cognitive_grids(
                fused_grids,
                self._clip01(fused_score, default=VLM_FINAL_SCORE_THR),
                source="final",
            )
        else:
            grid = self._world_to_grid(fx, fy, fz)
            if self._is_grid_in_bounds(grid):
                cog = self.cognitive_map.data.setdefault(grid, {"attraction": 0.0})
                cog["attraction"] = self._clip01(
                    fused_score, default=VLM_FINAL_SCORE_THR
                )
        print(
            f"[VLM] 最终确认范围: score={fused_score:.2f} ranges={inlier_count} "
            f"spread={spread:.1f}m pos=({fx:.1f},{fy:.1f},{fz:.1f})"
        )

    def _print_search_progress(
        self, uav_pos, exploit_target, exploit_score, explore_target, explore_reward
    ):
        now = time.time()
        status_changed = self.auto_status != self._last_progress_status
        if (not status_changed) and (now - self._last_progress_print_time) < 5.0:
            return
        self._last_progress_print_time = now
        self._last_progress_status = self.auto_status

        def _dist_xy(pos):
            if pos is None:
                return None
            return float(np.hypot(uav_pos[0] - pos[0], uav_pos[1] - pos[1]))

        orbit_msg = (
            f"orbit={len(self._orbit_view_images)}/{ORBIT_FINAL_VIEW_COUNT}"
            if (self._orbit_active or self._orbit_final_pending)
            else "orbit=idle"
        )
        e_dist = _dist_xy(exploit_target)
        x_dist = _dist_xy(explore_target)
        e_msg = (
            "none" if exploit_target is None else f"{exploit_score:.2f}/{e_dist:.1f}m"
        )
        x_msg = (
            "none" if explore_target is None else f"{explore_reward:.2f}/{x_dist:.1f}m"
        )
        print(
            f"[AUTO][PROGRESS] status={self.auto_status} vlm={self.vlm_call_count}/{VLM_CALL_LIMIT} "
            f"{orbit_msg} exploit={e_msg} explore={x_msg}"
        )

    def _candidate_cluster_radius_m(self):
        try:
            return max(1.0, float(CANDIDATE_CLUSTER_RADIUS_M))
        except (TypeError, ValueError):
            return 15.0

    def _get_high_attraction_clusters(self):
        thr = float(CANDIDATE_CLUSTER_ATTR_THR)
        high_cells = {}
        for grid, cell in self.cognitive_map.data.items():
            if self._is_attraction_grid_blocked(grid):
                continue
            attraction = self._clip01(cell.get("attraction", 0.0))
            if attraction >= thr:
                high_cells[grid] = attraction
        if not high_cells:
            return []

        clusters = []
        unvisited = set(high_cells.keys())
        while unvisited:
            seed = unvisited.pop()
            queue = deque([seed])
            cluster = [seed]
            while queue:
                gi, gj, gk = queue.popleft()
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        for dk in (-1, 0, 1):
                            if di == 0 and dj == 0 and dk == 0:
                                continue
                            ng = (gi + di, gj + dj, gk + dk)
                            if ng in unvisited:
                                unvisited.remove(ng)
                                queue.append(ng)
                                cluster.append(ng)

            weights = np.array(
                [max(high_cells[g], 1e-3) for g in cluster], dtype=np.float64
            )
            if weights.size == 0:
                continue
            sum_w = float(np.sum(weights))
            cx = cy = cz = 0.0
            for g, w in zip(cluster, weights):
                wx, wy, wz = self._grid_to_world(*g)
                cx += float(w) * wx / sum_w
                cy += float(w) * wy / sum_w
                cz += float(w) * wz / sum_w
            vlm_cells = sum(
                1
                for g in cluster
                if str(self.semantic_map.data.get(g, {}).get("label", "")).startswith(
                    VLM_LABEL_PREFIX
                )
            )
            clusters.append(
                {
                    "center": self._clamp_target_in_bounds((cx, cy, cz)),
                    "score": float(np.max(weights)),
                    "mean_score": float(np.mean(weights)),
                    "size": int(len(cluster)),
                    "vlm_cells": int(vlm_cells),
                    "cells": list(cluster),
                    "anchor": cluster[int(np.argmax(weights))],
                }
            )
        clusters.sort(
            key=lambda item: (item["score"], item["mean_score"], item["size"]),
            reverse=True,
        )
        return clusters

    def _try_confirm_from_high_attraction_clusters(self):
        if (
            not CANDIDATE_CLUSTER_CONFIRM_ENABLE
            or self._vlm_final_target is not None
            or self._orbit_active
            or self._orbit_final_pending
        ):
            return None
        now = time.time()
        all_clusters = self._get_high_attraction_clusters()
        strong = next(
            (
                item
                for item in all_clusters
                if float(item["score"]) >= CANDIDATE_SINGLE_ATTR_THR
                and not self._is_orbit_anchor_on_cooldown(item.get("anchor"), now)
            ),
            None,
        )
        if strong is not None:
            fx, fy, fz = self._clamp_target_in_bounds(strong["center"])
            score = self._clip01(float(strong["score"]), default=0.0)
            self._latest_exploit_anchor_grid = strong.get("anchor")
            self._last_exploit_score = score
            self._candidate_cluster_confirm_info = {
                "count": 1,
                "cell_count": int(strong["size"]),
                "vlm_cell_count": int(strong.get("vlm_cells", 0)),
                "radius_m": 0.0,
                "attr_thr": float(CANDIDATE_SINGLE_ATTR_THR),
                "mean_score": float(strong.get("mean_score", score)),
                "max_score": score,
                "pos": [fx, fy, fz],
                "direct_single": True,
                "verified_by_orbit_vlm": None,
            }
            print(
                f"[CANDIDATE] 超高吸引力单点直接触发环视: "
                f"score={score:.2f} cells={int(strong['size'])} pos=({fx:.1f},{fy:.1f},{fz:.1f})"
            )
            return (fx, fy, fz)
        min_count = max(1, int(CANDIDATE_CLUSTER_MIN_COUNT))
        min_size = max(1, int(CANDIDATE_CLUSTER_LARGE_SIZE))
        min_vlm_cells = max(1, int(CANDIDATE_CLUSTER_MIN_VLM_CELLS))
        min_mean_score = float(CANDIDATE_CLUSTER_MIN_MEAN_SCORE)
        clusters = [
            item
            for item in all_clusters
            if int(item["size"]) >= min_size
            and int(item.get("vlm_cells", 0)) >= min_vlm_cells
            and float(item["mean_score"]) >= min_mean_score
            and not self._is_orbit_anchor_on_cooldown(item.get("anchor"), now)
        ]
        if len(clusters) < min_count:
            return None

        radius = self._candidate_cluster_radius_m()
        best_group = None
        best_key = None
        for cluster in clusters:
            cx, cy, _ = cluster["center"]
            group = [
                item
                for item in clusters
                if float(np.hypot(item["center"][0] - cx, item["center"][1] - cy))
                <= radius
            ]
            if len(group) < min_count:
                continue
            scores = [float(item["score"]) for item in group]
            total_cells = sum(int(item["size"]) for item in group)
            total_vlm_cells = sum(int(item.get("vlm_cells", 0)) for item in group)
            if (
                total_cells < min_count * min_size
                or total_vlm_cells < min_count * min_vlm_cells
            ):
                continue
            key = (
                len(group),
                total_vlm_cells,
                total_cells,
                float(np.mean(scores)),
                float(np.max(scores)),
            )
            if best_key is None or key > best_key:
                best_key = key
                best_group = group
        if best_group is None:
            return None

        weights = np.array(
            [max(float(item["score"]), 1e-3) for item in best_group], dtype=np.float64
        )
        centers = np.array([item["center"] for item in best_group], dtype=np.float64)
        center = np.average(centers, axis=0, weights=weights)
        fx, fy, fz = self._clamp_target_in_bounds(
            (float(center[0]), float(center[1]), float(center[2]))
        )
        candidate_pos = (fx, fy, fz)
        anchor_item = max(best_group, key=lambda item: float(item["score"]))
        self._latest_exploit_anchor_grid = anchor_item.get("anchor")
        self._last_exploit_score = self._clip01(float(best_key[4]), default=0.0)
        self._candidate_cluster_confirm_info = {
            "count": int(len(best_group)),
            "cell_count": int(sum(int(item["size"]) for item in best_group)),
            "vlm_cell_count": int(
                sum(int(item.get("vlm_cells", 0)) for item in best_group)
            ),
            "radius_m": float(radius),
            "attr_thr": float(CANDIDATE_CLUSTER_ATTR_THR),
            "mean_score": float(np.mean([item["score"] for item in best_group])),
            "max_score": float(best_key[4]),
            "pos": [fx, fy, fz],
            "verified_by_orbit_vlm": None,
        }
        print(
            f"[CANDIDATE] 高吸引力簇触发环视验证: count={len(best_group)} "
            f"cells={self._candidate_cluster_confirm_info['cell_count']} "
            f"vlm_cells={self._candidate_cluster_confirm_info['vlm_cell_count']} "
            f"radius={radius:.1f}m thr={CANDIDATE_CLUSTER_ATTR_THR:.2f} "
            f"pos=({fx:.1f},{fy:.1f},{fz:.1f})"
        )
        return candidate_pos

    def _best_visual_result_pos(self, uav_pos):
        candidates = []

        def add(pos, score, reason):
            if pos is not None:
                clamped = self._clamp_target_in_bounds(pos)
                if self._is_attraction_grid_blocked(self._world_to_grid(*clamped)):
                    return
                candidates.append((float(score), clamped, reason))

        add(self._vlm_final_target, 1.00, "vlm_final")
        add(self._candidate_cluster_confirmed_pos, 0.95, "candidate_confirmed")
        info = self._candidate_cluster_confirm_info or {}
        if info.get("pos"):
            add(
                info["pos"],
                info.get("max_score", info.get("mean_score", 0.80)),
                "candidate_cluster",
            )
        add(self._confirmed_target_pos, 0.85, "confirmed_target")
        add(self._confirm_lock_target, self._confirm_lock_score, "confirm_lock")
        add(self._exploit_lock_target, self._exploit_lock_score, "exploit_lock")
        add(self._last_exploit_target, self._last_exploit_score, "last_exploit")
        add(
            getattr(self, "_fs_target", None),
            getattr(self, "_fs_last_conf", 0.50),
            "airhunt_last_waypoint",
        )
        add(getattr(self, "_stmr_last_target", None), 0.45, "stmr_last_goal")
        add(getattr(self, "_prp_last_target", None), 0.55, "prp_last_goal")
        add(self._last_planned_target, 0.25, "last_planned_target")
        if self.cognitive_map is not None:
            best = None
            for grid, cell in self.cognitive_map.data.items():
                if self._is_attraction_grid_blocked(grid):
                    continue
                score = self._clip01(cell.get("attraction", 0.0), default=0.0)
                if best is None or score > best[0]:
                    best = (score, self._grid_to_world(*grid))
            if best is not None:
                add(best[1], best[0], "best_attraction_cell")
        if not candidates:
            return self._clamp_target_in_bounds(uav_pos), "uav_current"
        candidates.sort(key=lambda x: x[0], reverse=True)
        return candidates[0][1], candidates[0][2]

    def _save_final_maps(self):
        if self._maps_saved or self._run_log_dir is None:
            return
        self._maps_saved = True
        import json as _json

        for name, obj in [
            ("cognitive", self.cognitive_map),
            ("semantic", self.semantic_map),
            ("uncertainty", self.uncertainty_map),
        ]:
            if obj is None or not obj.data:
                continue
            try:
                serialized = {}
                for k, v in obj.data.items():
                    serialized[str(k)] = (
                        v if not isinstance(v, (defaultdict,)) else dict(v)
                    )
                path = self._run_log_dir / f"final_{name}_map.json"
                with open(path, "w", encoding="utf-8") as f:
                    _json.dump(serialized, f, ensure_ascii=False, indent=2, default=str)
                print(f"[SAVE] {path}")
            except Exception as e:
                print(f"[SAVE] {name}_map 保存失败: {e}")

    def _force_finish_with_best_visual(self, uav_pos, reason):
        result_pos, source = self._best_visual_result_pos(uav_pos)
        self._search_result_pos = result_pos
        self.target_found = True
        self.found_time = time.time()
        self.search_fail_reason = f"{reason}:{source}"
        self._finish_mission_clock()
        self._stop_perception()
        self._save_final_maps()
        print(
            f"[AUTO] 达到上限，使用当前最佳视觉位置结束: reason={reason} source={source} "
            f"pos=({result_pos[0]:.1f},{result_pos[1]:.1f},{result_pos[2]:.1f})"
        )
        return True

    def _stop_perception(self):
        if self._perception_stopped:
            return
        self._perception_stopped = True
        self._orbit_active = False
        self._orbit_anchor_key = None
        self._orbit_wp_start_ts = 0.0
        self._orbit_timeout_count = 0
        self._reset_orbit_final_state()
        self._initial_scan_active = False
        self._initial_scan_waiting_vlm = False
        self._initial_scan_reached_frame = None
        self._vlm_status = "IDLE"
        self._wait_vlm_queue(timeout=30.0)
        self.vlm_region_hits = []
        self.current_vlm_boxes = []
        self._vlm_verify_samples.clear()
        self._vlm_verify_anchor = None
        self._confirm_lock_target = None
        self._confirm_lock_steps = 0
        self._vlm_capture_pending = False
        self._vlm_capture_snapshot = None
        self._vlm_last_trigger_pos = None
        self._vlm_last_trigger_yaw = None
        self._vlm_last_trigger_reason = ""
        self._vlm_motion_ready_pending = False
        self._vlm_motion_pending_reason = ""
        self.last_gsam_attraction_scores = {}
        print("[PERCEPTION] 目标已找到，已停止GSAM/VLM感知")

    def _wait_vlm_thread(self, timeout=30.0):
        self._wait_vlm_queue(timeout=timeout)

    def _print_cycle_perception(self, gsam_snap, vlm_hits):
        if gsam_snap:
            y_msg = ", ".join(
                f"{d['label']} c{d['confidence']:.2f} a{d['attraction']:.2f}"
                for d in gsam_snap[:6]
            )
            print(f"[CYCLE][GSAM] n={len(gsam_snap)} | {y_msg}")
        else:
            print("[CYCLE][GSAM] n=0")
        if vlm_hits:
            v_msg = ", ".join(
                f"{h.get('label', 'target')} {str(h.get('level', 'context'))[:3]} "
                f"s{h['score']:.2f} bbox={h.get('bbox', '?')} w={h.get('world_reason', 'ok')}"
                for h in vlm_hits[:4]
            )
            print(f"[CYCLE][VLM ] n={len(vlm_hits)} | {v_msg}")
        else:
            print("[CYCLE][VLM ] n=0")

    def _get_exploit_target(self):
        now = time.time()

        if self._exploit_anchor_blocklist:
            self._exploit_anchor_blocklist = {
                k: ts for k, ts in self._exploit_anchor_blocklist.items() if ts > now
            }

        high_cells = {}
        for grid, cell in self.cognitive_map.data.items():
            if self._is_attraction_grid_blocked(grid):
                continue
            attraction = self._clip01(cell.get("attraction", 0.0))
            if attraction < EXPLOIT_CLUSTER_THR:
                continue
            high_cells[grid] = attraction

        if not high_cells:
            self._latest_exploit_anchor_grid = None
            return None, 0.0, 1.0

        unvisited = set(high_cells.keys())
        best_target = None
        best_score = -1.0
        best_anchor = None
        best_u_avg = 1.0

        while unvisited:
            seed = unvisited.pop()
            queue = deque([seed])
            cluster = [seed]
            while queue:
                gi, gj, gk = queue.popleft()
                for di in (-1, 0, 1):
                    for dj in (-1, 0, 1):
                        for dk in (-1, 0, 1):
                            if di == 0 and dj == 0 and dk == 0:
                                continue
                            ng = (gi + di, gj + dj, gk + dk)
                            if ng in unvisited:
                                unvisited.remove(ng)
                                queue.append(ng)
                                cluster.append(ng)

            a_vals = np.array([high_cells[g] for g in cluster], dtype=np.float32)
            if a_vals.size == 0:
                continue
            u_vals = np.array(
                [self._get_uncertainty(g) for g in cluster], dtype=np.float32
            )
            uncertainty_support = np.power(np.clip(u_vals, 0.0, 1.0), EXPLOIT_UNC_POWER)
            effective_a_vals = a_vals * uncertainty_support
            max_a = float(np.max(effective_a_vals))
            mean_a = float(np.mean(effective_a_vals))
            cluster_score = EXPLOIT_CLUSTER_W1 * max_a + EXPLOIT_CLUSTER_W2 * mean_a
            if cluster_score < EXPLOIT_MIN_EFFECTIVE_SCORE:
                continue

            sum_w = float(np.sum(effective_a_vals))
            if sum_w <= 1e-6:
                continue
            cx = cy = cz = 0.0
            for g, w in zip(cluster, effective_a_vals):
                gx, gy, gz = self._grid_to_world(*g)
                ww = float(w)
                cx += ww * gx / sum_w
                cy += ww * gy / sum_w
                cz += ww * gz / sum_w
            anchor_idx = int(np.argmax(effective_a_vals))
            anchor_grid = cluster[anchor_idx]

            if self._is_exploit_anchor_blocked(anchor_grid, now):
                continue

            if cluster_score > best_score:
                best_score = cluster_score
                best_target = (cx, cy, cz)
                best_anchor = anchor_grid
                best_u_avg = float(np.mean(u_vals))

        self._latest_exploit_anchor_grid = best_anchor
        if best_target is None:
            return None, 0.0, 1.0
        return (
            self._clamp_target_in_bounds(best_target),
            self._clip01(best_score),
            self._clip01(best_u_avg),
        )

    def _compute_exploration_reward(self, candidate_pos):
        if not self._is_flight_pos_in_bounds(candidate_pos):
            return -1e9, 0
        center_grid = self._world_to_grid(*candidate_pos)
        if not self._is_grid_in_bounds(center_grid):
            return -1e9, 0
        max_offset = int(UNCERTAINTY_VIEW_RANGE / self.grid_res_xy) + 1
        reward = 0.0
        valid_count = 0
        for di in range(-max_offset, max_offset + 1):
            for dj in range(-max_offset, max_offset + 1):
                cell = (center_grid[0] + di, center_grid[1] + dj)
                if not self._is_uncertainty_key_in_bounds(cell):
                    continue
                cx, cy_, _ = self._uncertainty_key_to_world(cell)
                dist = float(np.hypot(cx - candidate_pos[0], cy_ - candidate_pos[1]))
                if dist > UNCERTAINTY_VIEW_RANGE:
                    continue
                if dist < EXPLORE_GAIN_MIN_DIST_M:
                    continue
                old_u = self._get_uncertainty(cell)
                new_u = self._predict_uncertainty_after_observation(old_u)
                reward += old_u - new_u
                valid_count += 1
        if valid_count <= 0:
            return 0.0, 0
        return float(reward), valid_count

    def _get_explore_target(self, uav_pos, uav_yaw, prefer_inner=False):
        _ = prefer_inner
        now = time.time()
        if self._explore_lock_target is not None:
            locked_pos = self._clamp_flight_pos_in_bounds(self._explore_lock_target)
            locked_score, valid_count = self._compute_exploration_reward(locked_pos)
            lock_dist = float(
                np.hypot(locked_pos[0] - uav_pos[0], locked_pos[1] - uav_pos[1])
            )
            release_for_orbit = self._has_orbit_ready_attraction(now)
            if lock_dist > EXPLORE_LOCK_RELEASE_DIST_M and not release_for_orbit:
                self._explore_lock_target = locked_pos
                self._explore_lock_score = (
                    max(0.0, float(locked_score)) if valid_count > 0 else 0.0
                )
                return locked_pos, self._explore_lock_score

        best_pos = None
        best_score = -1.0
        best_angle = None

        angles = [(uav_yaw + d) % 360.0 for d in (0, 45, 90, 135, 180, -135, -90, -45)]
        for angle_deg in angles:
            angle_rad = np.radians(angle_deg)
            for r in EXPLORE_MULTI_RADII:
                cand = (
                    uav_pos[0] + r * np.cos(angle_rad),
                    uav_pos[1] + r * np.sin(angle_rad),
                    uav_pos[2],
                )
                if not self._is_flight_pos_in_bounds(cand):
                    cand = self._clamp_flight_pos_in_bounds(cand)
                score, valid_count = self._compute_exploration_reward(cand)
                if valid_count <= 0:
                    continue
                if score > best_score:
                    best_score = score
                    best_pos = cand
                    best_angle = angle_deg

        if best_pos is None:
            yaw_rad = np.radians(uav_yaw)
            mid_r = EXPLORE_MULTI_RADII[len(EXPLORE_MULTI_RADII) // 2]
            best_pos = (
                uav_pos[0] + mid_r * np.cos(yaw_rad),
                uav_pos[1] + mid_r * np.sin(yaw_rad),
                uav_pos[2],
            )
            best_score = 0.0
        if best_angle is not None:
            self._explore_last_angle = float(best_angle % 360.0)

        best_pos = self._clamp_flight_pos_in_bounds(best_pos)
        best_score = max(0.0, float(best_score))
        if self._explore_lock_target is not None:
            locked_pos = self._clamp_flight_pos_in_bounds(self._explore_lock_target)
            locked_score, locked_valid = self._compute_exploration_reward(locked_pos)
            locked_score = max(0.0, float(locked_score))
            lock_dist = float(
                np.hypot(locked_pos[0] - uav_pos[0], locked_pos[1] - uav_pos[1])
            )
            if locked_valid > 0 and lock_dist > EXPLORE_SWITCH_KEEP_DIST_M:
                lock_yaw = np.degrees(
                    np.arctan2(locked_pos[1] - uav_pos[1], locked_pos[0] - uav_pos[0])
                )
                best_yaw = np.degrees(
                    np.arctan2(best_pos[1] - uav_pos[1], best_pos[0] - uav_pos[0])
                )
                angle_gap = self._angle_delta_deg(best_yaw, lock_yaw)
                required_gain = max(
                    EXPLORE_SWITCH_MARGIN_ABS,
                    locked_score * EXPLORE_SWITCH_MARGIN_RATIO,
                )
                if (
                    angle_gap >= EXPLORE_SWITCH_ANGLE_DEG
                    and (best_score - locked_score) < required_gain
                ):
                    self._explore_lock_target = locked_pos
                    self._explore_lock_time = now
                    self._explore_lock_score = locked_score
                    self._explore_last_angle = float(lock_yaw % 360.0)
                    return locked_pos, locked_score
        self._explore_lock_target = best_pos
        self._explore_lock_time = now
        self._explore_lock_score = best_score
        return best_pos, best_score

    def _has_orbit_ready_attraction(self, now_ts=None):
        if self.cognitive_map is None:
            return False
        now = time.time() if now_ts is None else float(now_ts)
        for grid, cell in self.cognitive_map.data.items():
            if self._is_attraction_grid_blocked(grid):
                continue
            attraction = self._clip01(cell.get("attraction", 0.0), default=0.0)
            if attraction < ORBIT_START_ATTR_THR:
                continue
            if self._is_exploit_anchor_blocked(grid, now):
                continue
            if self._is_orbit_anchor_on_cooldown(grid, now):
                continue
            return True
        return False

    def _unit_dir_xy(self, from_pos, to_pos):
        dx = float(to_pos[0]) - float(from_pos[0])
        dy = float(to_pos[1]) - float(from_pos[1])
        d = float(np.hypot(dx, dy))
        if d < 1e-6:
            return None
        return (dx / d, dy / d, d)

    def _fuse_directional_target(
        self, uav_pos, exploit_pos, explore_pos, exploit_u_avg=1.0
    ):
        ex_v = (
            self._unit_dir_xy(uav_pos, exploit_pos) if exploit_pos is not None else None
        )
        sp_v = (
            self._unit_dir_xy(uav_pos, explore_pos) if explore_pos is not None else None
        )
        if ex_v is None and sp_v is None:
            return None
        if ex_v is None:
            return explore_pos
        if sp_v is None:
            return exploit_pos
        ex_dx, ex_dy, ex_dist = ex_v
        sp_dx, sp_dy, _ = sp_v

        u_clamped = max(0.0, min(1.0, float(exploit_u_avg)))
        explore_bonus = (1.0 - u_clamped) * float(EXPLORE_ADAPTIVE_BONUS_MAX)
        w_s = min(0.85, float(EXPLORE_DIR_WEIGHT) + explore_bonus)
        w_e = 1.0 - w_s
        fdx = w_e * ex_dx + w_s * sp_dx
        fdy = w_e * ex_dy + w_s * sp_dy
        norm = float(np.hypot(fdx, fdy))
        if norm < 1e-6:
            return exploit_pos
        fdx /= norm
        fdy /= norm

        step = ex_dist * 0.8
        step = min(step, float(EXPLORE_MULTI_RADII[-1]))
        target = (
            uav_pos[0] + step * fdx,
            uav_pos[1] + step * fdy,
            float(exploit_pos[2]),
        )
        return self._clamp_flight_pos_in_bounds(target)

    def _orbit_anchor_key_of(self, anchor):
        if anchor is None:
            return None
        try:
            return int(anchor[0]), int(anchor[1]), int(anchor[2])
        except (TypeError, ValueError, IndexError):
            return None

    def _anchor_distance_xy(self, a, b):
        if a is None or b is None:
            return float("inf")
        try:
            ax, ay, _ = self._grid_to_world(*a)
            bx, by, _ = self._grid_to_world(*b)
            return float(np.hypot(ax - bx, ay - by))
        except Exception:
            return float("inf")

    def _anchor_raw_attraction(self, anchor):
        if anchor is None or self.cognitive_map is None:
            return 0.0
        return self._clip01(
            (self.cognitive_map.data.get(anchor) or {}).get("attraction", 0.0)
        )

    def _orbit_ready_score(self, score, anchor):
        return max(
            self._clip01(score, default=0.0), self._anchor_raw_attraction(anchor)
        )

    def _is_attraction_grid_blocked(self, grid):
        if grid in self.confirmed_wrong:
            return True
        if self.map_bounds_scaled is None:
            return False
        try:
            gx, gy, _ = self._grid_to_world(*grid)
        except (TypeError, ValueError, IndexError):
            return False
        return any(
            float(np.hypot(gx - cx, gy - cy)) <= radius
            for cx, cy, radius in self._orbit_rejected_regions
        )

    def _is_exploit_anchor_blocked(self, anchor, now_ts=None):
        key = self._orbit_anchor_key_of(anchor)
        if key is None:
            return False
        now = time.time() if now_ts is None else float(now_ts)
        expired = [k for k, ts in self._exploit_anchor_blocklist.items() if ts <= now]
        for k in expired:
            self._exploit_anchor_blocklist.pop(k, None)
        for blocked_key, until in self._exploit_anchor_blocklist.items():
            if now >= float(until):
                continue
            if key == blocked_key:
                return True
            if (
                self._anchor_distance_xy(key, blocked_key)
                <= EXPLOIT_ANCHOR_BLOCK_RADIUS_M
            ):
                return True
        return False

    def _is_orbit_anchor_on_cooldown(self, anchor, now_ts=None):
        key = self._orbit_anchor_key_of(anchor)
        if key is None:
            return False
        now = time.time() if now_ts is None else float(now_ts)
        return now < float(self._orbit_anchor_cooldown_until.get(key, 0.0))

    def _restore_camera_pitch(self):
        if self.camera_rgb is None:
            return
        if getattr(self, "_orbit_camera_pitch", -25.0) == -25.0:
            return
        try:
            cam_tf = carla.Transform(
                carla.Location(x=1.5, z=2.0),
                carla.Rotation(pitch=-25.0),
            )
            self.camera_rgb.set_transform(cam_tf)
            self.camera_depth.set_transform(cam_tf)
            self._orbit_camera_pitch = -25.0
        except Exception:
            pass

    def _reset_orbit_final_state(self):
        self._orbit_view_images = []
        self._orbit_view_meta = []
        self._orbit_view_indices = set()
        self._orbit_final_pending = False
        self._orbit_final_result = None
        self._restore_camera_pitch()

    def _capture_orbit_view(self, view_idx, img_snap, uav_pos, sync_frame):
        if img_snap is None:
            return
        idx = int(view_idx)
        if (
            idx in self._orbit_view_indices
            or len(self._orbit_view_images) >= ORBIT_FINAL_VIEW_COUNT
        ):
            return
        try:
            view_img = Image.fromarray(np.asarray(img_snap, dtype=np.uint8)).convert(
                "RGB"
            )
        except Exception as e:
            print(f"[ORBIT] 视角采样失败: idx={idx} err={e}")
            return
        self._orbit_view_indices.add(idx)
        self._orbit_view_images.append(view_img.copy())
        self._orbit_view_meta.append(
            {
                "idx": idx,
                "frame": int(sync_frame),
                "uav_pos": [float(uav_pos[0]), float(uav_pos[1]), float(uav_pos[2])],
                "center": list(self._orbit_center)
                if self._orbit_center is not None
                else None,
            }
        )
        print(
            f"[ORBIT] 采样环视视角 {len(self._orbit_view_images)}/{ORBIT_FINAL_VIEW_COUNT} "
            f"idx={idx} frame={int(sync_frame)}"
        )

    @staticmethod
    def _bool_from_vlm_value(value):
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
        text = str(value).strip().lower()
        return text in {
            "true",
            "yes",
            "y",
            "1",
            "confirmed",
            "final",
            "match",
            "target",
        }

    def _parse_orbit_final_decision(self, raw_text):
        data = self._json_load_loose(raw_text)
        if not isinstance(data, dict):
            raise ValueError("orbit final response is not a JSON object")
        flag_value = data.get(
            "is_final",
            data.get("confirmed", data.get("target_found", data.get("match", False))),
        )
        is_final = self._bool_from_vlm_value(flag_value)
        confidence = self._clip01(
            data.get(
                "confidence",
                data.get("score", data.get("probability", 1.0 if is_final else 0.0)),
            ),
            default=1.0 if is_final else 0.0,
        )
        reason = str(data.get("reason", data.get("evidence", ""))).strip()
        try:
            center_views = int(
                data.get("center_aligned_view_count", data.get("center_views", 0)) or 0
            )
        except (TypeError, ValueError):
            center_views = 0

        raw_views = data.get("supporting_views", [])
        supporting_views = []
        if isinstance(raw_views, list):
            max_views = int(ORBIT_FINAL_VIEW_COUNT)
            supporting_views = [
                v for v in raw_views if isinstance(v, int) and 0 <= v < max_views
            ]

            if (
                len(raw_views) > max_views
                and len(supporting_views) < len(raw_views) * 0.5
            ):
                confidence = min(confidence, 0.49)

        return {
            "is_final": bool(is_final),
            "confidence": float(confidence),
            "center_aligned_view_count": max(0, center_views),
            "reason": reason,
            "supporting_views": supporting_views,
            "raw_json": data,
        }

    def _run_orbit_final_vlm(
        self, images, image_file, view_count, candidate_pos, candidate_info
    ):
        max_views = int(view_count)
        num_refs = len(images) - 1

        prompt = (
            f"You are a strict visual verification expert. You are given "
            f"{num_refs} reference image(s) of ONE specific target object "
            f"(Image 1-{num_refs}) and 1 stitched orbit grid image "
            f"(Image {num_refs + 1}). Your job is to decide, with high precision, "
            f"whether that SAME target object is physically present at the orbit center.\n\n"
            f"IMAGES 1-{num_refs} (Reference — GROUND TRUTH):\n"
            f"The target is the object at the CENTER of each reference image "
            f"(framed center-frame). Study its defining attributes: overall shape and "
            f"silhouette, dominant colors, material/texture, size and proportions, and any "
            f"distinctive markings, patterns, or structural parts. Ignore background and "
            f"edge clutter. These attributes are the ONLY definition of the target.\n\n"
            f"IMAGE {num_refs + 1} (Orbit Grid — EVIDENCE):\n"
            f"A single stitched image of {max_views} UAV orbit views in a 4×2 grid "
            f"(4 columns × 2 rows):\n"
            f"  Top row (left→right):    View 0 | View 1 | View 2 | View 3\n"
            f"  Bottom row (left→right): View 4 | View 5 | View 6 | View 7\n"
            f'Each cell is labeled "View N" at its top. The UAV orbited one candidate '
            f"location, each view 45° apart. The ORBIT CENTER — the candidate being "
            f"verified — is at/near the CENTER of every cell. Only judge the object at the "
            f"cell center; objects at cell edges are NOT the candidate and MUST be ignored.\n\n"
            "TASK: Decide CONFIRM (is_final=true) or REJECT (is_final=false) for whether the "
            "reference target is the object located at the orbit center across the views.\n\n"
            "MATCHING RULES (identity, not mere category):\n"
            "- Match on concrete visual attributes: shape/silhouette, color, texture, "
            "proportions, and distinctive markings. Require agreement on MULTIPLE attributes.\n"
            "- Same category but different instance (e.g. a different building/vehicle/court "
            "of the same type) is NOT a match → REJECT.\n"
            "- Viewpoint, scale, lighting/weather, and PARTIAL occlusion may differ across "
            "views — tolerate these as long as the core attributes still agree.\n"
            "- Judge each of the "
            f"{max_views} views INDEPENDENTLY, then reason across them: a genuine target is "
            "consistently at the center as the angle rotates.\n\n"
            "DECISION POLICY (precision over recall — false confirms are costly):\n"
            f"- CONFIRM only if the SAME target instance is clearly identifiable at the "
            f"center in at least {int(ORBIT_FINAL_MIN_CENTER_VIEWS)} distinct views AND no "
            f"strong contradicting evidence (a clearly different object at center in most "
            f"other views).\n"
            "- When evidence is ambiguous, generic, or based on a single view → REJECT.\n"
            "- Do NOT confirm from the name hint alone or from category resemblance.\n\n"
            f"Target name hint: '{TARGET_NAME}' (auxiliary context only, NOT evidence).\n"
            f"Scene context: {TARGET_SCENE_HINT} (auxiliary context only).\n\n"
            "CONFIDENCE = probability that center object IS the reference target "
            "(calibrate honestly):\n"
            "- 0.85-0.98: unmistakable same-instance match at center in 3+ views\n"
            "- 0.60-0.84: same instance in 2 views at center, some occlusion/ambiguity\n"
            "- 0.35-0.59: only weak or category-level resemblance, not convincing\n"
            "- 0.00-0.34: no credible match, or a different object occupies the center\n\n"
            "center_aligned_view_count = number of DISTINCT View indices in which the target "
            "(or its distinctive parts) is clearly at/near the center. Count conservatively; "
            "do not count a view unless you can point to a concrete matching attribute.\n\n"
            "OUTPUT CONSTRAINTS:\n"
            f"- supporting_views MUST list only the View indices you actually counted, each "
            f"an integer in 0-{max_views - 1} ({max_views} views total).\n"
            "- center_aligned_view_count MUST equal len(supporting_views) and be "
            f"<= {max_views}.\n"
            f"- NEVER invent indices outside 0-{max_views - 1}.\n"
            "- reason: cite the specific matching or mismatching attributes; < 200 chars.\n\n"
            "Return JSON only (no markdown, no extra text):\n"
            '{"is_final":true|false,"confidence":float,"center_aligned_view_count":int,'
            '"supporting_views":[int],"reason":"brief concrete evidence"}'
        )
        gen_cfg = GenerationConfig(max_new_tokens=256, temperature=0.3)
        request_record = {
            "stage": "orbit_final_request",
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "prompt": prompt,
            "image_file": image_file,
            "image_count": len(images),
            "view_count": int(view_count),
            "candidate_pos": [float(v) for v in candidate_pos]
            if candidate_pos is not None
            else None,
            "candidate_info": candidate_info,
            "view_meta": list(self._orbit_view_meta),
            "max_new_tokens": int(getattr(gen_cfg, "max_new_tokens", 0) or 0),
            "temperature": float(getattr(gen_cfg, "temperature", 0.0) or 0.0),
        }
        request_file = self._save_orbit_final_artifact(
            f"orbit_final_{self.vlm_call_count + 1:03d}_request.json",
            request_record,
        )
        raw_text = self._vlm_infer(
            prompt,
            images,
            gen_cfg,
            stage="orbit_final_infer",
            extra={
                "image_file": image_file,
                "view_count": int(view_count),
                "candidate_pos": [float(v) for v in candidate_pos]
                if candidate_pos is not None
                else None,
            },
        )

        try:
            parsed = self._parse_orbit_final_decision(raw_text)
        except Exception as parse_err:
            print(f"  [ORBIT] 最终决策解析失败: {parse_err}")
            print(f"  [ORBIT] raw_text 前200字符: {str(raw_text)[:200]}")

            parsed = {
                "is_final": False,
                "confidence": 0.0,
                "center_aligned_view_count": 0,
                "reason": f"parse_error: {str(parse_err)[:80]}",
                "supporting_views": [],
                "raw_json": {},
            }
        center_views = int(parsed.get("center_aligned_view_count", 0))

        if center_views > int(ORBIT_FINAL_VIEW_COUNT):
            print(
                f"  [ORBIT] VLM 幻觉: center_aligned_view_count={center_views}"
                f" > {ORBIT_FINAL_VIEW_COUNT} (实际环视数)，拒绝"
            )
            center_views = 0
        confirmed = bool(
            parsed["is_final"]
            and parsed["confidence"] >= ORBIT_FINAL_CONFIRM_CONF_THR
            and center_views >= ORBIT_FINAL_MIN_CENTER_VIEWS
        )
        record = {
            "stage": "orbit_final",
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "prompt": prompt,
            "request_file": request_file,
            "image_file": image_file,
            "image_count": len(images),
            "image_sizes": [list(img.size) for img in images] if images else [],
            "view_count": int(view_count),
            "candidate_pos": [float(v) for v in candidate_pos]
            if candidate_pos is not None
            else None,
            "candidate_info": candidate_info,
            "raw_response": raw_text,
            "decision": parsed,
            "confirmed": confirmed,
            "threshold": float(ORBIT_FINAL_CONFIRM_CONF_THR),
            "min_center_views": int(ORBIT_FINAL_MIN_CENTER_VIEWS),
            "view_meta": list(self._orbit_view_meta),
        }
        decision_file = self._save_orbit_final_artifact(
            f"orbit_final_{self.vlm_call_count:03d}_decision.json",
            record,
        )
        record["decision_file"] = decision_file
        return record

    def _start_orbit_final_decision(self):
        if self._orbit_final_pending:
            return True

        with self._vlm_queue_lock:
            has_orbit_in_queue = any(
                item["type"] == "orbit_final" for item in self._vlm_queue
            )
        if has_orbit_in_queue:
            self._vlm_status = "ORBIT_FINAL_WAIT"
            return True
        if not self._orbit_view_images:
            self._finish_orbit_without_confirm("完整一圈但没有可用环视视角")
            return False

        candidate_pos = self._orbit_center
        candidate_info = dict(self._candidate_cluster_confirm_info or {})

        ref_imgs_for_vlm = self._get_vlm_reference_images()
        orbit_imgs = [
            img.convert("RGB")
            for img in self._orbit_view_images[:ORBIT_FINAL_VIEW_COUNT]
        ]
        view_count = min(len(self._orbit_view_images), ORBIT_FINAL_VIEW_COUNT)

        orbit_grid, grid_w, grid_h = self._build_orbit_grid(orbit_imgs[:view_count])

        all_images = ref_imgs_for_vlm + [orbit_grid]

        image_file = None
        self._orbit_final_pending = True
        self._orbit_final_result = None
        self._vlm_status = "ORBIT_FINAL"
        print(
            f"[ORBIT] 完整环视结束，拼接{view_count}视角为{grid_w}×{grid_h}网格，"
            f"加入 VLM 队列(共{len(all_images)}图: {len(ref_imgs_for_vlm)}ref + 1grid) "
            f"candidate=({candidate_pos[0]:.1f},{candidate_pos[1]:.1f},{candidate_pos[2]:.1f})"
        )

        uav_pos = (candidate_pos[0], candidate_pos[1], candidate_pos[2])
        self._enqueue_vlm_urgent(
            {
                "type": "orbit_final",
                "images": all_images,
                "image_file": image_file,
                "view_count": view_count,
                "candidate_pos": candidate_pos,
                "candidate_info": candidate_info,
                "uav_pos": uav_pos,
                "uav_yaw": 0.0,
            }
        )
        return True

    def _consume_orbit_final_result(self):
        if not self._orbit_final_pending:
            return False
        if self._orbit_final_result is None:
            return True

        result = self._orbit_final_result
        self._orbit_final_pending = False
        self._orbit_final_result = None
        decision = result.get("decision") if isinstance(result, dict) else None
        confirmed = bool(result.get("confirmed")) if isinstance(result, dict) else False
        confidence = 0.0
        center_views = 0
        reason = ""
        if isinstance(decision, dict):
            confidence = self._clip01(decision.get("confidence", 0.0), default=0.0)
            center_views = int(decision.get("center_aligned_view_count", 0) or 0)
            reason = str(decision.get("reason", "")).strip()
        print(
            f"[ORBIT] 最终VLM回复: confirmed={confirmed} confidence={confidence:.2f} "
            f"center_views={center_views} reason={reason or 'n/a'}"
        )

        if confirmed and self._orbit_center is not None:
            fx, fy, fz = self._clamp_target_in_bounds(self._orbit_center)
            self._vlm_final_target = (fx, fy, fz)
            self._confirmed_target_pos = self._vlm_final_target
            self._candidate_cluster_confirmed_pos = self._vlm_final_target
            if isinstance(self._candidate_cluster_confirm_info, dict):
                self._candidate_cluster_confirm_info["verified_by_orbit_vlm"] = True
                self._candidate_cluster_confirm_info[
                    "orbit_final_confidence"
                ] = confidence
                self._candidate_cluster_confirm_info["orbit_final_reason"] = reason
                self._candidate_cluster_confirm_info["pos"] = [fx, fy, fz]
            grid = self._world_to_grid(fx, fy, fz)
            if self._is_grid_in_bounds(grid):
                cog = self.cognitive_map.data.setdefault(grid, {"attraction": 0.0})
                cog["attraction"] = max(float(cog.get("attraction", 0.0)), confidence)
            self._orbit_active = False
            self._orbit_anchor_key = None
            self._orbit_score = 0.0
            self._orbit_wp_start_ts = 0.0
            self._orbit_timeout_count = 0
            self._reset_orbit_camera()
            self._vlm_status = "IDLE"
            self._reset_orbit_final_state()
            self.auto_status = "CONFIRM"
            print(
                f"[ORBIT] VLM确认最终目标位置: pos=({fx:.1f},{fy:.1f},{fz:.1f}) "
                f"confidence={confidence:.2f}"
            )
            return False

        if isinstance(self._candidate_cluster_confirm_info, dict):
            self._candidate_cluster_confirm_info["verified_by_orbit_vlm"] = False
            self._candidate_cluster_confirm_info["orbit_final_confidence"] = confidence
            self._candidate_cluster_confirm_info["orbit_final_reason"] = reason
        self._finish_orbit_without_confirm("环视最终VLM否定", permanently_reject=True)
        self._vlm_status = "IDLE"
        return False

    def _finish_orbit_without_confirm(self, reason, permanently_reject=False):
        self._reset_orbit_camera()
        now = time.time()
        decay_center = self._orbit_center
        self._orbit_active = False
        self._orbit_last_time = now
        self.auto_status = "EXPLORE"
        self._force_explore_until = max(
            self._force_explore_until, now + ORBIT_FORCE_EXPLORE_S
        )
        if permanently_reject:
            affected = self._permanently_reject_attraction_near(decay_center)
            action_msg = f"永久屏蔽{affected}格"
        else:
            affected = self._decay_attraction_near(decay_center)
            action_msg = f"衰减{affected}格"
        if self._orbit_anchor_key is not None:
            prev_until = float(
                self._orbit_anchor_cooldown_until.get(self._orbit_anchor_key, 0.0)
            )
            next_until = now + ORBIT_FAIL_COOLDOWN_S
            self._orbit_anchor_cooldown_until[self._orbit_anchor_key] = max(
                prev_until, next_until
            )
            left = max(
                0.0, self._orbit_anchor_cooldown_until[self._orbit_anchor_key] - now
            )
            print(f"[ORBIT] 结束未确认({reason})，同锚点冷却{left:.1f}s，{action_msg}，转探索")
        else:
            print(f"[ORBIT] 结束未确认({reason})，{action_msg}，转探索")
        self._orbit_anchor_key = None
        self._orbit_score = 0.0
        self._orbit_wp_start_ts = 0.0
        self._orbit_timeout_count = 0

        if self._orbit_first_wp is not None:
            self._orbit_return_wp = self._orbit_first_wp
            print(
                f"[ORBIT] 环视否定，返回第一拍摄点: "
                f"({self._orbit_first_wp[0]:.1f}, {self._orbit_first_wp[1]:.1f}, {self._orbit_first_wp[2]:.1f})"
            )

        paused = getattr(self, "_orbit_paused_locate_results", None)
        if paused:
            n_paused = len(paused)
            for result in paused:
                hits = result.get("hits") or []
                scan_idx = result.get("scan_view_idx")
                self._consume_vlm_hits_from_result(hits, result)
                if scan_idx is not None:
                    self._scan_view_results.append(
                        {
                            "view_idx": int(scan_idx),
                            "trigger": str(result.get("trigger_reason", "scan")),
                            "hits": list(hits),
                            "uav_pos": result.get("uav_pos"),
                            "uav_yaw": result.get("uav_yaw"),
                            "cam_tf": result.get("cam_tf"),
                            "ts": result.get("ts", now),
                        }
                    )
            self._orbit_paused_locate_results = []
            if n_paused > 0:
                print(f"[ORBIT] 恢复消费 {n_paused} 条暂停的 locate 结果")
        self._reset_orbit_final_state()

    def _decay_attraction_near(self, center):
        if center is None or self.cognitive_map is None:
            return 0
        radius = float(ORBIT_FAIL_ATTR_DECAY_RADIUS_M)
        factor = self._clip01(ORBIT_FAIL_ATTR_DECAY_FACTOR, default=0.8)
        changed = 0
        for grid, cell in list(self.cognitive_map.data.items()):
            if self._is_attraction_grid_blocked(grid):
                continue
            gx, gy, _ = self._grid_to_world(*grid)
            if float(np.hypot(gx - center[0], gy - center[1])) > radius:
                continue
            old_attr = self._clip01(cell.get("attraction", 0.0), default=0.0)
            if old_attr <= 0.0:
                continue
            cell["attraction"] = self._clip01(old_attr * factor, default=0.0)
            changed += 1
        return changed

    def _permanently_reject_attraction_near(self, center):
        if center is None or self.cognitive_map is None:
            return 0
        radius = float(ORBIT_REJECT_BLOCK_RADIUS_M)
        region = (float(center[0]), float(center[1]), radius)
        if region not in self._orbit_rejected_regions:
            self._orbit_rejected_regions.append(region)
        blocked = 0
        for grid, cell in list(self.cognitive_map.data.items()):
            gx, gy, _ = self._grid_to_world(*grid)
            if float(np.hypot(gx - center[0], gy - center[1])) > radius:
                continue
            self.confirmed_wrong.add(grid)
            cell["attraction"] = 0.0
            cell["attraction_source"] = "orbit_final_rejected"
            blocked += 1
        return blocked

    def _start_orbit_confirm(self, target_pos, uav_pos):
        if not ORBIT_CONFIRM_ENABLE:
            return
        center = self._clamp_target_in_bounds(target_pos)
        self._reset_orbit_final_state()
        self._orbit_active = True
        self._orbit_center = center
        self._orbit_idx = 0

        self._orbit_total = len(ORBIT_ANGLE_OFFSETS)
        self._orbit_base_angle = np.degrees(
            np.arctan2(uav_pos[1] - center[1], uav_pos[0] - center[0])
        )
        self._orbit_anchor_key = self._orbit_anchor_key_of(
            self._latest_exploit_anchor_grid
        )
        self._orbit_score = self._clip01(self._last_exploit_score, default=0.0)
        self._orbit_wp_start_ts = time.time()
        self._orbit_timeout_count = 0

        ang0 = np.deg2rad(self._orbit_base_angle + ORBIT_ANGLE_OFFSETS[0])
        self._orbit_first_wp = (
            center[0] + ORBIT_RADIUS_M * np.cos(ang0),
            center[1] + ORBIT_RADIUS_M * np.sin(ang0),
            max(center[2], ORBIT_ALTITUDE_M),
        )
        self._orbit_return_wp = None

        with self._vlm_queue_lock:
            queued_before = len(self._vlm_queue)
            results_before = len(self._vlm_queue_results)

        self.auto_status = "ORBIT"
        print(
            f"[ORBIT] 启动环绕确认(反方向序列): radius={ORBIT_RADIUS_M:.1f} "
            f"steps={self._orbit_total} score={self._orbit_score:.2f} "
            f"queued_locate={queued_before} queued_results={results_before} (暂停消费)"
        )

    def _maybe_preempt_orbit_by_better_exploit(self):
        if (
            not self._orbit_active
            or self._orbit_center is None
            or self._orbit_final_pending
        ):
            return False
        old_anchor = self._latest_exploit_anchor_grid
        target, score, _ = self._get_exploit_target()
        new_anchor = self._latest_exploit_anchor_grid
        if target is None or new_anchor is None:
            self._latest_exploit_anchor_grid = old_anchor
            return False
        new_key = self._orbit_anchor_key_of(new_anchor)
        if new_key is None or new_key == self._orbit_anchor_key:
            self._latest_exploit_anchor_grid = old_anchor
            return False
        dist = float(
            np.hypot(
                target[0] - self._orbit_center[0], target[1] - self._orbit_center[1]
            )
        )
        if (
            score < (self._orbit_score + ORBIT_PREEMPT_SCORE_MARGIN)
            or dist < ORBIT_PREEMPT_MIN_DIST_M
        ):
            self._latest_exploit_anchor_grid = old_anchor
            return False
        print(
            f"[ORBIT] 被更优高吸引力点抢占: old={self._orbit_score:.2f} "
            f"new={score:.2f} dist={dist:.1f}m"
        )
        self._orbit_active = False
        self._orbit_anchor_key = None
        self._orbit_score = 0.0
        self._orbit_wp_start_ts = 0.0
        self._orbit_timeout_count = 0
        self._reset_orbit_final_state()
        self.auto_status = "EXPLOIT"
        return True

    def _adjust_camera_pitch_for_orbit(self, uav_pos, center):
        if self.camera_rgb is None:
            return
        dx = float(center[0]) - float(uav_pos[0])
        dy = float(center[1]) - float(uav_pos[1])
        dz = float(center[2]) - float(uav_pos[2])
        dist_xy = float(np.hypot(dx, dy))
        if dist_xy < 1.0:
            return

        desired_pitch = float(np.degrees(np.arctan2(dz, dist_xy)))

        desired_pitch = float(np.clip(desired_pitch, -65.0, -12.0))

        current_pitch = float(getattr(self, "_orbit_camera_pitch", -25.0))
        if abs(desired_pitch - current_pitch) < 0.5:
            return
        try:
            cam_tf = carla.Transform(
                carla.Location(x=1.5, z=2.0),
                carla.Rotation(pitch=desired_pitch),
            )
            self.camera_rgb.set_transform(cam_tf)
            self.camera_depth.set_transform(cam_tf)
            self._orbit_camera_pitch = desired_pitch
        except Exception:
            pass

    def _reset_orbit_camera(self):
        if self.camera_rgb is None:
            return
        try:
            cam_tf = carla.Transform(
                carla.Location(x=1.5, z=2.0),
                carla.Rotation(pitch=-25.0),
            )
            self.camera_rgb.set_transform(cam_tf)
            self.camera_depth.set_transform(cam_tf)
            self._orbit_camera_pitch = -25.0
        except Exception:
            pass

    def _step_orbit_confirm(self, uav_pos, uav_yaw, dt_s, img_snap=None, sync_frame=-1):
        _ = uav_yaw
        if not self._orbit_active or self._orbit_center is None:
            return False
        now = time.time()
        if self._orbit_wp_start_ts <= 0.0:
            self._orbit_wp_start_ts = now

        if self._orbit_final_pending:
            return self._consume_orbit_final_result()
        if self._orbit_idx >= self._orbit_total:
            return self._start_orbit_final_decision()

        angle_offset = ORBIT_ANGLE_OFFSETS[self._orbit_idx % len(ORBIT_ANGLE_OFFSETS)]
        ang = np.deg2rad(self._orbit_base_angle + angle_offset)
        center = self._orbit_center
        wp_raw = (
            center[0] + ORBIT_RADIUS_M * np.cos(ang),
            center[1] + ORBIT_RADIUS_M * np.sin(ang),
            max(center[2], ORBIT_ALTITUDE_M),
        )
        wp = self._clamp_flight_pos_in_bounds(wp_raw)

        self._adjust_camera_pitch_for_orbit(uav_pos, center)

        wp_clamped = abs(wp[0] - wp_raw[0]) > 1.0 or abs(wp[1] - wp_raw[1]) > 1.0
        if wp_clamped:
            self._capture_orbit_view(self._orbit_idx, img_snap, uav_pos, sync_frame)
            self._orbit_idx += 1
            self._orbit_wp_start_ts = now
            print(
                f"[ORBIT] 围栏外航点已clamp, 立即捕获跳过: idx={self._orbit_idx}/{self._orbit_total}"
            )
            return True

        if np.hypot(uav_pos[0] - wp[0], uav_pos[1] - wp[1]) <= ORBIT_REACH_R:
            self._capture_orbit_view(self._orbit_idx, img_snap, uav_pos, sync_frame)
            self._orbit_idx += 1
            self._orbit_wp_start_ts = now
            return True

        if (now - self._orbit_wp_start_ts) > ORBIT_STEP_HARD_TIMEOUT_S:
            self._capture_orbit_view(self._orbit_idx, img_snap, uav_pos, sync_frame)
            self._orbit_idx += 1
            self._orbit_wp_start_ts = now
            self._orbit_timeout_count += 1
            print(
                f"[ORBIT] hard timeout({ORBIT_STEP_HARD_TIMEOUT_S:.0f}s) 跳过: idx={self._orbit_idx}/{self._orbit_total}"
            )
            return True

        self._navigate_step(
            wp,
            uav_pos,
            0.0,
            face_pos=center,
            yaw_speed=ORBIT_FACE_YAW_SPEED,
            speed=ORBIT_SPEED,
            dt_s=dt_s,
        )
        return True

    def _start_initial_scan(self, uav_yaw):
        if not INITIAL_SCAN_ENABLE:
            self._initial_scan_pending = False
            return
        self._initial_scan_pending = False
        self._initial_scan_active = True
        self._initial_scan_base_yaw = float(uav_yaw)
        self._initial_scan_idx = 0
        self._initial_scan_total = len(INITIAL_SCAN_YAW_OFFSETS)
        self._initial_scan_waiting_vlm = False
        self._initial_scan_reached_frame = None
        self._scan_capture_done = False
        self._scan_vlm_pending = False
        self._scan_view_results = []
        self._scan_views_sent = 0
        self.auto_status = "SCAN"
        print(
            f"[SCAN] 启动初始环视(非阻塞, VLM 主队列): steps={self._initial_scan_total} angles={list(INITIAL_SCAN_YAW_OFFSETS)}"
        )

    def _step_initial_scan(
        self,
        uav_yaw,
        dt_s,
        img_snap=None,
        dep_snap=None,
        ctf_snap=None,
        sync_frame=-1,
        detections=None,
    ):
        _ = detections
        if not self._initial_scan_active:
            return False
        dt = max(0.0, float(dt_s))
        tf = self.vehicle.get_transform()
        loc, rot = tf.location, tf.rotation

        if loc.z < INITIAL_SCAN_ALTITUDE_M - 0.5:
            loc.z = min(Z_MAX_M, loc.z + UAV_SPEED * dt)
            self._clamp_location_to_flight_bounds(loc)
            self.vehicle.set_transform(carla.Transform(loc, rot))
            return True

        if self._initial_scan_idx >= self._initial_scan_total:
            self._scan_capture_done = True
            self._initial_scan_active = False
            self.auto_status = "EXPLORE"

            if self._vlm_last_trigger_pos is None:
                self._vlm_last_trigger_pos = (
                    float(uav_pos[0]),
                    float(uav_pos[1]),
                    float(uav_pos[2]),
                )
                self._vlm_last_trigger_yaw = float(uav_yaw)
            if self._scan_views_sent == 0:
                self._scan_vlm_pending = False
            print(
                f"[SCAN] 全部{self._initial_scan_total}视角捕获完成"
                f"({self._scan_views_sent}已入队)，等待VLM结果..."
            )
            return False

        desired_yaw = (
            self._initial_scan_base_yaw
            + INITIAL_SCAN_YAW_OFFSETS[self._initial_scan_idx]
        ) % 360.0
        yaw_diff = (desired_yaw - uav_yaw + 180.0) % 360.0 - 180.0

        if abs(yaw_diff) <= 3.0:
            rot.yaw = desired_yaw
            self._clamp_location_to_flight_bounds(loc)
            self.vehicle.set_transform(carla.Transform(loc, rot))
            if self._initial_scan_reached_frame is None:
                self._initial_scan_reached_frame = int(sync_frame)
                return True
            if int(sync_frame) <= int(self._initial_scan_reached_frame):
                return True

            view_idx = int(self._initial_scan_idx)
            trigger_reason = (
                f"initial_scan_view_{view_idx + 1}/{self._initial_scan_total}"
            )

            if (
                img_snap is not None
                and dep_snap is not None
                and ctf_snap is not None
                and not self._vlm_call_limit_reached
            ):
                uav_pos = (float(loc.x), float(loc.y), float(loc.z))
                self._enqueue_vlm(
                    {
                        "type": "locate",
                        "img_snap": img_snap.copy(),
                        "depth_snap": dep_snap.copy(),
                        "cam_tf_snap": self._clone_transform(ctf_snap),
                        "snap_frame": sync_frame,
                        "trigger_reason": trigger_reason,
                        "scan_view_idx": view_idx,
                        "uav_pos": uav_pos,
                        "uav_yaw": float(desired_yaw),
                        "gsam_snap": [],
                    }
                )
                self._scan_views_sent += 1
                print(
                    f"[SCAN] 视角 {view_idx + 1}/{self._initial_scan_total} 入队 VLM 主队列"
                    f" uav=({uav_pos[0]:.1f},{uav_pos[1]:.1f},{uav_pos[2]:.1f}), 立即转下一角度"
                )
            else:
                print(f"[SCAN] 视角 {view_idx + 1}/{self._initial_scan_total} 无图像，跳过")

            self._initial_scan_idx += 1
            self._initial_scan_reached_frame = None
            if self._initial_scan_idx >= self._initial_scan_total:
                self._scan_capture_done = True
                self._initial_scan_active = False
                self.auto_status = "EXPLORE"
                print(
                    f"[SCAN] 全部{self._initial_scan_total}视角捕获完成"
                    f"({self._scan_views_sent}已入队)，等待VLM结果..."
                )
                return False

        max_yaw_step = INITIAL_SCAN_YAW_SPEED * dt
        rot.yaw += float(np.clip(yaw_diff, -max_yaw_step, max_yaw_step))
        self._clamp_location_to_flight_bounds(loc)
        self.vehicle.set_transform(carla.Transform(loc, rot))
        return True

    def _fuse_scan_results(self):
        if not self._scan_view_results:
            print("[SCAN-FUSE] 无视角结果，跳过融合")
            return

        all_projections = []
        views_with_detections = 0
        total_detections = 0

        for view in self._scan_view_results:
            hits = view.get("hits") or []
            if not hits:
                continue
            views_with_detections += 1
            uav_pos = view.get("uav_pos")
            for hit in hits:
                total_detections += 1
                world_pos = hit.get("world_pos")
                bbox = hit.get("bbox")
                score = hit.get("score", 0.5)
                label = hit.get("label", "target")

                if world_pos is not None:
                    all_projections.append(
                        (
                            world_pos[0],
                            world_pos[1],
                            world_pos[2],
                            score,
                            view["view_idx"],
                            label,
                            "direct",
                        )
                    )
                elif bbox is not None and uav_pos is not None:
                    cx = (bbox[0] + bbox[2]) // 2
                    cy = (bbox[1] + bbox[3]) // 2
                    K = self._build_camera_k(CAM_W, CAM_H, FOV_DEG)
                    cam_tf = view.get("cam_tf")
                    ground_wp = None
                    if cam_tf is not None:
                        try:
                            pose = self._transform_to_matrix(cam_tf)
                            ground_wp = self._ray_ground_intersect(
                                cx, cy, K, pose, ground_z=float(Z_MIN_M)
                            )
                        except Exception:
                            ground_wp = None
                    if ground_wp is not None:
                        all_projections.append(
                            (
                                ground_wp[0],
                                ground_wp[1],
                                ground_wp[2],
                                score * 0.75,
                                view["view_idx"],
                                label,
                                "ground_est",
                            )
                        )
                    else:
                        try:
                            fx = K[0, 0]
                            fy = K[1, 1]
                            cx_k = K[0, 2]
                            cy_k = K[1, 2]

                            angle_x = np.arctan2(cx - cx_k, fx)
                            angle_y = np.arctan2(cy - cy_k, fy)
                            uav_z = uav_pos[2]
                            est_dist = uav_z / max(
                                0.05, abs(np.sin(np.clip(angle_y, -1.5, -0.1)))
                            )
                            dx = np.tan(angle_x) * est_dist
                            dy = np.tan(angle_y) * est_dist
                            est_x = uav_pos[0] + dx
                            est_y = uav_pos[1] + dy
                            if abs(dx) < 200.0 and abs(dy) < 200.0:
                                ground_wp = (est_x, est_y, float(Z_MIN_M))
                                all_projections.append(
                                    (
                                        ground_wp[0],
                                        ground_wp[1],
                                        ground_wp[2],
                                        score * 0.5,
                                        view["view_idx"],
                                        label,
                                        "rough_est",
                                    )
                                )
                        except Exception:
                            pass

        if not all_projections:
            print(
                f"[SCAN-FUSE] views_with_det={views_with_detections} total_det={total_detections} "
                f"but no projectable positions"
            )
            return

        clusters = []
        used = set()
        CLUSTER_RADIUS_M = 15.0

        for i, (wx, wy, wz, sc, vi, lb, src) in enumerate(all_projections):
            if i in used:
                continue
            group = [all_projections[i]]
            used.add(i)
            for j, (wx2, wy2, wz2, sc2, vi2, lb2, src2) in enumerate(all_projections):
                if j in used:
                    continue
                dist = np.hypot(wx2 - wx, wy2 - wy)
                if dist <= CLUSTER_RADIUS_M:
                    group.append(all_projections[j])
                    used.add(j)

            if len(group) >= 1:
                pts = np.array([(g[0], g[1], g[2]) for g in group], dtype=np.float64)
                weights = np.array([max(0.1, g[3]) for g in group], dtype=np.float64)
                center = tuple(
                    float(v) for v in np.average(pts, axis=0, weights=weights)
                )
                clusters.append(
                    {
                        "center": center,
                        "count": len(group),
                        "views": sorted(set(g[4] for g in group)),
                        "mean_score": float(np.mean([g[3] for g in group])),
                        "max_score": float(max(g[3] for g in group)),
                        "labels": list(set(g[5] for g in group)),
                        "source_types": list(set(g[6] for g in group)),
                    }
                )

        if not clusters:
            print("[SCAN-FUSE] no clusters formed")
            return

        clusters.sort(key=lambda c: (c["count"], c["mean_score"]), reverse=True)

        fused_written = 0
        for rank, cluster in enumerate(clusters[:5]):
            center = cluster["center"]

            view_ratio = cluster["count"] / max(1, views_with_detections)
            fused_score = self._clip01(cluster["mean_score"] * 0.6 + view_ratio * 0.4)
            fused_score = self._clip01(fused_score * VLM_ATTR_GAIN)

            grids = self._world_radius_grids(center)
            if grids:
                cog_n = self._write_cognitive_grids(
                    grids, fused_score, source="vlm_fused"
                )
                sem_n = self._write_semantic_grids(
                    grids, f"vlm_fused:{cluster['labels'][0]}", fused_score
                )
                fused_written += cog_n
                print(
                    f"[SCAN-FUSE] cluster#{rank} pos=({center[0]:.1f},{center[1]:.1f}) "
                    f"views={cluster['views']} count={cluster['count']}/{views_with_detections} "
                    f"mean_score={cluster['mean_score']:.2f} fused_score={fused_score:.2f} "
                    f"cog={cog_n} sem={sem_n}"
                )

        print(
            f"[SCAN-FUSE] done: {len(all_projections)} projections → "
            f"{len(clusters)} clusters, {fused_written} cognitive grids written "
            f"(views_with_det={views_with_detections}/{len(self._scan_view_results)})"
        )

        self._scan_view_results = []

    def _maybe_start_orbit_confirm(self, uav_pos, target_pos):
        if not ORBIT_CONFIRM_ENABLE or self._orbit_active:
            return
        if self._vlm_final_target is not None or self.auto_status != "EXPLOIT":
            return
        anchor = self._latest_exploit_anchor_grid
        score = self._orbit_ready_score(self._last_exploit_score, anchor)
        if target_pos is None or score < ORBIT_START_ATTR_THR:
            return
        now = time.time()
        if (now - self._orbit_last_time) < ORBIT_COOLDOWN_S:
            return
        if self._is_orbit_anchor_on_cooldown(anchor, now):
            return
        if (
            anchor is not None
            and anchor == self._orbit_last_anchor
            and (now - self._orbit_last_time) < ORBIT_COOLDOWN_S
        ):
            return
        self._orbit_last_anchor = anchor
        self._last_exploit_score = score
        self._start_orbit_confirm(target_pos, uav_pos)

    def _world_to_image_uv(self, world_pos, cam_tf, width, height):
        pose = self._transform_to_matrix(cam_tf)
        inv_pose = np.linalg.inv(pose)
        pw = np.array([world_pos[0], world_pos[1], world_pos[2], 1.0], dtype=np.float64)
        pc = inv_pose @ pw
        x = float(pc[0])
        if x <= 1e-3:
            return None
        y = float(pc[1])
        z = float(pc[2])
        K = self._build_camera_k(width, height, FOV_DEG)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        u = cx + fx * (y / x)
        v = cy - fy * (z / x)
        return float(u), float(v)

    def _has_target_evidence_near(self, grid, detections):
        gx, gy, _ = self._grid_to_world(*grid)
        for det in detections:
            wx, wy, _ = det["world_pos"]
            if np.hypot(wx - gx, wy - gy) <= DENOISE_RADIUS:
                if self._clip01(det.get("attraction", 0.0)) >= (
                    ATTRACT_EXPLOIT_THR * 0.8
                ):
                    return True
        for hit in self.current_vlm_boxes:
            world_pos = hit.get("world_pos")
            if world_pos is None:
                continue
            if np.hypot(world_pos[0] - gx, world_pos[1] - gy) <= DENOISE_RADIUS:
                if self._clip01(hit.get("score", 0.0)) >= 0.55:
                    return True
        return False

    def _try_denoise(self, uav_pos, uav_yaw, cam_tf, detections):
        if not self.cognitive_map.data:
            return
        best = max(
            (
                (g, float(c.get("attraction", 0.0)))
                for g, c in self.cognitive_map.data.items()
                if not self._is_attraction_grid_blocked(g)
            ),
            key=lambda x: x[1],
            default=None,
        )
        if best is None or best[1] < ATTRACT_EXPLOIT_THR:
            self._denoise_track_grid = None
            self._denoise_neg_frames = 0
            self._denoise_view_bins = set()
            return

        grid, attr = best
        if self._denoise_track_grid is not None and self._denoise_track_grid != grid:
            tx, ty, _ = self._grid_to_world(*self._denoise_track_grid)
            gx_new, gy_new, _ = self._grid_to_world(*grid)
            if float(np.hypot(gx_new - tx, gy_new - ty)) <= DENOISE_RADIUS:
                grid = self._denoise_track_grid
        if self._denoise_track_grid != grid:
            self._denoise_track_grid = grid
            self._denoise_neg_frames = 0
            self._denoise_view_bins = set()

        gx, gy, gz = self._grid_to_world(*grid)
        dist = np.hypot(uav_pos[0] - gx, uav_pos[1] - gy)
        uv = self._world_to_image_uv((gx, gy, gz), cam_tf, CAM_W, CAM_H)
        centered = False
        if uv is not None:
            du = uv[0] - (CAM_W * 0.5)
            dv = uv[1] - (CAM_H * 0.5)
            centered = np.hypot(du, dv) <= (DENOISE_CENTER_NORM * min(CAM_W, CAM_H))

        close_enough = dist <= DENOISE_RADIUS
        has_evidence = self._has_target_evidence_near(grid, detections)

        if close_enough and centered:
            view_bin = int(
                ((uav_yaw % 360.0) + 0.5 * DENOISE_VIEW_BIN_DEG) // DENOISE_VIEW_BIN_DEG
            )
            self._denoise_view_bins.add(view_bin)
            if has_evidence:
                self._denoise_neg_frames = 0
            else:
                self._denoise_neg_frames += 1
        elif has_evidence:
            self._denoise_neg_frames = 0

        if (
            close_enough
            and centered
            and (not has_evidence)
            and self._denoise_neg_frames >= DENOISE_NEG_FRAMES
            and len(self._denoise_view_bins) >= DENOISE_MIN_VIEWS
        ):
            for g, cell in list(self.cognitive_map.data.items()):
                wx, wy, _ = self._grid_to_world(*g)
                if float(np.hypot(wx - gx, wy - gy)) <= DENOISE_RADIUS:
                    self.confirmed_wrong.add(g)
                    cell["attraction"] = 0.0
            self._denoise_track_grid = None
            self._denoise_neg_frames = 0
            self._denoise_view_bins = set()
            print(f"[去噪] 区域{grid} attr={attr:.2f} 负观测成立，加入C'")

    def _select_auto_action(self, uav_pos, uav_yaw):
        if self._orbit_return_wp is not None:
            ox, oy, oz = self._orbit_return_wp
            dist = float(np.hypot(uav_pos[0] - ox, uav_pos[1] - oy))
            if dist <= ORBIT_REACH_R:
                self._orbit_return_wp = None
                self._orbit_first_wp = None
                print(f"[ORBIT] 已回到第一拍摄点，继续搜索")
                return None
            else:
                self.auto_status = "EXPLORE"
                return self._clamp_target_in_bounds(self._orbit_return_wp)

        if self._vlm_final_target is not None:
            self.auto_status = "FOUND"
            self._explore_lock_target = None
            self._explore_lock_time = 0.0
            self._explore_lock_score = 0.0
            self._search_result_pos = self._clamp_target_in_bounds(
                self._vlm_final_target
            )
            self._print_search_progress(uav_pos, self._vlm_final_target, 1.0, None, 0.0)
            return None

        if self._last_uav_pos is not None:
            moved = np.hypot(
                uav_pos[0] - self._last_uav_pos[0], uav_pos[1] - self._last_uav_pos[1]
            )
            if moved < STUCK_MOVE_EPS:
                self._stuck_steps += 1
            else:
                self._stuck_steps = 0
        self._last_uav_pos = (uav_pos[0], uav_pos[1], uav_pos[2])

        if self._confirm_lock_target is not None and self._confirm_lock_steps > 0:
            self.auto_status = "CONFIRM"
            self._confirm_lock_steps -= 1
            self._print_search_progress(
                uav_pos, self._confirm_lock_target, self._confirm_lock_score, None, 0.0
            )
            return self._clamp_target_in_bounds(self._confirm_lock_target)

        now = time.time()
        if now < self._force_explore_until:
            explore_target, explore_reward = self._get_explore_target(
                uav_pos, uav_yaw, prefer_inner=False
            )
            self._last_explore_target = explore_target
            self._last_explore_reward = float(explore_reward)
            self.auto_status = "EXPLORE"
            self._print_search_progress(
                uav_pos, None, 0.0, explore_target, explore_reward
            )
            return explore_target

        exploit_target, exploit_score, exploit_u_avg = self._get_exploit_target()
        if exploit_target is None and self._confirmed_target_pos is not None:
            exploit_target = self._clamp_target_in_bounds(self._confirmed_target_pos)
            exploit_score = max(
                exploit_score, self._clip01(self._confirm_lock_score, default=0.70)
            )
        self._last_exploit_target = exploit_target
        self._last_exploit_score = self._clip01(exploit_score, default=0.0)
        self._last_exploit_u_avg = float(self._clip01(exploit_u_avg, default=1.0))

        anchor = self._latest_exploit_anchor_grid
        if anchor is not None and exploit_target is not None:
            same_anchor_area = (
                anchor == self._repeat_anchor_grid
                or self._anchor_distance_xy(anchor, self._repeat_anchor_grid)
                <= EXPLOIT_ANCHOR_BLOCK_RADIUS_M
            )
            if same_anchor_area:
                if self._repeat_anchor_seen_since <= 0.0:
                    self._repeat_anchor_seen_since = now
            else:
                self._repeat_anchor_grid = anchor
                self._repeat_anchor_seen_since = now
            repeat_age = now - self._repeat_anchor_seen_since
            if repeat_age >= REPEAT_EXPLOIT_UNCONFIRMED_S:
                key = self._orbit_anchor_key_of(anchor)
                if key is not None:
                    orbit_score = self._orbit_ready_score(exploit_score, anchor)
                    if (
                        ORBIT_CONFIRM_ENABLE
                        and orbit_score >= ORBIT_START_ATTR_THR
                        and not self._is_orbit_anchor_on_cooldown(anchor, now)
                    ):
                        print(
                            f"[REPEAT] anchor={key} 持续{repeat_age:.1f}s未确认，"
                            "立即启动环视验证，不做吸引力衰减"
                        )
                        self._repeat_anchor_grid = None
                        self._repeat_anchor_seen_since = 0.0
                        self._last_exploit_score = orbit_score
                        self._start_orbit_confirm(exploit_target, uav_pos)
                        return self._clamp_target_in_bounds(exploit_target)
                    self._exploit_anchor_blocklist[key] = now + REPEAT_EXPLOIT_PENALTY_S
                    print(
                        f"[REPEAT] anchor={key} 持续{repeat_age:.1f}s未确认，"
                        f"屏蔽{REPEAT_EXPLOIT_PENALTY_S:.0f}s 转探索；不衰减，衰减只在环视否定后执行"
                    )
                    self._repeat_anchor_grid = None
                    self._repeat_anchor_seen_since = 0.0

                    (
                        exploit_target,
                        exploit_score,
                        exploit_u_avg,
                    ) = self._get_exploit_target()
                    self._last_exploit_target = exploit_target
                    self._last_exploit_score = self._clip01(exploit_score, default=0.0)
                    self._last_exploit_u_avg = float(
                        self._clip01(exploit_u_avg, default=1.0)
                    )
                    anchor = self._latest_exploit_anchor_grid
        else:
            self._repeat_anchor_grid = None
            self._repeat_anchor_seen_since = 0.0

        if now < self._exploit_lock_until and self._exploit_lock_target is not None:
            if exploit_target is None:
                self._exploit_lock_until = 0.0
                self._exploit_lock_target = None
                self._exploit_lock_score = 0.0
            else:
                lock_dist = float(
                    np.hypot(
                        exploit_target[0] - self._exploit_lock_target[0],
                        exploit_target[1] - self._exploit_lock_target[1],
                    )
                )
                keep_locked = (
                    lock_dist <= EXPLOIT_LOCK_SWITCH_DIST_M
                    and exploit_score
                    <= (self._exploit_lock_score + EXPLOIT_STRONGER_MARGIN)
                )
                if keep_locked:
                    lock_uav_dist = float(
                        np.hypot(
                            self._exploit_lock_target[0] - uav_pos[0],
                            self._exploit_lock_target[1] - uav_pos[1],
                        )
                    )
                    if (
                        lock_uav_dist <= EXPLOIT_NEAR_STALL_M
                        and self._orbit_ready_score(
                            self._exploit_lock_score, self._exploit_commit_anchor
                        )
                        < ORBIT_START_ATTR_THR
                    ):
                        self._exploit_lock_until = 0.0
                        self._exploit_lock_target = None
                        self._exploit_lock_score = 0.0
                    else:
                        self.auto_status = "EXPLOIT"
                        self._print_search_progress(
                            uav_pos,
                            self._exploit_lock_target,
                            self._exploit_lock_score,
                            None,
                            0.0,
                        )
                        return self._clamp_target_in_bounds(self._exploit_lock_target)

        if anchor is not None and exploit_target is not None:
            if (
                anchor == self._exploit_commit_anchor
                or self._anchor_distance_xy(anchor, self._exploit_commit_anchor)
                <= EXPLOIT_ANCHOR_BLOCK_RADIUS_M
            ):
                self._exploit_commit_count += 1
            else:
                self._exploit_commit_anchor = anchor
                self._exploit_commit_count = 1
            if self._exploit_commit_count >= EXPLOIT_COMMIT_REPEAT:
                self._exploit_lock_until = now + EXPLOIT_COMMIT_SEC
                self._exploit_lock_target = exploit_target
                self._exploit_lock_score = exploit_score
        else:
            self._exploit_commit_anchor = None
            self._exploit_commit_count = 0

        explore_target, explore_reward = self._get_explore_target(
            uav_pos, uav_yaw, prefer_inner=False
        )
        self._last_explore_target = explore_target
        self._last_explore_reward = float(explore_reward)

        if exploit_target is None and explore_target is None:
            self.auto_status = "EXPLORE"
            self._print_search_progress(uav_pos, None, 0.0, None, 0.0)
            return None
        if exploit_target is None:
            self.auto_status = "EXPLORE"
            self._print_search_progress(
                uav_pos, None, 0.0, explore_target, explore_reward
            )
            return explore_target
        if explore_target is None:
            self.auto_status = "EXPLOIT"
            self._print_search_progress(
                uav_pos, exploit_target, exploit_score, None, 0.0
            )
            return exploit_target

        e_dist = float(
            np.hypot(uav_pos[0] - exploit_target[0], uav_pos[1] - exploit_target[1])
        )
        orbit_score = self._orbit_ready_score(exploit_score, anchor)
        if e_dist <= EXPLOIT_NEAR_STALL_M and orbit_score < ORBIT_START_ATTR_THR:
            key = self._orbit_anchor_key_of(anchor)
            if key is not None:
                self._exploit_anchor_blocklist[key] = now + REPEAT_EXPLOIT_PENALTY_S
                self._repeat_anchor_grid = None
                self._repeat_anchor_seen_since = 0.0
                print(f"[EXPLOIT] 近距低分候选 anchor={key} score={orbit_score:.2f}，转探索")
                (
                    exploit_target,
                    exploit_score,
                    exploit_u_avg,
                ) = self._get_exploit_target()
                self._last_exploit_target = exploit_target
                self._last_exploit_score = self._clip01(exploit_score, default=0.0)
                self._last_exploit_u_avg = float(
                    self._clip01(exploit_u_avg, default=1.0)
                )
                anchor = self._latest_exploit_anchor_grid
                orbit_score = self._orbit_ready_score(exploit_score, anchor)
                if exploit_target is None:
                    self.auto_status = "EXPLORE"
                    self._print_search_progress(
                        uav_pos, None, 0.0, explore_target, explore_reward
                    )
                    return explore_target
                e_dist = float(
                    np.hypot(
                        uav_pos[0] - exploit_target[0], uav_pos[1] - exploit_target[1]
                    )
                )
        if (
            ORBIT_CONFIRM_ENABLE
            and orbit_score >= ORBIT_START_ATTR_THR
            and (now - self._orbit_last_time) >= ORBIT_COOLDOWN_S
            and not self._is_orbit_anchor_on_cooldown(anchor, now)
        ):
            self._last_exploit_score = orbit_score
            self.auto_status = "EXPLOIT"
            self._start_orbit_confirm(exploit_target, uav_pos)
            return exploit_target
        if (
            exploit_score >= EXPLOIT_DOMINANT_THR
            and exploit_u_avg >= EXPLORE_ADAPTIVE_U_THRESHOLD
        ) or e_dist < EXPLOIT_DIRECT_DIST_M:
            self.auto_status = "EXPLOIT"
            self._print_search_progress(
                uav_pos, exploit_target, exploit_score, explore_target, explore_reward
            )
            return exploit_target

        fused = self._fuse_directional_target(
            uav_pos, exploit_target, explore_target, exploit_u_avg=exploit_u_avg
        )
        if fused is None:
            self.auto_status = "EXPLOIT"
            self._print_search_progress(
                uav_pos, exploit_target, exploit_score, explore_target, explore_reward
            )
            return exploit_target

        self.auto_status = "FUSED"
        self._print_search_progress(
            uav_pos, exploit_target, exploit_score, explore_target, explore_reward
        )
        return fused

    def _observation_waypoint(self, target_pos, uav_pos):
        tx, ty, tz = target_pos
        dx = float(uav_pos[0]) - float(tx)
        dy = float(uav_pos[1]) - float(ty)
        dist = float(np.hypot(dx, dy))
        if dist < 1e-6:
            yaw_rad = np.radians(
                float(self.vehicle.get_transform().rotation.yaw) + 180.0
            )
            dx, dy = np.cos(yaw_rad), np.sin(yaw_rad)
            dist = 1.0
        ux, uy = dx / dist, dy / dist
        waypoint = (
            float(tx) + NAV_STANDOFF_M * ux,
            float(ty) + NAV_STANDOFF_M * uy,
            max(float(tz) + NAV_ALTITUDE_ABOVE_TARGET_M, NAV_MIN_ALTITUDE_M),
        )
        return self._clamp_flight_pos_in_bounds(waypoint)

    def _navigate_step(
        self,
        target_pos,
        uav_pos,
        uav_yaw,
        face_pos=None,
        yaw_speed=None,
        speed=None,
        observe=False,
        dt_s=1.0 / FPS,
    ):
        _ = uav_yaw
        dt = max(0.0, float(dt_s))
        observe_center = self._clamp_target_in_bounds(target_pos)
        nav_target = (
            self._observation_waypoint(observe_center, uav_pos)
            if observe and face_pos is None
            else target_pos
        )
        tx, ty, tz = self._clamp_flight_pos_in_bounds(nav_target)
        tz = max(float(tz), float(NAV_MIN_ALTITUDE_M))
        dx = tx - uav_pos[0]
        dy = ty - uav_pos[1]
        dz = tz - uav_pos[2]
        dist_xy = np.hypot(dx, dy)
        spd = float(speed) if speed is not None else float(UAV_SPEED)

        tf = self.vehicle.get_transform()
        loc = tf.location
        rot = tf.rotation

        fx, fy = tx, ty
        if face_pos is not None:
            fx, fy = float(face_pos[0]), float(face_pos[1])
        elif observe:
            fx, fy = float(observe_center[0]), float(observe_center[1])
        face_dx = fx - uav_pos[0]
        face_dy = fy - uav_pos[1]
        face_dist = np.hypot(face_dx, face_dy)
        ys = float(yaw_speed) if yaw_speed is not None else float(UAV_YAW_SPEED)
        if face_dist > 2.0:
            desired_yaw = np.degrees(np.arctan2(face_dy, face_dx))
            yaw_diff = (desired_yaw - rot.yaw + 180) % 360 - 180
            max_yaw_step = ys * dt
            rot.yaw += float(np.clip(yaw_diff, -max_yaw_step, max_yaw_step))

        if dist_xy > 1.0:
            step = min(spd * dt, dist_xy)
            loc.x += step * dx / dist_xy
            loc.y += step * dy / dist_xy

        if abs(dz) > 0.4:
            step_z = min(spd * dt * 0.6, abs(dz))
            loc.z = max(Z_MIN_M, min(Z_MAX_M, loc.z + step_z * np.sign(dz)))

        self._clamp_location_to_flight_bounds(loc)
        self.vehicle.set_transform(carla.Transform(loc, rot))

    def setup(self):
        print("=" * 60)
        print("ReF-AVS")
        print("=" * 60)
        self.uav_trajectory = []
        self._reset_mission_clock()
        self._last_semantic_panel = None
        self._last_attraction_panel = None
        self._last_uncertainty_panel = None
        self.found_time = None
        self._search_result_pos = None
        self._vlm_search_image_saved = False
        pygame.init()
        self.display = pygame.display.set_mode(
            (WINDOW_W, WINDOW_H), pygame.HWSURFACE | pygame.DOUBLEBUF
        )
        pygame.display.set_caption("ReF-AVS")
        self.clock = pygame.time.Clock()
        self.font_title = pygame.font.Font(None, TITLE_FONT_SIZE)
        self.font_legend = pygame.font.Font(None, 20)

        print("[1/7] 连接仿真环境...")
        self.client = carla.Client("localhost", 2000)
        self.client.set_timeout(10.0)
        self.world = self.client.get_world()
        print("  OK: 仿真环境已连接")

        print("[2/7] 生成UAV...")
        self.vehicle = self.world.get_spectator()
        initial_pose = INITIAL_UAV_POSE
        initial_z = max(float(initial_pose["z"]), float(INITIAL_SCAN_ALTITUDE_M))
        self.vehicle.set_transform(
            carla.Transform(
                carla.Location(
                    x=float(initial_pose["x"]),
                    y=float(initial_pose["y"]),
                    z=initial_z,
                ),
                carla.Rotation(
                    pitch=float(initial_pose["pitch"]),
                    yaw=float(initial_pose["yaw"]),
                    roll=float(initial_pose["roll"]),
                ),
            )
        )
        print(f"  OK: UAV已生成 z={initial_z:.1f}m")

        print("[3/7] 创建RGB/深度相机...")
        bp_lib = self.world.get_blueprint_library()
        cam_tf = carla.Transform(
            carla.Location(x=1.5, z=2.0), carla.Rotation(pitch=-25)
        )
        rgb_bp = bp_lib.find("sensor.camera.rgb")
        rgb_bp.set_attribute("image_size_x", str(CAM_W))
        rgb_bp.set_attribute("image_size_y", str(CAM_H))
        rgb_bp.set_attribute("fov", str(FOV_DEG))
        self.camera_rgb = self.world.spawn_actor(rgb_bp, cam_tf, attach_to=self.vehicle)
        self.camera_rgb.listen(self._on_image)
        dep_bp = bp_lib.find("sensor.camera.depth")
        dep_bp.set_attribute("image_size_x", str(CAM_W))
        dep_bp.set_attribute("image_size_y", str(CAM_H))
        dep_bp.set_attribute("fov", str(FOV_DEG))
        self.camera_depth = self.world.spawn_actor(
            dep_bp, cam_tf, attach_to=self.vehicle
        )
        self.camera_depth.listen(self._on_depth)
        print("  OK: 相机就绪")

        print(f"[4/7] 检查百炼 VLM API ({VLM_API_MODEL})...")
        if not _vlm_api_key():
            raise RuntimeError(
                "DASHSCOPE_API_KEY 未设置；请先执行 " 'export DASHSCOPE_API_KEY="sk-xxxxxxxx"'
            )
        print(f"  OK: 百炼 API 已配置 endpoint={VLM_API_BASE_URL}")

        self._start_vlm_queue_worker()

        image_dir = os.path.join(os.path.dirname(__file__), "..", "image")
        n_aux = len(TARGET_IMAGE_FILES_AUX)
        print(
            f"[5/7] 加载目标图片({len(TARGET_IMAGE_FILES)}张"
            f"{' + ' + str(n_aux) + '张ClearNoon辅助' if n_aux else ''})并加载GSAM..."
        )
        if not TARGET_NAME or not TARGET_IMAGE_FILES:
            raise RuntimeError("ReF-AVS需要由target.json注入目标名称和参考图片")
        print(f"  目标名称: {TARGET_NAME}")
        print(f"  场景提示: {TARGET_SCENE_HINT}")
        image_paths = []
        for fn in TARGET_IMAGE_FILES:
            if os.path.isabs(fn):
                image_paths.append(fn)
            else:
                image_paths.append(os.path.join(image_dir, fn))
        self.target_images = [Image.open(p) for p in image_paths]
        for i, fn in enumerate(TARGET_IMAGE_FILES):
            print(f"  目标图{i+1}: {fn} ({self.target_images[i].size})")

        aux_paths = []
        for fn in TARGET_IMAGE_FILES_AUX:
            if os.path.isabs(fn):
                aux_paths.append(fn)
            else:
                aux_paths.append(os.path.join(image_dir, fn))
        self.target_images_aux = [Image.open(p) for p in aux_paths]
        if self.target_images_aux:
            for i, fn in enumerate(TARGET_IMAGE_FILES_AUX):
                print(f"  辅助参考图{i+1}: {fn} ({self.target_images_aux[i].size})")
        self.target_description = TARGET_DESCRIPTION

        self.initial_attraction_scores = {}
        self.gsam_classes = list(self._target_fallback_priors().keys())
        self.label_colors = {}
        for i, cls in enumerate(self.gsam_classes):
            self.label_colors[cls] = _PALETTE[i % len(_PALETTE)]
        self.label_colors["vlm_region"] = VLM_BOX_COLOR

        if getattr(self, "_gsam_detector", None) is None:
            self._init_gsam()
        else:
            print("  OK: 复用已加载 GroundedSAM")

        print("[6/7] 初始化三维地图...")
        bounds_xy, _ = get_map_bounds_and_resolution(
            self.world.get_map(),
            base_resolution=MAP_RES_XY,
            max_resolution=MAP_RES_XY,
            margin=MAP_MARGIN_M,
            z_min=Z_MIN_M,
            z_max=Z_MAX_M,
        )
        x_min, x_max, y_min, y_max, _, _ = bounds_xy
        x_min = float(np.floor(x_min / GRID_STEP) * GRID_STEP)
        x_max = float(np.ceil(x_max / GRID_STEP) * GRID_STEP)
        y_min = float(np.floor(y_min / GRID_STEP) * GRID_STEP)
        y_max = float(np.ceil(y_max / GRID_STEP) * GRID_STEP)
        z_max_scaled = Z_MIN_M + (Z_MAX_M - Z_MIN_M) * self.z_scale
        self.map_bounds_scaled = (x_min, x_max, y_min, y_max, Z_MIN_M, z_max_scaled)
        self.map_bounds_real = (x_min, x_max, y_min, y_max, Z_MIN_M, Z_MAX_M)
        self._update_flight_bounds()
        tf = self.vehicle.get_transform()
        loc = self._clamp_location_to_flight_bounds(tf.location)
        self.vehicle.set_transform(carla.Transform(loc, tf.rotation))
        self.semantic_map = SemanticMap(
            bounds=self.map_bounds_scaled, resolution=MAP_RES_XY
        )
        self.cognitive_map = CognitiveMap(
            bounds=self.map_bounds_scaled, resolution=MAP_RES_XY
        )
        self.uncertainty_map = UncertaintyMap(
            bounds=self.map_bounds_scaled, resolution=MAP_RES_XY
        )
        self.uncertainty_map.alpha = 0.0
        print("  OK: 地图初始化完成")
        print("[7/7] 环境与GSAM已就绪，开始VLM目标先验调用...")
        self.initial_attraction_scores = self._analyze_target_image_priors()
        vlm_classes = list(self.initial_attraction_scores.keys())
        self.gsam_classes = (
            vlm_classes if vlm_classes else list(self._target_fallback_priors().keys())
        )
        self._gsam_detector.set_classes(self.gsam_classes)
        self.label_colors = {}
        for i, cls in enumerate(self.gsam_classes):
            self.label_colors[cls] = _PALETTE[i % len(_PALETTE)]
        self.label_colors["vlm_region"] = VLM_BOX_COLOR
        print(
            "  OK: 全部环境已加载，VLM先验分析完成  "
            f"先验类={len(vlm_classes)}  "
            f"检测类={len(self.gsam_classes)}"
        )
        print(f"  检测类别: {self.gsam_classes}")

        mode_str = "自动" if self.auto_mode else "手动"
        print("\n" + "=" * 60)
        print(f"系统就绪 ({mode_str}模式，M键切换)")
        print("  手动: WASD前后转向  QE升降  ←→平移  ESC退出")
        print("  K键: 跳过当前任务并继续下一个 (批处理中生效)")
        print(
            f"  感知: GroundedSAM持续扫描 + VLM姿态触发定位("
            f"移动{VLM_TRIGGER_MOVE_M:.0f}m / 旋转{VLM_TRIGGER_YAW_DEG:.0f}deg / 融合阈值{VLM_TRIGGER_COMBINED_SCORE:.1f})"
        )
        print("  确认策略: 初始环视完成后，靠近高吸引力区域执行环绕确认")
        print("  自动策略: 方向向量自适应融合 — 聚类不确定性越低explore越强")
        print(
            f"  融合权重: exploit基准={EXPLOIT_DIR_WEIGHT:.2f}  explore基准={EXPLORE_DIR_WEIGHT:.2f}  "
            f"自适应加成最大={EXPLORE_ADAPTIVE_BONUS_MAX:.2f}  主导需u≥{EXPLORE_ADAPTIVE_U_THRESHOLD}"
        )
        print(
            f"  探索采样: 多档距离={EXPLORE_MULTI_RADII}m  视野范围={UNCERTAINTY_VIEW_RANGE}m  未观测格子={UNCERTAINTY_UNSEEN_VAL}"
        )
        print(
            f"  不确定性更新: 每{UNCERTAINTY_UPDATE_INTERVAL_S:.1f}s 可见格下降{UNCERTAINTY_DROP_PER_SEC:.2f}"
        )
        print(
            f"  飞行参数: UAV_SPEED={UAV_SPEED}m/s  YAW_SPEED={UAV_YAW_SPEED}deg/s  "
            f"EXPLORE_YAW={EXPLORE_YAW_SPEED}deg/s  ORBIT_SPEED={ORBIT_SPEED}m/s  "
            f"ORBIT_FACE_YAW={ORBIT_FACE_YAW_SPEED}deg/s"
        )
        print("=" * 60 + "\n")

    def _scale_z(self, z_real):
        return Z_MIN_M + (z_real - Z_MIN_M) * self.z_scale

    def _unscale_z(self, z_scaled):
        return Z_MIN_M + (z_scaled - Z_MIN_M) / self.z_scale

    def _world_to_grid(self, x, y, z_real):
        z_scaled = self._scale_z(z_real)
        x_min, _, y_min, _, z_min, _ = self.map_bounds_scaled
        return (
            int((x - x_min) / self.grid_res_xy),
            int((y - y_min) / self.grid_res_xy),
            int((z_scaled - z_min) / self.grid_res_xy),
        )

    def _grid_to_world(self, i, j, k):
        x_min, _, y_min, _, z_min, _ = self.map_bounds_scaled
        x = x_min + (i + 0.5) * self.grid_res_xy
        y = y_min + (j + 0.5) * self.grid_res_xy
        z_scaled = z_min + (k + 0.5) * self.grid_res_xy
        return x, y, self._unscale_z(z_scaled)

    def _grid_shape(self):
        x_min, x_max, y_min, y_max, z_min, z_max = self.map_bounds_scaled
        nx = max(1, int(np.ceil((x_max - x_min) / self.grid_res_xy)))
        ny = max(1, int(np.ceil((y_max - y_min) / self.grid_res_xy)))
        nz = max(1, int(np.ceil((z_max - z_min) / self.grid_res_xy)))
        return nx, ny, nz

    def _is_grid_in_bounds(self, grid):
        i, j, k = grid
        nx, ny, nz = self._grid_shape()
        return (0 <= i < nx) and (0 <= j < ny) and (0 <= k < nz)

    def _clamp_target_in_bounds(self, pos):
        x, y, z = pos
        x_min, x_max, y_min, y_max, z_min, z_max = self.map_bounds_real
        eps = max(0.5 * self.grid_res_xy, 1e-3)
        x = float(np.clip(x, x_min + eps, x_max - eps))
        y = float(np.clip(y, y_min + eps, y_max - eps))
        z = float(np.clip(z, z_min, z_max))
        return (x, y, z)

    def _update_flight_bounds(self):
        x_min, x_max, y_min, y_max, z_min, z_max = self.map_bounds_real
        inset = max(float(FLIGHT_FENCE_INSET_M), 1e-3)
        if (x_max - x_min) <= 2 * inset or (y_max - y_min) <= 2 * inset:
            inset = max(0.5 * self.grid_res_xy, 1e-3)
        self.flight_bounds_real = (
            x_min + inset,
            x_max - inset,
            y_min + inset,
            y_max - inset,
            z_min,
            z_max,
        )

    def _clamp_flight_pos_in_bounds(self, pos):
        if self.flight_bounds_real is None:
            return self._clamp_target_in_bounds(pos)
        x, y, z = pos
        x_min, x_max, y_min, y_max, z_min, z_max = self.flight_bounds_real
        return (
            float(np.clip(x, x_min, x_max)),
            float(np.clip(y, y_min, y_max)),
            float(np.clip(z, z_min, z_max)),
        )

    def _is_flight_pos_in_bounds(self, pos):
        if self.flight_bounds_real is None:
            return self._is_world_pos_in_bounds(pos)
        x, y, z = pos
        x_min, x_max, y_min, y_max, z_min, z_max = self.flight_bounds_real
        return (x_min <= x <= x_max) and (y_min <= y <= y_max) and (z_min <= z <= z_max)

    def _clamp_location_to_flight_bounds(self, loc):
        loc.x, loc.y, loc.z = self._clamp_flight_pos_in_bounds((loc.x, loc.y, loc.z))
        return loc

    def _prune_sync_cache(self, frame):
        min_keep = frame - self._sync_cache_keep
        for k in [k for k in self._image_cache.keys() if k < min_keep]:
            self._image_cache.pop(k, None)
            self._image_tf_cache.pop(k, None)
            self._image_ts_cache.pop(k, None)
        for k in [k for k in self._depth_cache.keys() if k < min_keep]:
            self._depth_cache.pop(k, None)
        for k in [k for k in self._depth_tf_cache.keys() if k < min_keep]:
            self._depth_tf_cache.pop(k, None)
            self._depth_ts_cache.pop(k, None)

    def _set_synced_pair(self, image_frame, depth_frame):
        img = self._image_cache.get(image_frame)
        dep = self._depth_cache.get(depth_frame)
        if img is None or dep is None:
            return False
        img_ts = float(self._image_ts_cache.get(image_frame, -1.0))
        dep_ts = float(self._depth_ts_cache.get(depth_frame, -1.0))
        if (
            img_ts >= 0.0
            and dep_ts >= 0.0
            and abs(img_ts - dep_ts) > SENSOR_SYNC_MAX_DT_S
        ):
            return False

        self.current_image = img
        self.current_depth = dep
        self.current_cam_tf = self._depth_tf_cache.get(
            depth_frame
        ) or self._image_tf_cache.get(image_frame)
        self.current_image_frame = int(image_frame)
        self.current_depth_frame = int(depth_frame)
        self.current_tf_frame = int(depth_frame)
        self.current_sync_ts = dep_ts if dep_ts >= 0.0 else img_ts

        self._image_cache.pop(image_frame, None)
        self._image_tf_cache.pop(image_frame, None)
        self._image_ts_cache.pop(image_frame, None)
        self._depth_cache.pop(depth_frame, None)
        self._depth_tf_cache.pop(depth_frame, None)
        self._depth_ts_cache.pop(depth_frame, None)
        return True

    def _try_sync_nearest_locked(self):
        if not self._image_ts_cache or not self._depth_ts_cache:
            return False
        best = None
        for ifr, its in self._image_ts_cache.items():
            for dfr, dts in self._depth_ts_cache.items():
                dt = abs(float(its) - float(dts))
                if dt > SENSOR_SYNC_MAX_DT_S:
                    continue
                if best is None or dt < best[0]:
                    best = (dt, ifr, dfr)
        if best is None:
            return False
        return self._set_synced_pair(best[1], best[2])

    def _try_sync_frame(self, frame):
        if frame in self._image_cache and frame in self._depth_cache:
            return self._set_synced_pair(frame, frame)
        return False

    def _on_image(self, image):
        array = np.frombuffer(image.raw_data, dtype=np.uint8)
        array = array.reshape((image.height, image.width, 4))[:, :, :3]
        frame = int(getattr(image, "frame", -1))
        ts = float(getattr(image, "timestamp", -1.0))
        with self._sensor_lock:
            self._image_cache[frame] = array[:, :, ::-1]
            self._image_tf_cache[frame] = image.transform
            self._image_ts_cache[frame] = ts
            self._try_sync_frame(frame)
            self._prune_sync_cache(frame)

    def _on_depth(self, image):
        raw = np.frombuffer(image.raw_data, dtype=np.uint8).copy()
        d = raw.reshape((image.height, image.width, 4))[:, :, :3].astype(np.float32)
        d = d[:, :, ::-1]
        depth_norm = (d[:, :, 0] + d[:, :, 1] * 256 + d[:, :, 2] * 256 * 256) / (
            256**3 - 1
        )
        frame = int(getattr(image, "frame", -1))
        ts = float(getattr(image, "timestamp", -1.0))
        with self._sensor_lock:
            self._depth_cache[frame] = depth_norm * 1000.0
            self._depth_tf_cache[frame] = image.transform
            self._depth_ts_cache[frame] = ts
            self._try_sync_frame(frame)
            self._prune_sync_cache(frame)

    @staticmethod
    def _clone_transform(tf):
        if tf is None:
            return None
        return carla.Transform(
            carla.Location(x=tf.location.x, y=tf.location.y, z=tf.location.z),
            carla.Rotation(
                pitch=tf.rotation.pitch, yaw=tf.rotation.yaw, roll=tf.rotation.roll
            ),
        )

    def _get_synced_sensor_snapshot(self):
        with self._sensor_lock:
            if (
                self.current_image is None or self.current_depth is None
            ) and self._try_sync_nearest_locked():
                pass
            elif self.current_image is None or self.current_depth is None:
                self._try_sync_nearest_locked()
            if self.current_image is None or self.current_depth is None:
                return None, None, None, -1
            if self.current_image_frame < 0 or self.current_depth_frame < 0:
                return None, None, None, -1
            if self.current_cam_tf is None:
                return None, None, None, -1
            frame_id = int(self.current_depth_frame)
            return (
                self.current_image.copy(),
                self.current_depth.copy(),
                self._clone_transform(self.current_cam_tf),
                frame_id,
            )

    def _build_camera_k(self, width, height, fov):
        focal = width / (2.0 * np.tan(np.radians(fov) / 2.0))
        return np.array([[focal, 0, width / 2.0], [0, focal, height / 2.0], [0, 0, 1]])

    def _transform_to_matrix(self, transform):
        import math

        loc = transform.location
        rot = transform.rotation
        roll, pitch, yaw = (
            math.radians(rot.roll),
            math.radians(rot.pitch),
            math.radians(rot.yaw),
        )
        cr, sr = math.cos(roll), math.sin(roll)
        cp, sp = math.cos(pitch), math.sin(pitch)
        cy, sy = math.cos(yaw), math.sin(yaw)
        R = np.array(
            [
                [cy * cp, -cy * sp * sr - sy * cr, -cy * sp * cr + sy * sr],
                [sy * cp, -sy * sp * sr + cy * cr, -sy * sp * cr - cy * sr],
                [sp, cp * sr, cp * cr],
            ]
        )
        T = np.eye(4)
        T[:3, :3] = R
        T[:3, 3] = [loc.x, loc.y, loc.z]
        return T

    def _project_depth_to_world_carla(self, u, v, depth, K, pose):
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        ray = np.array([1.0, (u - cx) / fx, -(v - cy) / fy], dtype=np.float64)
        ray /= max(np.linalg.norm(ray), 1e-9)
        point_cam = np.array([ray[0] * depth, ray[1] * depth, ray[2] * depth, 1.0])
        pw = pose @ point_cam
        return float(pw[0]), float(pw[1]), float(pw[2])

    def _ray_ground_intersect(self, u, v, K, pose, ground_z=None):
        if ground_z is None:
            ground_z = float(Z_MIN_M)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]

        ray_cam = np.array([1.0, (u - cx) / fx, -(v - cy) / fy], dtype=np.float64)
        ray_cam /= max(np.linalg.norm(ray_cam), 1e-9)

        origin = np.array([pose[0, 3], pose[1, 3], pose[2, 3]], dtype=np.float64)
        direction = (pose[:3, :3] @ ray_cam).astype(np.float64)

        if abs(direction[2]) < 1e-9:
            return None
        t = (ground_z - origin[2]) / direction[2]
        if t <= 0:
            return None
        wx = origin[0] + direction[0] * t
        wy = origin[1] + direction[1] * t
        wz = ground_z
        if not self._is_world_pos_in_bounds((wx, wy, wz)):
            return None
        return (float(wx), float(wy), float(wz))

    def _sample_depth_center(self, depth_map, u, v):
        if depth_map is None:
            return None
        h, w = depth_map.shape
        if not (0 <= u < w and 0 <= v < h):
            return None
        for win in (self.depth_window, self.depth_window + 4, self.depth_window + 8):
            half = max(1, int(win) // 2)
            patch = depth_map[
                max(0, v - half) : min(h - 1, v + half) + 1,
                max(0, u - half) : min(w - 1, u + half) + 1,
            ]
            valid = patch[(patch > self.min_depth_m) & (patch < self.max_depth_m)]
            if valid.size > 0:
                return float(np.median(valid))
        return None

    def _apply_manual_control(self, keys, dt_s):
        tf = self.vehicle.get_transform()
        loc = tf.location
        rot = tf.rotation
        yaw_rad = np.deg2rad(rot.yaw)
        dt = max(0.0, float(dt_s))
        linear_step = UAV_SPEED * dt
        yaw_step = UAV_YAW_SPEED * dt
        moved = False
        if keys[pygame.K_w]:
            loc.x += linear_step * np.cos(yaw_rad)
            loc.y += linear_step * np.sin(yaw_rad)
            moved = True
        if keys[pygame.K_s]:
            loc.x -= linear_step * np.cos(yaw_rad)
            loc.y -= linear_step * np.sin(yaw_rad)
            moved = True
        if keys[pygame.K_a]:
            rot.yaw -= yaw_step
            moved = True
        if keys[pygame.K_d]:
            rot.yaw += yaw_step
            moved = True
        if keys[pygame.K_q]:
            loc.z = min(Z_MAX_M, loc.z + linear_step)
            moved = True
        if keys[pygame.K_e]:
            loc.z = max(Z_MIN_M, loc.z - linear_step)
            moved = True
        if keys[pygame.K_LEFT]:
            loc.x += linear_step * np.cos(yaw_rad + np.pi / 2)
            loc.y += linear_step * np.sin(yaw_rad + np.pi / 2)
            moved = True
        if keys[pygame.K_RIGHT]:
            loc.x += linear_step * np.cos(yaw_rad - np.pi / 2)
            loc.y += linear_step * np.sin(yaw_rad - np.pi / 2)
            moved = True
        if moved:
            self._clamp_location_to_flight_bounds(loc)
            self.vehicle.set_transform(carla.Transform(loc, rot))
        return moved

    def detect_objects(self, image_snap, depth_snap, cam_tf_snap):
        if image_snap is None or depth_snap is None or cam_tf_snap is None:
            return []
        if not self.gsam_classes:
            return []

        if self._gsam_detector is None:
            self._init_gsam()

        self._gsam_detector.set_classes(self.gsam_classes)
        raw_results = self._gsam_detector.detect(image_snap, depth_snap)

        detections = []
        pose_matrix = self._transform_to_matrix(cam_tf_snap)
        h_snap, w_snap = image_snap.shape[:2]
        depth_h, depth_w = depth_snap.shape[:2]
        depth_scale_x = depth_w / max(1, w_snap)
        depth_scale_y = depth_h / max(1, h_snap)
        K = self._build_camera_k(depth_w, depth_h, FOV_DEG)

        for result in raw_results:
            x1, y1, x2, y2 = self._det_field(result, "bbox", (0, 0, 0, 0))
            label = self._det_field(result, "label", "")
            conf = self._det_field(result, "confidence", 0)
            mask = self._det_field(result, "mask", None)
            center_2d = self._det_field(result, "center_2d", None)
            depth_value = self._det_field(result, "depth", None)
            if (h_snap, w_snap) != (depth_h, depth_w):
                depth_value = None

            if conf < 0.50:
                continue

            if center_2d is not None:
                u, v = center_2d
            else:
                u, v = int((x1 + x2) / 2), int((y1 + y2) / 2)

            depth_u = int(np.clip(round(u * depth_scale_x), 0, depth_w - 1))
            depth_v = int(np.clip(round(v * depth_scale_y), 0, depth_h - 1))
            radius_rgb = 0.25 * max(float(x2 - x1), float(y2 - y1))
            radius_px = int(
                np.clip(
                    radius_rgb * 0.5 * (depth_scale_x + depth_scale_y),
                    SEMANTIC_IMAGE_RADIUS_PX * min(depth_scale_x, depth_scale_y),
                    128 * max(depth_scale_x, depth_scale_y),
                )
            )
            center_grids = self._image_circle_grids(
                depth_snap, cam_tf_snap, (depth_u, depth_v), radius_px
            )

            mask_grids = self._mask_to_world_grids(mask, depth_snap, cam_tf_snap)
            map_grids = list(set(center_grids + mask_grids))

            if depth_value is None:
                depth_value = self._sample_depth_center(depth_snap, depth_u, depth_v)

            fallback_world_pos = None
            if depth_value is not None:
                fallback_world_pos = self._project_depth_to_world_carla(
                    depth_u, depth_v, depth_value, K, pose_matrix
                )
                fallback_world_pos = (
                    fallback_world_pos[0],
                    fallback_world_pos[1],
                    max(Z_MIN_M, min(Z_MAX_M, fallback_world_pos[2])),
                )

                world_disk = self._world_radius_grids(fallback_world_pos)
                map_grids = list(set(map_grids + world_disk))

            if depth_value is None and not map_grids:
                continue

            if depth_value is not None and (
                depth_value < SEMANTIC_DIST_MIN_M or depth_value > SEMANTIC_DIST_MAX_M
            ):
                if not map_grids:
                    continue
                depth_value = None

            if depth_value is not None:
                world_pos = fallback_world_pos
            else:
                pts = np.array(
                    [self._grid_to_world(*g) for g in map_grids], dtype=np.float64
                )
                mean_pos = np.mean(pts, axis=0)
                world_pos = (float(mean_pos[0]), float(mean_pos[1]), float(mean_pos[2]))

            dot = {
                "world_pos": world_pos,
                "label": label,
                "distance": depth_value,
                "confidence": conf,
                "bbox": (int(x1), int(y1), int(x2), int(y2)),
                "map_grids": map_grids,
                "mask": mask,
            }
            detections.append(dot)

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return detections

    def _init_gsam(self):
        from grounded_sam import create_grounded_sam

        print("[GSAM] 初始化 GroundedSAM...")
        self._gsam_detector = create_grounded_sam(
            box_threshold=GSAM_BOX_THRESHOLD,
            text_threshold=GSAM_TEXT_THRESHOLD,
            device_id=GSAM_DEVICE_ID,
            use_sam=True,
        )
        print(f"  OK: GroundedSAM 已加载 (device=cuda:{GSAM_DEVICE_ID}, 物理GPU2)")

    def _update_semantic_map(self, detections, step):
        for det in detections:
            conf = float(det.get("confidence", 1.0))
            label = det["label"]
            grids = det.get("map_grids") or []
            if not grids:
                x, y, z = det["world_pos"]
                z = max(Z_MIN_M, min(Z_MAX_M, z))
                grid = self._world_to_grid(x, y, z)
                grids = [grid] if self._is_grid_in_bounds(grid) else []
            self._write_semantic_grids(grids, label, conf, step=step)

    @staticmethod
    def _det_field(r, name, default=None):
        if hasattr(r, name):
            return getattr(r, name)
        if isinstance(r, dict):
            return r.get(name, default)
        return default

    def _run_background_gsam(self, img_snap, depth_snap, cam_tf_snap):
        if self._gsam_detector is None:
            return []
        if not self.initial_attraction_scores:
            return []

        if type(self._gsam_detector).__name__ != "GroundedSAM":
            return []
        self._gsam_detector.set_classes(list(BG_GSAM_CLASSES))
        raw = self._gsam_detector.detect(img_snap, depth_snap)
        dets = []
        for r in raw:
            conf = self._det_field(r, "confidence", 0)
            if conf < 0.40:
                continue
            label = self._det_field(r, "label", "")
            bbox = self._det_field(r, "bbox", (0, 0, 0, 0))
            center_2d = self._det_field(r, "center_2d", None)
            depth_val = self._det_field(r, "depth", None)
            if img_snap.shape[:2] != depth_snap.shape[:2]:
                depth_val = None
            mask = self._det_field(r, "mask", None)

            u = center_2d[0] if center_2d else int((bbox[0] + bbox[2]) / 2)
            v = center_2d[1] if center_2d else int((bbox[1] + bbox[3]) / 2)
            rgb_h, rgb_w = img_snap.shape[:2]
            dep_h, dep_w = depth_snap.shape[:2]
            depth_u = int(np.clip(round(u * dep_w / max(1, rgb_w)), 0, dep_w - 1))
            depth_v = int(np.clip(round(v * dep_h / max(1, rgb_h)), 0, dep_h - 1))
            d = depth_val or self._sample_depth_center(depth_snap, depth_u, depth_v)
            grids = []
            world_pos = None
            if d is not None:
                K = self._build_camera_k(dep_w, dep_h, FOV_DEG)
                P = self._transform_to_matrix(cam_tf_snap)
                wx, wy, wz = self._project_depth_to_world_carla(
                    depth_u, depth_v, d, K, P
                )
                world_pos = (wx, wy, max(Z_MIN_M, min(Z_MAX_M, wz)))
                grids = self._world_radius_grids(world_pos)

                if grids:
                    self._write_semantic_grids(grids, label, conf)

                matched_key, matched_score = self._fuzzy_prior_lookup(
                    label, self.initial_attraction_scores
                )
                attr = (
                    self._clip01(matched_score * conf * GSAM_ATTR_GAIN)
                    if matched_key is not None
                    else 0.0
                )
                self._write_gsam_cognitive_grids(grids, attr)
            if grids or world_pos is not None:
                dets.append(
                    {
                        "world_pos": world_pos,
                        "label": label,
                        "confidence": conf,
                        "distance": d,
                        "bbox": tuple(int(v) for v in bbox),
                        "map_grids": grids,
                        "mask": mask,
                    }
                )
        return dets

    def _get_visible_cells_cone(self, camera_transform, fov, view_range):
        cam_loc = camera_transform.location
        cam_rot = camera_transform.rotation
        yaw = np.deg2rad(cam_rot.yaw)
        pitch = np.deg2rad(cam_rot.pitch)
        forward = np.array(
            [
                np.cos(yaw) * np.cos(pitch),
                np.sin(yaw) * np.cos(pitch),
                np.sin(pitch),
            ]
        )
        norm = np.linalg.norm(forward)
        if norm > 1e-6:
            forward /= norm
        cos_half = np.cos(np.deg2rad(fov) * 0.5)
        center_grid = self._world_to_grid(cam_loc.x, cam_loc.y, Z_MIN_M)
        max_offset_xy = int(view_range / self.grid_res_xy) + 1
        visible = []
        for di in range(-max_offset_xy, max_offset_xy + 1):
            for dj in range(-max_offset_xy, max_offset_xy + 1):
                cell = (center_grid[0] + di, center_grid[1] + dj)
                if not self._is_uncertainty_key_in_bounds(cell):
                    continue
                cx, cy_, cz = self._uncertainty_key_to_world(cell)
                vec = np.array([cx - cam_loc.x, cy_ - cam_loc.y, cz - cam_loc.z])
                dist3 = np.linalg.norm(vec)
                dist_xy = float(np.hypot(cx - cam_loc.x, cy_ - cam_loc.y))
                if dist3 < 1e-6 or dist_xy > view_range or vec[2] > 0.0:
                    continue
                if np.dot(vec / dist3, forward) >= cos_half:
                    visible.append(cell)
        return visible

    def _update_uncertainty_from_cells(self, uav_pos, visible_cells, elapsed_s):
        _ = uav_pos
        for cell in visible_cells:
            key = self._uncertainty_key(cell)
            if not self._is_uncertainty_key_in_bounds(key):
                continue
            old_val = self._get_uncertainty(key)
            new_val = self._predict_uncertainty_after_observation(old_val, elapsed_s)
            self.uncertainty_map.data[key] = new_val

    def _get_vlm_label_color(self, label):
        key = str(label).strip().lower()
        if key in self.vlm_label_colors:
            return self.vlm_label_colors[key]
        seed = hashlib.md5(key.encode("utf-8")).hexdigest()
        hue = (int(seed[:8], 16) % 360) / 360.0
        sat = 0.78
        val = 0.95
        i = int(hue * 6.0)
        f = hue * 6.0 - i
        i = i % 6
        p = val * (1.0 - sat)
        q = val * (1.0 - f * sat)
        t = val * (1.0 - (1.0 - f) * sat)
        if i == 0:
            r, g, b = val, t, p
        elif i == 1:
            r, g, b = q, val, p
        elif i == 2:
            r, g, b = p, val, t
        elif i == 3:
            r, g, b = p, q, val
        elif i == 4:
            r, g, b = t, p, val
        else:
            r, g, b = val, p, q
        color = (int(255 * r), int(255 * g), int(255 * b))
        self.vlm_label_colors[key] = color
        return color

    def _get_label_color(self, label):
        if str(label).startswith("vlm:"):
            return self._get_vlm_label_color(label)
        return self.label_colors.get(label, get_label_color(label))

    @staticmethod
    def _attraction_to_color(score):
        s = max(0.0, min(1.0, float(score)))
        if s <= 0.5:
            return (int(510 * s), 255, 0)
        return (255, int(510 * (1.0 - s)), 0)

    @staticmethod
    def _uncertainty_to_color(score):
        s = max(0.0, min(1.0, float(score)))
        light = np.array(UNC_COLOR_LIGHT, dtype=np.float32)
        dark = np.array(UNC_COLOR_DARK, dtype=np.float32)
        c = light + s * (dark - light)
        return (int(c[0]), int(c[1]), int(c[2]))

    def _project_point(self, point, bounds, surface_size):
        width, height = surface_size
        x_min, x_max, y_min, y_max, z_min, _ = bounds
        x0 = point[0] - 0.5 * (x_min + x_max)
        y0 = point[1] - 0.5 * (y_min + y_max)
        z0 = point[2] - z_min
        az = np.radians(self.view_azimuth_deg)
        el = np.radians(self.view_elevation_deg)
        x1 = np.cos(az) * x0 - np.sin(az) * y0
        y1 = np.sin(az) * x0 + np.cos(az) * y0
        y2 = np.cos(el) * y1 - np.sin(el) * z0
        z2 = np.sin(el) * y1 + np.cos(el) * z0
        scale = min(
            width / (max(x_max - x_min, 1e-6) * 1.2),
            height / (max(y_max - y_min, 1e-6) * 1.2),
        )
        return (
            int(width * 0.5 + x1 * scale),
            int(height * 0.65 + y2 * scale),
            y2 + 0.25 * z2,
        )

    def _draw_3d_grid(self, surface, bounds):
        width, height = surface.get_size()
        x_min, x_max, y_min, y_max, z_min, _ = bounds
        layer = pygame.Surface((width, height), pygame.SRCALPHA)
        color = (60, 60, 60, 120)
        for x in self._grid_ticks(x_min, x_max):
            p1 = self._project_point((x, y_min, z_min), bounds, (width, height))
            p2 = self._project_point((x, y_max, z_min), bounds, (width, height))
            pygame.draw.line(layer, color, (p1[0], p1[1]), (p2[0], p2[1]), 1)
        for y in self._grid_ticks(y_min, y_max):
            p1 = self._project_point((x_min, y, z_min), bounds, (width, height))
            p2 = self._project_point((x_max, y, z_min), bounds, (width, height))
            pygame.draw.line(layer, color, (p1[0], p1[1]), (p2[0], p2[1]), 1)
        surface.blit(layer, (0, 0))

    def _draw_points_3d(self, surface, points, bounds):
        width, height = surface.get_size()
        layer = pygame.Surface((width, height), pygame.SRCALPHA)
        projected = [
            (self._project_point(item["pos"], bounds, (width, height)), item)
            for item in points
        ]
        projected.sort(key=lambda x: (x[0][2], x[1]["alpha"]))
        for (sx, sy, _), item in projected:
            pygame.draw.circle(
                layer, (*item["color"], item["alpha"]), (sx, sy), item["radius"]
            )
        surface.blit(layer, (0, 0))

    def _topdown_params(self, bounds, surface_size):
        width, height = surface_size
        x_min, x_max, y_min, y_max, _, _ = bounds
        pad = 34
        scale = min(
            (width - 2 * pad) / max(x_max - x_min, 1e-6),
            (height - 2 * pad) / max(y_max - y_min, 1e-6),
        )
        return scale, 0.5 * (x_min + x_max), 0.5 * (y_min + y_max)

    def _project_point_2d(self, point, bounds, surface_size):
        width, height = surface_size
        scale, cx, cy = self._topdown_params(bounds, surface_size)
        sx = int(width * 0.5 + (float(point[0]) - cx) * scale)
        sy = int(height * 0.5 - (float(point[1]) - cy) * scale)
        return sx, sy

    def _grid_ticks(self, lo, hi, step=GRID_STEP):
        start = float(np.ceil(float(lo) / step) * step)
        end = float(np.floor(float(hi) / step) * step)
        vals = []
        v = start
        while v <= end + 1e-6:
            vals.append(float(v))
            v += step
        return vals

    def _draw_2d_grid(self, surface, bounds):
        width, height = surface.get_size()
        x_min, x_max, y_min, y_max, _, _ = bounds
        layer = pygame.Surface((width, height), pygame.SRCALPHA)
        color = (60, 60, 60, 95)
        font = pygame.font.Font(None, 16)
        for x in self._grid_ticks(x_min, x_max):
            a = self._project_point_2d((x, y_min, Z_MIN_M), bounds, (width, height))
            b = self._project_point_2d((x, y_max, Z_MIN_M), bounds, (width, height))
            pygame.draw.line(layer, color, a, b, 1)
            if int(round(x)) % 100 == 0:
                layer.blit(
                    font.render(str(int(round(x))), True, (95, 95, 95)),
                    (a[0] + 2, height - 22),
                )
        for y in self._grid_ticks(y_min, y_max):
            a = self._project_point_2d((x_min, y, Z_MIN_M), bounds, (width, height))
            b = self._project_point_2d((x_max, y, Z_MIN_M), bounds, (width, height))
            pygame.draw.line(layer, color, a, b, 1)
            if int(round(y)) % 100 == 0:
                layer.blit(
                    font.render(str(int(round(y))), True, (95, 95, 95)), (6, a[1] + 2)
                )
        p0 = self._project_point_2d((x_min, y_min, Z_MIN_M), bounds, (width, height))
        p1 = self._project_point_2d((x_max, y_max, Z_MIN_M), bounds, (width, height))
        pygame.draw.rect(
            layer,
            (35, 35, 35, 150),
            (
                min(p0[0], p1[0]),
                min(p0[1], p1[1]),
                abs(p1[0] - p0[0]),
                abs(p1[1] - p0[1]),
            ),
            1,
        )
        surface.blit(layer, (0, 0))

    def _draw_uncertainty_cells_2d(self, surface, bounds):
        if self.uncertainty_map is None:
            return
        width, height = surface.get_size()
        layer = pygame.Surface((width, height), pygame.SRCALPHA)
        x_min, x_max, y_min, y_max, _, _ = self.map_bounds_scaled
        sx0, sy0 = self._project_point_2d(
            (x_min, y_min, Z_MIN_M), bounds, (width, height)
        )
        sx1, sy1 = self._project_point_2d(
            (x_max, y_max, Z_MIN_M), bounds, (width, height)
        )
        base_rect = (
            min(sx0, sx1),
            min(sy0, sy1),
            abs(sx1 - sx0) + 1,
            abs(sy1 - sy0) + 1,
        )
        pygame.draw.rect(
            layer, (*self._uncertainty_to_color(UNCERTAINTY_UNSEEN_VAL), 255), base_rect
        )
        for key_raw, val_raw in self.uncertainty_map.data.items():
            key = self._uncertainty_key(key_raw)
            if not self._is_uncertainty_key_in_bounds(key):
                continue
            ix, iy = key
            x0 = x_min + ix * self.grid_res_xy
            x1 = x_min + (ix + 1) * self.grid_res_xy
            y0 = y_min + iy * self.grid_res_xy
            y1 = y_min + (iy + 1) * self.grid_res_xy
            sx0, sy0 = self._project_point_2d(
                (x0, y0, Z_MIN_M), bounds, (width, height)
            )
            sx1, sy1 = self._project_point_2d(
                (x1, y1, Z_MIN_M), bounds, (width, height)
            )
            rect = (
                min(sx0, sx1),
                min(sy0, sy1),
                max(1, abs(sx1 - sx0) + 1),
                max(1, abs(sy1 - sy0) + 1),
            )
            color = self._uncertainty_to_color(
                self._clip01(val_raw, default=UNCERTAINTY_UNSEEN_VAL)
            )
            pygame.draw.rect(layer, (*color, 255), rect)
        surface.blit(layer, (0, 0))

    def _draw_attraction_cells_2d(self, surface, bounds):
        width, height = surface.get_size()
        layer = pygame.Surface((width, height), pygame.SRCALPHA)
        x_min, x_max, y_min, y_max, _, _ = self.map_bounds_scaled

        sx0, sy0 = self._project_point_2d(
            (x_min, y_min, Z_MIN_M), bounds, (width, height)
        )
        sx1, sy1 = self._project_point_2d(
            (x_max, y_max, Z_MIN_M), bounds, (width, height)
        )
        base_rect = (
            min(sx0, sx1),
            min(sy0, sy1),
            abs(sx1 - sx0) + 1,
            abs(sy1 - sy0) + 1,
        )
        pygame.draw.rect(layer, (240, 240, 240, 255), base_rect)

        for grid, cog_cell in self.cognitive_map.data.items():
            attraction = float(cog_cell.get("attraction", 0.0))
            try:
                ix, iy = int(grid[0]), int(grid[1])
            except (TypeError, ValueError):
                continue
            x0 = x_min + ix * self.grid_res_xy
            x1 = x_min + (ix + 1) * self.grid_res_xy
            y0 = y_min + iy * self.grid_res_xy
            y1 = y_min + (iy + 1) * self.grid_res_xy
            sx0, sy0 = self._project_point_2d(
                (x0, y0, Z_MIN_M), bounds, (width, height)
            )
            sx1, sy1 = self._project_point_2d(
                (x1, y1, Z_MIN_M), bounds, (width, height)
            )
            rect = (
                min(sx0, sx1),
                min(sy0, sy1),
                max(1, abs(sx1 - sx0) + 1),
                max(1, abs(sy1 - sy0) + 1),
            )
            if self._is_attraction_grid_blocked(grid):
                color = (180, 180, 180)
            else:
                color = self._attraction_to_color(attraction)
            pygame.draw.rect(layer, (*color, 220), rect)
        surface.blit(layer, (0, 0))

    def _collect_semantic_points(self):
        points = []
        for grid, cell in self.semantic_map.data.items():
            gx, gy, gz = self._grid_to_world(*grid)
            conf = max(0.0, min(1.0, float(cell.get("conf", 0.0))))
            points.append(
                {
                    "pos": (gx, gy, gz),
                    "color": self._get_label_color(cell.get("label", "")),
                    "alpha": int(SEMANTIC_ALPHA_BASE + SEMANTIC_ALPHA_GAIN * conf),
                    "radius": SEMANTIC_POINT_RADIUS,
                }
            )
        return points

    def _collect_uncertainty_points(self):
        points = []
        for grid, val_raw in self.uncertainty_map.data.items():
            key = self._uncertainty_key(grid)
            if not self._is_uncertainty_key_in_bounds(key):
                continue
            gx, gy, gz = self._uncertainty_key_to_world(key)
            val = max(0.0, min(1.0, float(val_raw)))
            color = self._uncertainty_to_color(val)
            points.append(
                {
                    "pos": (gx, gy, gz),
                    "color": color,
                    "alpha": 255,
                    "radius": UNCERTAINTY_POINT_RADIUS,
                }
            )
        return points

    def _collect_attraction_points(self):
        THRESHOLD = 0.10
        points = []
        for grid, cog_cell in self.cognitive_map.data.items():
            attraction = float(cog_cell.get("attraction", 0.0))
            if attraction < THRESHOLD:
                continue
            gx, gy, gz = self._grid_to_world(*grid)
            t = (attraction - THRESHOLD) / (1.0 - THRESHOLD)
            color = self._attraction_to_color(t)

            if self._is_attraction_grid_blocked(grid):
                color = (150, 150, 150)
                alpha = 120
                radius = 2
            else:
                alpha = int(180 + 75 * t)
                radius = 2
            points.append(
                {
                    "pos": (gx, gy, gz),
                    "color": color,
                    "alpha": alpha,
                    "radius": radius,
                }
            )
        return points

    def _draw_colorbar_legend(self, surface, color_fn, ticks, title=""):
        font = pygame.font.Font(None, 17)
        title_font = pygame.font.Font(None, 18)
        bx = surface.get_width() - 30
        by = surface.get_height() - 115
        bw, bh = 14, 100

        bg = pygame.Rect(bx - 40, by - 18, bw + 50, bh + 30)
        pygame.draw.rect(surface, (255, 255, 255), bg)
        pygame.draw.rect(surface, (0, 0, 0), bg, 1)

        if title:
            t_surf = title_font.render(title, True, (0, 0, 0))
            surface.blit(t_surf, (bx - 4, by - 16))

        steps = 30
        for i in range(steps):
            t = 1.0 - i / steps
            color = color_fn(t)
            ry = by + int(i * bh / steps)
            rh = max(1, int(bh / steps) + 1)
            pygame.draw.rect(surface, color, (bx, ry, bw, rh))
        pygame.draw.rect(surface, (0, 0, 0), (bx, by, bw, bh), 1)

        for score, label in ticks:
            ly = by + int((1.0 - score) * bh)
            surface.blit(font.render(label, True, (0, 0, 0)), (bx - 32, ly - 6))

    def _draw_attraction_legend(self, surface):
        self._draw_colorbar_legend(
            surface,
            color_fn=self._attraction_to_color,
            ticks=[(1.0, "1.0"), (0.5, "0.5"), (0.0, "0.0")],
            title="A",
        )

    def _draw_uncertainty_legend(self, surface):
        self._draw_colorbar_legend(
            surface,
            color_fn=self._uncertainty_to_color,
            ticks=[(1.0, "1.0"), (0.5, "0.5"), (0.0, "0.0")],
            title="U",
        )

    def _current_target_marker_pos(self):
        return self._vlm_final_target or self._candidate_cluster_confirmed_pos

    def _current_target_marker_pos_2d(self):
        return self._current_target_marker_pos()

    def _draw_target_marker_3d(self, surface, target_pos, color=None):
        if target_pos is None:
            return
        bounds = self.map_bounds_real
        w, h = surface.get_size()
        sx, sy, _ = self._project_point(target_pos, bounds, (w, h))
        color = color or TARGET_MARKER_COLOR
        pygame.draw.circle(surface, color, (sx, sy), 9, 2)
        pygame.draw.line(surface, color, (sx - 12, sy), (sx + 12, sy), 2)
        pygame.draw.line(surface, color, (sx, sy - 12), (sx, sy + 12), 2)

    def _draw_uav_3d(self, surface, uav_pos, uav_yaw):
        bounds = self.map_bounds_real
        w, h = surface.get_size()
        sx, sy, _ = self._project_point(uav_pos, bounds, (w, h))
        pygame.draw.circle(surface, (255, 0, 0), (sx, sy), UAV_POINT_RADIUS)
        yaw_rad = np.deg2rad(uav_yaw)
        end = (
            uav_pos[0] + UAV_ARROW_LEN * np.cos(yaw_rad),
            uav_pos[1] + UAV_ARROW_LEN * np.sin(yaw_rad),
            uav_pos[2],
        )
        ex, ey, _ = self._project_point(end, bounds, (w, h))
        pygame.draw.line(surface, (0, 128, 255), (sx, sy), (ex, ey), 2)

    def _draw_uav_2d(self, surface, uav_pos, uav_yaw):
        bounds = self.map_bounds_real
        w, h = surface.get_size()
        sx, sy = self._project_point_2d(uav_pos, bounds, (w, h))
        pygame.draw.circle(surface, (255, 0, 0), (sx, sy), UAV_POINT_RADIUS)
        yaw_rad = np.deg2rad(uav_yaw)
        end = (
            uav_pos[0] + UAV_ARROW_LEN * np.cos(yaw_rad),
            uav_pos[1] + UAV_ARROW_LEN * np.sin(yaw_rad),
            uav_pos[2],
        )
        ex, ey = self._project_point_2d(end, bounds, (w, h))
        pygame.draw.line(surface, (0, 128, 255), (sx, sy), (ex, ey), 2)

    def _reset_mission_clock(self):
        self.mission_start_ts = None
        self.mission_end_ts = None
        self.mission_elapsed_s = 0.0
        self.mission_start_pos = None
        self._mission_last_pos = None
        self._mission_last_yaw = None

    def _update_mission_clock(self, uav_pos, uav_yaw=None):
        pos = (float(uav_pos[0]), float(uav_pos[1]), float(uav_pos[2]))
        if self._mission_last_pos is None:
            self._mission_last_pos = pos
            self._mission_last_yaw = None if uav_yaw is None else float(uav_yaw)
            return
        lx, ly, lz = self._mission_last_pos
        moved = float(
            np.sqrt((pos[0] - lx) ** 2 + (pos[1] - ly) ** 2 + (pos[2] - lz) ** 2)
        )
        yaw_delta = 0.0
        if uav_yaw is not None and self._mission_last_yaw is not None:
            yaw_delta = abs(
                (float(uav_yaw) - float(self._mission_last_yaw) + 180.0) % 360.0 - 180.0
            )
        if moved < MISSION_START_MOVE_EPS_M and yaw_delta < MISSION_START_YAW_EPS_DEG:
            return
        if self.mission_start_ts is None:
            self.mission_start_ts = time.time()
            self.mission_start_pos = self._mission_last_pos
            print(
                f"[METRIC] 首次动作，开始计时: pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) "
                f"move={moved:.2f}m yaw={yaw_delta:.1f}deg"
            )
        self._mission_last_pos = pos
        self._mission_last_yaw = None if uav_yaw is None else float(uav_yaw)

    def get_mission_elapsed_s(self, now_ts=None):
        if self.mission_start_ts is None:
            return 0.0
        end_ts = (
            self.mission_end_ts
            if self.mission_end_ts is not None
            else (time.time() if now_ts is None else float(now_ts))
        )
        return max(0.0, float(end_ts) - float(self.mission_start_ts))

    def _finish_mission_clock(self):
        if self.mission_end_ts is None:
            self.mission_end_ts = time.time()
        self.mission_elapsed_s = self.get_mission_elapsed_s(self.mission_end_ts)

    def _append_uav_trajectory(self, uav_pos):
        if not self.uav_trajectory:
            self.uav_trajectory.append(
                (float(uav_pos[0]), float(uav_pos[1]), float(uav_pos[2]))
            )
            return
        px, py, pz = self.uav_trajectory[-1]
        dist = np.hypot(float(uav_pos[0]) - px, float(uav_pos[1]) - py)
        if dist >= 0.6 or abs(float(uav_pos[2]) - pz) >= 0.6:
            self.uav_trajectory.append(
                (float(uav_pos[0]), float(uav_pos[1]), float(uav_pos[2]))
            )

    def _draw_uav_traj_3d(self, surface, bounds):
        if len(self.uav_trajectory) < 2:
            return
        w, h = surface.get_size()
        pts = [self._project_point(p, bounds, (w, h)) for p in self.uav_trajectory]
        xy = [(p[0], p[1]) for p in pts]
        pygame.draw.lines(surface, UAV_TRAJ_COLOR, False, xy, UAV_TRAJ_WIDTH)

    def _draw_uav_traj_2d(self, surface, bounds):
        if len(self.uav_trajectory) < 2:
            return
        w, h = surface.get_size()
        pts = [self._project_point_2d(p, bounds, (w, h)) for p in self.uav_trajectory]
        pygame.draw.lines(surface, UAV_TRAJ_COLOR, False, pts, UAV_TRAJ_WIDTH)

    def _draw_target_marker_2d(self, surface, target_pos, color=None):
        if target_pos is None:
            return
        bounds = self.map_bounds_real
        w, h = surface.get_size()
        sx, sy = self._project_point_2d(target_pos, bounds, (w, h))
        color = color or TARGET_MARKER_COLOR
        pygame.draw.circle(surface, color, (sx, sy), 9, 2)
        pygame.draw.line(surface, color, (sx - 12, sy), (sx + 12, sy), 2)
        pygame.draw.line(surface, color, (sx, sy - 12), (sx, sy + 12), 2)

    def _draw_panel_title(self, surface, title):
        if self.font_title is None:
            return
        text = self.font_title.render(title, True, TITLE_COLOR)
        surface.blit(text, (surface.get_width() - text.get_width() - 10, 10))

    def _draw_semantic_legend(self, surface):
        if not self.semantic_map.data or self.font_legend is None:
            return
        labels = {
            c.get("label") for c in self.semantic_map.data.values() if c.get("label")
        }
        labels = list(labels)[:10]
        x, y = 10, 70
        for label in labels:
            pygame.draw.rect(surface, self._get_label_color(label), (x, y, 12, 12))
            surface.blit(
                self.font_legend.render(label, True, (0, 0, 0)), (x + 16, y - 2)
            )
            y += 16

    def run(self):
        frame_count = 0

        self._start_stdout_capture()
        try:
            running = True
            while running:
                dt_ms = self.clock.tick(FPS)

                dt_s = max(1e-3, min(float(dt_ms) / 1000.0, 0.25))
                if (
                    self.max_runtime_s is not None
                    and self.get_mission_elapsed_s() >= float(self.max_runtime_s)
                ):
                    tf_now = self.vehicle.get_transform()
                    self._force_finish_with_best_visual(
                        (tf_now.location.x, tf_now.location.y, tf_now.location.z),
                        f"timeout_{int(float(self.max_runtime_s))}s",
                    )
                    running = False
                    continue
                display_w, display_h = self.display.get_size()

                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        self.user_abort = True
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            self.user_abort = True
                            running = False
                        elif event.key == pygame.K_m:
                            if self._orbit_active or self._orbit_final_pending:
                                print("[模式] 环视采样中，忽略模式切换以保证 8 视角完整")
                                continue
                            self.auto_mode = not self.auto_mode
                            mode_str = "自动" if self.auto_mode else "手动"
                            if not self.auto_mode:
                                self._orbit_active = False
                            print(f"[模式] 切换为{mode_str}模式")
                        elif event.key == pygame.K_k:
                            self.user_skip = True
                            running = False
                            print("[SKIP] 跳过当前任务 (K键)")

                keys = pygame.key.get_pressed()

                (
                    img_snap,
                    dep_snap,
                    ctf_snap,
                    sync_frame,
                ) = self._get_synced_sensor_snapshot()
                if (
                    img_snap is None
                    or dep_snap is None
                    or ctf_snap is None
                    or sync_frame < 0
                ):
                    if not self.auto_mode:
                        self._apply_manual_control(keys, dt_s)
                    continue

                tf = self.vehicle.get_transform()
                uav_pos = (tf.location.x, tf.location.y, tf.location.z)
                uav_yaw = tf.rotation.yaw
                self._update_mission_clock(uav_pos, uav_yaw)
                self._append_uav_trajectory(uav_pos)
                orbit_exclusive = bool(self._orbit_active or self._orbit_final_pending)
                scan_phase = bool(
                    self._initial_scan_pending or self._initial_scan_active
                )

                self._consume_vlm_queue_results()
                detections = []
                if not self.target_found:
                    if not orbit_exclusive and not scan_phase:
                        detections = self.detect_objects(img_snap, dep_snap, ctf_snap)
                        self._update_cognitive_from_gsam(detections)

                    now_bg = time.time()
                    if (
                        not orbit_exclusive
                        and not scan_phase
                        and now_bg - self._bg_gsam_last_ts >= BG_GSAM_INTERVAL_S
                    ):
                        self._bg_gsam_last_ts = now_bg
                        bg_dets = self._run_background_gsam(
                            img_snap, dep_snap, ctf_snap
                        )
                        if bg_dets:
                            print(
                                f"[CYCLE][BG-GSAM] det={len(bg_dets)} "
                                f"labels={set(d['label'] for d in bg_dets)}"
                            )

                    if detections:
                        self._set_last_sam_visual(img_snap, detections, "GSAM")

                    if (
                        detections
                        and (frame_count - self.last_map_update_frame)
                        >= MAP_UPDATE_INTERVAL
                    ):
                        self._update_semantic_map(detections, frame_count)
                        self.last_map_update_frame = frame_count

                    visible_cells = (
                        []
                        if orbit_exclusive
                        else self._get_visible_cells_cone(
                            ctf_snap, FOV_DEG, UNCERTAINTY_VIEW_RANGE
                        )
                    )
                    if visible_cells:
                        now_unc = time.time()
                        if self._last_uncertainty_update_ts <= 0.0:
                            self._last_uncertainty_update_ts = now_unc
                        elapsed_unc = now_unc - self._last_uncertainty_update_ts
                        if elapsed_unc >= UNCERTAINTY_UPDATE_INTERVAL_S:
                            self._update_uncertainty_from_cells(
                                uav_pos, visible_cells, elapsed_unc
                            )
                            self._last_uncertainty_update_ts = now_unc

                    if (
                        not orbit_exclusive
                        and self._vlm_call_limit_reached
                        and self._vlm_final_target is None
                        and self._vlm_status == "IDLE"
                        and not self.vlm_region_hits
                    ):
                        self._force_finish_with_best_visual(
                            uav_pos, f"vlm_call_limit_{VLM_CALL_LIMIT}"
                        )
                        running = False
                        continue

                    self._consume_vlm_queue_results()

                    if self.vlm_region_hits:
                        self._consume_vlm_hits()

                    point_vlm_paused = bool(
                        self._initial_scan_pending
                        or self._initial_scan_active
                        or self._orbit_active
                        or self._orbit_final_pending
                    )
                    if point_vlm_paused and self._vlm_capture_pending:
                        self._vlm_capture_pending = False
                        self._vlm_capture_snapshot = None
                        self._vlm_capture_count = 0

                    now_capture = time.time()
                    motion_ready, motion_reason = self._vlm_motion_trigger(
                        uav_pos, uav_yaw
                    )
                    if (
                        motion_ready
                        and self._vlm_status == "INFERRING"
                        and not point_vlm_paused
                        and self._vlm_final_target is None
                    ):
                        self._vlm_motion_ready_pending = True
                        self._vlm_motion_pending_reason = str(motion_reason)
                    if self._vlm_motion_ready_pending:
                        motion_ready = True
                        motion_reason = self._vlm_motion_pending_reason or motion_reason
                    if (
                        self._vlm_final_target is None
                        and not point_vlm_paused
                        and (self._vlm_capture_pending or motion_ready)
                    ):
                        if not self._vlm_capture_pending:
                            self._vlm_status = "CAPTURE"
                            self._vlm_capture_pending = True
                            self._vlm_motion_ready_pending = False
                            self._vlm_motion_pending_reason = ""
                            self._vlm_capture_deadline = now_capture + max(
                                0.30, 2.0 * VLM_CAPTURE_HOLD_S
                            )
                            self._vlm_capture_count = 0
                            self._vlm_capture_last_frame = sync_frame
                            self._vlm_capture_snapshot = None

                        if sync_frame != self._vlm_capture_last_frame:
                            self._vlm_capture_last_frame = sync_frame
                            self._vlm_capture_count += 1
                            self._vlm_capture_snapshot = (
                                img_snap.copy(),
                                dep_snap.copy(),
                                self._clone_transform(ctf_snap),
                                sync_frame,
                                (
                                    float(uav_pos[0]),
                                    float(uav_pos[1]),
                                    float(uav_pos[2]),
                                ),
                                float(uav_yaw),
                                str(motion_reason),
                            )

                        ready = self._vlm_capture_count >= 2
                        timed_ready = (
                            self._vlm_capture_snapshot is not None
                            and now_capture >= self._vlm_capture_deadline
                        )
                        if ready or timed_ready:
                            (
                                i,
                                d,
                                ctf,
                                sf,
                                trigger_pos,
                                trigger_yaw,
                                trigger_reason,
                            ) = self._vlm_capture_snapshot
                            gsam_snap = [
                                {
                                    "label": str(det.get("label", "")),
                                    "confidence": self._clip01(
                                        det.get("confidence", 0.0)
                                    ),
                                    "attraction": self._clip01(
                                        det.get("attraction", 0.0)
                                    ),
                                }
                                for det in detections[:10]
                            ]
                            self._vlm_capture_pending = False
                            self._vlm_capture_snapshot = None
                            self._vlm_last_trigger_pos = trigger_pos
                            self._vlm_last_trigger_yaw = trigger_yaw
                            self._vlm_last_trigger_reason = trigger_reason

                            self._enqueue_vlm(
                                {
                                    "type": "locate",
                                    "img_snap": i,
                                    "depth_snap": d,
                                    "cam_tf_snap": ctf,
                                    "snap_frame": sf,
                                    "trigger_reason": trigger_reason,
                                    "uav_pos": trigger_pos,
                                    "uav_yaw": trigger_yaw,
                                    "gsam_snap": gsam_snap,
                                    "scan_view_idx": None,
                                }
                            )
                            print(
                                f"[VLM] 飞行定位请求入队 uav=({trigger_pos[0]:.1f},{trigger_pos[1]:.1f},{trigger_pos[2]:.1f}) "
                                f"reason={trigger_reason}"
                            )
                    elif self._vlm_final_target is None and not point_vlm_paused:
                        self._vlm_status = "WAIT_MOVE"
                    else:
                        self._consume_vlm_hits()
                else:
                    self._vlm_status = "IDLE"
                    self._vlm_capture_pending = False
                    self._vlm_capture_snapshot = None
                    self._vlm_motion_ready_pending = False
                    self._vlm_motion_pending_reason = ""
                    self.vlm_region_hits = []
                    self.current_vlm_boxes = []

                if (
                    not self.target_found
                    and not (self._initial_scan_pending or self._initial_scan_active)
                    and not self._orbit_active
                    and not self._orbit_final_pending
                ):
                    cluster_pos = self._try_confirm_from_high_attraction_clusters()
                    if cluster_pos is not None:
                        self._last_planned_target = cluster_pos
                        self._start_orbit_confirm(cluster_pos, uav_pos)

                if self._scan_vlm_pending:
                    self._fuse_scan_results()
                    self._scan_vlm_pending = False
                    print(f"[SCAN] {self._scan_views_sent}视角VLM结果全部收齐，多视角融合完成")

                if self.auto_mode and not self.target_found:
                    self._try_denoise(uav_pos, uav_yaw, ctf_snap, detections)
                    acted = False

                    if self._vlm_capture_pending:
                        acted = True
                    if not acted:
                        if self._initial_scan_pending:
                            self._start_initial_scan(uav_yaw)
                        if self._initial_scan_active:
                            self.auto_status = "SCAN"

                            self._step_initial_scan(
                                uav_yaw,
                                dt_s,
                                img_snap=img_snap,
                                dep_snap=dep_snap,
                                ctf_snap=ctf_snap,
                                sync_frame=sync_frame,
                                detections=detections,
                            )
                            acted = True
                        elif self._orbit_active:
                            self.auto_status = "ORBIT"

                            self._last_planned_target = self._orbit_center
                            self._step_orbit_confirm(
                                uav_pos,
                                uav_yaw,
                                dt_s,
                                img_snap=img_snap,
                                sync_frame=sync_frame,
                            )
                            acted = True
                    if not acted:
                        target_pos = self._select_auto_action(uav_pos, uav_yaw)

                        if target_pos is not None:
                            dx = float(target_pos[0]) - float(uav_pos[0])
                            dy = float(target_pos[1]) - float(uav_pos[1])
                            if (dx * dx + dy * dy) > 1.0:
                                self._last_planned_target = target_pos
                        if target_pos is None:
                            self.target_found = True
                            self.found_time = time.time()
                            self._finish_mission_clock()
                            self._stop_perception()
                            self._save_final_maps()
                            result_pos = (
                                self._search_result_pos
                                if self._search_result_pos is not None
                                else uav_pos
                            )
                            self._search_result_pos = result_pos
                            print(
                                f"[AUTO] 已确认候选位置: "
                                f"({result_pos[0]:.1f},{result_pos[1]:.1f},{result_pos[2]:.1f})"
                            )
                        else:
                            observe_nav = self.auto_status == "CONFIRM"
                            nav_yaw_speed = (
                                EXPLORE_YAW_SPEED
                                if self.auto_status == "EXPLORE"
                                else None
                            )
                            self._navigate_step(
                                target_pos,
                                uav_pos,
                                uav_yaw,
                                yaw_speed=nav_yaw_speed,
                                observe=observe_nav,
                                dt_s=dt_s,
                            )
                            tf_after = self.vehicle.get_transform()
                            uav_after = (
                                tf_after.location.x,
                                tf_after.location.y,
                                tf_after.location.z,
                            )
                            self._maybe_start_orbit_confirm(uav_after, target_pos)
                    frame_count += 1
                elif not self.auto_mode:
                    if self._apply_manual_control(keys, dt_s):
                        frame_count += 1
                else:
                    frame_count += 1

                tf_metric = self.vehicle.get_transform()
                self._update_mission_clock(
                    (tf_metric.location.x, tf_metric.location.y, tf_metric.location.z),
                    tf_metric.rotation.yaw,
                )

                _S = PANEL_W / CAM_W
                img_disp = cv2.resize(img_snap, (PANEL_W, PANEL_H))

                font_small = pygame.font.Font(None, 20)
                font_info = pygame.font.Font(None, 20)

                rgb_surface = pygame.surfarray.make_surface(img_disp.swapaxes(0, 1))
                for det in detections:
                    x1, y1, x2, y2 = [int(v * _S) for v in det["bbox"]]
                    label = det["label"]
                    box_color = self._get_label_color(label)
                    pygame.draw.rect(
                        rgb_surface,
                        box_color,
                        (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                        2,
                    )
                    conf = self._clip01(det.get("confidence", 0.0))
                    attr = self._clip01(det.get("attraction", 0.0))
                    txt = font_small.render(
                        f"Y {label[:14]} c{conf:.2f} a{attr:.2f}", True, box_color
                    )
                    rgb_surface.blit(txt, (int(x1), max(0, int(y1) - 18)))
                for i, hit in enumerate(self.current_vlm_boxes):
                    bbox = hit.get("bbox")
                    if not bbox:
                        continue
                    x1, y1, x2, y2 = [int(v * _S) for v in bbox]
                    score = self._clip01(hit.get("score", 0.5))
                    full_label = str(hit.get("label", "target"))
                    label = full_label[:12]

                    vlm_color = VLM_PALETTE[i % len(VLM_PALETTE)]

                    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
                    for seg in range(4):
                        sx = x1 + seg * (x2 - x1) // 4
                        ex = x1 + (seg + 1) * (x2 - x1) // 4
                        if seg % 2 == 0:
                            pygame.draw.line(
                                rgb_surface, vlm_color, (sx, y1), (ex, y1), 2
                            )
                            pygame.draw.line(
                                rgb_surface, vlm_color, (sx, y2), (ex, y2), 2
                            )
                    for seg in range(4):
                        sy = y1 + seg * (y2 - y1) // 4
                        ey = y1 + (seg + 1) * (y2 - y1) // 4
                        if seg % 2 == 0:
                            pygame.draw.line(
                                rgb_surface, vlm_color, (x1, sy), (x1, ey), 2
                            )
                            pygame.draw.line(
                                rgb_surface, vlm_color, (x2, sy), (x2, ey), 2
                            )
                    pygame.draw.line(
                        rgb_surface, vlm_color, (cx - 8, cy), (cx + 8, cy), 1
                    )
                    pygame.draw.line(
                        rgb_surface, vlm_color, (cx, cy - 8), (cx, cy + 8), 1
                    )
                    txt = font_small.render(f"V {label} {score:.2f}", True, vlm_color)
                    rgb_surface.blit(txt, (x1, max(0, y1 - 18)))

                vlm_colors = {
                    "IDLE": (120, 120, 120),
                    "WAIT_MOVE": (90, 120, 160),
                    "CAPTURE": (0, 128, 255),
                    "INFER": (255, 140, 0),
                    "ORBIT_FINAL_WAIT": (120, 0, 180),
                    "ORBIT_FINAL": (200, 0, 160),
                }
                vlm_c = vlm_colors.get(self._vlm_status, (120, 120, 120))
                status_text = font_small.render(f"VLM:{self._vlm_status}", True, vlm_c)
                status_bg = pygame.Rect(
                    8, PANEL_H - 28, status_text.get_width() + 22, 20
                )
                pygame.draw.rect(rgb_surface, (245, 245, 245), status_bg)
                pygame.draw.circle(rgb_surface, vlm_c, (16, PANEL_H - 18), 5)
                rgb_surface.blit(status_text, (24, PANEL_H - 26))
                self._draw_panel_title(rgb_surface, "RGB + Detection")

                gsam_surface = pygame.Surface((PANEL_W, PANEL_H))
                gsam_surface.fill((40, 40, 40))
                with self._last_sam_visual_lock:
                    last_sam_overlay = (
                        None
                        if self._last_gsam_overlay is None
                        else self._last_gsam_overlay.copy()
                    )
                    last_sam_source = self._last_sam_source
                    last_sam_count = self._last_sam_detection_count
                    last_sam_info = list(self._last_sam_detection_info)
                if last_sam_overlay is not None:
                    gsam_pyg = pygame.surfarray.make_surface(
                        last_sam_overlay.swapaxes(0, 1)
                    )
                    gsam_surface.blit(gsam_pyg, (0, 0))
                else:
                    waiting = font_info.render(
                        "Waiting for first SAM mask...", True, (180, 180, 180)
                    )
                    gsam_surface.blit(waiting, (20, PANEL_H // 2))
                det_info = font_info.render(
                    f"Last SAM[{last_sam_source or '-'}]: {last_sam_count}",
                    True,
                    (0, 255, 100),
                )
                gsam_surface.blit(det_info, (10, 10))
                for i, (label, confidence) in enumerate(last_sam_info):
                    lb = label[:18]
                    cf = confidence
                    line = font_small.render(f"G {lb} c={cf:.2f}", True, (220, 220, 60))
                    gsam_surface.blit(line, (10, 32 + i * 16))
                self._draw_panel_title(gsam_surface, "Last SAM Mask")

                semantic_panel = pygame.Surface((PANEL_W, PANEL_H))
                semantic_panel.fill((255, 255, 255))
                self._draw_3d_grid(semantic_panel, self.map_bounds_real)
                self._draw_points_3d(
                    semantic_panel,
                    self._collect_semantic_points(),
                    self.map_bounds_real,
                )
                self._draw_uav_traj_3d(semantic_panel, self.map_bounds_real)
                self._draw_uav_3d(semantic_panel, uav_pos, uav_yaw)
                semantic_panel_clean = semantic_panel.copy()
                self._draw_target_marker_3d(
                    semantic_panel, self._last_planned_target, DECISION_MARKER_COLOR
                )
                self._draw_semantic_legend(semantic_panel)
                self._draw_semantic_legend(semantic_panel_clean)
                if self.semantic_map.data:
                    n_obj = len(self.semantic_map.data)
                    n_lbl = len(
                        {
                            c.get("label")
                            for c in self.semantic_map.data.values()
                            if c.get("label")
                        }
                    )
                    obj_text = font_info.render(f"Objects: {n_obj}", True, (0, 0, 0))
                    lbl_text = font_info.render(f"Labels: {n_lbl}", True, (0, 0, 150))
                    semantic_panel.blit(obj_text, (10, 10))
                    semantic_panel.blit(lbl_text, (10, 32))
                    semantic_panel_clean.blit(obj_text, (10, 10))
                    semantic_panel_clean.blit(lbl_text, (10, 32))
                self._draw_panel_title(semantic_panel, "Semantic 3D")
                self._draw_panel_title(semantic_panel_clean, "Semantic 3D")

                attraction_panel = pygame.Surface((PANEL_W, PANEL_H))
                attraction_panel.fill((255, 255, 255))
                self._draw_attraction_cells_2d(attraction_panel, self.map_bounds_real)
                self._draw_2d_grid(attraction_panel, self.map_bounds_real)
                self._draw_uav_traj_2d(attraction_panel, self.map_bounds_real)
                self._draw_uav_2d(attraction_panel, uav_pos, uav_yaw)
                attraction_panel_clean = attraction_panel.copy()
                self._draw_target_marker_2d(
                    attraction_panel, self._last_exploit_target, (255, 0, 200)
                )
                self._draw_target_marker_2d(
                    attraction_panel,
                    self._current_target_marker_pos_2d(),
                    TARGET_MARKER_COLOR,
                )
                self._draw_attraction_legend(attraction_panel)
                self._draw_attraction_legend(attraction_panel_clean)
                n_cog = len(self.cognitive_map.data)
                scored_text = font_info.render(f"Scored: {n_cog}", True, (0, 0, 0))
                denoised_text = font_info.render(
                    f"Denoised: {len(self.confirmed_wrong)}", True, (120, 120, 120)
                )
                attraction_panel.blit(scored_text, (10, 10))
                attraction_panel.blit(denoised_text, (10, 32))
                attraction_panel_clean.blit(scored_text, (10, 10))
                attraction_panel_clean.blit(denoised_text, (10, 32))
                if n_cog > 0:
                    max_attr = max(
                        float(c.get("attraction", 0))
                        for c in self.cognitive_map.data.values()
                    )
                    max_text = font_info.render(
                        f"MaxAttr: {max_attr:.2f}", True, (200, 80, 0)
                    )
                    attraction_panel.blit(max_text, (10, 54))
                    attraction_panel_clean.blit(max_text, (10, 54))
                self._draw_panel_title(attraction_panel, "Attraction 2D")
                self._draw_panel_title(attraction_panel_clean, "Attraction 2D")

                uncertainty_panel = pygame.Surface((PANEL_W, PANEL_H))
                uncertainty_panel.fill((255, 255, 255))
                self._draw_uncertainty_cells_2d(uncertainty_panel, self.map_bounds_real)
                self._draw_2d_grid(uncertainty_panel, self.map_bounds_real)
                self._draw_uav_traj_2d(uncertainty_panel, self.map_bounds_real)
                self._draw_uav_2d(uncertainty_panel, uav_pos, uav_yaw)
                uncertainty_panel_clean = uncertainty_panel.copy()
                self._draw_uncertainty_legend(uncertainty_panel)
                self._draw_uncertainty_legend(uncertainty_panel_clean)
                observed_cells = (
                    len(self.uncertainty_map.data) if self.uncertainty_map.data else 0
                )
                nx, ny, _ = self._grid_shape()
                total_unc_cells = max(1, int(nx) * int(ny))
                if observed_cells > 0:
                    explored = sum(
                        1 for v in self.uncertainty_map.data.values() if v < 0.9
                    )
                    updated_sum = float(
                        np.sum(
                            [
                                self._clip01(v, default=UNCERTAINTY_UNSEEN_VAL)
                                for v in self.uncertainty_map.data.values()
                            ]
                        )
                    )
                    mean_unc = (
                        updated_sum
                        + (total_unc_cells - observed_cells) * UNCERTAINTY_UNSEEN_VAL
                    ) / total_unc_cells
                else:
                    explored = 0
                    mean_unc = 1.0
                observed_text = font_info.render(
                    f"Observed: {observed_cells}", True, (0, 0, 0)
                )
                explored_text = font_info.render(
                    f"Explored: {explored}", True, (0, 0, 150)
                )
                mean_text = font_info.render(
                    f"MeanU: {mean_unc:.2f}", True, (0, 120, 0)
                )
                uncertainty_panel.blit(observed_text, (10, 10))
                uncertainty_panel.blit(explored_text, (10, 32))
                uncertainty_panel.blit(mean_text, (10, 54))
                uncertainty_panel_clean.blit(observed_text, (10, 10))
                uncertainty_panel_clean.blit(explored_text, (10, 32))
                uncertainty_panel_clean.blit(mean_text, (10, 54))
                self._draw_panel_title(uncertainty_panel, "Uncertainty 2D")
                self._draw_panel_title(uncertainty_panel_clean, "Uncertainty 2D")

                vlm_panel = pygame.Surface((PANEL_W, PANEL_H))
                vlm_panel.fill((245, 245, 250))
                self._draw_panel_title(vlm_panel, "VLM Communication")

                y_off = 30

                status_color = {
                    "EXPLORE": (0, 120, 200),
                    "EXPLOIT": (200, 120, 0),
                    "CONFIRM": (0, 180, 60),
                    "SCAN": (100, 100, 200),
                    "ORBIT": (200, 0, 160),
                }.get(self.auto_status, (80, 80, 80))
                hdr = font_small.render(
                    f"St:{self.auto_status} VLM:#{self.vlm_call_count} "
                    f"Think:{self._last_vlm_elapsed_ms}ms "
                    f"T:{TARGET_NAME or '?'}",
                    True,
                    status_color,
                )
                vlm_panel.blit(hdr, (10, y_off))
                y_off += 22

                BOX_COLORS_BY_LEVEL = {
                    "target": (255, 50, 50),
                    "possible": (255, 180, 30),
                    "context": (50, 150, 255),
                }

                if not self._vlm_history:
                    txt = font_small.render(
                        "(waiting for first VLM call...)", True, (150, 150, 150)
                    )
                    vlm_panel.blit(txt, (10, y_off))
                else:
                    shown = 0
                    for entry in reversed(self._vlm_history):
                        if y_off >= PANEL_H - 20:
                            break
                        scene_thumb = entry.get("scene_thumb")
                        boxes = entry.get("boxes") or []

                        if scene_thumb is not None and boxes:
                            tw, th = scene_thumb.size

                            max_w = min(tw, PANEL_W - 20)
                            if tw > max_w:
                                ratio = max_w / tw
                                tw, th = int(tw * ratio), int(th * ratio)
                                scene_thumb = scene_thumb.resize(
                                    (tw, th), Image.LANCZOS
                                )

                            ts = pygame.image.fromstring(
                                scene_thumb.tobytes("raw", "RGB"),
                                scene_thumb.size,
                                "RGB",
                            )
                            thumb_x = 8
                            vlm_panel.blit(ts, (thumb_x, y_off))

                            for box in boxes:
                                color = BOX_COLORS_BY_LEVEL.get(
                                    box.get("level", "context"), (100, 100, 200)
                                )
                                bx1, by1 = box["x1"], box["y1"]
                                bx2, by2 = box["x2"], box["y2"]

                                bx1 = max(0, min(tw - 1, bx1))
                                by1 = max(0, min(th - 1, by1))
                                bx2 = max(0, min(tw - 1, bx2))
                                by2 = max(0, min(th - 1, by2))
                                if bx2 <= bx1 or by2 <= by1:
                                    continue

                                rect = pygame.Rect(
                                    thumb_x + bx1, y_off + by1, bx2 - bx1, by2 - by1
                                )
                                pygame.draw.rect(vlm_panel, color, rect, 2)

                                lbl_text = f"{box['label']} {box['score']:.2f}"
                                lbl_surf = font_small.render(
                                    lbl_text, True, (255, 255, 255)
                                )
                                lbl_bg = pygame.Surface(
                                    (
                                        lbl_surf.get_width() + 4,
                                        lbl_surf.get_height() + 2,
                                    )
                                )
                                lbl_bg.fill(color)
                                lbl_bg.blit(lbl_surf, (2, 1))
                                lbl_y = max(0, y_off + by1 - lbl_bg.get_height())
                                vlm_panel.blit(lbl_bg, (thumb_x + bx1, lbl_y))

                            y_off += th + 8

                            stage_line = font_small.render(
                                f"[{entry['ts']}] #{entry['call_idx']} {entry['stage_summary']} "
                                f"({entry['elapsed_ms']}ms) hits={len(boxes)}",
                                True,
                                (0, 80, 160),
                            )
                            vlm_panel.blit(stage_line, (10, y_off))
                            y_off += 20
                            shown += 1
                        elif entry.get("thumb") is not None:
                            thumb = entry["thumb"]
                            tw2, th2 = thumb.size
                            max_w2 = min(tw2, PANEL_W - 20, 280)
                            if tw2 > max_w2:
                                ratio2 = max_w2 / tw2
                                tw2, th2 = int(tw2 * ratio2), int(th2 * ratio2)
                                thumb = thumb.resize((tw2, th2), Image.LANCZOS)
                            ts2 = pygame.image.fromstring(
                                thumb.tobytes("raw", "RGB"), thumb.size, "RGB"
                            )
                            vlm_panel.blit(ts2, (8, y_off))
                            stage_line2 = font_small.render(
                                f"[{entry['ts']}] #{entry['call_idx']} {entry['stage_summary']} "
                                f"({entry['elapsed_ms']}ms)",
                                True,
                                (0, 80, 160),
                            )
                            vlm_panel.blit(
                                stage_line2, (8 + tw2 + 4, y_off + (th2 - 17) // 2)
                            )
                            y_off += max(th2, 20) + 8
                            shown += 1
                        else:
                            stage_line3 = font_small.render(
                                f"[{entry['ts']}] #{entry['call_idx']} {entry['stage_summary']} "
                                f"({entry['elapsed_ms']}ms) — pending...",
                                True,
                                (120, 120, 160),
                            )
                            vlm_panel.blit(stage_line3, (10, y_off))
                            y_off += 20
                            shown += 1

                        if shown >= 2:
                            break

                if self.target_images:
                    tthumb = self.target_images[0].copy()
                    tthumb.thumbnail((80, 80))
                    ts2 = pygame.image.fromstring(
                        tthumb.tobytes("raw", "RGB"), tthumb.size, "RGB"
                    )
                    vlm_panel.blit(ts2, (PANEL_W - 90, PANEL_H - 90))
                    ttxt = font_small.render("TARGET", True, (200, 50, 50))
                    vlm_panel.blit(ttxt, (PANEL_W - 90, PANEL_H - 108))

                self.display.fill((40, 40, 40))

                col_w = display_w // 3
                row_h = display_h // 2
                panels = [
                    (rgb_surface, 0, 0),
                    (gsam_surface, 1, 0),
                    (semantic_panel, 2, 0),
                    (attraction_panel, 0, 1),
                    (uncertainty_panel, 1, 1),
                    (vlm_panel, 2, 1),
                ]
                for surf, col, row in panels:
                    sw = min(col_w, surf.get_width())
                    sh = min(row_h, surf.get_height())
                    ox = col * col_w + (col_w - sw) // 2
                    oy = row * row_h + (row_h - sh) // 2
                    if sw == surf.get_width() and sh == surf.get_height():
                        self.display.blit(surf, (ox, oy))
                    else:
                        self.display.blit(
                            pygame.transform.smoothscale(surf, (sw, sh)), (ox, oy)
                        )

                font_hud = pygame.font.Font(None, 26)
                self.display.blit(
                    font_hud.render(f"Frame: {frame_count}", True, (255, 255, 100)),
                    (10, 10),
                )
                self.display.blit(
                    font_hud.render(
                        f"Pos: ({uav_pos[0]:.1f},{uav_pos[1]:.1f},{uav_pos[2]:.1f})",
                        True,
                        (255, 255, 100),
                    ),
                    (10, 36),
                )

                if self.auto_mode:
                    status = self.auto_status
                    sc = STATUS_COLORS.get(status, (255, 255, 0))
                    self.display.blit(
                        font_hud.render(f"[AUTO] {status}", True, sc), (10, 62)
                    )
                    if self._last_planned_target is not None:
                        tx, ty, tz = self._last_planned_target
                        self.display.blit(
                            font_hud.render(
                                f"Target: ({tx:.0f},{ty:.0f},{tz:.0f})", True, sc
                            ),
                            (10, 88),
                        )
                    if self.target_found:
                        font_big = pygame.font.Font(None, 52)
                        msg = "TARGET CANDIDATE FOUND"
                        clr = (0, 200, 0)
                        t_surf = font_big.render(msg, True, clr)
                        self.display.blit(
                            t_surf,
                            (
                                display_w // 2 - t_surf.get_width() // 2,
                                display_h // 2 - t_surf.get_height() // 2,
                            ),
                        )
                else:
                    self.display.blit(
                        font_hud.render(
                            "[MANUAL] M:切换自动  WASD:移动  QE:升降  ESC:退出",
                            True,
                            STATUS_COLORS["MANUAL"],
                        ),
                        (10, 62),
                    )

                font_hint = pygame.font.Font(None, 22)
                hint_surf = font_hint.render(
                    "K: skip task   ESC: abort", True, (255, 210, 90)
                )
                self.display.blit(
                    hint_surf, (display_w - hint_surf.get_width() - 10, 10)
                )

                self._last_semantic_panel = semantic_panel_clean.copy()
                self._last_attraction_panel = attraction_panel_clean.copy()
                self._last_uncertainty_panel = uncertainty_panel_clean.copy()
                pygame.display.flip()
                if (
                    self.auto_exit_on_found
                    and self.target_found
                    and self.found_time is not None
                ):
                    if (time.time() - self.found_time) >= float(self.auto_exit_hold_s):
                        print("[AUTO] 目标完成后自动退出本轮")
                        running = False

        except KeyboardInterrupt:
            print("\n用户中断")
        finally:
            self._finish_mission_clock()
            if self.auto_cleanup:
                self.cleanup()

    def cleanup(self):
        print("\n清理中...")
        self._shutdown_vlm_queue()

        if self.preserve_gsam_on_cleanup:
            print("  保留 GroundedSAM 供下一任务复用")
        elif getattr(self, "_gsam_detector", None) is not None:
            try:
                self._gsam_detector.close()
            except Exception:
                pass
            self._gsam_detector = None
            torch.cuda.empty_cache()
        torch.cuda.empty_cache()
        if self.camera_rgb:
            self.camera_rgb.destroy()
        if self.camera_depth:
            self.camera_depth.destroy()
        if self.vehicle and self.vehicle.type_id != "spectator":
            self.vehicle.destroy()
        try:
            if self.vlm_dump_root.exists() and self.vlm_dump_root.is_dir():
                has_files = any(self.vlm_dump_root.glob("hit_*_rgb.png")) or any(
                    self.vlm_dump_root.glob("hit_*_depth.png")
                )
                if not has_files:
                    self.vlm_dump_root.rmdir()
            parent = self.vlm_dump_root.parent
            if parent.exists() and parent.is_dir() and not any(parent.iterdir()):
                parent.rmdir()
        except Exception:
            pass
        pygame.quit()
        print("清理完成")

        self._stop_stdout_capture()


if __name__ == "__main__":
    test = ReFAVS()
    test.setup()
    test.run()
