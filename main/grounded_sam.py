import os
import sys
import logging
import warnings
import numpy as np
import cv2
import torch
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field


warnings.filterwarnings("ignore")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
for _mod in (
    "groundingdino",
    "segment_anything",
    "transformers",
    "taming",
    "groundingdino.models.GroundingDINO",
    "PIL",
    "torch",
):
    logging.getLogger(_mod).setLevel(logging.WARNING)


os.environ.setdefault("TRANSFORMERS_OFFLINE", "0")


_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_DIR = os.getenv(
    "REF_AVS_WEIGHTS_DIR",
    os.path.join(_THIS_DIR, "..", "models", "GroundedSAM", "weights"),
)


GROUNDINGDINO_CONFIG = os.path.join(
    os.path.dirname(__import__("groundingdino").__file__),
    "config",
    "GroundingDINO_SwinT_OGC.py",
)
GROUNDINGDINO_WEIGHTS = os.path.join(WEIGHTS_DIR, "groundingdino_swint_ogc.pth")


SAM_WEIGHTS = os.path.join(WEIGHTS_DIR, "sam_vit_h_4b8939.pth")


DEVICE_ID = 0
DEVICE = f"cuda:{DEVICE_ID}" if torch.cuda.is_available() else "cpu"


@dataclass
class DetectionResult:
    bbox: Tuple[int, int, int, int]
    label: str
    confidence: float
    mask: Optional[np.ndarray] = None
    center_2d: Optional[Tuple[int, int]] = None
    depth: Optional[float] = None


class GroundedSAM:
    def __init__(
        self,
        gd_config: str = GROUNDINGDINO_CONFIG,
        gd_weights: str = GROUNDINGDINO_WEIGHTS,
        sam_weights: str = SAM_WEIGHTS,
        box_threshold: float = 0.25,
        text_threshold: float = 0.20,
        device: str = DEVICE,
    ):
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.device = device
        self.custom_classes = None
        self._gd_model = None
        self._sam_model = None

        print(f"[GSAM] init on {device}", flush=True)

        self._load_groundingdino(gd_config, gd_weights)

        if os.path.exists(sam_weights):
            self._load_sam(sam_weights)
        else:
            print(f"  ⚠ SAM 权重未找到: {sam_weights}")
            print(f"    将仅使用 GroundingDINO 检测（无分割mask）")

    def _load_groundingdino(self, config_path: str, weights_path: str):
        from groundingdino.util.inference import load_model

        if not os.path.exists(weights_path):
            raise FileNotFoundError(
                f"GroundingDINO 权重未找到: {weights_path}\n"
                f"请下载: wget https://github.com/IDEA-Research/GroundingDINO/"
                f"releases/download/v0.1.0-alpha/groundingdino_swint_ogc.pth"
            )

        print(f"  - 加载 GroundingDINO (Swin-T)...", flush=True)
        self._gd_model = load_model(config_path, weights_path, device=self.device)
        print(f"  OK: GroundingDINO 已加载")

    def _load_sam(self, weights_path: str):
        from segment_anything import sam_model_registry

        print(f"  - 加载 SAM (ViT-H)...", flush=True)

        if "vit_h" in weights_path:
            model_type = "vit_h"
        elif "vit_l" in weights_path:
            model_type = "vit_l"
        elif "vit_b" in weights_path:
            model_type = "vit_b"
        else:
            model_type = "vit_h"

        sam = sam_model_registry[model_type](checkpoint=weights_path)
        sam.to(device=self.device)
        sam.eval()
        self._sam_model = sam
        print(f"  OK: SAM ({model_type}) 已加载")

    def _sam_offload_to_cpu(self):
        if self._sam_model is not None:
            self._sam_model.to("cpu")

    def _sam_move_to_gpu(self):
        if self._sam_model is not None:
            self._sam_model.to(self.device)

    def _gd_offload_to_cpu(self):
        if self._gd_model is not None:
            self._gd_model.to("cpu")

    def set_classes(self, classes: List[str]):
        self.custom_classes = classes

    def detect(
        self,
        image: np.ndarray,
        depth: Optional[np.ndarray] = None,
    ) -> List[DetectionResult]:
        if self.custom_classes is None:
            raise RuntimeError("请先调用 set_classes() 设置检测类别")

        text_prompt = " . ".join(self.custom_classes) + " ."

        boxes_gd, logits, phrases = self._run_groundingdino(image, text_prompt)

        if len(boxes_gd) == 0:
            return []

        results = []

        masks = None
        if self._sam_model is not None and len(boxes_gd) > 0:
            masks = self._run_sam(image, boxes_gd)

        h, w = image.shape[:2]

        for i, (box_cxcywh, conf, phrase) in enumerate(zip(boxes_gd, logits, phrases)):
            cx, cy, bw, bh = box_cxcywh
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)

            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            u = int((x1 + x2) / 2)
            v = int((y1 + y2) / 2)

            result = DetectionResult(
                bbox=(x1, y1, x2, y2),
                label=phrase,
                confidence=float(conf),
                center_2d=(u, v),
            )

            if masks is not None and i < len(masks):
                result.mask = masks[i].astype(bool)

            if depth is not None:
                if 0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]:
                    d_val = float(depth[v, u])
                    if 0.1 < d_val < 1000.0:
                        result.depth = d_val

            results.append(result)

        return results

    def _run_groundingdino(
        self, image: np.ndarray, text_prompt: str
    ) -> Tuple[torch.Tensor, torch.Tensor, List[str]]:
        from groundingdino.util.inference import predict

        image_tensor = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
        image_tensor = image_tensor.to(self.device)

        boxes, logits, phrases = predict(
            model=self._gd_model,
            image=image_tensor,
            caption=text_prompt,
            box_threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            device=self.device,
        )

        return boxes, logits, phrases

    def _run_sam(self, image: np.ndarray, boxes_gd: torch.Tensor) -> List[np.ndarray]:
        from segment_anything import SamPredictor

        self._sam_move_to_gpu()

        h, w = image.shape[:2]

        boxes_xyxy = []
        for box in boxes_gd:
            cx, cy, bw, bh = box
            x1 = (cx - bw / 2) * w
            y1 = (cy - bh / 2) * h
            x2 = (cx + bw / 2) * w
            y2 = (cy + bh / 2) * h
            boxes_xyxy.append([x1, y1, x2, y2])

        if len(boxes_xyxy) == 0:
            return []

        input_boxes = torch.tensor(boxes_xyxy, device=self.device)

        predictor = SamPredictor(self._sam_model)
        predictor.set_image(image)

        transformed_boxes = predictor.transform.apply_boxes_torch(
            input_boxes, image.shape[:2]
        )

        masks, scores, _ = predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=False,
        )

        masks_np = []
        for i in range(masks.shape[0]):
            mask = masks[i, 0].cpu().numpy()

            mask_resized = cv2.resize(
                mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
            )
            masks_np.append(mask_resized > 0.5)

        return masks_np

    def verify_target(
        self, image: np.ndarray, target_bbox: Tuple[int, int, int, int]
    ) -> np.ndarray:
        if self._sam_model is None:
            raise RuntimeError("SAM 模型未加载，无法做精细分割")

        from segment_anything import SamPredictor

        self._sam_move_to_gpu()

        predictor = SamPredictor(self._sam_model)
        predictor.set_image(image)

        input_box = torch.tensor([target_bbox], device=self.device)
        transformed_box = predictor.transform.apply_boxes_torch(
            input_box, image.shape[:2]
        )

        masks, scores, _ = predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_box,
            multimask_output=True,
        )

        best_idx = scores[0].argmax()
        mask = masks[0, best_idx].cpu().numpy()

        h, w = image.shape[:2]
        mask_resized = cv2.resize(
            mask.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR
        )

        return mask_resized > 0.5

    def segment_crop(
        self,
        image: np.ndarray,
        bbox_xyxy: Tuple[int, int, int, int],
        pad_ratio: float = 0.10,
        min_crop_size: int = 256,
    ) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
        if self._sam_model is None:
            raise RuntimeError("SAM 模型未加载")
        from segment_anything import SamPredictor

        self._sam_move_to_gpu()

        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox_xyxy]

        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        pad_w, pad_h = int(bw * pad_ratio), int(bh * pad_ratio)
        cx1 = max(0, x1 - pad_w)
        cy1 = max(0, y1 - pad_h)
        cx2 = min(w, x2 + pad_w)
        cy2 = min(h, y2 + pad_h)
        crop = image[cy1:cy2, cx1:cx2].copy()
        ch, cw = crop.shape[:2]
        if ch < 1 or cw < 1:
            raise ValueError(f"Invalid crop: {bbox_xyxy}")

        scale = 1.0
        if min(ch, cw) < min_crop_size:
            scale = min_crop_size / min(ch, cw)
            new_w, new_h = int(cw * scale), int(ch * scale)
            crop = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        predictor = SamPredictor(self._sam_model)
        predictor.set_image(crop)

        h_sam, w_sam = crop.shape[:2]

        cx_pt, cy_pt = w_sam // 2, h_sam // 2
        input_point = np.array([[cx_pt, cy_pt]])
        input_label = np.array([1])

        masks, scores, _ = predictor.predict(
            point_coords=input_point,
            point_labels=input_label,
            multimask_output=True,
        )
        best_idx = scores.argmax()
        mask = masks[best_idx].astype(bool)

        if scale != 1.0:
            mask = (
                cv2.resize(
                    mask.astype(np.float32), (cw, ch), interpolation=cv2.INTER_LINEAR
                )
                > 0.5
            )

        return mask, (cx1, cy1, cx2, cy2)

    def visualize(
        self,
        image: np.ndarray,
        results: List[DetectionResult],
        show_mask: bool = True,
        save_path: Optional[str] = None,
    ) -> np.ndarray:
        vis = image.copy()

        for r in results:
            x1, y1, x2, y2 = r.bbox

            if show_mask and r.mask is not None:
                color_mask = np.random.randint(0, 255, (3,), dtype=np.uint8)
                vis[r.mask] = (vis[r.mask] * 0.5 + color_mask * 0.5).astype(np.uint8)

            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)

            text = f"{r.label} {r.confidence:.2f}"
            cv2.putText(
                vis, text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2
            )

        if save_path:
            cv2.imwrite(save_path, cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))

        return vis

    def close(self):
        del self._gd_model
        del self._sam_model
        torch.cuda.empty_cache()


def create_grounded_sam(
    box_threshold: float = 0.25,
    text_threshold: float = 0.20,
    device_id: int = 0,
    use_sam: bool = True,
) -> GroundedSAM:
    device = f"cuda:{device_id}" if torch.cuda.is_available() else "cpu"

    sam_weights = SAM_WEIGHTS if use_sam else ""

    gsam = GroundedSAM(
        gd_config=GROUNDINGDINO_CONFIG,
        gd_weights=GROUNDINGDINO_WEIGHTS,
        sam_weights=sam_weights,
        box_threshold=box_threshold,
        text_threshold=text_threshold,
        device=device,
    )
    return gsam


if __name__ == "__main__":
    print("=" * 60)
    print("Grounded-SAM 测试")
    print("=" * 60)

    gsam = create_grounded_sam(use_sam=False)

    test_classes = ["building", "car", "tree", "road", "sign"]
    gsam.set_classes(test_classes)

    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    print(f"\n测试图像: {test_image.shape}")

    try:
        results = gsam.detect(test_image)
        print(f"检测到 {len(results)} 个物体")
    except Exception as e:
        print(f"检测失败 (预期，因为测试图像无内容): {e}")

    print("\n✅ GroundedSAM 模块创建成功")
