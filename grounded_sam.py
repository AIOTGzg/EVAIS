"""Open-vocabulary boxes and shared, box-prompted SAM segmentation."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from config import IMAGE_SIZE


@dataclass(frozen=True)
class Box:
    xyxy: tuple
    score: float

    def __post_init__(self):
        x1, y1, x2, y2 = self.xyxy
        w, h = IMAGE_SIZE
        if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h and 0 <= self.score <= 1):
            raise ValueError("Invalid pixel box or evidence score")


class GroundedSAM:
    def __init__(self, cfg, dino_config, weights_dir, device):
        from groundingdino.util.inference import load_model
        from segment_anything import sam_model_registry, SamPredictor

        self.cfg = cfg
        self.device = device
        weights = Path(weights_dir)
        self.detector = load_model(str(dino_config),
                                   str(weights / "groundingdino_swint_ogc.pth"),
                                   device=device).to(device).eval()
        sam = sam_model_registry["vit_h"](checkpoint=str(weights / "sam_vit_h_4b8939.pth"))
        self.predictor = SamPredictor(sam.to(device).eval())

    def detect(self, rgb, phrases):
        from groundingdino.util.inference import Model, predict

        width, height = IMAGE_SIZE
        image = Model.preprocess_image(np.ascontiguousarray(rgb[:, :, ::-1]))
        results = []
        # Prompt per phrase to preserve the exact phrase-to-weight mapping.
        for phrase, weight in phrases:
            boxes, scores, labels = predict(
                model=self.detector, image=image, caption=phrase, device=self.device,
                box_threshold=self.cfg.box_threshold, text_threshold=self.cfg.text_threshold)
            for (cx, cy, w, h), score, label in zip(boxes.tolist(), scores.tolist(), labels):
                left = max(0, (cx - w / 2) * width)
                top = max(0, (cy - h / 2) * height)
                right = min(width, (cx + w / 2) * width)
                bottom = min(height, (cy + h / 2) * height)
                if label.strip() and left < right and top < bottom:
                    results.append(Box((left, top, right, bottom), score * weight))
        return results

    def segment(self, rgb, boxes):
        if not boxes:
            return
        self.predictor.set_image(rgb)
        for box in boxes:
            masks, _, _ = self.predictor.predict(
                box=np.asarray(box.xyxy, dtype=np.float32), multimask_output=False)
            yield masks[0].astype(bool), box.score
