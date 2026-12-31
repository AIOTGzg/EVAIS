"""DashScope-compatible Qwen3-VL-Plus adapter for the three VLM tasks."""
import base64
from io import BytesIO
import json
import math
import os

import numpy as np
from PIL import Image
import requests

from config import IMAGE_SIZE, VLM_MODEL
from grounded_sam import Box


def image_part(rgb):
    data = BytesIO()
    Image.fromarray(rgb).save(data, format="PNG")
    encoded = base64.b64encode(data.getvalue()).decode("ascii")
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + encoded}}


def view_grid(views):
    """Row-major, padded at the end. Preserve the sensor aspect ratio."""
    cols = math.ceil(math.sqrt(len(views)))
    rows = cols
    width, height = IMAGE_SIZE
    w, h = width // cols, height // cols
    grid = Image.new("RGB", IMAGE_SIZE)
    for index, view in enumerate(views):
        grid.paste(Image.fromarray(view).resize((w, h)), (index % cols * w, index // cols * h))
    return np.array(grid), rows, cols


def unit(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Expected a normalized number from VLM")
    return float(value)


class Qwen:
    def __init__(self, reference, cfg):
        self.cfg = cfg
        self.reference = reference
        self.images = [image_part(rgb) for rgb in reference.images]

    def _request(self, prompt, timeout, tokens, observation=None):
        target = {"name": self.reference.name, "description": self.reference.hint}
        content = [{"type": "text", "text": "Target and reference photos: " +
                    json.dumps(target, ensure_ascii=False)}, *self.images]
        if observation is not None:
            content.append({"type": "text", "text": "Current observation follows."})
            content.append(image_part(observation))
        content.append({"type": "text", "text": prompt + " Return only a JSON object."})
        response = requests.post(
            "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
            headers={"Authorization": "Bearer " + os.environ["DASHSCOPE_API_KEY"]},
            json={"model": VLM_MODEL, "temperature": self.cfg.temperature,
                  "max_tokens": tokens, "messages": [{"role": "user", "content": content}]},
            timeout=timeout, allow_redirects=False)
        response.raise_for_status()
        raw = response.json()["choices"][0]["message"]["content"].strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
        return json.loads(raw)

    def phrases(self, timeout):
        data = self._request(
            'Generate short English Grounding DINO noun phrases for the target, distinctive '
            'parts, structures and nearby landmarks. Assign relevance weights in [0,1]. '
            'Use {"phrases":[{"text":string,"weight":number}]}.', timeout, self.cfg.phrase_tokens)
        pairs = [(p["text"].strip(), unit(p["weight"])) for p in data["phrases"]]
        if not pairs or any(not text for text, _ in pairs):
            raise ValueError("Missing detector prompts")
        return pairs

    def locate(self, rgb, timeout):
        data = self._request(
            'Locate plausible instances and related landmarks in the last image only, using '
            'the reference photos. Return {"boxes":[{"xyxy":[left,top,right,bottom],'
            '"score":number}]}. Normalize all coordinates and evidence scores to [0,1]. '
            'Use an empty list when there is no relevant object.', timeout, self.cfg.locate_tokens, rgb)
        result = []
        for item in data["boxes"]:
            x1, y1, x2, y2 = map(unit, item["xyxy"])
            w, h = IMAGE_SIZE
            result.append(Box((w*x1, h*y1, w*x2, h*y2), unit(item["score"])))
        return result

    def verify(self, views, fraction, timeout):
        grid, rows, cols = view_grid(views)
        data = self._request(
            f'The last image contains {len(views)} orbit views in a {rows} by {cols} grid. '
            'Read left to right then top to bottom, ignoring trailing padding. Compare the '
            'same candidate across views to the specified instance using appearance, parts '
            'and relative landmark positions. Return {"score":number,"n_center":integer}. '
            f'Score the joint match in [0,1]. Count views where the candidate center lies '
            f'in the central rectangle of width and height fraction {fraction} of its tile.',
            timeout, self.cfg.verify_tokens, grid)
        count = data["n_center"]
        if type(count) is not int or not 0 <= count <= len(views):
            raise ValueError("Invalid centered view count")
        return unit(data["score"]), count
