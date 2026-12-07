"""Inference + water contamination metric for trained YOLO-seg models."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

log = logging.getLogger(__name__)


@dataclass
class InferenceResult:
    image: np.ndarray  # RGB
    boxes: np.ndarray  # (n, 4) xyxy
    masks: np.ndarray  # (n, h, w) bool
    class_ids: np.ndarray
    class_names: list[str]
    scores: np.ndarray


def load_model(weights: str | Path):
    """Load a YOLO checkpoint once and reuse it (predict() is called per image).

    The cache key includes the file's modification time, so retraining into
    the same ``best.pt`` (``exist_ok=True``) loads the new weights instead of
    silently re-evaluating the old model in a long-lived notebook session.
    """
    path = Path(weights)
    mtime = path.stat().st_mtime_ns if path.is_file() else None
    return _load_model_cached(str(weights), mtime)


@lru_cache(maxsize=4)
def _load_model_cached(weights: str, mtime: int | None):
    from ultralytics import YOLO

    return YOLO(weights)


def predict(
    weights,
    image_path: str | Path,
    conf: float = 0.35,
    imgsz: int = 1024,
    device: str | None = None,
) -> InferenceResult:
    """Run a trained YOLO-seg checkpoint on one image.

    ``weights`` is a checkpoint path or an already-loaded Ultralytics model.
    ``imgsz`` defaults to 1024 because most real floating plastic is tiny in
    the frame; ``device=None`` lets Ultralytics pick the GPU if there is one
    (the old ``"0"`` default crashed on CPU-only machines).
    """
    import cv2

    model = load_model(weights) if isinstance(weights, str | Path) else weights
    with Image.open(image_path) as im:
        image = np.array(im.convert("RGB"))
    # Ultralytics reads numpy input as OpenCV-style BGR (it flips to RGB
    # itself, as it does for training images loaded with cv2.imread). Passing
    # the RGB array fed the model red/blue-swapped photos at evaluation time.
    bgr = np.ascontiguousarray(image[..., ::-1])
    res = model.predict(bgr, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]

    n = 0 if res.boxes is None else len(res.boxes)
    boxes = res.boxes.xyxy.cpu().numpy() if n else np.zeros((0, 4))
    scores = res.boxes.conf.cpu().numpy() if n else np.zeros(0)
    class_ids = res.boxes.cls.cpu().numpy().astype(int) if n else np.zeros(0, dtype=int)
    # NOTE: res.masks.data is at the model's processed resolution, NOT the
    # original image size — rasterize the masks.xy polygons instead, which
    # are in original-image coordinates.
    masks = np.zeros((n, *image.shape[:2]), dtype=bool)
    if res.masks is not None:
        for i, poly in enumerate(res.masks.xy):
            if len(poly) >= 3:
                buf = np.zeros(image.shape[:2], dtype=np.uint8)  # uint8: portable across OpenCV
                cv2.fillPoly(buf, [np.round(poly).astype(np.int32)], 1)
                masks[i] = buf.astype(bool)
    return InferenceResult(
        image=image,
        boxes=boxes,
        masks=masks,
        class_ids=class_ids,
        class_names=[res.names[i] for i in class_ids],
        scores=scores,
    )


def contamination_index(result: InferenceResult) -> float:
    """Surface Plastic Contamination Index: % of pixels covered by plastic masks."""
    h, w = result.image.shape[:2]
    if len(result.masks) == 0:
        return 0.0
    plastic_pixels = np.any(result.masks, axis=0).sum()
    return float(plastic_pixels / (h * w) * 100.0)


def visualize(
    result: InferenceResult, save_path: str | Path | None = None, show: bool = True
) -> None:
    """Plot detections with masks, boxes, labels and the contamination index.

    ``show=False`` only saves the figure (and closes it), so batch evaluation
    does not render one inline figure per photo in a notebook.
    """
    ratio = contamination_index(result)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(result.image)
    ax.set_title(
        f"Plastic residue detection — {len(result.class_ids)} objects, coverage {ratio:.1f}%",
        fontsize=12,
    )
    ax.axis("off")

    colors = plt.cm.tab10(np.linspace(0, 1, 10))
    # One RGBA layer for all instances (one full-size float layer per instance
    # used to be allocated, ~40 MB each on a 1280 px photo).
    overlay = np.zeros((*result.image.shape[:2], 4), dtype=np.float32)
    for i in range(len(result.class_ids)):
        overlay[result.masks[i]] = (*colors[i % len(colors)][:3], 0.45)
    if len(result.class_ids):
        ax.imshow(overlay)
    for i in range(len(result.class_ids)):
        color = colors[i % len(colors)]
        x1, y1, x2, y2 = result.boxes[i]
        rect = plt.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor=color, linewidth=2)
        ax.add_patch(rect)
        ax.text(
            x1,
            max(0, y1 - 6),
            f"{result.class_names[i]} {result.scores[i]:.0%}",
            color="white",
            fontsize=9,
            weight="bold",
            bbox=dict(facecolor=color, alpha=0.85, pad=1, edgecolor="none"),
        )
    fig.tight_layout()
    if save_path:
        fig.savefig(save_path, dpi=120, bbox_inches="tight")
        log.info("Saved visualization to %s", save_path)
    if show:
        plt.show()
    else:
        plt.close(fig)
