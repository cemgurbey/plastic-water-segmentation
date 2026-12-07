"""YOLO-seg label parsing shared by evaluation and the preview tools."""

from __future__ import annotations

import numpy as np


def parse_yolo_seg_line(line: str) -> tuple[int, np.ndarray] | None:
    """``class x1 y1 x2 y2 ...`` -> ``(class_id, (n, 2) normalized coords)``.

    Returns None for blank, box-only (``class cx cy w h``) or malformed lines
    (odd coordinate count, non-numbers) instead of raising mid-evaluation.
    """
    parts = line.split()
    if len(parts) < 7 or (len(parts) - 1) % 2:  # class + at least 3 (x, y) points
        return None
    try:
        class_id = int(parts[0])
        coords = np.array([float(v) for v in parts[1:]], dtype=np.float64).reshape(-1, 2)
    except ValueError:
        return None
    return class_id, coords
