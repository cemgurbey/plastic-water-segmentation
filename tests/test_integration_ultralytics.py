"""End-to-end checks against a real Ultralytics install (skipped without it).

A randomly initialised yolo11n-seg is built from its YAML, so nothing is
downloaded. These tests pin down the contract with Ultralytics that the
light-weight unit tests can only fake: input channel order, the result
objects predict() reads, and model.val() on the eval dataset layout.
"""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

pytest.importorskip("torch")
ultralytics = pytest.importorskip("ultralytics")

from plastic_water_seg.eval.inference import predict  # noqa: E402
from plastic_water_seg.eval.run import evaluate_dir, make_yolo_eval_dataset, map_eval  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.integration


@pytest.fixture(scope="module")
def random_ckpt(tmp_path_factory) -> Path:
    model = ultralytics.YOLO("yolo11n-seg.yaml")
    path = tmp_path_factory.mktemp("w") / "random.pt"
    model.save(str(path))
    return path


def test_model_sees_rgb_like_in_training(tmp_path):
    model = ultralytics.YOLO("yolo11n-seg.yaml")
    seen = []
    model.model.register_forward_pre_hook(lambda mod, args: seen.append(args[0]))
    img = tmp_path / "red.png"
    Image.new("RGB", (64, 64), (255, 0, 0)).save(img)
    predict(model, img, imgsz=64, device="cpu")
    ours = seen[-1][0].mean(dim=(1, 2)).tolist()
    model.predict(str(img), imgsz=64, device="cpu", verbose=False)  # Ultralytics' own loader
    ref = seen[-1][0].mean(dim=(1, 2)).tolist()
    assert np.allclose(ours, ref) and ours[0] > 0.9 and ours[2] < 0.1


def test_evaluate_and_map_end_to_end(tmp_path, random_ckpt):
    headline = evaluate_dir(
        random_ckpt,
        REPO / "test_images",
        out_dir=tmp_path / "out",
        split="dev",
        imgsz=160,
        conf=0.5,
        device="cpu",
        save_vis=False,
    )
    assert headline["images"] == 15
    yaml_path = make_yolo_eval_dataset(REPO / "test_images", out_dir=tmp_path / "ev")
    maps = map_eval(random_ckpt, yaml_path, split="val", imgsz=160, device="cpu")
    assert set(maps) == {"box_map50", "box_map50_95", "mask_map50", "mask_map50_95"}
    assert all(0.0 <= v <= 1.0 for v in maps.values())
