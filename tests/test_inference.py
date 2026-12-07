import sys
import types
from types import SimpleNamespace

import numpy as np
from PIL import Image

import plastic_water_seg.eval.inference as inf


class SpyModel:
    """Records what predict() hands to Ultralytics; detects nothing."""

    def __init__(self):
        self.images = []

    def predict(self, image, **kwargs):
        self.images.append(image)
        return [SimpleNamespace(boxes=None, masks=None, names={})]


def test_predict_hands_ultralytics_bgr_but_returns_rgb(tmp_path):
    path = tmp_path / "red.png"
    Image.new("RGB", (8, 6), (255, 0, 0)).save(path)
    model = SpyModel()
    result = inf.predict(model, path)
    sent = model.images[0]
    assert sent.shape == (6, 8, 3)
    assert (sent[..., 2] == 255).all() and (sent[..., 0] == 0).all()  # BGR, as Ultralytics expects
    assert (result.image[..., 0] == 255).all()  # result keeps RGB for plotting/metrics


def test_load_model_reloads_when_checkpoint_changes(tmp_path, monkeypatch):
    loads = []

    class FakeYOLO:
        def __init__(self, path):
            loads.append(path)

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=FakeYOLO))
    inf._load_model_cached.cache_clear()
    ckpt = tmp_path / "best.pt"
    ckpt.write_bytes(b"v1")
    a = inf.load_model(ckpt)
    assert inf.load_model(str(ckpt)) is a  # cached
    import os

    st = ckpt.stat()
    os.utime(ckpt, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))  # retrained
    assert inf.load_model(ckpt) is not a
    assert len(loads) == 2
    inf._load_model_cached.cache_clear()


def test_visualize_without_show_closes_the_figure(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.close("all")
    masks = np.zeros((1, 20, 30), dtype=bool)
    masks[0, 5:10, 5:15] = True
    res = inf.InferenceResult(
        image=np.zeros((20, 30, 3), dtype=np.uint8),
        boxes=np.array([[5, 5, 15, 10]], dtype=float),
        masks=masks,
        class_ids=np.array([0]),
        class_names=["plastic_bottle"],
        scores=np.array([0.9]),
    )
    out = tmp_path / "vis.jpg"
    inf.visualize(res, save_path=out, show=False)
    assert out.exists() and plt.get_fignums() == []
