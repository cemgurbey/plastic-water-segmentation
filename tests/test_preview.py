from pathlib import Path

from plastic_water_seg.data.preview import label_size_stats, save_label_grid

REPO = Path(__file__).resolve().parents[1]


def test_real_test_set_objects_are_small():
    stats = label_size_stats(REPO / "test_images", REPO / "test_images" / "labels")
    assert stats["plastic_bottle"]["count"] == 137
    assert stats["plastic_bottle"]["median_pct"] < 0.5


def test_label_grid_writes_image(tmp_path):
    out = save_label_grid(
        REPO / "test_images", tmp_path / "grid.jpg", REPO / "test_images" / "labels", n=6, tile=64
    )
    assert out.exists() and out.stat().st_size > 0


def test_stats_include_png_images(tmp_path):
    from PIL import Image

    (tmp_path / "images").mkdir()
    (tmp_path / "labels").mkdir()
    Image.new("RGB", (10, 10)).save(tmp_path / "images" / "a.png")
    (tmp_path / "labels" / "a.txt").write_text("1 0.1 0.1 0.6 0.1 0.6 0.6\n")
    stats = label_size_stats(tmp_path / "images")
    assert stats["plastic_bag"]["count"] == 1
