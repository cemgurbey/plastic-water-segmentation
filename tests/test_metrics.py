from pathlib import Path

import numpy as np

from plastic_water_seg.eval.inference import InferenceResult
from plastic_water_seg.eval.metrics import (
    evaluate_predictions,
    load_splits,
    macro_recall,
    summarize,
)

REPO = Path(__file__).resolve().parents[1]


def _result(masks, class_ids):
    masks = np.array(masks, dtype=bool)
    return InferenceResult(
        image=np.zeros((*masks.shape[1:], 3), dtype=np.uint8),
        boxes=np.zeros((len(class_ids), 4)),
        masks=masks,
        class_ids=np.array(class_ids, dtype=int),
        class_names=[str(c) for c in class_ids],
        scores=np.ones(len(class_ids)),
    )


def _mask(y1, y2, x1, x2, shape=(50, 50)):
    m = np.zeros(shape, dtype=bool)
    m[y1:y2, x1:x2] = True
    return m


def test_perfect_prediction():
    gt = [(0, _mask(0, 10, 0, 10)), (2, _mask(20, 40, 20, 40))]
    res = _result([gt[0][1], gt[1][1]], [0, 2])
    m = evaluate_predictions(gt, res)
    assert m["plastic_bottle"].tp == 1 and m["plastic_debris"].tp == 1
    assert sum(x.fp + x.fn for x in m.values()) == 0


def test_wrong_class_scores_zero_strict_but_hits_agnostic():
    gt = [(2, _mask(20, 40, 20, 40))]  # debris
    res = _result([gt[0][1]], [1])  # predicted as bag
    strict = evaluate_predictions(gt, res)
    assert strict["plastic_debris"].fn == 1 and strict["plastic_bag"].fp == 1
    ag = evaluate_predictions(gt, res, class_agnostic=True)
    assert ag["plastic"].tp == 1 and ag["plastic"].fp == 0


def test_macro_recall_weighs_images_equally():
    many = [(0, _mask(i, i + 1, 0, 1)) for i in range(10)]  # 10 GT, none found
    one = [(0, _mask(0, 10, 0, 10))]  # 1 GT, found
    img_a = evaluate_predictions(many, _result(np.zeros((0, 50, 50)), []))
    img_b = evaluate_predictions(one, _result([one[0][1]], [0]))
    pooled = summarize([img_a, img_b])["plastic_bottle"].recall
    assert abs(pooled - 1 / 11) < 1e-9
    assert abs(macro_recall([img_a, img_b]) - 0.5) < 1e-9


def test_repo_split_file_covers_all_photos():
    splits = load_splits(REPO / "test_images" / "SPLITS.csv")
    assert len(splits) == 40
    assert set(splits.values()) == {"dev", "test"}
    assert sum(v == "dev" for v in splits.values()) == 15


def _brute_force(gt_labels, result, iou_threshold=0.5):
    """The original all-pairs, full-image matching, as a reference."""
    from plastic_water_seg.config import CATEGORY_NAMES
    from plastic_water_seg.eval.metrics import mask_iou

    out = {}
    for class_id, name in enumerate(CATEGORY_NAMES):
        gts = [m for c, m in gt_labels if c == class_id]
        preds = [i for i, c in enumerate(result.class_ids) if c == class_id]
        pairs = sorted(
            ((mask_iou(g, result.masks[p]), gi, p) for gi, g in enumerate(gts) for p in preds),
            reverse=True,
        )
        used_g, used_p, ious = set(), set(), []
        for iou, gi, p in pairs:
            if iou >= iou_threshold and gi not in used_g and p not in used_p:
                used_g.add(gi)
                used_p.add(p)
                ious.append(iou)
        out[name] = (len(used_g), len(preds) - len(used_p), len(gts) - len(used_g), ious)
    return out


def test_fast_matching_equals_brute_force():
    rng = np.random.default_rng(0)
    shape = (120, 160)

    def rand_mask():
        m = np.zeros(shape, dtype=bool)
        y, x = rng.integers(0, 100), rng.integers(0, 140)
        m[y : y + rng.integers(1, 30), x : x + rng.integers(1, 30)] = True
        return m

    for _ in range(25):
        gt = [(int(rng.integers(0, 3)), rand_mask()) for _ in range(rng.integers(0, 8))]
        preds = [rand_mask() for _ in range(rng.integers(0, 10))]
        classes = [int(rng.integers(0, 3)) for _ in preds]
        # some predictions are shifted copies of GT so there are real matches
        for c, m in gt[:3]:
            preds.append(np.roll(m, int(rng.integers(-3, 4)), axis=1))
            classes.append(c)
        res = _result(np.array(preds).reshape(-1, *shape), classes)
        fast = evaluate_predictions(gt, res, iou_threshold=0.3)
        ref = _brute_force(gt, res, iou_threshold=0.3)
        for name, m in fast.items():
            tp, fp, fn, ious = ref[name]
            assert (m.tp, m.fp, m.fn) == (tp, fp, fn)
            assert np.allclose(sorted(m.matched_ious), sorted(ious))


def test_malformed_label_lines_are_skipped(tmp_path):
    from plastic_water_seg.eval.metrics import load_yolo_labels

    f = tmp_path / "x.txt"
    f.write_text(
        "0 0.1 0.1 0.5 0.1 0.5 0.5\n"  # valid triangle
        "1 0.5 0.5 0.2 0.2\n"  # detection box, not a polygon
        "2 0.1 0.1 0.5 0.1 0.5\n"  # odd number of coordinates
        "x 0.1 0.1 0.5 0.1 0.5 0.5\n"  # bad class id
        "\n"
    )
    labels = load_yolo_labels(f, (100, 100))
    assert [c for c, _ in labels] == [0]
    assert labels[0][1].sum() > 0
