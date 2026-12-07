# First real-photo evaluation: findings vs previous results

> **Update (v2.1.0):** the real-photo P/R/F1 and contamination numbers in
> this report were computed with red/blue-swapped input (`predict()` passed
> RGB arrays to Ultralytics, which reads numpy input as BGR). The synthetic
> validation mAP figures were not affected. Conclusions about colour-dependent
> failures (algae and vegetation called "bag", missed transparent bottles)
> should be re-checked after re-running the evaluation. See
> `results/README.md`.

**Repo:** `cemgurbey/plastic-water-segmentation` · **Date:** 2026-11-16
**Test set:** 40 copyright-free photos in `test_images/` (10 Openverse, 30 Wikimedia
Commons; CC0 / CC BY / CC BY-SA / public domain — attribution in
`test_images/SOURCES.csv`)
**Models:** repo-trained `yolo11n-seg` vs COCO-pretrained `yolo11n-seg` baseline,
both at confidence 0.35. Full method and per-image tables:
[`results/README.md`](README.md), [`repo_model/summary.csv`](repo_model/summary.csv),
[`coco_baseline/summary.csv`](coco_baseline/summary.csv).

## TL;DR

| | Previous results | What we found |
|---|---|---|
| Real-photo evaluation | None existed — no test images, no trained weights, no results | 40 photos evaluated, results in `results/` |
| Repo model, overall | Synthetic val mask mAP50 **0.799** (15 images) | Detections in **18/40** photos; per-class P/R/F1 @ mask IoU 0.5: bottle 0.00/0.00, bag 0.00/0.00, debris 0.50/0.02 — **1 true positive in 213** ground-truth instances; mean contamination **8.58%** (corrected — the first figure, 2.58%, was understated by a mask-resolution bug, §3) |
| Repo model, bottles | Synthetic val mask mAP50 **0.986** | **0 of 137** bottles matched at IoU 0.5 (2 photos got a bottle prediction, neither matched; nearest miss is image 01 at IoU 0.37) |
| Repo model, bags | Synthetic val mask mAP50 **0.486** (weakest class) | Catch-all: **20 of 26** detections were "bag", **0 matched** at IoU 0.5 — mostly giant masks on algae/vegetation |
| Repo model, debris | Synthetic val mask mAP50 **0.926** | **1 of 45** debris instances matched (the plate in image 28, IoU 0.64) |
| COCO baseline | Expected: "finds bottles, misses bags/debris" | **0/40** bottles — even at conf 0.10, only 1 in 40; 0 true positives in 213 instances |
| Colab notebook | Would not run (import errors) | Runs, after three fixes (see §5) |

The headline is the gap between synthetic validation and real photos: a model that
looked strong on synthetic data (mask mAP50 0.799, bottles 0.986) is weak on real
water, and the COCO baseline that was expected to at least find bottles found none.

## 1. What existed before (previous results)

Before this work the project had **no real-photo results at all**:

- **No test images.** `test_images/` was in `.gitignore`; nothing in the repo
  measured performance on real water.
- **No trained weights.** `*.pt` is gitignored and no checkpoint was shipped,
  so "the model" could not be run without training first.
- **The only numbers were synthetic-validation metrics** from training on
  procedurally generated data — 15 validation images, 47 instances:

| Class | Box mAP50 | Mask mAP50 |
|---|---|---|
| plastic_bottle | 0.986 | 0.986 |
| plastic_bag | 0.668 | 0.486 |
| plastic_debris | 0.943 | 0.926 |
| **All classes** | **0.866** | **0.799** |

- **The README's expectations** (written before any evaluation) said a model
  trained on the small procedural demo set "will miss a lot on real photos",
  and that the COCO baseline "finds bottles but not bags/debris". The first
  half was right; the second half turned out to be wrong — the baseline found
  no bottles at all (§4).

## 2. What we did

- **Test set.** 40 photos of plastic in/on water, curated from Openverse and
  Wikimedia Commons with clear CC0/CC BY/CC BY-SA/public-domain licensing,
  resized to max 1280 px. Rough visual tags (not ground truth): 24 debris,
  14 bottle, 2 bag. Nothing in the set was used for training.
- **Local run (CPU, smoke-test scale).** Procedural synthetic data only —
  60 train / 15 val images, `ProceduralPainter`, SAM refinement off —
  trained `yolo11n-seg` for 10 epochs (imgsz 640, batch 8). The notebook's
  production recipe is `yolo11m-seg`, 50 epochs, on a Colab GPU with
  diffusion data, so these numbers are a floor, not a ceiling.
- **Evaluation.** Both models ran on all 40 photos at conf 0.35, with
  per-image visualizations and `summary.csv` files. The COCO baseline was
  additionally re-run at conf 0.25 and 0.10 to check the zero result was
  real and not a threshold artifact.
- **Ground-truth labels (added 2026-11-17).** Every photo now has a
  hand-verified YOLO-seg label file (`test_images/labels/`, 213 instances:
  137 bottle, 31 bag, 45 debris), built by locating each object, refining
  it to a mask with SAM 2, and checking every overlay. Dense debris fields
  are labelled as one region, not per fragment, so debris recall measures
  region detection. Image 22 (river foam) is intentionally unlabelled.
  Known gaps are documented in `test_images/README.md` — the labels are a
  lower bound on what's visible, not a perfect census. With labels in
  place, the models are scored with proper per-class precision/recall/F1
  at mask IoU ≥ 0.5 (`results/metrics.csv`, `results/metrics_coco.csv`;
  new module `src/plastic_water_seg/eval/metrics.py`, wired into the
  notebook §8).

## 3. What we found — the repo-trained model

| Metric | Value |
|---|---|
| Images with ≥ 1 detection | **18 / 40** |
| Images with zero detections | 22 / 40 |
| Mean contamination index | **8.58%** (corrected; see the mask note) |
| Total objects detected | 26 (4 bottle, 20 bag, 2 debris) |
| Ground-truth instances | 213 (137 bottle, 31 bag, 45 debris) |
| True positives @ mask IoU 0.5 | **1** (the plate in image 28, IoU 0.64) |
| Bottle recall @ IoU 0.5 | **0.00** (0/137) |
| Bag recall @ IoU 0.5 | **0.00** (0/31) |
| Debris recall @ IoU 0.5 | **0.02** (1/45) |
| Overall P / R / F1 @ IoU 0.5 | **0.04 / 0.00 / 0.01** |
| Bottle-tagged photos with a bottle detection | **2 / 14** (images 01, 32) |
| Bottle-tagged photos with no detection at all | 9 / 14 |
| Dense Marilao River patches detected (13–16) | **0 / 4** |

**Mask note — the contamination correction.** The first published mean
contamination (2.58%) was wrong: `predict()` used Ultralytics'
`res.masks.data`, which is at the model's processed resolution
(e.g. 448×640), not the photo's — so mask areas were counted against the
wrong pixel total and mask IoU could not be computed at all. `predict()`
now rasterizes the `masks.xy` polygons at the photo's own resolution.
Detection counts are unaffected; the corrected mean contamination is
**8.58%** — and that number is itself mostly false positives (see failure
mode 1).

**The class-agnostic nuance.** Scored strictly per class at IoU 0.5, the
model finds almost nothing. But 8 of its 26 detections overlap real
plastic at IoU ≥ 0.25 (3 at ≥ 0.5) — it often senses plastic and labels
it wrong. Images 38 and 30 both overlap real debris regions at IoU ~0.6
with the wrong class. So the failure is class confusion plus coarse
masks, not total blindness — which is what the diffusion training run
needs to fix.

Failure modes, in order of importance:

1. **Class confusion — "bag" became the catch-all.** 20 of the 26 detections
   were `plastic_bag`, including debris nests, reeds and algae. The bag class
   was already the weakest on synthetic validation (mask mAP50 0.486), and on
   real photos it absorbs everything the model cannot classify. The giant
   "bag" masks on algae and vegetation (35% of the frame in image 25, 29%
   in images 03 and 09) are also what inflates the contamination index.
2. **Transparent bottles are missed.** 0 of 137 ground-truth bottles matched
   at IoU 0.5. The large, clearly visible Danube bottle in image 12 got
   nothing, and the nearest miss — the clean bottle in image 01 — scores
   only IoU 0.37 because the model's mask is 2.7× the true mask.
   Procedural training draws opaque rounded rectangles; real bottles are
   transparent, horizontal and half-submerged, with refraction and
   reflections the training data never showed.
3. **Dense scenes are invisible.** All four dense Marilao River patches
   (13–16) returned zero detections. Training caps at 4 objects per image
   with no overlap allowed, so dense multi-object scenes are out of
   distribution.
4. **False positives on texture and people.** A third of the frame of algae
   was called a bag (image 03, 29.4% "coverage"), and a "bottle" box landed
   on a person's head (image 32, 38% confidence).
5. **What worked:** the clean, isolated bottle in image 01 — detected at 63%
   with a good mask — and the plate in image 28, the one true positive. The
   pipeline works when the object looks like the training data; it fails
   when it doesn't.

![Repo model on real photos: hits, misses and failure modes](figures/real_photo_examples.jpg)

## 4. What we found — the COCO baseline vs expectation

- **Expectation:** a COCO-pretrained detector should find bottles (a COCO
  class) while missing bags and debris (not COCO classes).
- **Reality: 0/40 bottles at conf 0.35.**
- **Verified, not assumed.** The model loads and detects other things fine:
  at conf 0.10 it calls the bottle in image 33 an "airplane" (0.26) and a
  "boat" (0.24). Re-running all 40 photos at conf 0.25 still found 0
  bottles; at conf 0.10 it found exactly 1 (image 32). The zero is real.
- **Interpretation:** transparent, horizontal, half-submerged bottles on
  water are effectively out-of-distribution for COCO's `bottle` class
  (upright, opaque bottles on tables). This is the strongest argument the
  project has for needing its own training data — even a general-purpose
  detector cannot see this object class in this setting.

## 5. What changed in the repo tonight (so the comparison is reproducible)

| Commit | Change |
|---|---|
| `bd88d19` | 40 copyright-free test images + notebook §8 (evaluate on real photos) |
| `325ccc9` | Colab fixes: regular `pip install .` instead of editable `-e` (editable installs need a kernel restart before the import works); weights path taken from `model.trainer.save_dir` instead of a hardcoded `logs/...` path (Ultralytics nests runs under `runs/<task>/<project>/<name>/`) |
| `309c917` | First results: `results/repo_model/`, `results/coco_baseline/`, `results/README.md` |
| `8c89592` | `.gitignore` fix: the unanchored `data/` pattern also matched `src/plastic_water_seg/data/`, and hatchling drops gitignored paths from the wheel — `pip install .` built a package without the data subpackage (`ModuleNotFoundError: No module named 'plastic_water_seg.data'`). Artifact dirs are now anchored to the repo root (`/data/` …) |
| `de476f3` | `USE_DIFFUSION` toggle in the notebook config cell (default off = procedural quickstart) |
| `b1f6824` | Ground-truth labels for all 40 photos (213 instances) + `eval/metrics.py` (per-class P/R/F1 @ mask IoU 0.5, wired into notebook §8) + the `predict()` mask-resolution fix (contamination corrected 2.58% → 8.58%) + notebook set to the diffusion production config (200 train / 40 val, `yolo11m-seg`, 50 epochs) + this report's baseline corrected to the real metrics |
| `2462926` | Diffusion model load fix: `variant="fp16"` in `DiffusionInpainter._load()` — `runwayml/stable-diffusion-inpainting` ships only fp16 safetensors weights, so loading with `use_safetensors=True` and no variant raised "Could not find the necessary `safetensors` weights" and killed the first Colab GPU run in the synthesis cell |
| `60dc418` | REPORT.md §7: the Colab diffusion run's results (0/40, all metrics 0.00 — worse than baseline) with the training diagnosis and next steps; raw CSVs in `results/diffusion_run/` |

## 6. Why the gap, and what to do next

The gap is a data-distribution gap, not a modeling bug: procedural shapes,
60 training images, procedural water backgrounds, no dense scenes, and a bag
class the model never learned to separate. The fixes, in priority order:

1. **Diffusion training path** (`USE_DIFFUSION = True` in the notebook) —
   photorealistic inpainted objects with real water interaction. Start with
   200 images, then 500+.
2. **Real backgrounds** in `data/backgrounds/` (rivers, canals, algae, reeds,
   glare) — not the 40 test images, which stay the eval set.
3. **Dense scenes** — raise `max_objects` to 6–8 so Marilao-style patches
   appear in training.
4. **More training** — 50 epochs, `yolo11m-seg`, `imgsz` 1024 for small
   objects; lower inference confidence toward 0.25 for recall.
5. **Prompt tuning** — the class prompts live in `config.py` (`CATEGORIES`);
   check the §5 samples first: if diffusion draws bags that look like
   debris, the labels teach the confusion.
6. **Judge on §8, not on synthetic val.** Synthetic mAP overstated real
   performance by a wide margin; the 40-photo summary is the metric that
   matters now. Re-running §8 after each training change is the loop.

## 7. Colab diffusion run (2026-11-17, 01:40–04:34 EST) — worse, not better

The production recipe ran end-to-end on a T4 GPU: diffusion synthesis
(200 train / 40 val, ~70 min), `yolo11m-seg`, 50 epochs (~20 min), §8
evaluation. The result was **worse than the procedural baseline, not
better** — the model detected nothing at all:

| Metric | Procedural baseline (§3) | Diffusion run (§8, Colab) |
|---|---|---|
| Images with ≥ 1 detection | 18 / 40 | **0 / 40** |
| Mean contamination index | 8.58% | **0.00%** |
| True positives @ mask IoU 0.5 | 1 | **0** |
| Bottle recall @ IoU 0.5 | 0.00 (0/137) | **0.00 (0/137)** |
| Bag recall @ IoU 0.5 | 0.00 (0/31) | **0.00 (0/31)** |
| Debris recall @ IoU 0.5 | 0.02 (1/45) | **0.00 (0/45)** |
| Overall P / R / F1 @ IoU 0.5 | 0.04 / 0.00 / 0.01 | **0.00 / 0.00 / 0.00** |

Raw files: [`diffusion_run/metrics.csv`](diffusion_run/metrics.csv),
[`diffusion_run/summary.csv`](diffusion_run/summary.csv) (both downloaded
from the Colab session; the session's `dataset/` and `runs/` do not
persist to the repo).

**This is consistent with the training outcome, not a pipeline error.**
On the 40-image synthetic validation set (103 instances) the trained
model scored mask mAP50 **0.0135** (box mAP50 0.0272), with box
precision **0.006** at recall 0.72 — it proposes boxes everywhere at very
low confidence, and nothing clears the 0.35 inference threshold, on
synthetic images or real ones (the §8-style demo on a synthetic image
also found 0 objects). Final-epoch losses were still high (box 2.39,
seg 3.93, cls 3.50). A model that scores 0.01 mAP on its *own*
validation distribution has not learned the training data — so the
problem is upstream in the synthesized data, not the real-photo gap:
the diffusion-inpainted objects and/or their SAM-refined masks are
probably misaligned or unrealistic, teaching the model noise. (For
contrast, the procedural run's 10-epoch `yolo11n-seg` at least detected
26 objects.)

**Run notes.** The first attempt died in the synthesis cell on the
`safetensors` weights error (§5, `variant="fp16"` fix, commit
`2462926`); the re-run initially failed the same way because the setup
cell installed a stale pre-fix clone (the fix had been pushed minutes
before the run started) and the old module stayed cached in the kernel
— fixed by a session restart and a force-reinstall from the fixed
commit, after which synthesis ran cleanly. The first "Run all" was also
lost while the runtime was still connecting to the GPU. Total wall time
2 h 53 m.

**What to try next, in order:**

1. **Look at the synthesized data first.** Regenerate a handful of
   samples and inspect them with their labels: do the inpainted objects
   look like plastic on water, and do the masks actually cover them?
   If the masks are wrong, no amount of training helps — fix the
   synthesis (prompts, SAM refinement, mask-to-polygon step) before
   retraining.
2. **Isolate the variable.** Train the same `yolo11m-seg` / 50-epoch
   config on procedural data: if that learns (mAP well above 0.03 on
   its own val), the problem is the diffusion data, not the training
   setup.
3. **Check the inference threshold only after (1) and (2).** Lowering
   conf from 0.35 would surface detections, but with precision at
   0.006 they'd be almost all false positives — it treats a symptom,
   not the cause.
4. More data (500+ images) helps only once the data is consistent;
   scaling up noisy labels scales up the noise.
