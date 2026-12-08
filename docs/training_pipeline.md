# Training pipeline and target library

This document explains what happens between `python src/main.py -c configs/<exp>.yaml -t` and the
finished run folder, and how the PGDA target library (`python src/main.py -l`) is built. For every
parameter it says what it does and what changes when you turn it up or down.

The design rule behind everything: **the Albumentations pipeline is the only experimental variable.**
Data, test set, model, optimizer and loss stay identical between runs; Ultralytics' own augmentations
are always off.

---

## 1. Overview

```
run config (YAML)
   │  config.load_run_config: validate sections, resolve paths, forbid Ultralytics aug keys
   ▼
FrameRecords  ── formats.py: one loader per on-disk layout (IR_label.json → pixel box or None)
   │
   ▼  sampling.py: stride_fraction per split (seeded)
train / val records            test records = frozen configs/test_set.csv (never resampled)
   │                                   │
   │  manifests/*.csv + *.txt, data.yaml (channels: 1)
   ▼
build_albumentations(augmentation:, train_records)  ── checked on a real frame before training
   │
   ▼
RecordDetectionTrainer (Ultralytics DetectionTrainer)
   │  RecordYOLODataset: labels from records, transforms = AlbuStep → LetterBox → Format
   ▼
training loop (Ultralytics: loss, optimizer, LR schedule, EMA, val each epoch, best.pt/last.pt)
   │
   ▼
evaluate_test: best.pt on the frozen test set → test_metrics.json
   │
   ▼  (optional, run.robustness_suite)
evaluate_robustness: same frames, fixed corruptions → robustness_metrics.json
```

---

## 2. Stages in detail

### 2.1 Config loading (`src/config.py: load_run_config`)

- Top-level sections: `run`, `datasets`, `sampling`, `model`, `train`, `augmentation`. Unknown
  sections raise a `ConfigError`.
- Defaults are filled in (`run.seed` 42, `deterministic` true, `checkpoint_every_n_epochs` -1, ...).
- `train:` must not contain Ultralytics augmentation keys (`mosaic`, `fliplr`, `hsv_*`, ...) nor keys
  that other sections set (`imgsz`, `seed`, `model`, `data`, ...).
- `augmentation:` is validated structurally (sections, `order`, `p` in [0, 1], groups not nested).

### 2.2 Frames (`data_handler/formats.py`, `sources.py`, `sampling.py`)

- A **format loader** reads one split folder of one dataset and returns `FrameRecord`s: image path,
  pixel box `(x, y, w, h)` or `None`, image size, dataset, sequence, frame index.
- The same split of all enabled datasets is concatenated (train = every `train/`, ...). A missing split
  folder is skipped with a warning; if nothing is left the run stops (`NoDataError`).
- The **sampler** reduces the frames. The seed is `run.seed + split index`, so train and val get
  independent but reproducible draws.
- The **test set** is not sampled at training time: it is read from the frozen file `run.test_set`
  (made once with `--freeze-test`), matched by dataset + sequence + frame index, and its sha256 goes
  into `test_metrics.json`. This is what makes runs comparable.

### 2.3 Run folder snapshots (`training/run.py`)

`weights/<YYYYMMDD-HHMMSS>_<config name>/` receives `config.yaml`, `config.resolved.yaml` (incl. the
final Ultralytics overrides), `augmentation.txt`, `git.txt`, `env.txt`, `manifests/`, `data.yaml`
and `run.log` *before* training starts, so a crashed run is still documented.

### 2.4 Augmentation pipeline (`data_handler/augmentation.py`)

- Sections are walked in `augmentation.order` (default `sota → default → edge_cases → ir`: first the
  scene is built (copy-paste), then generic changes, then the camera effects, as in the physical chain).
- Each enabled entry becomes one Albumentations transform; each enabled `one_of` group becomes an
  `A.OneOf`. Everything is put into one `A.Compose` with YOLO-format boxes.
- Before training every enabled transform is run once with p = 1 on a real training frame
  (`check_transforms`), so a wrong parameter fails now and not inside a DataLoader worker hours later.
- ACB and PGDAA receive the **full** train records (copy sources, priors), also in a dry run.

### 2.5 Dataset and transforms (`data_handler/yolo_dataset.py`)

`RecordYOLODataset` subclasses Ultralytics' `YOLODataset`:

- `get_img_files` / `get_labels` come from the records, so no label `.txt` or `.cache` files exist.
- Images are read as 1 channel (`data.yaml: channels: 1`).
- `build_transforms` replaces Ultralytics' whole augmentation stack:

  | mode  | steps                                              |
  |-------|----------------------------------------------------|
  | train | `AlbuStep(Compose)` → `LetterBox(imgsz)` → `Format` |
  | val   | (`EvalAlbuStep` for robustness tests) → `LetterBox` → `Format` |

**Why `AlbuStep` exists.** Ultralytics passes a `labels` dict between transform steps
(`img` as H×W×1, boxes inside an `Instances` object in pixel xyxy, `cls` as N×1). Albumentations
expects `image=`, `bboxes=` (here normalised YOLO xywh) and `class_labels=`. `AlbuStep` is the adapter:

1. drops the channel axis (all our augmentations are defined on H×W uint8),
2. converts the boxes to normalised xywh and calls the Compose,
3. passes `frame_key` = `<run seed>|<dataset>/<split>/<seq>/<frame>` (ACB `fixed: true` uses it),
4. writes image, boxes and classes back, **including boxes that did not exist before** (ACB/PGDAA add
   pasted targets; PGDAA replaces the whole sample),
5. gives each DataLoader worker its own Compose seed.

Ultralytics' built-in `Albumentations` step cannot do this: it is only constructed inside its
mosaic/affine stack (which we switch off), it tracks boxes by their original index and therefore
cannot return added boxes, it passes H×W×1 images, and it has no `frame_key`. So the adapter is
needed; it is about 30 lines.

### 2.6 Training (`training/trainer.py`, Ultralytics)

`RecordDetectionTrainer` only overrides `build_dataset` (records instead of label folders) and
`save_model` (1-based `epoch<N>.pt` snapshots). Everything else is standard Ultralytics:

- **Preprocessing**: uint8 → float / 255. No mean/std normalisation.
- **Model**: `model.weights` (`*.pt` pretrained, `*.yaml` from scratch). The pretrained first conv is
  summed over RGB to 1 channel.
- **Loss** (YOLOv8, template default `yolov8m`): one anchor-free head, `reg_max: 16`. Loss =
  `box · CIoU-loss + cls · BCE + dfl · DFL` (Distribution Focal Loss: every box side is predicted as a
  distribution over 16 bins). Positive samples come from the Task-Aligned Assigner (TOOD, top 10);
  boxes smaller than the stride are enlarged for candidate selection (small-target-aware assignment).
- **Inference**: NMS with Ultralytics' val defaults (IoU 0.7, conf 0.001, max_det 300), for the val
  split and the test evaluation alike; no code sets them.
- **Optimizer / LR**: fixed SGD with Nesterov momentum; `lr0`, `lrf`, `momentum`, `weight_decay`,
  `warmup_*`, `cos_lr`, `nbs` (see 3.4). The loss and the optimizer are constants of the thesis, the same
  in every run.
- **Validation** after every epoch on the val split; `best.pt` = highest fitness (val mAP50-95).
- **EMA** of the weights is what is saved and validated.
- **Early stopping** after `patience` epochs without improvement.

### 2.7 Evaluation (`training/evaluate.py`)

- **Test**: `best.pt`, one inference pass over the frozen test set. Per-image matching statistics are
  kept, then metrics are computed per group: all frames, per dataset, per target size
  (`sqrt(w·h)` ≤10 / 10–30 / 30–50 / >50 px), and false alarms (conf ≥ 0.25) on frames without a target.
- **Robustness** (optional): for each test in the suite the same frames are corrupted before the
  letterbox (`EvalAlbuStep`), seeded per frame from crc32(test name + frame id). Every model sees the
  identical corrupted frames. Output: per test the groups and `delta = test − clean`.

---

## 3. Parameters and their influence

### 3.1 `run`

| key | effect | influence |
|---|---|---|
| `seed` | seeds Python/NumPy/torch, frame sampling, Ultralytics, ACB `fixed` | different seed = different train/val sample, init of new layers, augmentation draws. Use 2–3 seeds per experiment to measure run-to-run variance before calling a difference real. |
| `deterministic` | deterministic cuDNN kernels | `true`: repeatable, a bit slower. Keep `true` for the thesis. |
| `output_root` | parent of the run folders | — |
| `checkpoint_every_n_epochs` | extra `epoch<N>.pt` | disk space only. |
| `test_after_training` | evaluate `best.pt` on the frozen test set | needed for `test_metrics.json` and robustness. |
| `test_set` | frozen test frames | must be the same file for all compared runs. |
| `robustness_suite` | corruption suite after the test | must be the same file for all compared runs. |

### 3.2 `datasets`, `sampling`

| key | effect | influence |
|---|---|---|
| `datasets[].enabled` | include a dataset | changes the data distribution: only compare runs with the same set. |
| `sampling.<split>.stride` | keep every n-th frame per sequence | neighbouring frames are near-duplicates; a larger stride removes redundancy at almost no information loss and speeds up epochs. Too large removes rare views. |
| `sampling.<split>.fraction` | random share after the stride | smaller = faster, less data; a low-data regime makes augmentation effects larger. |
| `sampling.test` | only for `--freeze-test` | — |

### 3.3 `model`

| key | effect | influence |
|---|---|---|
| `weights` | `yolov8m.pt` (pretrained, template default) / `yolov8m.yaml` (scratch) | pretrained converges faster and usually higher; from scratch shows augmentation effects more strongly but needs far more epochs. n/s/m/l/x trade speed for capacity. |
| `imgsz` | letterbox size | frames are 640×512 and `scaleup: false`, so 640 = native resolution. A smaller size shrinks tiny drones below the stride (8 px for P3): recall on ≤10 px targets drops. Larger than 640 does not upscale (scaleup off) and only adds padding. |

### 3.4 `train` (passed to Ultralytics)

| key | effect | influence |
|---|---|---|
| `epochs` | training length | the LR schedule is stretched over it, so changing it changes the whole schedule, not only the end. |
| `batch` | images per step, fixed int ≥ 1 | AutoBatch (`-1`, fractions) is rejected because it depends on the GPU. Gradients are accumulated to `nbs` (64) images, so the effective batch is ≥ 64 either way. |
| `device` | `auto` → GPU 0 if CUDA, else CPU | no effect on results apart from GPU nondeterminism. |
| `amp` | mixed precision | faster, tiny numerical differences. |
| `workers` | DataLoader processes | speed only (augmentation runs here, so heavy pipelines need more). |
| `cache` | keep images in RAM/disk | speed only. |
| `optimizer` | fixed: `SGD` (Nesterov) in the template | `auto` is rejected: it **ignores `lr0` and `momentum`** and picks MuSGD (lr 0.01, momentum 0.9) if `ceil(N_train / 64) · epochs > 10 000`, else AdamW (lr 0.002), so the optimizer would depend on dataset size and epochs. SGD with lr0 0.01 / momentum 0.937 / wd 5e-4 is the YOLO standard (YOLOv5 hyperparameter evolution on COCO). |
| `lr0` | initial LR (after warmup) | too high: unstable, too low: slow. SGD ~0.01, AdamW ~0.001. |
| `lrf` | final LR = `lr0 · lrf` | lower = more fine convergence at the end. |
| `cos_lr` | cosine instead of linear decay | small effect; keep fixed. |
| `momentum` | SGD momentum / Adam β1 | standard 0.937 (SGD). |
| `weight_decay` | L2 regularisation (scaled by batch/nbs) | higher = stronger regularisation; interacts with augmentation (both regularise). |
| `warmup_epochs` | linear LR/momentum warmup | protects pretrained weights in the first epochs. |
| `patience` | early stopping | stops runs at different epochs; fine, since `best.pt` is used. |
| `box`, `cls`, `dfl` (7.5 / 0.5 / 1.5, pinned in the template) | loss weights | Ultralytics defaults, kept fixed for every run. Higher `box` favours localisation (IoU), higher `cls` favours confidence calibration / fewer false alarms. |

### 3.5 `augmentation`

General:

| key | effect |
|---|---|
| `order` | order of the sections. Copy-paste before IR effects means pasted targets also get the camera noise (physically correct). |
| `bbox.min_visibility` | a box that keeps less than this fraction after a spatial transform (crop, affine) is dropped; too low keeps boxes around invisible remnants, too high drops partly visible drones. |
| `bbox.clip` | clip boxes to the image. |
| `<section>.enabled`, entry `enabled` | switch on/off. A disabled entry costs nothing. |
| entry `p` | probability per image. With several entries, the share of images that get at least one of them is 1 − Π(1 − p_i). |
| `one_of.p` | probability that exactly one member runs; member `p` = relative weight. |

**sota.ACB** (Tong et al. 2024): copies small training targets with context, RandAugments the patch,
blends it in.

| param | influence |
|---|---|
| `p` | share of images that get pastes (paper: whole set enriched → 1.0). |
| `max_area_ratio` | only boxes below this share of the frame are copy sources (0.15 % ≈ 22×22 px on 640×512). |
| `num_targets` | pastes per image; more = more positives per image, more crowded scenes. |
| `num_ops`, `magnitude` | RandAugment N and M; the "auto" part = grid search over them, one run per point. High M makes small targets vanish or saturate. |
| `ops` | allowed RandAugment operations. |
| `context`, `min_context_px` | how much surrounding is copied (fraction of box side, at least N px). More context = more realistic halo but a more visible patch rectangle. |
| `fusion` | `paper` (Eq. 6), `background` (variant), `none` (hard copy). |
| `fixed` | `true`: same pastes per frame every epoch (enriched dataset); `false`: new pastes each epoch (more variety). |

**sota.PGDAA** (Wang et al. 2022): with probability p the sample is replaced by a synthetic image
(target-free train frame + library targets). Needs the library (section 4).

| param | influence |
|---|---|
| `p` | share of synthetic samples; paper's synthesis ratio r ↔ p = r/(1+r). |
| `num_targets` | targets per synthetic image. |
| `subfigure_split`, `crop_scale` | random crop of the background resized to the frame (zooms the background, more variety); off = ablation. |
| `max_area_ratio`, `area_jitter` | prior A: target box size is drawn from the real small-box sizes ×U(1±jitter). |
| `scr_perception`, `scr_percentiles`, `d` | prior S: targets that would be too bright/faint at the chosen spot are shifted to a realistic SCR (signal-to-clutter ratio) from the library's 20–80 % range, measured in a ring of radius d. |
| `gaussian_sigma` | soft edge of the paste (0 = hard mask). |
| `color_jitter` | brightness/contrast jitter after the SCR shift. |
| `target_ops` | flips/affine/elastic/grid/piecewise-affine on the cutout. |

**default**: generic Albumentations transforms (`HorizontalFlip`, `Affine`, ...; no VerticalFlip,
GaussNoise, GaussianBlur: sky-above-ground prior, and noise/blur are modelled in `ir`) and the grey-value
operations `histogram_shift` (level: `Y + δ`, δ ~ U(±`delta_limit`)) and `histogram_compression`
(gain around the median, γ ~ U(`gamma_min`, `gamma_max`), γ < 1 = less contrast). Their parameters are
the Albumentations ones.

**edge_cases**: difficult detection cases.

| name | params | influence |
|---|---|---|
| `zoom_out` | `max_ratio`, `fill` | SSD zoom-out (Liu et al. 2016): the frame is placed at a random spot on a canvas up to `max_ratio`× its side (filled with the mean grey value) and resized back, so every target shrinks by 1/r. More tiny targets; too high makes small drones vanish (SSD: 4, template: 2). |
| `occlusion` | `num_holes_range`, `hole_height_range`, `hole_width_range`, `fill` | object-aware Random Erasing (Zhong et al. 2020) via `ConstrainedCoarseDropout`: holes inside every box, sized relative to the box. Larger holes = harder occlusion; a box with less than `bbox.min_visibility` visible is dropped. |

**ir**: IR camera effects in physical order. Every parameter is a single value (fixed), a range `[min, max]`
(drawn uniformly per image by `IRTransform`) or a list of texts (one chosen per image, e.g. `mode: [column, row]`).
Both limits are checked when the pipeline is built.

| name | params | influence |
|---|---|---|
| `optical_blur` | `sigma_0`, `rho ≈ 1` | defocus; spreads a tiny target, lowers its peak contrast. |
| `motion_blur` | `sigma_0`, `rho < 1`, `theta` | smear along `theta`. |
| `fpn` | `sigma_gain`, `sigma_offset`, `mode` | fixed-pattern noise (gain/offset per pixel/column/row). |
| `stripe_noise` | `sigma_offset` | column offsets. |
| `netd` | `sigma` (relative to [0, 1]) | temporal noise; higher = cheaper camera, lower SCR. |
| `salt_and_pepper` | `p`, `q` | dead/hot pixels; creates point-like false targets. |

---

## 4. Target library (`data_handler/target_library.py`, `python src/main.py -l`)

PGDA pastes **real targets cut out by their pixel mask**. Our datasets only have boxes, so the library
builds pseudo masks from local contrast and stores the cutouts once, offline.

### 4.1 Steps

1. **Load** the train split of every dataset in `LibraryConfig.datasets` (only train, because the
   library feeds a training augmentation; no test leakage).
2. **Select candidates** (`select_candidates`), with a funnel count after each filter:
   - frames with a target;
   - optional tag filter (`require_tags`, `exclude_tags`; Anti-UAV410 only);
   - size class `TS` in `target_size_classes`;
   - box not touching the image border and its window (box ± `ring_radius`) below the HUD band (`hud_rows`);
   - thinning per sequence: every `frame_stride`-th frame, then at most `max_frames_per_sequence` evenly spaced.
3. **Local contrast** (`local_contrast`): background ring = (box ± `ring_radius`) minus (box ± `ring_gap`), HUD rows
   excluded. μ_b, σ_b (≥ `min_background_std`) of the ring; polarity = bright or dark, whichever extreme in
   the box is further from μ_b; peak SCR = |extreme − μ_b| / σ_b. Rejected if peak SCR < `min_scr`.
4. **Pseudo mask** (`segment_target`):
   - signed contrast `s = polarity · (I − μ_b)`; threshold = max(`threshold_std_factor` · σ_b, `threshold_peak_fraction` · peak);
   - only pixels inside box ± `box_tolerance`;
   - 3×3 closing, connected components; keep the blob with the peak pixel; blobs ≥
     `min_blob_fraction` × that blob count as a second part → rejected (`split_mask`), smaller ones
     are dropped; holes filled;
   - quality checks: ≥ `min_mask_pixels` pixels, fill = mask px / box area within `mask_fill_range`.
5. **Cutout**: union of box and mask box + `cutout_padding`; pixels outside the mask = 0, mask = alpha channel
   (grey+alpha PNG). Statistics per target (PGDA Eq. 1/2 with the pseudo mask): μ_t, peak, SCR,
   area ratio, saturated.
6. **Write** `targets/*.png`, `library.csv` (one row per target) and `build_info.json` (config,
   funnel, rejection reasons, counts).

### 4.2 How PGDAA uses it

- **T**: all *bright* cutouts (PGDA assumes the target is warmer than its background).
- **S**: the `scr` column between `scr_percentiles` → target SCR range for SCR perception.
- **A** and **B_O** do not come from the library but from the run's train records (small box area
  ratios, and frames without a target).

So the library changes what PGDAA can paste (shapes, intensities) and the SCR range it aims for. A
rebuilt library changes PGDAA runs; keep it fixed while comparing (its `build_info.json` documents it).

### 4.3 `LibraryConfig` parameters

| param | default | influence |
|---|---|---|
| `datasets` | all | sources of target shapes. |
| `split` | `train` | keep train (no test leakage). |
| `require_tags`, `exclude_tags` | off | restrict to "clean" frames (Anti-UAV410 only, 47/200 sequences tagged). Stricter = fewer but cleaner targets, less diversity. |
| `target_size_classes` | 0–3 | which TS classes are cut out. Large targets are scaled down by PGDAA anyway. |
| `hud_rows` | 96 | excludes the text overlay band at the top. |
| `frame_stride`, `max_frames_per_sequence` | 10, 100 | fewer near-duplicates; lower stride/higher max = larger library but less diverse per sample, and long sequences dominate. |
| `ring_radius`, `ring_gap` | 20, 2 | ring for μ_b/σ_b (`ring_radius` = PGDA's SCR neighbourhood); `ring_gap` keeps the target's halo out of the background statistics. |
| `min_background_std` | 1.0 | avoids huge SCR on perfectly flat sky. |
| `min_scr` | 5.0 | rejects targets too faint to segment; higher = cleaner masks, but the library loses the dimmest (hardest) targets and S shifts upward. |
| `threshold_std_factor`, `threshold_peak_fraction` | 3.0, 0.2 | mask threshold; higher = tighter masks (core only, thin parts like rotor arms cut off), lower = masks bleed into the background. |
| `box_tolerance` | 2 | how far the mask may leave the annotated box. |
| `min_blob_fraction` | 0.25 | when a second blob counts as part of the target (→ reject) vs. noise (→ drop). |
| `min_mask_pixels` | 4 | minimum target size in pixels. |
| `mask_fill_range` | (0.05, 0.9) | rejects masks that are almost empty (segmentation failed) or fill the whole box (background leaked in). |
| `cutout_padding` | 2 | border around the cutout (alpha 0 there). |

The default config is used by `main.py -l`; `notebooks/05_target_library.ipynb` builds it with a
custom config and analyses rejections and the SCR/size distributions.
