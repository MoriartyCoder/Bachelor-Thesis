"""Target library for PGDA(A): masked target cutouts from the train split of all datasets.

Builds the library. Reading it and pasting cutouts (used by the augmentation) is in
augmentations/sota.py (`load_library`, `read_cutout`, `gaussian_paste`).

Wang, Li, Huang, Wu, Jie, Tao: "Prior-Guided Data Augmentation for Infrared Small Target
Detection", IEEE JSTARS 15 (2022), Sec. III.

PGDA crops *every* training target by its pixel mask (the set T), pastes it with a
Gaussian-weighted mask ("Gaussian paste") and adjusts its intensity to the training SCR
distribution ("SCR perception"). Our datasets only have boxes, so this module builds the set T
from pseudo masks. To stay close to "every training target", the default uses all datasets in
``datasets`` and no tag filter; only targets whose pseudo mask fails are missing (mostly the faintest):

1. Candidates: frames with a target. Optionally (``require_tags`` / ``exclude_tags``) only frames
   whose Anti-UAV410 tags in ``IR_label.json`` are not set (CST-AntiUAV has no tags). Frames near the
   HUD band or touching the image border are left out, and each sequence is thinned
   (every ``frame_stride``-th frame, at most ``max_frames_per_sequence``) because neighbouring frames
   are near-duplicates.
2. Pseudo mask: inside the box, the target is separated from its local background by a contrast
   threshold. The background is the ring (box +- ring_radius) minus (box +- ring_gap), with
   ring_radius = 20 as PGDA's SCR neighbourhood. The polarity (bright/dark
   target) comes from the stronger extreme in the box.
   Small specks are dropped; if the mask still consists of several blobs, the target is rejected
   (``split_mask``), so every cutout is one connected piece.
3. Cutout: the target pixels are kept and everything else is 0 (black). The mask is the alpha
   channel, so the background is also transparent ("LA" PNG).

Tags in ``IR_label.json`` (per frame; only 47 of the 200 train sequences have them, the older
``2019092*`` recordings have empty lists). The official README names the attributes; the key
mapping below is confirmed for these:
    OC = occlusion, FM = fast motion, SV = scale variation, DBC = dynamic background clutter,
    TS = target size class 0..3 (measured edges on sqrt(w*h): <=10, <=30, <=50, >50 px).
Not documented: LR (always 0 in our copy), VE, IC. The README's thermal crossover is "TC",
which is not a key here. Measured (notebook 05): VE is set on every frame without a target, so it
is in effect out-of-view; IC frames have the lowest local contrast of all tags (median peak SCR ~3),
which fits thermal crossover. The default uses no tag filter (PGDA uses every target); the
first proof of concept excluded every tag (``require_tags=True, exclude_tags=TAG_KEYS``).

Library layout (``config.LIBRARY_DIR``)::

    library.csv        one row per target (see LIBRARY_COLUMNS)
    build_info.json    LibraryConfig, filter funnel, segmentation results, timestamp
    targets/<dataset>__<seq>__<frame:06d>.png

Only the train split is used, because the library feeds a training augmentation.
"""
from __future__ import annotations

import json
import math
import shutil
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from augmentations.sota import CSV_FILE, load_library
from config import LIBRARY_DIR, DatasetName
from data_handler.formats import FrameRecord
from data_handler.sources import NoDataError, load_dataset_split
from log_setup import get_logger

logger = get_logger(__name__)

TAG_KEYS = ("LR", "VE", "OC", "FM", "SV", "IC", "DBC")
SIZE_KEY = "TS"
SIZE_EDGES = (10.0, 30.0, 50.0)  # sqrt(w*h) in px; reproduces TS on all tagged train frames
SIZE_CLASSES = {0: "<=10 px", 1: "10-30 px", 2: "30-50 px", 3: ">50 px"}
TAG_NAMES = {
    "LR": "undokumentiert (immer 0)", 
    "VE": "undokumentiert, gemessen: Ziel nicht sichtbar", 
    "OC": "Okklusion",
    "FM": "schnelle Bewegung", 
    "SV": "Skalenänderung", 
    "IC": "undokumentiert, gemessen: geringer Kontrast",
    "DBC": "dynamischer Hintergrund-Clutter",
}

INFO_FILE = "build_info.json"
TARGETS_DIR = "targets"

LIBRARY_COLUMNS = [
    "id", "file", "dataset", "split", "seq", "frame_idx", "src_img", "img_w", "img_h",
    "src_x", "src_y", "src_w", "src_h",          # annotated box in the source frame
    "cut_x", "cut_y", "cut_w", "cut_h",          # cutout position/size in the source frame
    "box_x", "box_y", "box_w", "box_h",          # annotated box in cutout coordinates
    "mask_x", "mask_y", "mask_w", "mask_h",      # tight mask box in cutout coordinates
    "target_size_class", "polarity", "background_mean", "background_std", "target_mean", "peak", "scr",
    "scr_peak", "threshold",
    "mask_px", "fill", "area_ratio", "saturated", *TAG_KEYS,
]


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class LibraryConfig:
    """All settings of the library build. Written to build_info.json, so every library records how it was made."""

    # Which data the targets are taken from
    datasets: tuple[DatasetName, ...] = tuple(DatasetName)  # datasets whose targets are used (default: all known)
    split: str = "train"                    # split the targets come from (only train: the library feeds a training augmentation)

    # Candidate selection (select_candidates)
    require_tags: bool = False              # True: only frames from tagged sequences (only Anti-UAV410 has tags)
    exclude_tags: tuple[str, ...] = ()      # a frame with any of these tags set is dropped (e.g. TAG_KEYS)
    target_size_classes: tuple[int, ...] = (0, 1, 2, 3)  # target size classes (TS) that are kept, see SIZE_CLASSES
    hud_rows: int = 96                      # height of the HUD band at the top; the ring around the box must start below it
    frame_stride: int = 20                  # per sequence keep only every n-th of the remaining frames ...
    max_frames_per_sequence: int = 100      # ... and of those at most this many, evenly spread over the sequence

    # Local contrast (local_contrast; the neighbourhood of PGDA Eq. 2)
    ring_radius: int = 20                   # the background ring reaches this many px out from the box
    ring_gap: int = 2                       # px directly around the box left out of the ring (blurred edge of the target)
    min_background_std: float = 1.0         # lower bound for the background std (a flat sky would give a huge SCR)
    min_scr: float = 5.0                    # targets with a peak SCR below this are rejected (too faint to segment)

    # Pseudo mask (segment_target)
    threshold_std_factor: float = 3.0       # mask threshold >= this many background stds above the background ...
    threshold_peak_fraction: float = 0.2    # ... and >= this fraction of the strongest target contrast
                                            # (0.3 cut off thin rotor arms)
    box_tolerance: int = 2                  # the mask may reach this many px outside the annotated box
    min_blob_fraction: float = 0.25         # a blob with at least this fraction of the main blob's area counts as a
                                            # second part of the target (-> rejected as split_mask); smaller blobs are dropped
    min_mask_pixels: int = 4                # masks with fewer pixels are rejected
    mask_fill_range: tuple[float, float] = (0.05, 0.9)  # allowed range of mask pixels / box area
    cutout_padding: int = 2                 # px of border added around the cutout

    def __post_init__(self) -> None:
        """Turn the values into their stored types and check them, so a wrong setting fails before the build."""
        # Accept a single dataset as well as a list, and store DatasetName members
        if isinstance(self.datasets, (str, DatasetName)):
            self.datasets = (self.datasets,)
        self.datasets = tuple(DatasetName(dataset) for dataset in self.datasets)
        if not self.datasets:
            raise ValueError("datasets is empty")

        # Lists from YAML/JSON become tuples (the dataclass stays comparable and printable)
        self.exclude_tags = tuple(self.exclude_tags)
        self.target_size_classes = tuple(int(size_class_id) for size_class_id in self.target_size_classes)
        self.mask_fill_range = tuple(float(value) for value in self.mask_fill_range)

        # Range checks
        unknown_tags = set(self.exclude_tags) - set(TAG_KEYS)
        if unknown_tags:
            raise ValueError(f"Unknown tags {sorted(unknown_tags)}. Known: {TAG_KEYS}")

        if not set(self.target_size_classes) <= set(SIZE_CLASSES):
            raise ValueError(f"target_size_classes must be a subset of {sorted(SIZE_CLASSES)}")

        if self.frame_stride < 1 or self.max_frames_per_sequence < 1:
            raise ValueError("frame_stride and max_frames_per_sequence must be >= 1")

        if not 0 <= self.ring_gap < self.ring_radius:
            raise ValueError("need 0 <= ring_gap < ring_radius")

        if not 0.0 <= self.threshold_peak_fraction < 1.0:
            raise ValueError("threshold_peak_fraction must be in [0, 1)")

        lowest_fill, highest_fill = self.mask_fill_range
        if not 0.0 <= lowest_fill < highest_fill:
            raise ValueError("mask_fill_range must be (lowest, highest) with 0 <= lowest < highest")

    def to_dict(self) -> dict:
        """Settings as a JSON-ready dict (datasets as their folder names)."""
        settings = asdict(self)
        settings["datasets"] = [dataset.value for dataset in self.datasets]
        return settings


# ---------------------------------------------------------------------------
# Tags and candidate selection
# ---------------------------------------------------------------------------
def size_class(w, h):
    """TS class from the box size (scalar or arrays), with the edges measured on Anti-UAV410."""
    return np.digitize(np.sqrt(np.asarray(w, dtype=float) * np.asarray(h, dtype=float)), SIZE_EDGES, right=True)


def load_frame_tags(split_dir: Path) -> dict[str, dict[str, list[int]] | None]:
    """Per sequence the tag lists (TAG_KEYS + TS), or None if the sequence is untagged.

    List index i belongs to frame_idx i (same order as the boxes).
    """
    split_dir = Path(split_dir)
    out: dict[str, dict[str, list[int]] | None] = {}
    keys = (*TAG_KEYS, SIZE_KEY)
    for seq_dir in sorted(p for p in split_dir.iterdir() if p.is_dir()):
        label_file = seq_dir / "IR_label.json"
        if not label_file.exists():
            continue

        with open(label_file, encoding="utf-8") as f:
            ann = json.load(f)

        n = len(ann.get("exist") or ann.get("gt_rect") or ann.get("gt") or [])
        tags = {k: list(ann.get(k) or []) for k in keys}
        if n and all(len(tags[k]) == n for k in keys):
            out[seq_dir.name] = tags
        else:
            if any(tags[k] for k in keys):
                logger.warning(f"{seq_dir.name}: tag lists incomplete ({ {k: len(v) for k, v in tags.items()} } "
                               f"for {n} frames), treated as untagged.")
            out[seq_dir.name] = None
    n_tagged = sum(v is not None for v in out.values())
    logger.debug(f"{split_dir}: {n_tagged}/{len(out)} sequences tagged")
    return out


def tag_table(tags: dict[str, dict[str, list[int]] | None]) -> pd.DataFrame:
    """One row per frame of every tagged sequence: seq, frame_idx, TAG_KEYS..., TS."""
    parts = [pd.DataFrame({"seq": seq, "frame_idx": np.arange(len(t[SIZE_KEY])), **t})
             for seq, t in tags.items() if t is not None]
    if not parts:
        return pd.DataFrame(columns=["seq", "frame_idx", *TAG_KEYS, SIZE_KEY])
    return pd.concat(parts, ignore_index=True)


@dataclass(slots=True)
class Candidate:
    """A frame whose target passed the candidate filters and will be segmented for the library."""

    record: FrameRecord                     # the frame (image path, target box, dataset, sequence, frame number)
    target_size_class: int                  # size class 0..3 of the target (TS tag, or computed from the box)
    tags: dict[str, int] | None             # Anti-UAV410 attribute tags of the frame (TAG_KEYS -> 0/1);
                                            # None if the sequence has no tags


def _evenly_spaced_indices(list_length: int, number_to_pick: int) -> np.ndarray:
    """Up to `number_to_pick` indices spread evenly over a list of `list_length` (first and last included).

    Example: (10, 3) -> [0, 4, 9]. If the list is shorter than `number_to_pick`, every index is returned.
    """
    return np.unique(np.linspace(0, list_length - 1, min(number_to_pick, list_length)).round().astype(int))


def _clear_of_hud_and_border(record: FrameRecord, config: LibraryConfig) -> bool:
    """True if the target box keeps at least 1 px distance to every image border and the background ring
    above it (box top - ring_radius) starts below the HUD band, so the contrast measurement sees only sky."""
    box_x, box_y, box_width, box_height = record.bbox
    away_from_border = (box_x >= 1 and box_y >= 1
                        and box_x + box_width <= record.img_w - 1 and box_y + box_height <= record.img_h - 1)
    below_hud = box_y - config.ring_radius >= config.hud_rows
    return away_from_border and below_hud


def select_candidates(records: list[FrameRecord], tags: dict[str, dict[str, list[int]] | None],
                      config: LibraryConfig) -> tuple[list[Candidate], dict[str, int]]:
    """Choose the frames of one dataset split whose target is cut out for the library.

    The frames pass a chain of filters, in this order:
      1. the frame has an annotated target box;
      2. only with ``config.require_tags``: the sequence has Anti-UAV410 tags;
      3. none of the tags in ``LibraryConfig.exclude_tags`` is set for the frame;
      4. the target size class (TS tag, or computed from the box) is in ``LibraryConfig.target_size_classes``;
      5. the box does not touch the image border and its background ring lies below the HUD band;
      6. thinning per sequence: every ``frame_stride``-th remaining frame, and of those at most
         ``max_frames_per_sequence``, evenly spread (neighbouring frames are near-duplicates, and every
         sequence should contribute a similar number of targets).

    Args:
        records: all frames of one dataset split.
        tags: per sequence name the tag lists from `load_frame_tags` (None = sequence has no tags).
        config: library settings.

    Returns:
        The selected candidates (sorted by sequence, then frame), and the "funnel": filter step name ->
        number of frames still left after that step. The funnel is logged and written to build_info.json.
    """
    funnel: dict[str, int] = {"frames": len(records)}

    # Filter 1: keep only frames with a target and attach the frame's tags. A sequence whose tag lists
    # are shorter than the sequence is treated as untagged for the frames past the end.
    frames_and_tags = []
    for record in records:
        if record.bbox is None:
            continue

        sequence_tags = tags.get(record.seq)
        if sequence_tags is not None and record.frame_idx >= len(sequence_tags[SIZE_KEY]):
            sequence_tags = None

        if sequence_tags is None:
            frame_tags = None
        else:
            frame_tags = {tag_name: int(sequence_tags[tag_name][record.frame_idx])
                          for tag_name in (*TAG_KEYS, SIZE_KEY)}
        frames_and_tags.append((record, frame_tags))
    funnel["with_target"] = len(frames_and_tags)

    # Filter 2 (optional): drop the frames of sequences without tags
    if config.require_tags:
        frames_and_tags = [(record, frame_tags) for record, frame_tags in frames_and_tags if frame_tags is not None]
        funnel["tagged_sequence"] = len(frames_and_tags)

    # Filter 3: drop frames where one of the excluded tags is set (untagged frames are kept)
    frames_and_tags = [(record, frame_tags) for record, frame_tags in frames_and_tags
                       if frame_tags is None or not any(frame_tags[tag_name] for tag_name in config.exclude_tags)]
    funnel["no_excluded_tag"] = len(frames_and_tags)

    # Filter 4: keep only the wanted target size classes. Tagged frames use their TS tag; untagged
    # frames get the class from the box size (same edges, see SIZE_EDGES)
    candidates_in_size_classes = []
    for record, frame_tags in frames_and_tags:
        if frame_tags is not None:
            target_size_class = frame_tags[SIZE_KEY]
        else:
            target_size_class = int(size_class(record.bbox[2], record.bbox[3]))

        if target_size_class in config.target_size_classes:
            attribute_tags = None if frame_tags is None else {tag_name: frame_tags[tag_name] for tag_name in TAG_KEYS}
            candidates_in_size_classes.append(Candidate(record, target_size_class, attribute_tags))
    funnel["size_class"] = len(candidates_in_size_classes)

    # Filter 5: drop targets at the image border or with the background ring in the HUD band
    clear_candidates = [candidate for candidate in candidates_in_size_classes
                        if _clear_of_hud_and_border(candidate.record, config)]
    funnel["clear_of_hud_and_border"] = len(clear_candidates)

    # Filter 6: thin out every sequence. Group by (dataset, sequence), sort by frame number, take every
    # frame_stride-th frame, then at most max_frames_per_sequence of them, evenly spread
    candidates_by_sequence: dict[tuple[str, str], list[Candidate]] = defaultdict(list)
    for candidate in clear_candidates:
        candidates_by_sequence[(candidate.record.dataset.value, candidate.record.seq)].append(candidate)

    selected = []
    for sequence_key in sorted(candidates_by_sequence):
        sequence_candidates = sorted(candidates_by_sequence[sequence_key],
                                     key=lambda candidate: candidate.record.frame_idx)
        strided_candidates = sequence_candidates[::config.frame_stride]
        picked_indices = _evenly_spaced_indices(len(strided_candidates), config.max_frames_per_sequence)
        selected.extend(strided_candidates[i] for i in picked_indices)
    funnel["thinned"] = len(selected)

    logger.info("Candidates: " + " -> ".join(f"{step} {count}" for step, count in funnel.items())
                + f" ({len(candidates_by_sequence)} sequences)")
    return selected, funnel


# ---------------------------------------------------------------------------
# Local contrast and pseudo mask
# ---------------------------------------------------------------------------
@dataclass(slots=True)
class Contrast:
    """How strongly a target stands out from the background ring around its box (result of `local_contrast`)."""

    background_mean: float          # mean grey value of the background ring
    background_std: float           # standard deviation of the ring's grey values (at least min_background_std)
    polarity: int                   # +1 = target brighter than the background, -1 = darker
    scr_peak: float                 # peak signal-to-clutter ratio: distance of the most extreme box pixel (in the
                                    # polarity direction) to background_mean, divided by background_std
    background_pixel_count: int     # number of ring pixels the statistics were computed from


def _box_to_pixel_corners(bbox, image_width: int, image_height: int) -> tuple[int, int, int, int] | None:
    """Box (x, y, width, height) in float px -> whole-pixel corners (left, top, right, bottom), right/bottom
    exclusive, enlarged to full pixels and cut at the image border. None if nothing of the box is left."""
    box_x, box_y, box_width, box_height = bbox
    left, top = max(math.floor(box_x), 0), max(math.floor(box_y), 0)
    right, bottom = min(math.ceil(box_x + box_width), image_width), min(math.ceil(box_y + box_height), image_height)
    return (left, top, right, bottom) if right > left and bottom > top else None


def local_contrast(image: np.ndarray, bbox, ring_radius: int = 20, ring_gap: int = 2,
                   min_background_std: float = 1.0, hud_rows: int = 0) -> Contrast | None:
    """Measure how strongly the target in `bbox` stands out from the background right around it.

    The background is a square ring around the box: the window (box +- ring_radius) without the inner
    part (box +- ring_gap). The gap leaves out the blurred edge of the target. Rows above `hud_rows` are
    left out of the ring because the HUD band is not background. The polarity is decided by which box
    pixel is further from the background mean: the brightest (bright target) or the darkest (dark target).
    Same measurement as `scr_extreme` in notebooks/06_measure.ipynb.

    Args:
        image: grayscale frame, shape (height, width).
        bbox: target box (x, y, width, height) in px.
        ring_radius, ring_gap, min_background_std, hud_rows: see LibraryConfig.

    Returns:
        Contrast, or None if the box is empty or fewer than 30 ring pixels remain.
    """
    image_height, image_width = image.shape[:2]

    # Box as whole-pixel corners inside the image
    pixel_box = _box_to_pixel_corners(bbox, image_width, image_height)
    if pixel_box is None:
        return None

    box_left, box_top, box_right, box_bottom = pixel_box

    # Window = box enlarged by ring_radius on every side, cut at the image border
    window_left, window_top = max(box_left - ring_radius, 0), max(box_top - ring_radius, 0)
    window_right = min(box_right + ring_radius, image_width)
    window_bottom = min(box_bottom + ring_radius, image_height)
    window = image[window_top:window_bottom, window_left:window_right].astype(np.float32)

    # Ring = whole window minus the box enlarged by ring_gap (indices relative to the window)
    ring = np.ones(window.shape, bool)
    ring[max(box_top - ring_gap, 0) - window_top:min(box_bottom + ring_gap, image_height) - window_top,
         max(box_left - ring_gap, 0) - window_left:min(box_right + ring_gap, image_width) - window_left] = False

    # Remove the rows of the HUD band from the ring
    if hud_rows > window_top:
        ring[:hud_rows - window_top, :] = False

    background_pixels = window[ring]
    if background_pixels.size < 30:
        return None

    # Background statistics; the std is kept >= min_background_std so a flat sky gives no huge SCR
    background_mean = float(background_pixels.mean())
    background_std = max(float(background_pixels.std()), min_background_std)

    # Contrast of the brightest and of the darkest box pixel; the larger one sets polarity and peak SCR
    box_pixels = image[box_top:box_bottom, box_left:box_right].astype(np.float32)
    bright_scr = (float(box_pixels.max()) - background_mean) / background_std
    dark_scr = (background_mean - float(box_pixels.min())) / background_std
    polarity = 1 if bright_scr >= dark_scr else -1

    return Contrast(background_mean, background_std, polarity, max(bright_scr, dark_scr), int(background_pixels.size))


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill holes in a boolean mask: every pixel that cannot be reached from outside the mask becomes True."""
    padded = np.pad(mask.astype(np.uint8), 1)
    cv2.floodFill(padded, None, (0, 0), 1)  # everything reachable from outside becomes 1
    return mask | (padded[1:-1, 1:-1] == 0)


@dataclass
class TargetCut:
    """Result of `segment_target` for one target. `ok` only if `reason == "ok"`. For a rejected target the
    fields are filled as far as the computation got (notebook 05 shows rejected targets with window and mask)."""

    reason: str                                         # "ok", or why the target was rejected
                                                        # (empty_box, no_background, low_scr, tiny_mask,
                                                        # fill_low, fill_high, split_mask)
    contrast: Contrast | None = None                    # background statistics and peak SCR from local_contrast
    context: np.ndarray | None = None                   # uint8 window (box +- ring_radius) around the target
    context_origin: tuple[int, int] = (0, 0)            # (x, y) of the window's top-left corner in the frame
    context_mask: np.ndarray | None = None              # bool target mask in window coordinates
    threshold: float = float("nan")                     # mask threshold on polarity * (grey value - background_mean)
    cutout_gray: np.ndarray | None = None               # uint8 cutout of the target, 0 outside the mask
    cutout_mask: np.ndarray | None = None               # bool target mask in cutout coordinates (alpha channel)
    cutout_origin: tuple[int, int] = (0, 0)             # (x, y) of the cutout's top-left corner in the frame
    box_in_cutout: tuple[float, float, float, float] | None = None   # annotated box (x, y, w, h) in cutout coords
    mask_box_in_cutout: tuple[int, int, int, int] | None = None      # tight box around the mask in cutout coords
    statistics: dict = field(default_factory=dict)      # mask_px, fill, target_mean, peak, scr, area_ratio, saturated
                                                        # (keys = library.csv columns)

    @property
    def ok(self) -> bool:
        """True if the target was accepted and has a cutout."""
        return self.reason == "ok"


def segment_target(image: np.ndarray, bbox, config: LibraryConfig) -> TargetCut:
    """Separate the target pixels from the background inside the annotated box and cut them out.

    The datasets only have boxes, so a pseudo mask is made from the local contrast:
      1. measure the background around the box (`local_contrast`); reject too faint targets;
      2. mark the pixels near the box whose contrast to the background is above a threshold;
      3. close small gaps, keep the blob with the strongest pixel (+ large neighbours), fill holes;
      4. reject masks that are too small, cover too little or too much of the box, or have several blobs;
      5. cut out box + mask, set everything outside the mask to 0;
      6. compute the target statistics PGDA needs (PGDA Eq. 1 and Eq. 2).

    Args:
        image: grayscale uint8 frame, shape (height, width).
        bbox: annotated box (x, y, width, height) in px.
        config: library settings.

    Returns:
        TargetCut with reason "ok", or with the reason of the rejection.
    """
    image_height, image_width = image.shape

    # Box as whole-pixel corners; an empty box cannot be segmented
    pixel_box = _box_to_pixel_corners(bbox, image_width, image_height)
    if pixel_box is None:
        return TargetCut("empty_box")

    box_left, box_top, box_right, box_bottom = pixel_box

    # Context window = box +- ring_radius (same window as local_contrast); kept in the result for the notebook
    window_left, window_top = max(box_left - config.ring_radius, 0), max(box_top - config.ring_radius, 0)
    window_right = min(box_right + config.ring_radius, image_width)
    window_bottom = min(box_bottom + config.ring_radius, image_height)
    window = image[window_top:window_bottom, window_left:window_right]
    cut = TargetCut("ok", context=window.copy(), context_origin=(window_left, window_top))

    # Step 1: background statistics and peak SCR; targets too faint to segment are rejected
    contrast = local_contrast(image, bbox, config.ring_radius, config.ring_gap, config.min_background_std,
                              config.hud_rows)
    if contrast is None:
        cut.reason = "no_background"
        return cut

    cut.contrast = contrast
    if contrast.scr_peak < config.min_scr:
        cut.reason = "low_scr"
        return cut

    # Step 2: signed contrast of every window pixel to the background mean. Multiplying by the polarity
    # makes target pixels positive for bright and dark targets alike.
    signed_contrast = contrast.polarity * (window.astype(np.float32) - contrast.background_mean)

    # Only pixels inside the box enlarged by box_tolerance may belong to the mask
    tolerance = config.box_tolerance
    allowed_area = np.zeros(window.shape, bool)
    allowed_area[max(box_top - tolerance, window_top) - window_top:min(box_bottom + tolerance, window_bottom) - window_top,
                 max(box_left - tolerance, window_left) - window_left:min(box_right + tolerance, window_right) - window_left] = True

    # Threshold = the larger of: threshold_std_factor background stds, and threshold_peak_fraction of the
    # strongest target contrast. Pixels above it are foreground.
    peak_contrast = contrast.scr_peak * contrast.background_std
    threshold = max(config.threshold_std_factor * contrast.background_std, config.threshold_peak_fraction * peak_contrast)
    cut.threshold = threshold
    foreground = (signed_contrast > threshold) & allowed_area

    # Step 3: close one-pixel gaps (3x3 closing) and split the foreground into connected blobs
    closed = cv2.morphologyEx(foreground.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8)).astype(bool)
    closed &= allowed_area
    blob_count, blob_labels, blob_statistics, _ = cv2.connectedComponentsWithStats(closed.astype(np.uint8),
                                                                                   connectivity=8)
    if blob_count <= 1:  # label 0 is the background, so no blob was found
        cut.context_mask = closed
        cut.reason = "tiny_mask"
        return cut

    # The main blob contains the pixel with the strongest contrast in the allowed area. If the
    # closing left that pixel outside every blob (label 0), the largest blob is used instead.
    allowed_contrast = np.where(allowed_area, signed_contrast, -np.inf)
    peak_row, peak_column = np.unravel_index(np.argmax(allowed_contrast), signed_contrast.shape)
    main_blob = blob_labels[peak_row, peak_column]
    blob_areas = blob_statistics[:, cv2.CC_STAT_AREA]
    if main_blob == 0:
        main_blob = 1 + int(np.argmax(blob_areas[1:]))

    # Keep the main blob and every blob with at least min_blob_fraction of its area (a second part of the
    # target, rejected below as split_mask); smaller blobs are noise and dropped. Then fill holes.
    kept_blobs = [label for label in range(1, blob_count)
                  if label == main_blob or blob_areas[label] >= config.min_blob_fraction * blob_areas[main_blob]]
    mask = _fill_holes(np.isin(blob_labels, kept_blobs))
    cut.context_mask = mask

    # Step 4: quality checks. fill = share of the annotated box area covered by the mask
    mask_pixel_count = int(mask.sum())
    fill = mask_pixel_count / max(bbox[2] * bbox[3], 1e-6)
    cut.statistics = {"mask_px": mask_pixel_count, "fill": fill}
    if mask_pixel_count < config.min_mask_pixels:
        cut.reason = "tiny_mask"
        return cut

    if fill < config.mask_fill_range[0]:  # almost empty: segmentation failed
        cut.reason = "fill_low"
        return cut

    if fill > config.mask_fill_range[1]:  # fills the whole box: background leaked into the mask
        cut.reason = "fill_high"
        return cut

    if len(kept_blobs) > 1:  # target split into several parts: a cutout must be one connected blob
        cut.reason = "split_mask"
        return cut

    # Step 5: cutout rectangle = union of the annotated box and the mask's bounding box, plus
    # cutout_padding on every side, cut at the image border (frame coordinates)
    mask_rows, mask_columns = np.nonzero(mask)
    mask_left, mask_top = mask_columns.min() + window_left, mask_rows.min() + window_top
    mask_right, mask_bottom = mask_columns.max() + 1 + window_left, mask_rows.max() + 1 + window_top
    cutout_left = max(min(box_left, mask_left) - config.cutout_padding, 0)
    cutout_top = max(min(box_top, mask_top) - config.cutout_padding, 0)
    cutout_right = min(max(box_right, mask_right) + config.cutout_padding, image_width)
    cutout_bottom = min(max(box_bottom, mask_bottom) + config.cutout_padding, image_height)

    # Move the mask from window to cutout coordinates via a mask of the whole frame
    frame_mask = np.zeros((image_height, image_width), bool)
    frame_mask[window_top:window_bottom, window_left:window_right] = mask
    cutout_mask = frame_mask[cutout_top:cutout_bottom, cutout_left:cutout_right]
    cutout_pixels = image[cutout_top:cutout_bottom, cutout_left:cutout_right]

    # Grey values outside the mask become 0; box and mask box are stored relative to the cutout
    box_x, box_y, box_width, box_height = bbox
    cut.cutout_gray = np.where(cutout_mask, cutout_pixels, 0).astype(np.uint8)
    cut.cutout_mask = cutout_mask
    cut.cutout_origin = (cutout_left, cutout_top)
    cut.box_in_cutout = (float(box_x - cutout_left), float(box_y - cutout_top), float(box_width), float(box_height))
    cut.mask_box_in_cutout = (int(mask_left - cutout_left), int(mask_top - cutout_top),
                              int(mask_right - mask_left), int(mask_bottom - mask_top))

    # Step 6: target statistics (PGDA Eq. 1 and Eq. 2 with the pseudo mask): mean grey value of the
    # target (target_mean), its most extreme pixel (peak), SCR = |target_mean - background mean| / background std,
    # share of the frame covered by the target, and whether the extreme pixel is (nearly) saturated
    target_pixels = cutout_pixels[cutout_mask].astype(np.float32)
    target_mean = float(target_pixels.mean())
    extreme_value = float(target_pixels.max()) if contrast.polarity > 0 else float(target_pixels.min())
    cut.statistics.update({
        "target_mean": target_mean, 
        "peak": extreme_value,
        "scr": abs(target_mean - contrast.background_mean) / contrast.background_std,
        "area_ratio": mask_pixel_count / (image_width * image_height),
        "saturated": bool(extreme_value >= 250 if contrast.polarity > 0 else extreme_value <= 5),
    })
    return cut


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
def save_cutout(path: Path, gray: np.ndarray, mask: np.ndarray) -> None:
    """Gray + alpha PNG: gray is 0 and alpha is 0 outside the mask."""
    path.parent.mkdir(parents=True, exist_ok=True)
    gray_and_alpha = np.dstack([np.where(mask, gray, 0), mask.astype(np.uint8) * 255]).astype(np.uint8)
    Image.fromarray(gray_and_alpha).save(path)  # (H, W, 2) uint8 -> mode "LA"


def _library_row(cut: TargetCut, candidate: Candidate, target_id: str, relative_path: str,
                 config: LibraryConfig) -> dict:
    """One row of library.csv for an accepted target (columns: LIBRARY_COLUMNS; the column names stay
    short because sota.py and existing libraries read them)."""
    record, contrast, statistics = candidate.record, cut.contrast, cut.statistics
    tags = candidate.tags or {}
    return {
        "id": target_id, 
        "file": relative_path, 
        "dataset": record.dataset.value, 
        "split": config.split,
        "seq": record.seq, 
        "frame_idx": record.frame_idx, 
        "src_img": record.img_path,
        "img_w": record.img_w, 
        "img_h": record.img_h,
        "src_x": record.bbox[0], 
        "src_y": record.bbox[1], 
        "src_w": record.bbox[2], 
        "src_h": record.bbox[3],
        "cut_x": cut.cutout_origin[0], 
        "cut_y": cut.cutout_origin[1],
        "cut_w": cut.cutout_gray.shape[1], 
        "cut_h": cut.cutout_gray.shape[0],
        "box_x": cut.box_in_cutout[0], 
        "box_y": cut.box_in_cutout[1],
        "box_w": cut.box_in_cutout[2], 
        "box_h": cut.box_in_cutout[3],
        "mask_x": cut.mask_box_in_cutout[0], 
        "mask_y": cut.mask_box_in_cutout[1],
        "mask_w": cut.mask_box_in_cutout[2], 
        "mask_h": cut.mask_box_in_cutout[3],
        "target_size_class": candidate.target_size_class, 
        "polarity": "bright" if contrast.polarity > 0 else "dark",
        "background_mean": contrast.background_mean, 
        "background_std": contrast.background_std,
        "target_mean": statistics["target_mean"], 
        "peak": statistics["peak"],
        "scr": statistics["scr"], 
        "scr_peak": contrast.scr_peak, 
        "threshold": cut.threshold,
        "mask_px": statistics["mask_px"], 
        "fill": statistics["fill"], 
        "area_ratio": statistics["area_ratio"],
        "saturated": statistics["saturated"], **{tag_name: tags.get(tag_name, np.nan) for tag_name in TAG_KEYS},
    }


def build_library(config: LibraryConfig | None = None, output_dir: Path = LIBRARY_DIR,
                  overwrite: bool = False) -> pd.DataFrame:
    """Select, segment and save the targets. Returns the library table (as `load_library`).

    An existing `output_dir` is only replaced with `overwrite=True`, and only if it is a library
    (contains build_info.json); otherwise nothing is deleted.
    """
    config = config or LibraryConfig()
    output_dir = Path(output_dir)

    # Clear the output folder. An existing folder is only deleted with overwrite=True, and only if
    # it contains build_info.json (= it was made by this function), so no foreign folder is ever deleted.
    if output_dir.exists():
        if not overwrite:
            raise FileExistsError(f"{output_dir} exists. Use overwrite=True to rebuild it.")

        if any(output_dir.iterdir()) and not (output_dir / INFO_FILE).exists():
            raise FileExistsError(f"{output_dir} is not empty and has no {INFO_FILE}: not a target library, "
                                  "nothing deleted.")

        logger.info(f"Deleting existing library {output_dir}")
        shutil.rmtree(output_dir)

    start_time = time.perf_counter()

    # Step 1: choose the candidate frames. For every dataset, load all frames of the split and keep
    # only the frames whose target passes the filters of select_candidates (has a box, allowed tags
    # and size class, away from the HUD and the image border, thinned per sequence).
    # `funnel` stores per dataset how many frames are left after each filter, for build_info.json.
    candidates, funnel = [], {}
    for dataset in config.datasets:
        records = load_dataset_split(dataset, config.split)
        if not records:
            logger.warning(f"No frames in {dataset}/{config.split}, skipped.")
            continue

        logger.info(f"{dataset}:")
        dataset_candidates, dataset_funnel = select_candidates(records,
                                                               load_frame_tags(dataset.root / config.split),
                                                               config)
        candidates += dataset_candidates
        funnel[dataset.value] = dataset_funnel

    if not candidates:
        raise NoDataError(f"No candidates in {[dataset.value for dataset in config.datasets]}/{config.split}.")

    # Step 2: create the library folder and write a first build_info.json with status "incomplete".
    # The file marks the folder as a target library (so a later rebuild may delete it) and shows
    # that a build stopped halfway if the status is never set to "complete".
    (output_dir / TARGETS_DIR).mkdir(parents=True)
    build_info = {"created": datetime.now().isoformat(timespec="seconds"), 
                  "status": "incomplete",
                  "config": config.to_dict(), 
                  "funnel": funnel}
    (output_dir / INFO_FILE).write_text(json.dumps(build_info, indent=2), encoding="utf-8")

    # Step 3: cut out every candidate target. Read the frame, segment the target inside its box
    # (pseudo mask from the local contrast), and if the segmentation is accepted save the cutout
    # as a gray+alpha PNG and add one table row with its position, contrast values and tags.
    # `segmentation_results` counts the result of every candidate ("ok" or why it was rejected).
    library_rows, segmentation_results = [], Counter()
    for i, candidate in enumerate(candidates, 1):
        record = candidate.record
        image = cv2.imread(record.img_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            logger.warning(f"Cannot read {record.img_path}, skipped.")
            segmentation_results["unreadable"] += 1
            continue

        cut = segment_target(image, record.bbox, config)
        segmentation_results[cut.reason] += 1
        if cut.ok:
            # File name = dataset, sequence and frame number, so every cutout can be traced to its frame
            target_id = f"{record.dataset.value}__{record.seq}__{record.frame_idx:06d}"
            relative_path = f"{TARGETS_DIR}/{target_id}.png"
            save_cutout(output_dir / relative_path, cut.cutout_gray, cut.cutout_mask)
            library_rows.append(_library_row(cut, candidate, target_id, relative_path, config))

        # Progress message every 500 candidates
        if i % 500 == 0:
            logger.info(f"  {i}/{len(candidates)} candidates, {len(library_rows)} saved")

    # Step 4: write the library table (library.csv) and add the number of saved targets per
    # dataset as the last step of each funnel.
    library_table = pd.DataFrame(library_rows, columns=LIBRARY_COLUMNS)
    library_table.to_csv(output_dir / CSV_FILE, index=False)
    for dataset_name, dataset_funnel in funnel.items():
        dataset_funnel["saved"] = int((library_table.dataset == dataset_name).sum())

    # Step 5: overwrite build_info.json with status "complete" and the summary of the build
    # (funnel, segmentation results, number of targets and sequences, duration) and log the summary.
    sequence_count = int(library_table.groupby(["dataset", "seq"]).ngroups)
    build_info.update({"status": "complete", 
                       "funnel": funnel,
                       "segmentation": dict(segmentation_results.most_common()),
                       "n_targets": len(library_table), 
                       "n_sequences": sequence_count,
                       "per_dataset": library_table.dataset.value_counts().to_dict(),
                       "duration_s": round(time.perf_counter() - start_time, 1)})
    (output_dir / INFO_FILE).write_text(json.dumps(build_info, indent=2), encoding="utf-8")
    logger.info(f"Library: {len(library_table)} targets from {sequence_count} sequences "
                f"{build_info['per_dataset']} -> {output_dir} ({build_info['duration_s']} s). "
                f"Segmentation: {dict(segmentation_results.most_common())}")

    # Read the table back with the same reader the augmentation uses, so the caller gets the same format
    return load_library(output_dir)
