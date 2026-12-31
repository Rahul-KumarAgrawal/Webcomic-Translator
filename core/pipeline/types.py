"""Shared data structures for the modular manga translation pipeline."""

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
from PIL import Image


@dataclass
class BubbleRegion:
    """A detected speech bubble / text region in a comic page."""
    x: int
    y: int
    w: int
    h: int
    source_text: str              # raw OCR text
    translated_text: str = ""     # filled in by translator
    confidence: float = 1.0       # OCR confidence (0.0 - 1.0)
    font_cfg: dict = field(default_factory=dict)
    bubble_id: int = -1           # -1 if outside any bubble (narration), otherwise ID of the bubble mask
    mask_pts: Optional[np.ndarray] = None  # Full segmentation mask points from YOLO/layout detector
    text_mask_pts: Optional[np.ndarray] = None  # Tight text-shape polygon from text segmentation model
    skip_inpaint: bool = False    # True if the bubble should be ignored (keep original art)
    is_bubble_text: bool = False  # True if detector explicitly classified text as inside a speech bubble
    is_sfx: bool = False          # True if detector explicitly classified text as free-floating SFX/onomatopoeia
    sam_prompt_box: Optional[Tuple[int, int, int, int]] = None  # Deferred RT-DETR cid=0 box for continuous post-detection SAM pass
    rotated_box: Optional[dict] = None  # Tight rotated rounded-rect spec built from continuous SAM 2.1 Small fallback
    text_tilt_deg: Optional[float] = None  # Original ink-stroke tilt measured before inpainting (PIL CCW deg)

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) bounding box."""
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    def crop(self, image: Image.Image) -> Image.Image:
        """Return a cropped PIL Image of this region."""
        return image.crop(self.bbox)


def close_clipped_edge_bays(
    mask: np.ndarray, at_top: bool, at_bot: bool, at_left: bool, at_right: bool
) -> np.ndarray:
    """Bridge narrow dark text bays touching clipped image edges so contour fill covers them."""
    import cv2

    h, w = mask.shape[:2]
    if h < 4 or w < 4 or not (at_top or at_bot or at_left or at_right):
        return mask
    out = mask.copy()
    if at_top and w >= 24:
        kw = min(45, max(9, int(w * 0.08)) | 1)
        out[:3, :] = cv2.morphologyEx(out[:3, :], cv2.MORPH_CLOSE, np.ones((1, kw), np.uint8))
    if at_bot and w >= 24:
        kw = min(45, max(9, int(w * 0.08)) | 1)
        out[-3:, :] = cv2.morphologyEx(out[-3:, :], cv2.MORPH_CLOSE, np.ones((1, kw), np.uint8))
    if at_left and h >= 24:
        kh = min(45, max(9, int(h * 0.08)) | 1)
        out[:, :3] = cv2.morphologyEx(out[:, :3], cv2.MORPH_CLOSE, np.ones((kh, 1), np.uint8))
    if at_right and h >= 24:
        kh = min(45, max(9, int(h * 0.08)) | 1)
        out[:, -3:] = cv2.morphologyEx(out[:, -3:], cv2.MORPH_CLOSE, np.ones((kh, 1), np.uint8))
    return out


def mask_covers_box(
    mask_pts, x1: int, y1: int, x2: int, y2: int, min_span: float = 0.78, min_edge_frac: float = 0.25
) -> bool:
    """Return True only when *mask_pts* spans enough of *(x1, y1, x2, y2)* to cover its text."""
    import cv2

    bw = max(1, int(x2 - x1))
    bh = max(1, int(y2 - y1))
    if mask_pts is None or bw <= 0 or bh <= 0:
        return False
    pts = np.asarray(mask_pts, dtype=np.float32)
    if pts.ndim != 2 or len(pts) < 3:
        return False

    mx1, my1 = float(pts[:, 0].min()), float(pts[:, 1].min())
    mx2, my2 = float(pts[:, 0].max()), float(pts[:, 1].max())
    if max(0.0, min(x2, mx2) - max(x1, mx1)) < min_span * bw:
        return False
    if max(0.0, min(y2, my2) - max(y1, my1)) < min_span * bh:
        return False

    sw, sh = min(64, bw), min(64, bh)
    scaled = pts - np.array([x1, y1], dtype=np.float32)
    scaled[:, 0] *= sw / float(bw)
    scaled[:, 1] *= sh / float(bh)
    m = np.zeros((sh, sw), dtype=np.uint8)
    cv2.fillPoly(m, [np.round(scaled).astype(np.int32)], 255)
    ys = np.where(np.any(m > 0, axis=1))[0]
    xs = np.where(np.any(m > 0, axis=0))[0]
    if len(ys) == 0 or len(xs) == 0:
        return False
    cov_h = (ys.max() - ys.min() + 1) / float(sh)
    cov_w = (xs.max() - xs.min() + 1) / float(sw)
    if cov_w < min_span or cov_h < min_span or float(np.mean(m > 0)) < 0.35:
        return False
    b15_y = max(1, int(sh * 0.15))
    b15_x = max(1, int(sw * 0.15))
    min_edge = min(
        float(np.mean(m[:b15_y, :] > 0)),
        float(np.mean(m[-b15_y:, :] > 0)),
        float(np.mean(m[:, :b15_x] > 0)),
        float(np.mean(m[:, -b15_x:] > 0)),
    )
    return min_edge >= min_edge_frac


def filter_similar_seed_labels(
    lbl_map: np.ndarray,
    gray: np.ndarray,
    seed_ids: list,
    min_area_frac: float = 0.15,
    luma_tol: float = 25.0,
    ref_luma: Optional[float] = None,
) -> list:
    """Keep multi-component *seed_ids* whose area and brightness match the primary seeded component."""
    if len(seed_ids) <= 1:
        return seed_ids
    id_areas = {lid: int(np.sum(lbl_map == lid)) for lid in seed_ids}
    main_id = max(id_areas, key=id_areas.get)
    main_area = id_areas[main_id]
    base_luma = ref_luma if ref_luma is not None else float(np.median(gray[lbl_map == main_id]))
    filtered = [
        lid
        for lid in seed_ids
        if lid == main_id
        or (
            id_areas[lid] >= min_area_frac * main_area
            and abs(float(np.median(gray[lbl_map == lid])) - base_luma) <= luma_tol
        )
    ]
    return filtered or seed_ids


def erode_roi_mask(
    mask: np.ndarray,
    kernel: np.ndarray,
    bx1: int,
    by1: int,
    bx2: int,
    by2: int,
    img_w: int,
    img_h: int,
) -> np.ndarray:
    """Erode a tight ROI mask against 0 on interior edges while preserving page-clipped edges."""
    import cv2

    mp = cv2.copyMakeBorder(mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    if by1 <= 0:
        mp[0, 1:-1] = mp[1, 1:-1]
    if by2 >= img_h:
        mp[-1, 1:-1] = mp[-2, 1:-1]
    if bx1 <= 0:
        mp[1:-1, 0] = mp[1:-1, 1]
    if bx2 >= img_w:
        mp[1:-1, -1] = mp[1:-1, -2]
    mp[0, 0] = mp[0, 1] if by1 <= 0 else (mp[1, 0] if bx1 <= 0 else 0)
    mp[0, -1] = mp[0, -2] if by1 <= 0 else (mp[1, -1] if bx2 >= img_w else 0)
    mp[-1, 0] = mp[-1, 1] if by2 >= img_h else (mp[-2, 0] if bx1 <= 0 else 0)
    mp[-1, -1] = mp[-1, -2] if by2 >= img_h else (mp[-2, -1] if bx2 >= img_w else 0)
    return cv2.erode(mp, kernel, borderType=cv2.BORDER_REPLICATE)[1:-1, 1:-1]
