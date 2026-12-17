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
