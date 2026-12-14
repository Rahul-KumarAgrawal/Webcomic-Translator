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

    @property
    def bbox(self) -> Tuple[int, int, int, int]:
        """Return (x1, y1, x2, y2) bounding box."""
        return (self.x, self.y, self.x + self.w, self.y + self.h)

    def crop(self, image: Image.Image) -> Image.Image:
        """Return a cropped PIL Image of this region."""
        return image.crop(self.bbox)
