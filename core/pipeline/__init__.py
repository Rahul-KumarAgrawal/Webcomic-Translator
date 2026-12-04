"""Modular pipeline stage components for detection, OCR, inpainting, and rendering."""

from core.pipeline.types import BubbleRegion
from core.pipeline.detectors import DetectorMixin
from core.pipeline.ocr_engines import OCRMixin
from core.pipeline.inpainters import InpaintMixin
from core.pipeline.renderer import RendererMixin

__all__ = [
    "BubbleRegion",
    "DetectorMixin",
    "OCRMixin",
    "InpaintMixin",
    "RendererMixin",
]
