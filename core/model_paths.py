"""
core/model_paths.py
Centralized model & cache path resolver for CBZ Translator.

Unified layout under ./models/:
  models/detection/     MIT CTD, YOLO, Ogkalu, Mayo, Koharu Layout
  models/ocr/           Manga-OCR, Manga-OCR AR, Hayai, Ogkalu ONNX, Pororo, PPOCRv5, EasyOCR, MIT 48px
  models/inpainting/    LaMa, Mayo PanelCleaner, Ogkalu Dynamic LaMa, AOT, SAM
  models/font/          Yuzumarker ONNX & PyTorch
  models/upscaling/     Waifu2x
  models/translation/   NLLB base & LoRA finetuned checkpoints
  models/cache/         HuggingFace, Torch, Paddle caches

All resolvers check the unified ./models/ path first and fall back to legacy
locations (./Pipeline Koharu/, ./model/) if present, so nothing breaks.
"""

import os
import tempfile
from pathlib import Path

_ROOT = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

ROOT_DIR = _ROOT
MODELS_DIR = _ROOT / "models"
TEMP_DIR = _ROOT / "temp"

DETECTION_DIR = MODELS_DIR / "detection"
OCR_DIR = MODELS_DIR / "ocr"
INPAINTING_DIR = MODELS_DIR / "inpainting"
FONT_DIR = MODELS_DIR / "font"
UPSCALING_DIR = MODELS_DIR / "upscaling"
TRANSLATION_DIR = MODELS_DIR / "translation"
CACHE_DIR = MODELS_DIR / "cache"

HF_CACHE_DIR = CACHE_DIR / "hf"
TORCH_CACHE_DIR = CACHE_DIR / "torch"
PADDLE_CACHE_DIR = CACHE_DIR / "paddle"
EASYOCR_DIR = OCR_DIR / "easyocr"

# Legacy directories (checked only as fallback)
LEGACY_KOHARU_DIR = _ROOT / "Pipeline Koharu"
LEGACY_MODEL_DIR = _ROOT / "model"


def ensure_unified_dirs() -> None:
    """Create the unified models/* directory hierarchy if missing."""
    for d in (
        DETECTION_DIR,
        OCR_DIR,
        INPAINTING_DIR,
        FONT_DIR,
        UPSCALING_DIR,
        TRANSLATION_DIR,
        TRANSLATION_DIR / "base",
        TRANSLATION_DIR / "finetuned",
        CACHE_DIR,
        HF_CACHE_DIR,
        TORCH_CACHE_DIR,
        PADDLE_CACHE_DIR,
        EASYOCR_DIR,
        TEMP_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)


def resolve_first_existing(primary: Path, *fallbacks: Path) -> Path:
    """Return the first path that exists on disk, or *primary* if none exist yet."""
    if primary.exists():
        return primary
    for fb in fallbacks:
        if fb.exists():
            return fb
    return primary


def detection_path(*parts: str) -> Path:
    primary = DETECTION_DIR.joinpath(*parts)
    return resolve_first_existing(
        primary,
        LEGACY_KOHARU_DIR / "Detection and Layout" / Path(*parts),
        LEGACY_KOHARU_DIR / "Detection and Layout" / "models" / Path(*parts),
    )


def ocr_path(*parts: str) -> Path:
    primary = OCR_DIR.joinpath(*parts)
    return resolve_first_existing(
        primary,
        LEGACY_KOHARU_DIR / "OCR" / Path(*parts),
    )


def inpaint_path(*parts: str) -> Path:
    primary = INPAINTING_DIR.joinpath(*parts)
    return resolve_first_existing(
        primary,
        LEGACY_KOHARU_DIR / "Inpainting" / Path(*parts),
    )


def font_path(*parts: str) -> Path:
    primary = FONT_DIR.joinpath(*parts)
    return resolve_first_existing(
        primary,
        LEGACY_KOHARU_DIR / "OCR" / "font-detection" / Path(*parts),
        LEGACY_KOHARU_DIR / "Font Analysis" / Path(*parts),
    )


def easyocr_dir() -> Path:
    """Return unified EasyOCR weights directory (with fallback to legacy caches)."""
    if EASYOCR_DIR.exists() and any(EASYOCR_DIR.iterdir()):
        return EASYOCR_DIR
    for fb in (CACHE_DIR / "easyocr", LEGACY_MODEL_DIR / "easyocr_cache"):
        if fb.exists() and any(fb.iterdir()):
            return fb
    EASYOCR_DIR.mkdir(parents=True, exist_ok=True)
    return EASYOCR_DIR


def paddle_cache_dir() -> Path:
    if PADDLE_CACHE_DIR.exists() and any(PADDLE_CACHE_DIR.iterdir()):
        return PADDLE_CACHE_DIR
    legacy = LEGACY_MODEL_DIR / "paddle_cache"
    if legacy.exists() and any(legacy.iterdir()):
        return legacy
    PADDLE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    return PADDLE_CACHE_DIR


def translation_base_dir() -> Path:
    primary = TRANSLATION_DIR / "base"
    legacy = LEGACY_MODEL_DIR / "base"
    if (primary / "config.json").exists():
        return primary
    if (legacy / "config.json").exists():
        return legacy
    return primary


def translation_finetuned_dir() -> Path:
    primary = TRANSLATION_DIR / "finetuned"
    legacy = LEGACY_MODEL_DIR / "finetuned"
    if primary.exists() and any(primary.iterdir()):
        return primary
    if legacy.exists() and any(legacy.iterdir()):
        return legacy
    return primary


def sam_checkpoint_path() -> Path:
    primary = INPAINTING_DIR / "sam" / "sam_vit_b_01ec64.pth"
    return resolve_first_existing(
        primary,
        INPAINTING_DIR / "sam_vit_b_01ec64.pth",
        LEGACY_MODEL_DIR / "cache" / "sam_vit_b_01ec64.pth",
        HF_CACHE_DIR / "sam_vit_b_01ec64.pth",
    )


def configure_cache_env() -> None:
    """Point MIT, HuggingFace, Torch, Paddle, and Python temp env vars at ./models/ and ./temp/."""
    ensure_unified_dirs()
    temp_str = str(TEMP_DIR)
    os.environ["TEMP"] = temp_str
    os.environ["TMP"] = temp_str
    os.environ["TMPDIR"] = temp_str
    tempfile.tempdir = temp_str

    os.environ.setdefault("MIT_MODELS_DIR", str(MODELS_DIR))
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(HF_CACHE_DIR))
    os.environ.setdefault("TORCH_HOME", str(TORCH_CACHE_DIR))

    p_cache = str(paddle_cache_dir())
    os.environ.setdefault("PPOCR_HOME", p_cache)
    os.environ.setdefault("PADDLE_HOME", p_cache)
    os.environ.setdefault("PADDLEX_HOME", p_cache)
    os.environ.setdefault("HUB_HOME", p_cache)
