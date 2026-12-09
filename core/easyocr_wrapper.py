import logging
import os

import numpy as np
from PIL import Image, ImageOps

from core.model_paths import easyocr_dir
from core.paddleocr_wrapper import _extract_clean_bubble_crop, _order_ocr_lines

logger = logging.getLogger("core.easyocr")

# ── Cache Directory ─────────────────────────────────────────────────────────
_EASY_CACHE = str(easyocr_dir())
os.makedirs(_EASY_CACHE, exist_ok=True)

_easy_reader_instances = {}


def get_easyocr_reader(langs=["ja", "en"]):
    """Lazy load EasyOCR Reader. Uses a dictionary to cache models by language."""
    global _easy_reader_instances

    try:
        import easyocr
    except ImportError:
        logger.error("EasyOCR pip package not found. Please run 'pip install easyocr'")
        return None

    langs = sorted(list(set(langs)))
    cache_key = tuple(langs)

    if cache_key not in _easy_reader_instances:
        logger.info(f"Initializing EasyOCR for languages: {langs}")
        _easy_reader_instances[cache_key] = easyocr.Reader(
            langs,
            gpu=True,
            model_storage_directory=_EASY_CACHE,
            download_enabled=True,
        )

    return _easy_reader_instances[cache_key]


def map_lang_to_easy(lang_code: str) -> list:
    """
    Maps ISO/NLLB language codes to EasyOCR language codes.
    Returns a list because EasyOCR supports multi-language OCR.
    """
    if not lang_code:
        return ["ja", "en"]
    lang_code = lang_code.lower()
    if "jp" in lang_code or "japan" in lang_code:
        return ["ja", "en"]
    if "ko" in lang_code or "kor" in lang_code:
        return ["ko", "en"]
    if "zh" in lang_code or "ch" in lang_code:
        if "hant" in lang_code or "trad" in lang_code:
            return ["ch_tra", "en"]
        return ["ch_sim", "en"]
    if "en" in lang_code or "eng" in lang_code:
        return ["en"]
    if "fr" in lang_code or "fra" in lang_code:
        return ["fr", "en"]
    if "es" in lang_code or "spa" in lang_code:
        return ["es", "en"]
    if "de" in lang_code or "ger" in lang_code or "deu" in lang_code:
        return ["de", "en"]
    if "pt" in lang_code or "por" in lang_code:
        return ["pt", "en"]
    if "it" in lang_code or "ita" in lang_code:
        return ["it", "en"]
    if "ru" in lang_code or "rus" in lang_code:
        return ["ru", "en"]

    return ["en"]


def _prepare_easyocr_crop(crop_pil: Image.Image, cfg: dict) -> np.ndarray:
    """Pad crop cleanly and only upscale genuinely small crops to avoid stroke distortion."""
    rgb = crop_pil.convert("RGB")
    arr = np.array(rgb)
    edges = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    med = np.median(edges, axis=0)
    fill_color = (255, 255, 255) if float(np.min(med)) > 205 else tuple(int(c) for c in med)
    padded = ImageOps.expand(rgb, border=12, fill=fill_color)

    super_res = bool(cfg.get("ocr_super_res", True)) if cfg else True
    req_scale = float(cfg.get("ocr_upscale_factor", 2.0)) if cfg else 2.0
    w_c, h_c = padded.size

    if super_res and req_scale > 1.05 and (min(w_c, h_c) < 128 or h_c < 96):
        target_scale = min(req_scale, 2.5, max(1.25, 140.0 / max(1, min(w_c, h_c))))
        if target_scale > 1.1:
            padded = padded.resize(
                (int(round(w_c * target_scale)), int(round(h_c * target_scale))),
                resample=Image.LANCZOS,
            )

    gray = np.array(padded.convert("L"))
    p5, p95 = np.percentile(gray, [5, 95])
    if (p95 - p5) < 90:
        padded = ImageOps.autocontrast(padded.convert("L"), cutoff=1).convert("RGB")

    return np.array(padded)


def run_easyocr_on_regions(image: Image.Image, regions: list, cfg: dict = None) -> list:
    """
    Runs EasyOCR on a list of BubbleRegion objects with proper reading-order sorting.
    Modifies regions in-place.
    """
    if not regions:
        return regions

    lang_code = (cfg.get("source_lang_override") or cfg.get("source_lang") or "eng_Latn") if cfg else "eng_Latn"
    easy_langs = map_lang_to_easy(lang_code)
    print(f"DEBUG: [EasyOCR] Runtime Config - Source: {lang_code} -> EasyLangs: {easy_langs}")

    reader = get_easyocr_reader(easy_langs)
    if reader is None:
        return regions

    for region in regions:
        crop_pil = _extract_clean_bubble_crop(image, region, expand_px=4)
        if crop_pil.size[0] < 2 or crop_pil.size[1] < 2:
            continue

        crop = _prepare_easyocr_crop(crop_pil, cfg)

        try:
            results = reader.readtext(
                crop,
                detail=1,
                paragraph=False,
                batch_size=8,
                mag_ratio=1.5,
                contrast_ths=0.1,
                adjust_contrast=0.5,
                width_ths=0.65,
                ycenter_ths=0.5,
                height_ths=0.5,
            )
            if results:
                raw_items = [
                    (r[0], str(r[1]).strip(), float(r[2]))
                    for r in results
                    if len(r) >= 3 and str(r[1]).strip()
                ]
                lines, confs = _order_ocr_lines(raw_items, force_vertical=False, crop_size=(crop.shape[1], crop.shape[0]))
                if lines:
                    region.source_text = "\n".join(lines)
                    region.confidence = sum(confs) / len(confs)
        except Exception as e:
            logger.warning(f"EasyOCR failed on a region: {e}")

    return regions
