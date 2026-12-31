"""
core/batch_processor.py
CLI batch processing manager.

Usage (via run_batch.bat):
    python core/batch_processor.py --input ./input --output ./output --series "Solo Leveling"

Processes all CBZ files in --input sequentially, skipping already-translated files.
After processing, triggers fine-tuning if ≥ 10 approved pairs exist.
Sends a Windows toast notification on completion.
"""

import argparse
import json
import logging
import os
import shutil
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

from PIL import Image

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.model_paths import configure_cache_env
configure_cache_env()

from core.cbz_handler import extract_cbz, normalize_compression_options, repack_cbz
from core.inpainter import Inpainter
from core.pipeline.detectors import DetectorMixin, is_overlapping_text_duplicate
from core.notifier import notify_batch_done, notify_finetune_done
from core.translator import Translator
from core.google_vision import GoogleVisionDetector, GOOGLE_TO_NLLB
from memory.memory_manager import MemoryManager

# ── Logging setup ──────────────────────────────────────────────────────────────

def _setup_logging(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(log_dir, f"{stamp}_session.log")

    fmt = logging.Formatter("[%(asctime)s] %(levelname)-8s %(name)s: %(message)s",
                            datefmt="%H:%M:%S")
    root = logging.getLogger()
    root.setLevel(logging.INFO)

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    root.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    root.addHandler(ch)

    logger = logging.getLogger("batch_processor")
    logger.info("Session log: %s", log_path)
    return logger


# ── Config loading ─────────────────────────────────────────────────────────────

def _load_cfg(cfg_path: str = None) -> dict:
    import yaml
    if cfg_path is None:
        cfg_path = os.path.join(_ROOT, "config", "settings.yaml")
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception as exc:
        print(f"[WARNING] Could not load settings.yaml: {exc}. Using defaults.")
        return {}


def _get_font_cfg(cfg: dict, series: str) -> dict:
    """Get merged font config for a series (series overrides global default)."""
    default = (cfg.get("default_font") or {
        "family": None, "color": "auto", "size": "auto"
    })
    overrides = (cfg.get("series_fonts") or {}).get(series, {})
    return {**default, **overrides}


# ── Auto-Detect Language ────────────────────────────────────────────────────────

LANGDETECT_TO_NLLB = {
    "ja": "jpn_Jpan",
    "zh-cn": "zho_Hans",
    "zh-tw": "zho_Hant",
    "ko": "kor_Hang",
    "en": "eng_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "pt": "por_Latn",
    "nl": "nld_Latn",
    "sv": "swe_Latn",
    "da": "dan_Latn",
    "fi": "fin_Latn",
    "no": "nob_Latn",
    "pl": "pol_Latn",
    "cs": "ces_Latn",
    "sk": "slk_Latn",
    "ro": "ron_Latn",
    "hu": "hun_Latn",
    "hr": "hrv_Latn",
    "ru": "rus_Cyrl",
    "bg": "bul_Cyrl",
    "uk": "ukr_Cyrl",
    "be": "bel_Cyrl",
    "sr": "srp_Cyrl",
    "ar": "arb_Arab",
    "fa": "pes_Arab",
    "ur": "urd_Arab",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "gu": "guj_Gujr",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "mr": "mar_Deva",
    "ne": "nep_Deva",
    "tr": "tur_Latn",
    "vi": "vie_Latn",
    "id": "ind_Latn",
    "af": "afr_Latn",
    "sq": "sqi_Latn",
    "sw": "swa_Latn",
    "tl": "tgl_Latn",
}

DETECTED_CODE_ALIASES = {
    "jpn": "ja", "japanese": "ja",
    "zho": "zh-cn", "chi": "zh-cn", "cmn": "zh-cn", "zh": "zh-cn",
    "zh-hans": "zh-cn", "zh_cn": "zh-cn", "zh-cn": "zh-cn",
    "zh-hant": "zh-tw", "zh_tw": "zh-tw", "zh-tw": "zh-tw",
    "kor": "ko", "korean": "ko",
    "eng": "en", "english": "en",
    "spa": "es", "spanish": "es",
    "fra": "fr", "fre": "fr", "french": "fr",
    "deu": "de", "ger": "de", "german": "de",
    "ita": "it", "italian": "it",
    "por": "pt", "pt-br": "pt", "pt-pt": "pt", "portuguese": "pt",
    "rus": "ru", "russian": "ru",
    "nld": "nl", "dut": "nl", "dutch": "nl",
    "swe": "sv", "swedish": "sv",
    "dan": "da", "danish": "da",
    "fin": "fi", "finnish": "fi",
    "nor": "no", "nob": "no", "norwegian": "no",
    "pol": "pl", "polish": "pl",
    "ces": "cs", "cze": "cs", "czech": "cs",
    "slk": "sk", "slo": "sk", "slovak": "sk",
    "ron": "ro", "rum": "ro", "romanian": "ro",
    "hun": "hu", "hungarian": "hu",
    "hrv": "hr", "croatian": "hr",
    "bul": "bg", "bulgarian": "bg",
    "ukr": "uk", "ukrainian": "uk",
    "bel": "be", "belarusian": "be",
    "srp": "sr", "serbian": "sr",
    "ara": "ar", "arabic": "ar",
    "fas": "fa", "per": "fa", "pes": "fa", "persian": "fa",
    "urd": "ur", "urdu": "ur",
    "hin": "hi", "hindi": "hi",
    "ben": "bn", "bengali": "bn",
    "guj": "gu", "gujarati": "gu",
    "tam": "ta", "tamil": "ta",
    "tel": "te", "telugu": "te",
    "kan": "kn", "kannada": "kn",
    "mal": "ml", "malayalam": "ml",
    "mar": "mr", "marathi": "mr",
    "nep": "ne", "nepali": "ne",
    "tur": "tr", "turkish": "tr",
    "vie": "vi", "vietnamese": "vi",
    "ind": "id", "indonesian": "id",
    "afr": "af", "afrikaans": "af",
    "sqi": "sq", "alb": "sq", "albanian": "sq",
    "swa": "sw", "swahili": "sw",
    "tgl": "tl", "fil": "tl", "tagalog": "tl", "filipino": "tl",
}

def _normalize_detected_iso(value: str) -> Optional[str]:
    if not value:
        return None
    code = str(value).strip().lower().replace("_", "-")
    if not code:
        return None
    code = DETECTED_CODE_ALIASES.get(code, code)
    if code in LANGDETECT_TO_NLLB:
        return code
    base = code.split("-")[0]
    base = DETECTED_CODE_ALIASES.get(base, base)
    if base in LANGDETECT_TO_NLLB:
        return base
    return None

def _run_detector_manager_engine(
    engine_name: str,
    sample_pages: list,
    images: list,
    logger: logging.Logger,
    cfg: dict = None,
    cached_engine=None,
    unload_after: bool = True,
) -> Tuple[Optional[str], float]:
    """Run a DetectorManager plugin across candidate sample pages and optionally unload it afterwards."""
    try:
        if cached_engine is not None:
            active_engine = cached_engine
        else:
            from autodetect.manager import DetectorManager
            manager = DetectorManager()
            if engine_name not in manager.engines:
                return None, 0.0
            active_engine = manager.engines[engine_name]
        model_name = getattr(active_engine, "model", "unknown")
        logger.info("  Auto-detect: using engine '%s' with model '%s'...", active_engine.name, model_name)

        key = cfg.get(f"{engine_name}_api_key") if cfg else None
        if not key and engine_name.startswith("groq") and cfg:
            key = cfg.get("groq_api_key")
        if key:
            os.environ[f"{engine_name.upper()}_API_KEY"] = key
            if engine_name.startswith("groq"):
                os.environ["GROQ_API_KEY"] = key

        try:
            for test_img_path in sample_pages:
                logger.info("  Auto-detect: checking Page %d...", images.index(test_img_path) + 1)
                from PIL import Image
                import io
                try:
                    with Image.open(test_img_path) as tmp_img:
                        if tmp_img.mode != "RGB":
                            tmp_img = tmp_img.convert("RGB")
                        buf = io.BytesIO()
                        # Compress to save API bandwidth and ensure compatibility (Groq requires JPEG/PNG)
                        tmp_img.save(buf, format="JPEG", quality=80)
                        img_bytes = buf.getvalue()
                except Exception as img_err:
                    logger.warning("  Auto-detect: failed to convert %s to JPEG (%s), falling back to raw bytes.", test_img_path, img_err)
                    with open(test_img_path, "rb") as f:
                        img_bytes = f.read()

                result = active_engine.detect(img_bytes)
                if result.get("error"):
                    err_msg = str(result.get("error"))
                    logger.warning("  Auto-detect: engine '%s' failed on Page %d: %s", active_engine.name, images.index(test_img_path) + 1, err_msg)
                    if any(tok in err_msg for tok in (
                        "429", "Too Many Requests",
                        "NameResolutionError", "Failed to resolve", "ConnectionError",
                        "Max retries exceeded", "Missing API Key", "401", "403",
                    )):
                        break
                    continue

                if result.get("hasText") and result.get("languages"):
                    top_lang = result["languages"][0]
                    lang_name = str(top_lang.get("name", "")).lower()
                    detected_iso = _normalize_detected_iso(top_lang.get("iso_code") or top_lang.get("code") or top_lang.get("language_code"))

                    # Fall back to model-provided language name when no ISO code is returned.
                    name_to_iso = {
                        "japanese": "ja", "chinese": "zh-cn", "chinese (simplified)": "zh-cn",
                        "chinese (traditional)": "zh-tw", "traditional chinese": "zh-tw",
                        "simplified chinese": "zh-cn", "korean": "ko", "english": "en",
                        "spanish": "es", "french": "fr", "german": "de", "italian": "it",
                        "portuguese": "pt", "russian": "ru"
                    }
                    if not detected_iso:
                        detected_iso = _normalize_detected_iso(name_to_iso.get(lang_name) or lang_name)

                    script = top_lang.get("script", "").lower()
                    if lang_name == "chinese":
                        if "traditional" in script or "hant" in script:
                            detected_iso = "zh-tw"
                        elif "simplified" in script or "hans" in script:
                            detected_iso = "zh-cn"
                    elif "traditional" in lang_name:
                        detected_iso = "zh-tw"
                    elif "simplified" in lang_name:
                        detected_iso = "zh-cn"

                    if detected_iso:
                        conf_map = {"high": 1.0, "medium": 0.8, "low": 0.5}
                        prob = conf_map.get(top_lang.get("confidence", "medium"), 0.8)
                        evidence = top_lang.get("evidence") or result.get("transcription") or result.get("summary") or ""
                        if evidence:
                            logger.info("  Auto-detect: '%s' (%s) detected '%s' [%s] on Page %d; evidence: %s",
                                        active_engine.name, model_name, lang_name, detected_iso, images.index(test_img_path) + 1, str(evidence)[:160])
                        else:
                            logger.info("  Auto-detect: '%s' (%s) detected '%s' [%s] on Page %d",
                                        active_engine.name, model_name, lang_name, detected_iso, images.index(test_img_path) + 1)
                        return detected_iso, prob
                else:
                    logger.info("  Auto-detect: no text found on Page %d, trying next...", images.index(test_img_path) + 1)
        finally:
            if unload_after and hasattr(active_engine, "unload"):
                try:
                    active_engine.unload()
                except Exception:
                    pass
    except Exception as e:
        logger.warning("  DetectorManager engine '%s' failed: %s.", engine_name, e)
    return None, 0.0


def _auto_detect_language(images: list, logger: logging.Logger, cfg: dict = None) -> Tuple[Optional[str], float]:
    """
    Identifies the language of the comic.
    Uses a waterfall strategy checking pages 4 through 8 until text is found.
    """
    candidate_indices = [3, 4, 5, 6, 7] # Pages 4-8
    sample_pages = [images[i] for i in candidate_indices if i < len(images)]
    if not sample_pages:
        sample_pages = images[:min(3, len(images))]

    logger.info("  Auto-detect: sampling candidate pages %s...", 
                [images.index(p)+1 for p in sample_pages])

    raw_engine = cfg.get("auto_detect_engine", "gemini") if cfg else "gemini"
    engine = "local_paddle" if raw_engine == "local" else raw_engine

    # ── Choice 0: Detector Plugins (Groq, Local Qwen3-VL, Local PaddleOCR, etc.) ──
    detected_iso, prob = _run_detector_manager_engine(engine, sample_pages, images, logger, cfg)
    if detected_iso and (engine != "local_paddle" or prob >= 0.90):
        return detected_iso, prob
    paddle_fallback_result = (detected_iso, prob) if (engine == "local_paddle" and detected_iso) else (None, 0.0)

    # ── Choice 1: Gemini Multimodal (Legacy) ───────────────────────────
    if engine == "gemini":
        google_key = cfg.get("google_api_key") if cfg else None
        if google_key:
            logger.info("  Auto-detect: using Google Gemini Multimodal API...")
            try:
                from core.google_translator import GoogleTranslator
                detector = GoogleTranslator(api_key=google_key)
                for test_img in sample_pages:
                    detected = detector.detect_language_from_image(test_img)
                    if detected and detected != "unknown":
                        logger.info("  Auto-detect: Gemini detected '%s' on Page %d", detected, images.index(test_img) + 1)
                        return detected, 1.0
            except Exception as e:
                logger.warning("  Gemini auto-detect failed: %s.", e)
        else:
            logger.warning("  Auto-detect: Gemini selected but no API key found.")

    # ── Choice 2: Google Cloud Vision API ────────────────────────────────────
    if engine == "google":
        vision_key = os.path.join(_ROOT, "config", "google_vision_key.json")
        if os.path.exists(vision_key):
            logger.info("  Auto-detect: using Google Cloud Vision API...")
            try:
                detector = GoogleVisionDetector(vision_key)
                for test_img in sample_pages:
                    detected = detector.detect_language(test_img)
                    if detected:
                        logger.info("  Auto-detect: Google Vision detected '%s' on Page %d", detected, images.index(test_img) + 1)
                        return detected, 1.0
            except Exception as e:
                logger.warning("  Google Vision auto-detect failed: %s.", e)
        else:
            logger.warning("  Auto-detect: Google Cloud Vision selected but no JSON key found in config/.")

    # ── Choice 2.5: Local Qwen3-VL Fallback (when cloud engines fail or local_paddle is missing/uncertain) ─
    if engine != "local_qwen3_vl":
        if engine == "local_paddle" and paddle_fallback_result[0]:
            logger.info("  Auto-detect: local PaddleOCR confidence was %.0f%% ('%s'), falling back to local Qwen3-VL-2B to confirm...",
                        paddle_fallback_result[1] * 100, paddle_fallback_result[0])
        else:
            logger.info("  Auto-detect: falling back to local Qwen3-VL-2B...")
        q_iso, q_prob = _run_detector_manager_engine("local_qwen3_vl", sample_pages, images, logger, cfg)
        if q_iso and (not paddle_fallback_result[0] or q_prob >= paddle_fallback_result[1]):
            return q_iso, q_prob
        if paddle_fallback_result[0]:
            return paddle_fallback_result

    # ── Choice 3: Lightweight Offline Fallback: Intelligent PaddleOCR PP-OCRv5 ──
    if engine != "local_paddle":
        logger.info("  Auto-detect: falling back to local PaddleOCR (PP-OCRv5)...")
        detected_iso, prob = _run_detector_manager_engine("local_paddle", sample_pages, images, logger, cfg)
        if detected_iso:
            return detected_iso, prob

    logger.warning("  Could not detect language confidently across sampled pages.")
    return None, 0.0


def _extract_sample_pages_from_cbz(cbz_path: str, candidate_indices=(3, 4, 5, 6, 7)) -> Tuple[Optional[str], list]:
    """Extract only candidate sample pages (Pages 4-8, or first 3) from a CBZ for fast batch language detection."""
    import tempfile
    import zipfile

    img_exts = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")
    tmp_dir = None
    try:
        with zipfile.ZipFile(cbz_path, "r") as zf:
            names = sorted(
                n for n in zf.namelist()
                if not n.endswith("/") and n.lower().endswith(img_exts)
            )
            if not names:
                return None, []
            chosen = [names[i] for i in candidate_indices if i < len(names)]
            if not chosen:
                chosen = names[:min(3, len(names))]
            tmp_dir = tempfile.mkdtemp(prefix="lang_prescan_")
            paths = []
            for idx, name in enumerate(chosen):
                ext = Path(name).suffix.lower() or ".png"
                out_p = os.path.join(tmp_dir, f"sample_{idx:02d}{ext}")
                with zf.open(name) as src, open(out_p, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                paths.append(out_p)
            return tmp_dir, paths
    except Exception:
        if tmp_dir and os.path.isdir(tmp_dir):
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return None, []


def detect_languages_for_batch(
    jobs_with_paths: list,
    cfg: dict,
    logger: logging.Logger,
    on_progress=None,
    is_cancelled=None,
) -> dict:
    """
    Detect languages for multiple queued CBZ jobs in batch so local models
    (especially Qwen3-VL-2B) load ONCE, scan every chapter, and unload ONCE.

    Returns {job_id: (detected_iso, prob)}.
    """
    if not jobs_with_paths:
        return {}

    raw_engine = cfg.get("auto_detect_engine", "gemini") if cfg else "gemini"
    engine = "local_paddle" if raw_engine == "local" else raw_engine
    if engine not in ("local_paddle", "local_qwen3_vl"):
        return {}

    results = {}
    tmp_dirs = []
    sample_map = {}  # job_id -> (tmp_dir, sample_pages)

    try:
        for job_id, cbz_path in jobs_with_paths:
            if is_cancelled and is_cancelled(job_id):
                continue
            td, pages = _extract_sample_pages_from_cbz(cbz_path)
            if td:
                tmp_dirs.append(td)
            if pages:
                sample_map[job_id] = pages
            else:
                results[job_id] = (None, 0.0)

        active_ids = [jid for jid, _ in jobs_with_paths if jid in sample_map and not (is_cancelled and is_cancelled(jid))]
        if not active_ids:
            return results

        from autodetect.manager import DetectorManager
        manager = DetectorManager()

        needs_qwen = []
        paddle_candidates = {}

        # Pass 1: Fast local PaddleOCR across all chapters (if selected)
        if engine == "local_paddle":
            paddle_eng = manager.engines.get("local_paddle")
            try:
                for idx, jid in enumerate(active_ids):
                    if is_cancelled and is_cancelled(jid):
                        continue
                    if on_progress:
                        on_progress(jid, f"Detecting language ({idx + 1}/{len(active_ids)})...")
                    pages = sample_map[jid]
                    iso, prob = _run_detector_manager_engine(
                        "local_paddle", pages, pages, logger, cfg,
                        cached_engine=paddle_eng, unload_after=False,
                    )
                    if iso and prob >= 0.90:
                        results[jid] = (iso, prob)
                    else:
                        paddle_candidates[jid] = (iso, prob)
                        needs_qwen.append(jid)
            finally:
                if paddle_eng is not None and hasattr(paddle_eng, "unload"):
                    try:
                        paddle_eng.unload()
                    except Exception:
                        pass
        else:
            needs_qwen = list(active_ids)

        # Pass 2: Load local Qwen3-VL-2B ONCE for all remaining chapters, then unload ONCE
        if needs_qwen:
            qwen_eng = manager.engines.get("local_qwen3_vl")
            if qwen_eng is not None:
                logger.info("  Batch Auto-detect: scanning %d chapter(s) with one Qwen3-VL-2B load...", len(needs_qwen))
                try:
                    for idx, jid in enumerate(needs_qwen):
                        if is_cancelled and is_cancelled(jid):
                            continue
                        if on_progress:
                            on_progress(jid, f"Confirming language with Qwen ({idx + 1}/{len(needs_qwen)})...")
                        pages = sample_map[jid]
                        q_iso, q_prob = _run_detector_manager_engine(
                            "local_qwen3_vl", pages, pages, logger, cfg,
                            cached_engine=qwen_eng, unload_after=False,
                        )
                        p_iso, p_prob = paddle_candidates.get(jid, (None, 0.0))
                        if q_iso and (not p_iso or q_prob >= p_prob):
                            results[jid] = (q_iso, q_prob)
                        elif p_iso:
                            results[jid] = (p_iso, p_prob)
                        else:
                            results[jid] = (None, 0.0)
                finally:
                    if hasattr(qwen_eng, "unload"):
                        try:
                            qwen_eng.unload()
                        except Exception:
                            pass
            else:
                for jid in needs_qwen:
                    results[jid] = paddle_candidates.get(jid, (None, 0.0))
    finally:
        for td in tmp_dirs:
            if td and os.path.isdir(td):
                shutil.rmtree(td, ignore_errors=True)

    return results


# ── Main batch logic ───────────────────────────────────────────────────────────

def _normalize_rel_cbz_name(name: str) -> str:
    """Normalize a relative CBZ path (forward slashes, no traversal)."""
    raw = str(name or "").replace("\\", "/").strip("/")
    parts = [p.strip() for p in raw.split("/") if p.strip() and p.strip() != "."]
    if not parts or any(p == ".." or ":" in p for p in parts):
        raise ValueError(f"Invalid relative CBZ path: {name!r}")
    return "/".join(parts)


def _strip_cbz_ext(name: str) -> str:
    return name[:-4] if name.lower().endswith(".cbz") else name


def process_cbz(
    cbz_path: str,
    output_dir: str,
    series: str,
    cfg: dict,
    logger: logging.Logger,
    progress_callback=None,
    cbz_rel_name: Optional[str] = None,
) -> dict:
    """
    Translate a single CBZ file.

    Returns a dict with:
      { success, output_path, num_bubbles, elapsed }
    """
    start_time = time.time()
    cbz_name   = _normalize_rel_cbz_name(cbz_rel_name) if cbz_rel_name else Path(cbz_path).name
    cbz_stem   = _strip_cbz_ext(cbz_name)
    rel_parts  = cbz_name.split("/")
    stem_parts = cbz_stem.split("/")
    output_cbz = os.path.join(output_dir, *rel_parts)

    # Skip if already translated (unless force_retranslate is set)
    force = cfg.get("force_retranslate", False)
    if os.path.exists(output_cbz) and not force:
        logger.info("SKIP (already translated): %s", cbz_name)
        return {"success": True, "output_path": output_cbz, "num_bubbles": 0,
                "elapsed": 0, "skipped": True}

    # If forcing, remove prior output + session data so we start fresh
    if force and os.path.exists(output_cbz):
        logger.info("FORCE RE-TRANSLATE: removing old output for %s", cbz_name)
        os.remove(output_cbz)
    session_path = os.path.join(_ROOT, "web", "sessions", *stem_parts) + ".json"
    if force and os.path.exists(session_path):
        os.remove(session_path)
    crops_dir_old = os.path.join(_ROOT, "web", "sessions", "crops", *stem_parts)
    if force and os.path.exists(crops_dir_old):
        shutil.rmtree(crops_dir_old, ignore_errors=True)

    logger.info("━━━ Processing: %s ━━━", cbz_name)
    tmp_dir = None
    output_tmp = None

    try:
        # 1. Extract CBZ (with optional chunking)
        webtoon_strip_height = int(cfg.get("webtoon_strip_height", 0))
        manhwa_chunking_flag = cfg.get("manhwa_chunking")
        chunk_enabled = True if manhwa_chunking_flag is None else bool(manhwa_chunking_flag)
        chunk_height = int(cfg.get("chunk_height", 0)) if chunk_enabled else 0
        chunk_overlap = int(cfg.get("chunk_overlap", 0)) if chunk_height > 0 else 0
        dynamic_cut_enabled = bool(cfg.get("dynamic_page_cut", True))
        if chunk_height > 0 and chunk_overlap <= 0 and dynamic_cut_enabled:
            # Ensure boundary bubbles/SFX are seen whole by Phase 1 before dynamic cutting
            chunk_overlap = min(400, max(150, chunk_height // 6))
        tmp_dir, images = extract_cbz(
            cbz_path,
            webtoon_strip_height=webtoon_strip_height,
            chunk_height=chunk_height,
            chunk_overlap=chunk_overlap,
        )
        total_pages = len(images)
        logger.info("  Pages/Chunks: %d", total_pages)

        # ── Language Auto-Detect Phase ─────────────────────────────────────────
        source_lang_override = cfg.get("source_lang_override")
        if not source_lang_override or source_lang_override == "auto":
            logger.info("Source language is set to Auto-Detect. Starting detection phase...")
            detected_iso, prob = _auto_detect_language(images, logger, cfg)
            if not detected_iso or prob < 0.50:
                return {
                    "success": False,
                    "error": "Could not extract enough text to auto-detect language. Please select the language manually."
                }
            
            nllb_code = LANGDETECT_TO_NLLB.get(detected_iso)
            if not nllb_code:
                return {
                    "success": False,
                    "error": f"Detected language ISO code '{detected_iso}' is not supported by the translation pipeline. Please select manually."
                }
            
            # Map NLLB to readable name for the warning
            readable_lang = {
                "jpn_Jpan": "Japanese",
                "zho_Hans": "Chinese (Simplified)",
                "zho_Hant": "Chinese (Traditional)",
                "kor_Hang": "Korean",
                "eng_Latn": "English",
            }.get(nllb_code, nllb_code.split('_')[0].capitalize())

            if prob < 0.90:
                return {
                    "success": False,
                    "error": f"Language detected as {readable_lang} ({prob*100:.0f}% confidence). If this looks wrong, please select manually.",
                    "detected_source_lang": nllb_code,
                    "detected_source_lang_name": readable_lang,
                    "detected_prob": float(prob),
                }

            logger.info(f"Auto-detection successful. Confirmed source language: {nllb_code}")
            cfg["source_lang_override"] = nllb_code

        # ── Smart OCR Selection ──────────────────────────────────────────────
        if cfg.get("ocr_engine") == "auto":
            src = cfg.get("source_lang_override") or cfg.get("source_lang")
            if src == "jpn_Jpan":
                selected_ocr = cfg.get("auto_ocr_japanese") or cfg.get("auto_ocr_asian", "hayai_ocr")
            elif src and "zho" in src:
                selected_ocr = cfg.get("auto_ocr_chinese") or cfg.get("auto_ocr_asian", "baberu_ocr")
            elif src == "kor_Hang":
                selected_ocr = cfg.get("auto_ocr_korean", "pororo")
            else:
                selected_ocr = cfg.get("auto_ocr_others", "baberu_ocr")
            
            logger.info(f"  ✨ Smart OCR Selection: source language is '{src}', choosing engine '{selected_ocr}'")
            cfg["ocr_engine"] = selected_ocr

        # Always inject the resolved source language into the config for the OCR engines
        cfg["source_lang"] = cfg.get("source_lang_override")

        # Load chunk metadata if chunking was used (for deduplication)
        chunk_meta = None
        chunk_meta_path = os.path.join(tmp_dir, "chunk_metadata.json") if tmp_dir else None
        if chunk_meta_path and os.path.exists(chunk_meta_path):
            import json as _json
            with open(chunk_meta_path, "r", encoding="utf-8") as _f:
                chunk_meta = _json.load(_f)
            logger.info("  Chunk dedup enabled: %d chunks, overlap=%dpx",
                        chunk_meta["num_chunks"], chunk_meta["chunk_overlap"])

        output_tmp = tempfile.mkdtemp(prefix="cbz_output_")
        all_bubble_results = []  # list of (BubbleResult, page_num, crop_url)

        # Directory for bubble crop images and blank background cache
        crops_dir = os.path.join(_ROOT, "web", "sessions", "crops", *stem_parts)
        bg_cache_dir = os.path.join(_ROOT, "web", "sessions", "bg_cache", *stem_parts)
        os.makedirs(crops_dir, exist_ok=True)
        os.makedirs(bg_cache_dir, exist_ok=True)

        # ── STANDARD MODULAR PIPELINE ──────────────────────────────────────────
        all_bubble_results = _process_pages_standard(
            images, output_tmp, crops_dir, bg_cache_dir, cbz_name, series,
            cfg, logger, progress_callback, total_pages,
            chunk_meta=chunk_meta,
        )

        # 5. Reassemble chunks: trim overlap so output has no duplicated content
        if chunk_meta and chunk_meta.get("chunk_overlap", 0) > 0:
            if progress_callback:
                progress_callback(960, 1000, text="Trimming chunk overlaps...")
            _reassemble_chunks(output_tmp, chunk_meta, logger, all_bubble_results)

        # 6. Repack translated images into output CBZ (with optional compression)
        os.makedirs(os.path.dirname(output_cbz), exist_ok=True)
        compress_fmt, compress_q = normalize_compression_options(
            compress_output=bool(cfg.get("compress_output", False)),
            output_format=cfg.get("output_format", "webp"),
            output_quality=cfg.get("output_quality", 85),
            preset=cfg.get("compression_preset"),
        )
        if compress_fmt != "none":
            logger.info("  Compressing output images (%s, quality=%d)...", compress_fmt, compress_q)
            if progress_callback:
                progress_callback(975, 1000, text=f"Compressing output ({compress_fmt.upper()})...")
        elif progress_callback:
            progress_callback(980, 1000, text="Repacking CBZ...")
        repack_cbz(output_tmp, output_cbz, compress_format=compress_fmt, compress_quality=compress_q)
        if progress_callback:
            progress_callback(1000, 1000, text="Finalizing...")
        logger.info("  ✓ Output CBZ: %s (%.2f MB)", output_cbz, os.path.getsize(output_cbz) / 1e6)

        # 6. Save session bubble data for review page
        _save_session_data(
            cbz_name,
            all_bubble_results,
            series,
            chunk_meta=chunk_meta,
            cbz_path=str(Path(cbz_path).resolve()),
        )

        elapsed = time.time() - start_time
        return {
            "success":     True,
            "output_path": output_cbz,
            "num_bubbles": len(all_bubble_results),
            "elapsed":     elapsed,
        }

    except Exception as exc:
        elapsed = time.time() - start_time
        logger.error("FAILED %s: %s", cbz_name, exc, exc_info=True)
        return {
            "success": False,
            "error":   str(exc),
            "elapsed": elapsed,
        }
    finally:
        if tmp_dir:
            shutil.rmtree(tmp_dir, ignore_errors=True)
        if output_tmp:
            shutil.rmtree(output_tmp, ignore_errors=True)


# ── Chunk reassembly (trim overlap for clean output) ────────────────────────

def _find_safe_seam(h_A: int, actual_overlap: int, bubbles_A: list, bubbles_B: list) -> int:
    """Find a vertical cut position inside *actual_overlap* that avoids cutting any bubble."""
    if actual_overlap <= 0:
        return 0

    def _region_y_bounds(region, use_mask: bool) -> tuple:
        if use_mask:
            pts = getattr(region, "mask_pts", None)
            if pts is not None and len(pts) >= 3:
                ys = [p[1] for p in pts]
                return int(min(ys)), int(max(ys))
        return int(region.y), int(region.y + region.h)

    def _best_gap(use_mask: bool, paddings: tuple):
        for padding in paddings:
            intervals = []

            for region in bubbles_A:
                ry1, ry2 = _region_y_bounds(region, use_mask)
                y_start = ry1 - (h_A - actual_overlap) - padding
                y_end = ry2 - (h_A - actual_overlap) + padding
                if y_end > 0 and y_start < actual_overlap:
                    intervals.append([max(0, y_start), min(actual_overlap, y_end)])

            for region in bubbles_B:
                ry1, ry2 = _region_y_bounds(region, use_mask)
                y_start = ry1 - padding
                y_end = ry2 + padding
                if y_end > 0 and y_start < actual_overlap:
                    intervals.append([max(0, y_start), min(actual_overlap, y_end)])

            if not intervals:
                return actual_overlap // 2

            intervals.sort(key=lambda x: x[0])
            merged = []
            for iv in intervals:
                if not merged or iv[0] > merged[-1][1]:
                    merged.append(iv)
                else:
                    merged[-1][1] = max(merged[-1][1], iv[1])

            gaps = []
            if merged[0][0] > 0:
                gaps.append((0, merged[0][0]))
            for i in range(len(merged) - 1):
                gaps.append((merged[i][1], merged[i + 1][0]))
            if merged[-1][1] < actual_overlap:
                gaps.append((merged[-1][1], actual_overlap))

            if gaps:
                best_gap = max(gaps, key=lambda g: g[1] - g[0])
                return (best_gap[0] + best_gap[1]) // 2
        return None

    # 1. Prefer cutting cleanly outside full bubble polygons (avoids slicing bubble borders & English text)
    seam = _best_gap(use_mask=True, paddings=(30, 15, 0))
    if seam is not None:
        return seam

    # 2. If bubble outlines overlap in Y, fall back to cutting cleanly between text boxes
    seam = _best_gap(use_mask=False, paddings=(50, 30, 15, 0))
    if seam is not None:
        return seam

    return actual_overlap // 2


def _compute_chunk_seams(chunk_meta: dict, bubbles_by_chunk: dict) -> list:
    """Return per-boundary seam offsets (reusing cached seams if already computed)."""
    chunks_info = chunk_meta.get("chunks", [])
    num_chunks = len(chunks_info)
    overlap = chunk_meta.get("chunk_overlap", 0)
    if num_chunks <= 1 or overlap <= 0:
        return []

    cached = chunk_meta.get("seams")
    if isinstance(cached, list) and len(cached) == num_chunks - 1:
        return cached

    seams = []
    for idx in range(num_chunks - 1):
        cinfo_A = chunks_info[idx]
        cinfo_B = chunks_info[idx + 1]
        h_A = cinfo_A["y_end"] - cinfo_A["y_start"]
        actual_overlap = cinfo_A["y_end"] - cinfo_B["y_start"]
        if actual_overlap <= 0:
            seams.append(0)
            continue
        seams.append(_find_safe_seam(
            h_A, actual_overlap,
            bubbles_by_chunk.get(idx, []),
            bubbles_by_chunk.get(idx + 1, []),
        ))
    return seams


def _chunk_kept_y_range(idx: int, chunk_meta: dict, seams: list) -> tuple:
    """Return (keep_top, keep_bottom) in chunk-local y coords after seam trimming."""
    chunks_info = chunk_meta.get("chunks", [])
    num_chunks = len(chunks_info)
    cinfo = chunks_info[idx]
    h = cinfo["y_end"] - cinfo["y_start"]
    keep_top = 0
    keep_bottom = h

    if idx > 0:
        actual_overlap = chunks_info[idx - 1]["y_end"] - cinfo["y_start"]
        if actual_overlap > 0:
            keep_top = seams[idx - 1]
    if idx < num_chunks - 1:
        actual_overlap = cinfo["y_end"] - chunks_info[idx + 1]["y_start"]
        if actual_overlap > 0:
            keep_bottom = h - (actual_overlap - seams[idx])
    return keep_top, keep_bottom


def _region_in_kept_range(region, idx: int, num_chunks: int, keep_top: int, keep_bottom: int) -> bool:
    cy = region.y + region.h * 0.5
    if idx == num_chunks - 1:
        return keep_top <= cy <= keep_bottom
    return keep_top <= cy < keep_bottom


def _dedup_global_regions(page_data_list: list, chunks_info: list) -> list:
    """Collect and deduplicate detected bubbles/SFX across overlapping initial chunks in global coords."""
    num_chunks = len(chunks_info)
    candidates = []

    for c_idx, p_data in enumerate(page_data_list):
        cinfo = chunks_info[c_idx]
        y_off = int(cinfo["y_start"])
        c_h = max(1, int(cinfo["y_end"]) - y_off)
        for r in p_data.get("valid_regions", []):
            gy1 = y_off + int(r.y)
            gy2 = gy1 + int(r.h)
            full_x1, full_x2 = int(r.x), int(r.x + r.w)
            full_y1, full_y2 = gy1, gy2
            for attr in ("mask_pts", "text_mask_pts"):
                pts = getattr(r, attr, None)
                if pts is not None and len(pts) >= 3:
                    xs = [int(p[0]) for p in pts]
                    ys = [int(p[1]) + y_off for p in pts]
                    full_x1 = min(full_x1, min(xs))
                    full_x2 = max(full_x2, max(xs))
                    full_y1 = min(full_y1, min(ys))
                    full_y2 = max(full_y2, max(ys))
            local_top = full_y1 - y_off
            local_bot = full_y2 - y_off
            was_clipped = (
                (c_idx > 0 and (r.y <= 10 or local_top <= 6))
                or (c_idx < num_chunks - 1 and ((r.y + r.h) >= c_h - 10 or local_bot >= c_h - 6))
            )
            score = (
                not was_clipped,
                1 if getattr(r, "mask_pts", None) is not None else 0,
                len((r.source_text or "").strip()),
                int(r.w) * int(r.h),
                float(getattr(r, "confidence", 0.0) or 0.0),
            )
            candidates.append({
                "c_idx": c_idx,
                "y_off": y_off,
                "region": r,
                "gx1": int(r.x),
                "gy1": gy1,
                "gx2": int(r.x + r.w),
                "gy2": gy2,
                "full_x1": full_x1,
                "full_x2": full_x2,
                "full_y1": full_y1,
                "full_y2": full_y2,
                "was_clipped": was_clipped,
                "score": score,
            })

    candidates.sort(key=lambda item: item["score"], reverse=True)
    kept = []
    for cand in candidates:
        c_area = max(1, (cand["gx2"] - cand["gx1"]) * (cand["gy2"] - cand["gy1"]))
        is_dup = False
        for prev_idx, prev in enumerate(kept):
            if prev["c_idx"] == cand["c_idx"]:
                continue
            ix1 = max(cand["gx1"], prev["gx1"])
            iy1 = max(cand["gy1"], prev["gy1"])
            ix2 = min(cand["gx2"], prev["gx2"])
            iy2 = min(cand["gy2"], prev["gy2"])
            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
            if inter <= 0:
                continue
            p_area = max(1, (prev["gx2"] - prev["gx1"]) * (prev["gy2"] - prev["gy1"]))
            union = c_area + p_area - inter
            min_w = max(1, min(cand["gx2"] - cand["gx1"], prev["gx2"] - prev["gx1"]))
            min_h = max(1, min(cand["gy2"] - cand["gy1"], prev["gy2"] - prev["gy1"]))
            is_seam_clipped_dup = (
                cand["was_clipped"]
                and not prev["was_clipped"]
                and (iy2 - iy1) >= 0.55 * min_h
                and (ix2 - ix1) >= 0.45 * min_w
            )
            if is_seam_clipped_dup:
                is_dup = True
                break
            text_dup = is_overlapping_text_duplicate(
                (cand["gx1"], cand["gy1"], cand["gx2"], cand["gy2"]),
                getattr(cand["region"], "source_text", ""),
                (prev["gx1"], prev["gy1"], prev["gx2"], prev["gy2"]),
                getattr(prev["region"], "source_text", ""),
            )
            if text_dup == "a":
                is_dup = True
                break
            if text_dup == "b" and (not cand["was_clipped"] or prev["was_clipped"]):
                c_reg = cand["region"]
                p_reg = prev["region"]
                if c_reg.bubble_id == -1 and p_reg.bubble_id != -1:
                    if p_reg.mask_pts is None or DetectorMixin._mask_covers_box(
                        p_reg.mask_pts, c_reg.x, c_reg.y, c_reg.x + c_reg.w, c_reg.y + c_reg.h
                    ):
                        c_reg.bubble_id = p_reg.bubble_id
                        if c_reg.mask_pts is None:
                            c_reg.mask_pts = p_reg.mask_pts
                kept[prev_idx] = cand
                is_dup = True
                break
            if (inter / max(1, union)) > 0.35 or inter > 0.55 * min(c_area, p_area):
                prev["gx1"] = min(prev["gx1"], cand["gx1"])
                prev["gx2"] = max(prev["gx2"], cand["gx2"])
                prev["gy1"] = min(prev["gy1"], cand["gy1"])
                prev["gy2"] = max(prev["gy2"], cand["gy2"])
                prev["full_x1"] = min(prev["full_x1"], cand["full_x1"])
                prev["full_x2"] = max(prev["full_x2"], cand["full_x2"])
                prev["full_y1"] = min(prev["full_y1"], cand["full_y1"])
                prev["full_y2"] = max(prev["full_y2"], cand["full_y2"])
                is_dup = True
                break
        if not is_dup:
            kept.append(cand)
    return kept


def _compute_dynamic_page_cuts(chunk_meta: dict, global_items: list) -> list:
    """
    Compute global Y cut coordinates [0, G_0, ..., total_height] that never split
    a bubble or detected SFX across two pages (moving cuts up or down when needed).
    """
    chunks_info = chunk_meta.get("chunks", [])
    num_chunks = len(chunks_info)
    total_height = int(chunk_meta.get("total_stitched_height") or chunks_info[-1]["y_end"])
    if num_chunks <= 1:
        return [0, total_height]

    chunk_h = max(400, int(chunk_meta.get("chunk_height") or (chunks_info[0]["y_end"] - chunks_info[0]["y_start"])))
    overlap = max(0, int(chunk_meta.get("chunk_overlap", 0)))
    min_page_h = max(350, int(chunk_h * 0.30))
    search_radius = max(overlap, min(1400, max(700, int(chunk_h * 0.55))))

    def _find_clean_cut(lo: int, hi: int, ov_start: int, ov_end: int, nominal: int) -> int:
        if lo >= hi:
            return int(nominal)
        for use_full in (True, False):
            for padding in (30, 15, 6, 0):
                intervals = []
                for item in global_items:
                    y1 = (item["full_y1"] if use_full else item["gy1"]) - padding
                    y2 = (item["full_y2"] if use_full else item["gy2"]) + padding
                    if y2 > lo and y1 < hi:
                        intervals.append([max(lo, y1), min(hi, y2)])

                if not intervals:
                    if lo <= nominal <= hi:
                        return int(nominal)
                    return int(max(lo, min(hi, nominal)))

                intervals.sort(key=lambda iv: iv[0])
                merged = []
                for iv in intervals:
                    if not merged or iv[0] > merged[-1][1]:
                        merged.append(iv)
                    else:
                        merged[-1][1] = max(merged[-1][1], iv[1])

                gaps = []
                if merged[0][0] > lo:
                    gaps.append((lo, merged[0][0]))
                for i in range(len(merged) - 1):
                    if merged[i + 1][0] > merged[i][1]:
                        gaps.append((merged[i][1], merged[i + 1][0]))
                if merged[-1][1] < hi:
                    gaps.append((merged[-1][1], hi))

                if not gaps:
                    continue

                # Prefer a clean gap inside the original overlap window first
                if ov_end > ov_start:
                    ov_gaps = []
                    for g1, g2 in gaps:
                        og1, og2 = max(g1, ov_start), min(g2, ov_end)
                        if og2 > og1:
                            ov_gaps.append((og1, og2))
                    if ov_gaps:
                        best_ov = max(ov_gaps, key=lambda g: g[1] - g[0])
                        return int((best_ov[0] + best_ov[1]) // 2)

                # Otherwise shift cut to the nearest bubble-free / SFX-free gap (up or down page)
                best_cand = None
                best_dist = float("inf")
                best_width = -1
                for g1, g2 in gaps:
                    pad_keep = min(24, (g2 - g1) // 2)
                    if g2 <= nominal:
                        cand = g2 - pad_keep
                    elif g1 >= nominal:
                        cand = g1 + pad_keep
                    else:
                        cand = max(g1 + pad_keep, min(g2 - pad_keep, nominal))
                    dist = abs(cand - nominal)
                    width = g2 - g1
                    if dist < best_dist or (dist == best_dist and width > best_width):
                        best_dist = dist
                        best_width = width
                        best_cand = cand
                if best_cand is not None:
                    return int(best_cand)
        return int(max(lo, min(hi, nominal)))

    cuts = [0]
    for idx in range(num_chunks - 1):
        c_A = chunks_info[idx]
        c_B = chunks_info[idx + 1]
        ov_start = int(c_B["y_start"])
        ov_end = int(c_A["y_end"])
        nominal = (ov_start + ov_end) // 2 if ov_end > ov_start else ov_end
        lo = max(cuts[-1] + min_page_h, nominal - search_radius)
        hi = min(total_height - (num_chunks - 1 - idx) * min_page_h, nominal + search_radius)
        cuts.append(_find_clean_cut(lo, hi, ov_start, ov_end, nominal))
    cuts.append(total_height)
    return cuts


def _shift_region_y(region, shift_y: int, max_h: int) -> None:
    """Translate a region's vertical coordinates and polygons by *shift_y* inside a cut page."""
    region.y = max(0, int(round(region.y + shift_y)))
    if region.y + region.h > max_h and region.y < max_h:
        region.h = max(1, min(region.h, max_h - region.y))
    for attr in ("mask_pts", "text_mask_pts"):
        pts = getattr(region, attr, None)
        if pts is None or len(pts) < 3:
            continue
        shifted = []
        for p in pts:
            sy = max(0, min(max_h - 1, int(round(p[1] + shift_y))))
            shifted.append([int(p[0]), sy])
        setattr(region, attr, shifted)
    region._seam_y_range = None


def _apply_dynamic_page_cuts(page_data_list: list, chunk_meta: dict, logger: logging.Logger) -> None:
    """Re-slice in-memory chunks at bubble-free & SFX-free cuts and reassign deduplicated regions."""
    from PIL import Image

    chunks_info = chunk_meta.get("chunks", [])
    num_chunks = len(chunks_info)
    if num_chunks <= 1 or len(page_data_list) != num_chunks:
        return
    if any(p.get("image") is None for p in page_data_list):
        return

    global_items = _dedup_global_regions(page_data_list, chunks_info)
    cuts = _compute_dynamic_page_cuts(chunk_meta, global_items)

    orig_slices = [
        (int(cinfo["y_start"]), int(cinfo["y_end"]), p_data["image"])
        for cinfo, p_data in zip(chunks_info, page_data_list)
    ]
    img_w = orig_slices[0][2].width

    new_images = []
    for k in range(num_chunks):
        y1, y2 = cuts[k], cuts[k + 1]
        new_h = max(1, y2 - y1)
        oy1, oy2, oimg = orig_slices[k]
        if oy1 <= y1 and y2 <= oy2:
            new_img = oimg.crop((0, y1 - oy1, img_w, y2 - oy1))
        else:
            new_img = Image.new("RGB", (img_w, new_h), (0, 0, 0))
            for sy1, sy2, simg in orig_slices:
                iy1, iy2 = max(y1, sy1), min(y2, sy2)
                if iy2 > iy1:
                    strip = simg.crop((0, iy1 - sy1, img_w, iy2 - sy1))
                    new_img.paste(strip, (0, iy1 - y1))
        new_images.append(new_img)

    regions_by_chunk = [[] for _ in range(num_chunks)]
    for item in global_items:
        gcy = (item["gy1"] + item["gy2"]) * 0.5
        target_k = num_chunks - 1
        for k in range(num_chunks - 1):
            if gcy < cuts[k + 1]:
                target_k = k
                break
        r = item["region"]
        r.x = int(item["gx1"])
        r.y = int(item["gy1"] - item["y_off"])
        r.w = max(1, int(item["gx2"] - item["gx1"]))
        r.h = max(1, int(item["gy2"] - item["gy1"]))
        new_h = max(1, cuts[target_k + 1] - cuts[target_k])
        _shift_region_y(r, item["y_off"] - cuts[target_k], new_h)
        if item.get("was_clipped") and r.mask_pts is not None:
            try:
                import numpy as np
                from core.pipeline.detectors import DetectorMixin

                bx1 = max(0, int(item["full_x1"]))
                bx2 = min(img_w, int(item["full_x2"]) + 1)
                by1 = max(0, int(item["full_y1"] - cuts[target_k]))
                by2 = min(new_h, int(item["full_y2"] - cuts[target_k]) + 1)
                if bx2 - bx1 >= 12 and by2 - by1 >= 12:
                    full_poly = DetectorMixin._extract_rtdetr_bubble_poly(
                        np.array(new_images[target_k]), bx1, by1, bx2, by2
                    )
                    if full_poly is not None and DetectorMixin._mask_covers_box(
                        full_poly, r.x, r.y, r.x + r.w, r.y + r.h
                    ):
                        px1, py1 = int(np.min(full_poly[:, 0])), int(np.min(full_poly[:, 1]))
                        px2, py2 = int(np.max(full_poly[:, 0])) + 1, int(np.max(full_poly[:, 1])) + 1
                        collides = False
                        for o_item in global_items:
                            if o_item["region"] is r:
                                continue
                            ox1 = int(o_item["gx1"])
                            ox2 = int(o_item["gx2"])
                            oy1 = int(o_item["gy1"] - cuts[target_k])
                            oy2 = int(o_item["gy2"] - cuts[target_k])
                            ix1, iy1 = max(px1, ox1), max(py1, oy1)
                            ix2, iy2 = min(px2, ox2), min(py2, oy2)
                            if ix2 > ix1 and iy2 > iy1:
                                inter = (ix2 - ix1) * (iy2 - iy1)
                                o_area = max(1, (ox2 - ox1) * (oy2 - oy1))
                                if inter > 0.20 * o_area:
                                    collides = True
                                    break
                        if not collides:
                            r.mask_pts = full_poly.astype(int).tolist()
            except Exception:
                pass
        regions_by_chunk[target_k].append(r)

    total_kept = 0
    for k in range(num_chunks):
        regs = sorted(regions_by_chunk[k], key=lambda r: (r.y, r.x))
        valid_regs = [r for r in regs if not (not (r.source_text or "").strip() and r.bubble_id == -1)]
        page_data_list[k]["image"] = new_images[k]
        page_data_list[k]["regions"] = regs
        page_data_list[k]["valid_regions"] = valid_regs
        chunks_info[k]["y_start"] = cuts[k]
        chunks_info[k]["y_end"] = cuts[k + 1]
        chunks_info[k]["height"] = cuts[k + 1] - cuts[k]
        total_kept += len(valid_regs)

    chunk_meta["seams"] = [0] * (num_chunks - 1)
    chunk_meta["dynamic_cut_applied"] = True
    chunk_meta["already_trimmed"] = True
    logger.info(
        "  [Dynamic Page Cut] Adjusted %d chunk boundaries cleanly (%d bubbles/SFX assigned, 0 split cuts).",
        num_chunks - 1, total_kept,
    )


def _reassemble_chunks(output_dir: str, chunk_meta: dict, logger: logging.Logger, all_bubble_results: list = None):
    """
    After translating overlapping chunks, trim the overlap regions so the
    final output has no duplicated content.

    Strategy: for each pair of adjacent chunks, split the overlap zone at
    a bubble-free safe seam. The earlier chunk keeps its top portion (up to
    the seam), and the later chunk keeps its bottom portion (from the seam
    down). This gives the cleanest seam because each bubble is fully
    contained in the chunk where it appeared most completely.
    """
    from PIL import Image

    overlap = chunk_meta.get("chunk_overlap", 0)
    chunks_info = chunk_meta.get("chunks", [])
    num_chunks = len(chunks_info)

    if num_chunks <= 1 or overlap <= 0 or chunk_meta.get("already_trimmed"):
        return

    # Map bubbles to chunks
    bubbles_by_chunk = {i: [] for i in range(num_chunks)}
    if all_bubble_results:
        for br, region, page_num, crop_url in all_bubble_results:
            idx = page_num - 1
            if 0 <= idx < num_chunks:
                bubbles_by_chunk[idx].append(region)

    seams = _compute_chunk_seams(chunk_meta, bubbles_by_chunk)
    chunk_meta["seams"] = seams

    if all_bubble_results is not None:
        all_bubble_results[:] = [
            item for item in all_bubble_results
            if not (0 <= (item[2] - 1) < num_chunks)
            or _region_in_kept_range(
                item[1], item[2] - 1, num_chunks,
                *_chunk_kept_y_range(item[2] - 1, chunk_meta, seams),
            )
        ]

    logger.info("Reassembling %d chunks using dynamic seam carving...", num_chunks)

    import concurrent.futures

    def _trim_one_chunk(idx: int, cinfo: dict):
        chunk_file = cinfo["file"]
        out_name = f"page_{idx + 1:04d}.png"
        out_path = os.path.join(output_dir, out_name)

        if not os.path.exists(out_path):
            out_name = chunk_file
            out_path = os.path.join(output_dir, out_name)
        if not os.path.exists(out_path):
            logger.warning("  Reassemble: cannot find output for chunk %d, skipping", idx)
            return

        try:
            with Image.open(out_path) as img:
                w, h = img.size

                crop_top = 0
                crop_bottom = h

                if idx > 0:
                    prev_cinfo = chunks_info[idx - 1]
                    actual_overlap = prev_cinfo["y_end"] - cinfo["y_start"]
                    if actual_overlap > 0:
                        crop_top = seams[idx - 1]

                if idx < num_chunks - 1:
                    next_cinfo = chunks_info[idx + 1]
                    actual_overlap = cinfo["y_end"] - next_cinfo["y_start"]
                    if actual_overlap > 0:
                        crop_bottom = h - (actual_overlap - seams[idx])

                if (crop_top == 0 and crop_bottom == h) or crop_bottom <= crop_top:
                    return

                cropped = img.crop((0, crop_top, w, crop_bottom))

            cropped.save(out_path, format="PNG", compress_level=1)
            logger.debug("  Chunk %d: trimmed y[%d:%d] → %dpx",
                         idx, crop_top, crop_bottom, crop_bottom - crop_top)
        except Exception as e:
            logger.warning("  Reassemble error on chunk %d: %s", idx, e)

    max_workers = min(12, os.cpu_count() or 4, max(1, num_chunks))
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        list(pool.map(lambda pair: _trim_one_chunk(pair[0], pair[1]), enumerate(chunks_info)))

    logger.info("Chunk reassembly complete — overlap trimmed from output.")


# ── Chunk deduplication helper ──────────────────────────────────────────────

def _is_duplicate_bubble(
    bubble_y: int,
    bubble_text: str,
    chunk_idx: int,
    chunk_meta: dict,
    seen_bubbles: list,
    proximity_px: int = 50,
    text_threshold: float = 0.3,
) -> bool:
    """
    Check if a bubble at *bubble_y* (in chunk-local coords) with *bubble_text*
    was already processed in a previous chunk's overlap region.

    *seen_bubbles* is a list of (global_y, text) from all prior chunks.
    Returns True if this bubble should be skipped (duplicate).
    """
    # Disable deduplication for chunks to prevent blank bubbles at seams.
    # We rely on _reassemble_chunks using a dynamic seam to crop the overlap cleanly.
    return False

    chunks = chunk_meta.get("chunks", [])
    if chunk_idx >= len(chunks):
        return False

    current_chunk = chunks[chunk_idx]
    overlap = chunk_meta.get("chunk_overlap", 0)

    # Only check bubbles in the overlap region (top of current chunk)
    if bubble_y > overlap:
        return False  # bubble is below overlap zone — definitely new

    # Convert to global y
    global_y = current_chunk["y_start"] + bubble_y

    # Check against previously seen bubbles
    try:
        import editdistance
        has_editdist = True
    except ImportError:
        has_editdist = False

    for prev_global_y, prev_text in seen_bubbles:
        # Position proximity check
        if abs(global_y - prev_global_y) > proximity_px:
            continue

        # Text similarity check (case-insensitive so 'Studio' matches '黑鸟社 studio')
        bt_low = bubble_text.lower()
        pt_low = prev_text.lower()
        if has_editdist:
            max_len = max(len(bt_low), len(pt_low), 1)
            dist = editdistance.eval(bt_low, pt_low)
            similarity = 1.0 - (dist / max_len)
        else:
            # Fallback: exact match or substring
            similarity = 1.0 if bt_low == pt_low else (
                0.8 if (bt_low in pt_low or pt_low in bt_low) else 0.0
            )

        if similarity >= (1.0 - text_threshold):
            return True  # duplicate

    return False


def _bubble_to_global_y(bubble_y: int, chunk_idx: int, chunk_meta: dict) -> int:
    """Convert a chunk-local y coordinate to a global stitched y coordinate."""
    if not chunk_meta:
        return bubble_y
    chunks = chunk_meta.get("chunks", [])
    if chunk_idx >= len(chunks):
        return bubble_y
    return chunks[chunk_idx]["y_start"] + bubble_y


def _process_pages_standard(
    images, output_tmp, crops_dir, bg_cache_dir, cbz_name, series,
    cfg, logger, progress_callback, total_pages,
    chunk_meta=None,
):
    """Process all pages using the existing Inpainter + Translator pipeline."""
    from core.translator import Translator, BubbleResult

    translator = Translator(series=series, cfg=cfg)
    inpainter  = Inpainter(cfg=cfg)
    font_cfg   = _get_font_cfg(cfg, series)
    inpaint_engine = cfg.get("inpaint_engine", "lama")

    all_bubble_results = []
    seen_bubbles = []  # list of (global_y, source_text) for dedup
    
    # We'll store intermediate results per page to process in phases
    # Phase Data: { page_num, img_path, regions, pil_image }
    page_data_list = []

    # ── Phase 1: OCR All Pages ───────────────────────────────────────────────
    ocr_engine_active = str(cfg.get("ocr_engine", "auto")).lower()
    is_hybrid_vlm = ocr_engine_active in ("hybrid_qwen3_vl", "hybrid_qwen", "ppocr_qwen3")
    is_pure_vlm = ocr_engine_active in ("qwen3_vl", "qwen25_vl", "qwen2.5-vl", "qwen_vl")
    is_batch_hayai = (ocr_engine_active == "hayai_ocr") and len(images) > 1
    use_split_phase = is_hybrid_vlm or is_pure_vlm or is_batch_hayai
    logger.info("━━━ Phase 1: Extracting text (det=%s, ocr=%s)...", cfg.get("detection_engine", "auto"), ocr_engine_active)

    def _open_rgb(path: str):
        with Image.open(path) as im:
            return im.convert("RGB")

    import concurrent.futures
    prefetch_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2)
    prefetch_futs = {}
    prefetch_ahead = 3
    for pf_i in range(min(prefetch_ahead, len(images))):
        prefetch_futs[pf_i] = prefetch_pool.submit(_open_rgb, images[pf_i])

    def _get_prefetched(idx: int):
        nxt = idx + prefetch_ahead
        if nxt < len(images) and nxt not in prefetch_futs:
            prefetch_futs[nxt] = prefetch_pool.submit(_open_rgb, images[nxt])
        fut = prefetch_futs.pop(idx, None)
        return fut.result() if fut is not None else _open_rgb(images[idx])

    try:
        if use_split_phase:
            # Sub-phase 1a: Detect across all pages first (plus fast PP-OCRv5 in hybrid mode)
            detected_pages = []
            for page_idx, img_path in enumerate(images):
                page_num = page_idx + 1
                logger.info("  Detect Page %d/%d: %s", page_num, total_pages, Path(img_path).name)
                try:
                    pre_img = _get_prefetched(page_idx)
                    image, raw_regions = inpainter.detect_only(img_path, image=pre_img)
                    if is_hybrid_vlm and raw_regions:
                        from core.paddleocr_wrapper import run_paddle_ocr_on_regions

                        raw_regions = run_paddle_ocr_on_regions(image, raw_regions, cfg, use_v5=True)
                    detected_pages.append((page_idx, page_num, img_path, image, raw_regions))
                except Exception as e:
                    logger.error("  Detection Error on page %d: %s", page_num, e)
                    detected_pages.append((page_idx, page_num, img_path, None, []))
                if progress_callback:
                    pct_prog = int(350 * (page_idx + 1) / max(1, total_pages))
                    progress_callback(pct_prog, 1000, text=f"Detecting Page {page_num}/{total_pages}")

            inpainter.unload_detectors()
            try:
                from core.paddleocr_wrapper import unload_paddle_models
                unload_paddle_models()
            except ImportError:
                pass

            # Sub-phase 1b: Run global batched OCR across all pages (35% -> 68%)
            if is_batch_hayai:
                hayai_items = [(im, regs) for _pi, _pn, _ip, im, regs in detected_pages if im is not None and regs]
                try:
                    if hayai_items:
                        def _hayai_prog(done_c, total_c):
                            if progress_callback and total_c > 0:
                                pct_prog = 350 + int(330 * done_c / total_c)
                                progress_callback(
                                    pct_prog, 1000,
                                    text=f"Hayai OCR: {done_c}/{total_c} text crops ({len(hayai_items)} pages)...",
                                )
                        inpainter.run_hayai_ocr_batch(hayai_items, progress_callback=_hayai_prog)
                except Exception as e:
                    logger.warning("  [Hayai OCR] Global batch failed (%s); falling back to per-page OCR.", e)
            else:
                src_lang_hint = cfg.get("source_lang_override") or cfg.get("source_lang") or ""
                if is_hybrid_vlm:
                    vlm_items = []
                    total_regs = 0
                    hard_regs = 0
                    for _pi, _pn, _ip, im, regs in detected_pages:
                        if im is None or not regs:
                            continue
                        total_regs += len(regs)
                        hard = [r for r in regs if inpainter.needs_vlm_ocr(im, r, source_lang=src_lang_hint)]
                        if hard:
                            hard_regs += len(hard)
                            vlm_items.append((im, hard))
                    logger.info("  [Hybrid OCR] Escalating %d/%d hard regions to Qwen3-VL-2B (keeping %d clean PP-OCRv5 reads).", hard_regs, total_regs, total_regs - hard_regs)
                else:
                    vlm_items = [(im, regs) for _pi, _pn, _ip, im, regs in detected_pages if im is not None]

                try:
                    if vlm_items:
                        def _qwen_prog(done_c, total_c):
                            if progress_callback and total_c > 0:
                                pct_prog = 350 + int(330 * done_c / total_c)
                                progress_callback(
                                    pct_prog, 1000,
                                    text=f"Qwen3-VL OCR: {done_c}/{total_c} crops...",
                                )
                        inpainter.run_qwen_vl_batch(vlm_items, progress_callback=_qwen_prog)
                except Exception as e:
                    logger.warning("  [Qwen3-VL] Global batch failed (%s); falling back to per-page OCR.", e)

            ocr_label = "Hayai OCR" if is_batch_hayai else "Qwen3-VL OCR"
            for page_idx, page_num, img_path, image, raw_regions in detected_pages:
                logger.info("  %s Filter Page %d/%d: %s", ocr_label, page_num, total_pages, Path(img_path).name)
                try:
                    if image is None:
                        raise RuntimeError("Page detection failed")
                    if any(r.source_text and r.source_text.strip() for r in raw_regions) or not raw_regions:
                        regions = inpainter.filter_and_normalize_regions(image, raw_regions)
                    else:
                        regions = inpainter.ocr_and_filter(image, raw_regions)
                    valid_regions_for_page = []
                    for region in regions:
                        if not region.source_text.strip() and region.bubble_id == -1:
                            continue
                        if chunk_meta and _is_duplicate_bubble(region.y, region.source_text, page_idx, chunk_meta, seen_bubbles):
                            continue
                        region.font_cfg = font_cfg
                        valid_regions_for_page.append(region)
                        if chunk_meta:
                            global_y = _bubble_to_global_y(region.y, page_idx, chunk_meta)
                            seen_bubbles.append((global_y, region.source_text))
                    page_data_list.append({
                        "page_num": page_num,
                        "img_path": img_path,
                        "regions": regions,
                        "valid_regions": valid_regions_for_page,
                        "image": image,
                    })
                except Exception as e:
                    logger.error("  OCR Error on page %d: %s", page_num, e)
                    page_data_list.append({"page_num": page_num, "img_path": img_path, "regions": [], "valid_regions": [], "image": None})
                if progress_callback and ((page_idx + 1) % 5 == 0 or page_idx + 1 == total_pages):
                    pct_prog = 680 + int(40 * (page_idx + 1) / max(1, total_pages))
                    progress_callback(pct_prog, 1000, text=f"{ocr_label} Filtering Page {page_num}/{total_pages}")
        else:
            for page_idx, img_path in enumerate(images):
                page_num = page_idx + 1
                logger.info("  OCR Page %d/%d: %s", page_num, total_pages, Path(img_path).name)
                try:
                    pre_img = _get_prefetched(page_idx)
                    image, regions = inpainter.detect_and_ocr(img_path, image=pre_img)

                    valid_regions_for_page = []
                    for b_idx, region in enumerate(regions):
                        if not region.source_text.strip() and region.bubble_id == -1:
                            continue

                        if chunk_meta and _is_duplicate_bubble(region.y, region.source_text, page_idx, chunk_meta, seen_bubbles):
                            continue

                        region.font_cfg = font_cfg
                        valid_regions_for_page.append(region)

                        if chunk_meta:
                            global_y = _bubble_to_global_y(region.y, page_idx, chunk_meta)
                            seen_bubbles.append((global_y, region.source_text))

                    page_data_list.append({
                        "page_num": page_num,
                        "img_path": img_path,
                        "regions": regions,
                        "valid_regions": valid_regions_for_page,
                        "image": image
                    })
                except Exception as e:
                    logger.error("  OCR Error on page %d: %s", page_num, e)
                    page_data_list.append({"page_num": page_num, "img_path": img_path, "regions": [], "valid_regions": [], "image": None})

                if progress_callback:
                    pct_prog = int(720 * (page_idx + 1) / max(1, total_pages))
                    progress_callback(pct_prog, 1000, text=f"Scanning Page {page_num}/{total_pages}")
    finally:
        prefetch_pool.shutdown(wait=False)

    # Unload detection/OCR models to free VRAM for translation/inpainting
    inpainter.unload_models()
    
    # Also unload Paddle if it was used
    try:
        from core.paddleocr_wrapper import unload_paddle_models
        unload_paddle_models()
    except ImportError:
        pass

    # ── Seam-based Chunk Deduplication / Dynamic Page Cut (before Phase 2/3 & session save) ──
    if chunk_meta and chunk_meta.get("chunk_overlap", 0) > 0 and len(page_data_list) > 1:
        num_chunks = len(chunk_meta.get("chunks", []))
        if num_chunks == len(page_data_list):
            if cfg.get("dynamic_page_cut", True):
                _apply_dynamic_page_cuts(page_data_list, chunk_meta, logger)
            else:
                bubbles_by_chunk = {i: p["valid_regions"] for i, p in enumerate(page_data_list)}
                seams = _compute_chunk_seams(chunk_meta, bubbles_by_chunk)
                chunk_meta["seams"] = seams
                pruned_count = 0
                for idx, p_data in enumerate(page_data_list):
                    keep_top, keep_bottom = _chunk_kept_y_range(idx, chunk_meta, seams)
                    kept = [
                        r for r in p_data["valid_regions"]
                        if _region_in_kept_range(r, idx, num_chunks, keep_top, keep_bottom)
                    ]
                    for r in kept:
                        r._seam_y_range = (keep_top, keep_bottom)
                    pruned_count += len(p_data["valid_regions"]) - len(kept)
                    p_data["valid_regions"] = kept
                if pruned_count:
                    logger.info("  Seam dedup: pruned %d overlap-duplicate bubble(s) outside kept seams.", pruned_count)

    # ── Phase 1.5: Continuous SAM 2.1 Small Fallback (runs ONCE after all detection/OCR/SFX & YOLO unload) ──
    if any(
        getattr(r, "bubble_id", -1) == -1 and getattr(r, "sam_prompt_box", None) is not None
        for p_data in page_data_list
        for r in (p_data.get("valid_regions") or p_data.get("regions") or [])
    ):
        try:
            from core.sam_wrapper import apply_continuous_sam_fallback
            if progress_callback:
                progress_callback(720, 1000, text="Refining missed bubbles with SAM 2.1...")
            apply_continuous_sam_fallback(page_data_list, pad=3)
        except Exception as e:
            logger.warning("  [Phase 1.5 SAM] Continuous fallback skipped: %s", e)

    # ── Phase 2: Chapter-Wide Batch Translation ──────────────────────────────
    if cfg.get("translation_engine") == "manual":
        logger.info("  Manual mode: skipping translation phase.")
        for p_data in page_data_list:
            for r in p_data["valid_regions"]:
                r.translated_text = ""
    else:
        all_texts_to_translate = []
        region_map = [] # To map back results: (page_data_idx, region_idx)

        for p_idx, p_data in enumerate(page_data_list):
            for r_idx, region in enumerate(p_data["valid_regions"]):
                all_texts_to_translate.append(region.source_text)
                region_map.append((p_idx, r_idx))

        if all_texts_to_translate:
            logger.info("━━━ Phase 2: Translating (%s) batch of %d bubbles...", cfg.get("translation_engine", "nllb"), len(all_texts_to_translate))
            total_trans = len(all_texts_to_translate)
            if progress_callback:
                progress_callback(720, 1000, text=f"Translating {total_trans} bubbles...")

            # We translate in large chunks (e.g., 100 bubbles) to avoid hitting Gemini output limits
            # but still provide massive context.
            CHUNK_SIZE = 100
            all_translated_results = []
            
            for i in range(0, total_trans, CHUNK_SIZE):
                chunk = all_texts_to_translate[i : i + CHUNK_SIZE]
                done_t = min(i + CHUNK_SIZE, total_trans)
                logger.info("  Translating batch chunk %d-%d/%d...", i+1, done_t, total_trans)
                chunk_results = translator.translate_batch(chunk)
                all_translated_results.extend(chunk_results)
                if progress_callback:
                    pct_prog = 720 + int(100 * done_t / max(1, total_trans))
                    progress_callback(pct_prog, 1000, text=f"Translating {done_t}/{total_trans} bubbles...")

            # Apply results back to regions
            for (p_idx, r_idx), result in zip(region_map, all_translated_results):
                page_data_list[p_idx]["valid_regions"][r_idx].translated_text = result.translated_text
                # We'll store the result object for later too
                page_data_list[p_idx]["valid_regions"][r_idx]._result = result
        else:
            logger.info("━━━ Phase 2: No text found to translate.")

        if progress_callback:
            progress_callback(820, 1000, text="Translation complete.")

    # Unload translation model to free VRAM for inpainting
    translator.unload()
    
    # Aggressive VRAM Cleanup before Inpainting
    try:
        import torch
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("[VRAM] Flushed GPU cache to prepare for inpainting.")
    except:
        pass

    # ── Phase 3: Inpaint & Render All Pages ──────────────────────────────────
    logger.info("━━━ Phase 3: Inpainting (%s) and Rendering final pages...", inpaint_engine)
    use_yuzumarker = inpainter.cfg.get("font_detection_engine") == "yuzumarker"
    if use_yuzumarker:
        print("\n[AI] Using Yuzumarker Font Detection for rendering.")

    def _render_one_page(page_idx: int, p_data: dict) -> tuple:
        page_num = p_data["page_num"]
        img_path = p_data["img_path"]
        image = p_data["image"]
        regions = p_data["regions"]
        valid_regions = p_data["valid_regions"]
        page_results = []

        if not image:
            return page_idx, page_num, page_results

        try:
            if inpaint_engine in ("lama", "aot", "solid", "ogkalu", "panelcleaner") and regions:
                inpainted = inpainter.inpaint(image, regions)
            else:
                inpainted = image.copy()

            bg_cache_path = os.path.join(bg_cache_dir, f"page_{page_num:04d}.png")
            inpainted.save(bg_cache_path, format="PNG", compress_level=1)

            out_page = os.path.join(output_tmp, Path(img_path).stem + ".png")
            final = inpainter.render_text(inpainted, regions)
            final.save(out_page, format="PNG", compress_level=1)

            from core.translator import BubbleResult
            is_manual = cfg.get("translation_engine") == "manual"
            for b_idx, region in enumerate(valid_regions):
                crop_url = _save_crop(image, region, page_num, b_idx, crops_dir, cbz_name)
                if is_manual:
                    res = BubbleResult(region.source_text, "", "", 0.0, "manual", False, False, None)
                else:
                    trans_result = getattr(region, "_result", None)
                    res = BubbleResult(
                        source_text=region.source_text,
                        translated_text=trans_result.translated_text if trans_result else "",
                        source_lang=trans_result.source_lang if trans_result else "",
                        confidence=getattr(region, "confidence", 0.85),
                        source="inpainter_ocr",
                        approved=False,
                        edited=False,
                        memory_id=None,
                    )
                if res:
                    page_results.append((res, region, page_num, crop_url))
        except Exception as exc:
            logger.error("  Render Error on page %d: %s", page_num, exc)
            import shutil as _sh
            out_page = os.path.join(output_tmp, Path(img_path).name)
            _sh.copy2(img_path, out_page)

        return page_idx, page_num, page_results

    use_text_seg_p3 = str(cfg.get("text_mask_engine", "default") or "default").strip().lower() == "manga_text_seg_2025"
    can_parallel_phase3 = (
        inpaint_engine in ("solid", "none", "")
        and not use_yuzumarker
        and not use_text_seg_p3
        and len(page_data_list) > 1
    )
    if can_parallel_phase3:
        import concurrent.futures
        max_workers = min(8, os.cpu_count() or 4, len(page_data_list))
        logger.info("  [Parallel Phase 3] Rendering %d pages across %d worker threads...", len(page_data_list), max_workers)
        per_page = {}
        done_count = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [pool.submit(_render_one_page, idx, pd) for idx, pd in enumerate(page_data_list)]
            for fut in concurrent.futures.as_completed(futures):
                p_idx, p_num, p_res = fut.result()
                per_page[p_idx] = p_res
                done_count += 1
                if progress_callback:
                    pct_prog = 820 + int(140 * done_count / max(1, total_pages))
                    progress_callback(pct_prog, 1000, text=f"Rendering Page {done_count}/{total_pages}")
        for idx in sorted(per_page):
            all_bubble_results.extend(per_page[idx])
    else:
        for page_idx, p_data in enumerate(page_data_list):
            logger.info("  Render Page %d/%d", p_data["page_num"], total_pages)
            _, p_num, p_res = _render_one_page(page_idx, p_data)
            all_bubble_results.extend(p_res)
            if progress_callback:
                pct_prog = 820 + int(140 * (page_idx + 1) / max(1, total_pages))
                progress_callback(pct_prog, 1000, text=f"Rendering Page {p_num}/{total_pages}")

    try:
        os.makedirs(bg_cache_dir, exist_ok=True)
        with open(os.path.join(bg_cache_dir, ".floating_style"), "w", encoding="utf-8") as _fsf:
            _fsf.write(str(cfg.get("floating_text_style", "default") or "default").strip().lower())
    except OSError:
        pass

    inpainter.unload_models()
    translator.unload_model()
    return all_bubble_results


def _save_session_data(
    cbz_name: str,
    bubble_results,
    series: str,
    chunk_meta: dict = None,
    cbz_path: str = None,
):
    """
    Save bubble translation results to a JSON session file for the review UI.
    bubble_results is a list of (BubbleResult, page_num, crop_url) tuples.
    Stored at: web/sessions/<cbz_name>.json
    """
    sessions_dir = os.path.join(_ROOT, "web", "sessions")
    stem_parts = _strip_cbz_ext(_normalize_rel_cbz_name(cbz_name)).split("/")
    out_path = os.path.join(sessions_dir, *stem_parts) + ".json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    bubbles_data = [
        {
            "source_text":     b.source_text,
            "translated_text": b.translated_text,
            "source_lang":     b.source_lang,
            "confidence":      b.confidence,
            "source":          b.source,
            "approved":        b.approved,
            "edited":          b.edited,
            "memory_id":       b.memory_id,
            "page_num":        page_num,
            "crop_url":        crop_url,
            "x":               region.x,
            "y":               region.y,
            "w":               region.w,
            "h":               region.h,
            "mask_pts":        getattr(region, "mask_pts", None),
            "text_mask_pts":   getattr(region, "text_mask_pts", None),
            "rotated_box":     getattr(region, "rotated_box", None),
            "text_tilt_deg":   getattr(region, "text_tilt_deg", None),
            "is_bubble":       bool(getattr(region, "bubble_id", -1) != -1 or getattr(region, "is_bubble_text", False)),
            # All bubbles detected by bubble detector are treated as "in bubble"
            # Use conservative threshold. If no metadata, assume it's real content.
            "is_in_bubble":    True,
        }
        for b, region, page_num, crop_url in bubble_results
    ]
    
    # Final bubbles data
    data = {
        "cbz_name": cbz_name,
        "cbz_path": cbz_path,
        "series":   series,
        "created":  datetime.now().isoformat(),
        "chunk_meta": chunk_meta,
        "bubbles":  bubbles_data,
    }
    class NpEncoder(json.JSONEncoder):
        def default(self, obj):
            import numpy as np
            if isinstance(obj, np.integer):
                return int(obj)
            if isinstance(obj, np.floating):
                return float(obj)
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            return super(NpEncoder, self).default(obj)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, cls=NpEncoder)


def run_batch(input_dir: str, output_dir: str, series: str, cfg: dict,
              logger: logging.Logger, folder_prefix: Optional[str] = None):
    """Process all CBZ files in input_dir (including subfolders)."""
    from core.cbz_handler import _natural_sort_key

    input_root = Path(input_dir).resolve()
    cbz_files = sorted(
        (p for p in input_root.rglob("*") if p.is_file() and p.suffix.lower() == ".cbz"),
        key=lambda p: _natural_sort_key(p.relative_to(input_root).as_posix()),
    )
    if not cbz_files:
        logger.warning("No CBZ files found in: %s", input_dir)
        return

    logger.info("Found %d CBZ files in %s", len(cbz_files), input_dir)
    batch_start = time.time()
    total_bubbles = 0
    successes = 0

    for i, cbz_path in enumerate(cbz_files, 1):
        rel_posix = cbz_path.relative_to(input_root).as_posix()
        cbz_rel_name = f"{folder_prefix}/{rel_posix}" if folder_prefix else rel_posix
        file_series = series
        if (not file_series or file_series == "Unknown") and "/" in cbz_rel_name:
            file_series = cbz_rel_name.split("/")[0]

        logger.info("\n[%d/%d] %s", i, len(cbz_files), cbz_rel_name)
        result = process_cbz(
            str(cbz_path),
            output_dir,
            file_series,
            dict(cfg),
            logger,
            cbz_rel_name=cbz_rel_name,
        )

        if result.get("skipped"):
            continue
        if result["success"]:
            successes    += 1
            total_bubbles += result["num_bubbles"]
        else:
            logger.error("Failed: %s — %s", cbz_rel_name, result.get("error"))

    batch_elapsed = time.time() - batch_start

    # ── Toast notification ────────────────────────────────────────────────────
    notify_batch_done(
        cbz_name  = f"{successes}/{len(cbz_files)} files",
        num_bubbles=total_bubbles,
        elapsed_secs=batch_elapsed,
    )

    logger.info(
        "\n✓ Batch done: %d/%d succeeded, %d bubbles translated, %.1fs total.",
        successes, len(cbz_files), total_bubbles, batch_elapsed,
    )


# ── CLI entry point ────────────────────────────────────────────────────────────

def _save_crop(image, region, page_num, b_idx, crops_dir, cbz_name) -> str:
    """Helper to save a speech bubble crop for the review UI."""
    try:
        from urllib.parse import quote
        crop = image.crop(region.bbox)
        crop_name = f"p{page_num:04d}_b{b_idx:04d}.jpg"
        crop.save(os.path.join(crops_dir, crop_name), format="JPEG", quality=85)
        cbz_stem = _strip_cbz_ext(_normalize_rel_cbz_name(cbz_name))
        return f"/session_crop/{quote(cbz_stem, safe='/')}/{quote(crop_name)}"
    except Exception as e:
        logging.getLogger("batch_processor").debug("Crop save failed: %s", e)
        return ""

def main():
    parser = argparse.ArgumentParser(
        description="CBZ Translator — Batch Processor",
    )
    parser.add_argument("--input",  nargs="+", default=["./input"], help="One or more folders with CBZ files")
    parser.add_argument("--output", default=None,       help="Output folder (overrides settings.yaml)")
    parser.add_argument("--series", default="Unknown",  help="Series name (for memory & font settings)")
    parser.add_argument("--config", default=None,       help="Path to settings.yaml")
    args = parser.parse_args()

    cfg    = _load_cfg(args.config)
    logger = _setup_logging(os.path.join(_ROOT, "logs"))

    output_dir = (
        args.output
        or cfg.get("output_folder", "./output")
    )
    # Resolve relative paths from project root
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(_ROOT, output_dir)
    os.makedirs(output_dir, exist_ok=True)

    default_input_dir = os.path.abspath(os.path.join(_ROOT, "input"))
    input_dirs = args.input if isinstance(args.input, list) else [args.input]

    for raw_in in input_dirs:
        input_dir = raw_in if os.path.isabs(raw_in) else os.path.join(_ROOT, raw_in)
        os.makedirs(input_dir, exist_ok=True)

        folder_prefix = None
        if os.path.abspath(input_dir) != default_input_dir and args.output is None:
            folder_prefix = Path(input_dir).resolve().name

        run_batch(input_dir, output_dir, args.series, cfg, logger, folder_prefix=folder_prefix)


if __name__ == "__main__":
    main()
