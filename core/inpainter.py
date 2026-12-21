"""
core/inpainter.py
Clean facade over modular pipeline stages (core.pipeline.*) for:
  - Speech bubble & text detection
  - OCR across all supported engines
  - Background inpainting (text removal)
  - Translated text rendering with custom font settings

All external callers (core.batch_processor, web.app) keep using
`from core.inpainter import Inpainter, BubbleRegion` unchanged.
"""

import asyncio
import logging
from pathlib import Path
from typing import List, Tuple

import torch
from PIL import Image

from core.model_paths import MODELS_DIR, configure_cache_env
from core.pipeline import (
    BubbleRegion,
    DetectorMixin,
    InpaintMixin,
    OCRMixin,
    RendererMixin,
)

logger = logging.getLogger(__name__)

# Ensure MIT, HuggingFace, Torch, and Paddle env vars point to unified ./models/
configure_cache_env()

__all__ = ["BubbleRegion", "Inpainter"]


class Inpainter(DetectorMixin, OCRMixin, InpaintMixin, RendererMixin):
    """
    Modular facade combining detection, OCR, inpainting, and text rendering.
    """

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"[Inpainter] Using device: {self.device}")

        self._mit_cfg = cfg.get("mit", {})
        self._mocr_model = None
        self._ogkalu_text_model = None
        self._ogkalu_bubble_model = None
        self._aot_inpaint_sess = None
        self._ogkalu_inpaint_sess = None
        self._last_bubble_masks = []
        self._models_dir = MODELS_DIR

    def detect_only(self, image_path: str, image: Image.Image = None) -> Tuple[Image.Image, List[BubbleRegion]]:
        """Load image, optionally upscale, run detection + gap-filling + split/merge (no primary OCR)."""
        if image is None:
            image = Image.open(image_path).convert("RGB")
        logger.info(f"[DEBUG INPAINTER] Initial image.size = {image.size}")

        # ── 0. Global Pre-Process Upscale (Optional) ────────────────────────
        global_upscale_impl = self.cfg.get("global_upscale_impl", "none").lower()
        if global_upscale_impl != "none" or self.cfg.get("global_upscale", False) is True:
            if global_upscale_impl == "none" and self.cfg.get("global_upscale", False) is True:
                global_upscale_impl = "lanczos"

            w, h = image.size
            if global_upscale_impl == "waifu2x":
                logger.info(f"[Inpainter] Applying Waifu2x Global 2x Upscale: {w}x{h} -> {w*2}x{h*2}")
                try:
                    from manga_translator.upscaling.waifu2x import Waifu2xUpscaler

                    async def _run_waifu2x():
                        upscaler = Waifu2xUpscaler()
                        if not upscaler.is_downloaded():
                            logger.info("[Inpainter] Downloading Waifu2x models/binaries...")
                            await upscaler.download()
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                        if not upscaler.is_loaded():
                            await upscaler.load(device=device)
                        up_images = await upscaler.upscale([image], 2.0)
                        return up_images[0]

                    image = asyncio.run(_run_waifu2x())
                    logger.info(f"[Inpainter] Waifu2x upscaling complete. New size: {image.size}")
                except Exception as e:
                    logger.warning(f"[Inpainter] Waifu2x failed: {e}. Falling back to Lanczos.")
                    image = image.resize((w * 2, h * 2), resample=Image.LANCZOS)
            else:
                logger.info(f"[Inpainter] Applying Lanczos Global 2x Upscale: {w}x{h} -> {w*2}x{h*2}")
                image = image.resize((w * 2, h * 2), resample=Image.LANCZOS)

        det_engine = self.cfg.get("detection_engine", "default")
        ocr_engine = self.cfg.get("ocr_engine", "default")
        inp_engine = self.cfg.get("inpaint_engine", "lama")
        logger.info("[Modular] Using detection=%s, ocr=%s, inpaint=%s", det_engine, ocr_engine, inp_engine)

        # ── 1. Detection ────────────────────────────────────────────────────
        self._last_bubble_masks = []
        det_key = str(det_engine).lower()
        if det_key == "ogkalu_combine":
            regions = self._run_ogkalu_combine_detect(image)
        elif det_key == "koharu_layout":
            regions = self._run_koharu_layout_detect(image)
        elif det_key == "ogkalu_stable_dual":
            regions = self._run_ogkalu_stable_dual_detect(image)
        else:
            regions = self._run_ogkalu_rtdetr_detect(image)

        regions = self._resegment_horizontal_prose(image, regions)

        in_bubble = sum(1 for r in regions if r.bubble_id != -1)
        free_float = sum(1 for r in regions if r.bubble_id == -1)
        print(f"[PIPELINE] After DETECTION: {len(regions)} regions total ({in_bubble} in-bubble, {free_float} free-floating)")

        # ── 1c. OCR Gap-Filling (Safety Net) ────────────────────────────────
        if self.cfg.get("enable_gap_filling", False):
            try:
                import numpy as np
                from core.paddleocr_wrapper import run_paddle_gap_filling

                new_data = run_paddle_gap_filling(image, regions, self.cfg)
                if new_data:
                    logger.info("[Modular] Gap-Filling found %d missed text areas.", len(new_data))
                    bubble_polys = [np.asarray(p) for p in (getattr(self, "_last_bubble_masks", None) or [])]
                    for d in new_data:
                        matched_bid, matched_pts = self._match_bubble_for_box(
                            d["x"], d["y"], d["x"] + d["w"], d["y"] + d["h"], bubble_polys
                        )
                        br = BubbleRegion(
                            x=d["x"],
                            y=d["y"],
                            w=d["w"],
                            h=d["h"],
                            source_text=d["text"],
                            confidence=float(d.get("confidence", 0.85)),
                            bubble_id=matched_bid,
                            mask_pts=matched_pts,
                            is_bubble_text=(matched_bid != -1),
                        )
                        br._gap_fill_text = d["text"]
                        regions.append(br)
            except Exception as e:
                if not hasattr(self, "_gap_fill_warned"):
                    logger.warning(f"[Modular] Gap-Filling failed (will only warn once): {e}")
                    self._gap_fill_warned = True
        else:
            if not hasattr(self, "_gap_fill_off_logged"):
                logger.info("[Modular] Gap-Filling is OFF (skipping missed text scan).")
                self._gap_fill_off_logged = True

        # ── 1d. Split multi-paragraph blocks & merge same-column fragments before OCR ─
        regions = self._split_tall_regions(image, regions)
        regions = self._merge_nearby_regions(regions, image=image)
        if regions:
            import numpy as np

            img_np = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
            regions = [r for r in regions if not self._is_blank_region_np(img_np, *r.bbox)]
        return image, regions

    def ocr_and_filter(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Run configured OCR engine on pre-detected regions and apply SFX/nuisance/text cleanup."""
        ocr_engine = self.cfg.get("ocr_engine", "default")
        ocr_key = str(ocr_engine).lower()
        if ocr_key in ("paddle", "ppocr_v5", "ppocrv5", "paddle_v5"):
            paddle_ok = False
            use_v5 = ocr_key != "paddle"
            try:
                from core.paddleocr_wrapper import run_paddle_ocr_on_regions

                regions = run_paddle_ocr_on_regions(image, regions, self.cfg, use_v5=use_v5)
                paddle_ok = not regions or any(r.source_text and r.source_text.strip() for r in regions)
                if not paddle_ok:
                    logger.warning("[PaddleOCR] Extracted no text across detected regions; falling back to EasyOCR.")
            except Exception as e:
                logger.warning(f"[PaddleOCR] Failed ({e}); falling back to EasyOCR.")

            if not paddle_ok and regions:
                try:
                    from core.easyocr_wrapper import run_easyocr_on_regions

                    regions = run_easyocr_on_regions(image, regions, self.cfg)
                except Exception as e2:
                    logger.error(f"[PaddleOCR -> EasyOCR fallback] Failed: {e2}")
        elif ocr_key == "easyocr":
            try:
                from core.easyocr_wrapper import run_easyocr_on_regions

                regions = run_easyocr_on_regions(image, regions, self.cfg)
            except Exception as e:
                logger.error(f"Failed to run EasyOCR, falling back: {e}")
        elif ocr_key == "pororo":
            try:
                regions = self._run_pororo_ocr(image, regions)
            except Exception as e:
                print("\n" + "!" * 60)
                print(f"⚠️  WARNING: Pororo failed: {e}")
                print("Falling back to Manga-OCR...")
                print("!" * 60 + "\n")
                regions = self._run_manga_ocr_on_regions(image, regions)
        elif ocr_key == "manga-ocr":
            regions = self._run_manga_ocr_on_regions(image, regions)
        elif ocr_key == "manga_ocr_ar":
            try:
                regions = self._run_manga_ocr_ar(image, regions)
            except Exception as e:
                logger.warning(f"[Manga-OCR AR] Failed: {e}. Falling back to Manga-OCR.")
                regions = self._run_manga_ocr_on_regions(image, regions)
        elif ocr_key == "hayai_ocr":
            try:
                regions = self._run_hayai_ocr(image, regions)
            except Exception as e:
                logger.warning(f"[Hayai OCR] Failed: {e}. Falling back to Manga-OCR.")
                regions = self._run_manga_ocr_on_regions(image, regions)
        elif ocr_key == "baberu_ocr":
            try:
                regions = self._run_baberu_ocr(image, regions)
            except Exception as e:
                logger.warning(f"[Baberu OCR] Failed: {e}. Falling back to Manga-OCR.")
                regions = self._run_manga_ocr_on_regions(image, regions)
        elif ocr_key in ("qwen3_vl", "qwen25_vl", "qwen2.5-vl", "qwen_vl"):
            try:
                regions = self._run_qwen3_vl_ocr(image, regions)
            except Exception as e:
                logger.warning(f"[Qwen3-VL OCR] Failed ({e}); falling back to PaddleOCR.")
                from core.paddleocr_wrapper import run_paddle_ocr_on_regions

                regions = run_paddle_ocr_on_regions(image, regions, self.cfg)
        elif ocr_key in ("hybrid_qwen3_vl", "hybrid_qwen", "ppocr_qwen3"):
            try:
                regions = self._run_hybrid_qwen3_vl_ocr(image, regions)
            except Exception as e:
                logger.warning(f"[Hybrid Qwen3-VL OCR] Failed ({e}); using PaddleOCR results.")
                if not any(r.source_text and r.source_text.strip() for r in regions):
                    from core.paddleocr_wrapper import run_paddle_ocr_on_regions

                    regions = run_paddle_ocr_on_regions(image, regions, self.cfg)

        return self.filter_and_normalize_regions(image, regions, ocr_key=ocr_key)

    def filter_and_normalize_regions(
        self, image: Image.Image, regions: List[BubbleRegion], ocr_key: str = ""
    ) -> List[BubbleRegion]:
        """Run fallback symbol recovery, merging, SFX/nuisance filters, and OCR text normalization."""
        ocr_key = ocr_key or str(self.cfg.get("ocr_engine", "default")).lower()

        if regions:
            import numpy as np

            img_np = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
            regions = [r for r in regions if not self._is_blank_region_np(img_np, *r.bbox)]

        # Drop unmatched bubble-fallback candidates that produced no OCR text before symbol fallback
        regions = [
            r for r in regions
            if not getattr(r, "_bubble_fallback", False) or (r.source_text and r.source_text.strip())
        ]

        # ── 2b. Symbol-Only Fallback ────────────────────────────────────────
        regions = self._fallback_symbol_ocr(image, regions, ocr_key)

        # Preserve Paddle gap-filling text if the primary OCR returned empty
        for r in regions:
            if (not r.source_text or not r.source_text.strip()) and getattr(r, "_gap_fill_text", ""):
                r.source_text = r._gap_fill_text

        with_text = sum(1 for r in regions if r.source_text and r.source_text.strip())
        empty = sum(1 for r in regions if not r.source_text or not r.source_text.strip())
        free_with_text = sum(1 for r in regions if r.bubble_id == -1 and r.source_text and r.source_text.strip())
        print(f"[PIPELINE] After OCR: {len(regions)} regions ({with_text} with text, {empty} empty, {free_with_text} free-floating WITH text)")

        # ── 3. Final Deduplication & Merging ────────────────────────────────
        regions = self._merge_nearby_regions(regions, image=image)

        # ── 4. SFX / Noise Filtering ────────────────────────────────────────
        pre_sfx = len(regions)
        regions = self._apply_sfx_strictness_filter(image, regions)
        print(f"[PIPELINE] After SFX Filter: {len(regions)} regions (dropped {pre_sfx - len(regions)}, strictness={self.cfg.get('sfx_strictness', 0.55)})")

        # ── 5. Nuisance Filtering ───────────────────────────────────────────
        pre_nui = len(regions)
        regions = self._apply_nuisance_filter(regions)
        if pre_nui != len(regions):
            print(f"[PIPELINE] After Nuisance Filter: {len(regions)} regions (dropped {pre_nui - len(regions)})")

        # ── 5b. Hallucination / Low-Confidence OCR Filtering ────────────────
        hf_cfg = self.cfg.get("hallucination_filter") or {}
        if hf_cfg.get("enabled", False) and regions:
            pre_hf = len(regions)
            bubble_thr = float(hf_cfg.get("bubble_confidence_threshold", 0.10))
            float_thr = float(hf_cfg.get("floating_confidence_threshold", 0.85))
            max_dots = int(hf_cfg.get("max_dots_length", 8))
            kept_hf = []
            for r in regions:
                txt = (r.source_text or "").strip()
                conf = float(getattr(r, "confidence", 1.0) or 0.0)
                is_float = getattr(r, "bubble_id", -1) == -1
                if txt:
                    if len(txt) > max_dots and all(c in ".。・…·" for c in txt):
                        logger.info("[Hallucination Filter] Dropped dot run (len=%d): %r", len(txt), txt[:20])
                        continue
                    req_thr = float_thr if is_float else bubble_thr
                    if conf < req_thr:
                        logger.info(
                            "[Hallucination Filter] Dropped low-conf %s region (conf=%.2f < %.2f): %r",
                            "floating" if is_float else "bubble", conf, req_thr, txt[:30],
                        )
                        continue
                kept_hf.append(r)
            regions = kept_hf
            if pre_hf != len(regions):
                print(f"[PIPELINE] After Hallucination Filter: {len(regions)} regions (dropped {pre_hf - len(regions)})")

        logger.info(f"[DEBUG INPAINTER] Final image.size = {image.size}, Number of regions = {len(regions)}")
        import re
        from core.ocr_postprocessor import normalize_latin_ocr_text

        src_lang = self.cfg.get("source_lang_override") or self.cfg.get("source_lang") or ""
        for i, r in enumerate(regions):
            if r.source_text:
                r.source_text = re.sub(
                    r"([\uac00-\ud7af\u3040-\u30ff\u4e00-\u9fff])\s+([\uac00-\ud7af\u3040-\u30ff\u4e00-\u9fff])",
                    r"\1\2",
                    r.source_text,
                )
                r.source_text = re.sub(
                    r"([\uac00-\ud7af\u3040-\u30ff\u4e00-\u9fff])\s+([\uac00-\ud7af\u3040-\u30ff\u4e00-\u9fff])",
                    r"\1\2",
                    r.source_text,
                )
                r.source_text = normalize_latin_ocr_text(r.source_text, source_lang=src_lang)
            logger.debug(
                f"[DEBUG INPAINTER] Region {i}: bbox=({r.x}, {r.y}, w={r.w}, h={r.h}), max_w={image.size[0]}, max_h={image.size[1]}"
            )

        return regions

    def detect_and_ocr(self, image_path: str, image: Image.Image = None) -> Tuple[Image.Image, List[BubbleRegion]]:
        """
        Main entry point: loads image, optionally upscales, runs detection,
        runs OCR, applies post-filters, and returns (image, regions).
        """
        image, regions = self.detect_only(image_path, image=image)
        regions = self.ocr_and_filter(image, regions)
        return image, regions

    def process_page(self, image_path: str, translated_regions: List[BubbleRegion], output_path: str) -> str:
        """Full pipeline for one page: inpaint -> render -> save."""
        image = Image.open(image_path).convert("RGB")
        inpainted = self.inpaint(image, translated_regions)
        final = self.render_text(inpainted, translated_regions)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        final.save(output_path, format="PNG", optimize=False)
        logger.debug("Page saved: %s", output_path)
        return output_path

    def unload_detectors(self):
        """Free detection model VRAM before running heavy VLM OCR (e.g. Qwen2.5-VL on 4GB GPUs)."""
        unloaded = False
        if hasattr(self, "_koharu_layout_model") and self._koharu_layout_model is not None:
            logger.info("[Modular] [VRAM] Unloading Koharu Layout HighRes from VRAM...")
            del self._koharu_layout_model
            self._koharu_layout_model = None
            unloaded = True
        if hasattr(self, "_ogkalu_text_model") and self._ogkalu_text_model is not None:
            logger.info("[Modular] [VRAM] Unloading Ogkalu Stable Text model from VRAM...")
            del self._ogkalu_text_model
            self._ogkalu_text_model = None
            unloaded = True
        if hasattr(self, "_ogkalu_bubble_model") and self._ogkalu_bubble_model is not None:
            logger.info("[Modular] [VRAM] Unloading Ogkalu Stable Bubble model from VRAM...")
            del self._ogkalu_bubble_model
            self._ogkalu_bubble_model = None
            unloaded = True
        if hasattr(self, "_yolo11_bubble_model") and self._yolo11_bubble_model is not None:
            logger.info("[Modular] [VRAM] Unloading YOLO11m-seg Bubble model from VRAM...")
            del self._yolo11_bubble_model
            self._yolo11_bubble_model = None
            unloaded = True
        if hasattr(self, "_ogkalu_rtdetr_sess") and self._ogkalu_rtdetr_sess is not None:
            logger.info("[Modular] [VRAM] Unloading Ogkalu RT-DETR v2 session...")
            del self._ogkalu_rtdetr_sess
            self._ogkalu_rtdetr_sess = None
            unloaded = True
        if unloaded and torch.cuda.is_available():
            import gc
            gc.collect()
            torch.cuda.empty_cache()

    def unload_models(self):
        """Free VRAM by unloading lazy-loaded detection/OCR/inpaint models."""
        if hasattr(self, "_qwen3_vl_model") and self._qwen3_vl_model is not None:
            logger.info("[Modular] [VRAM] Unloading Qwen3-VL-2B (4-bit) from VRAM...")
            del self._qwen3_vl_model
            self._qwen3_vl_model = None
            if hasattr(self, "_qwen3_vl_processor"):
                del self._qwen3_vl_processor
                self._qwen3_vl_processor = None
        if self._mocr_model:
            logger.info("[Modular] [VRAM] Unloading MangaOCR model from VRAM...")
            del self._mocr_model
            self._mocr_model = None
        if hasattr(self, "_mocr") and self._mocr is not None:
            del self._mocr
            self._mocr = None
        if hasattr(self, "_pororo_brain_sess"):
            logger.info("[Modular] [VRAM] Unloading Pororo OCR sessions from VRAM...")
            del self._pororo_brain_sess
            if hasattr(self, "_pororo_craft_sess"):
                del self._pororo_craft_sess
        if hasattr(self, "_ogkalu_inpaint_sess") and self._ogkalu_inpaint_sess is not None:
            logger.info("[Modular] [VRAM] Unloading Ogkalu Inpaint session from VRAM...")
            del self._ogkalu_inpaint_sess
            self._ogkalu_inpaint_sess = None
        if hasattr(self, "_manga_text_seg_model") and self._manga_text_seg_model is not None:
            logger.info("[Modular] [VRAM] Unloading Manga-Text-Segmentation-2025 from VRAM...")
            del self._manga_text_seg_model
            self._manga_text_seg_model = None
        if hasattr(self, "_yolo11_bubble_model") and self._yolo11_bubble_model is not None:
            logger.info("[Modular] [VRAM] Unloading YOLO11m-seg Bubble model from VRAM...")
            del self._yolo11_bubble_model
            self._yolo11_bubble_model = None
        if hasattr(self, "_aot_inpaint_sess") and self._aot_inpaint_sess is not None:
            logger.info("[Modular] [VRAM] Unloading AOT Inpaint session from VRAM...")
            del self._aot_inpaint_sess
            self._aot_inpaint_sess = None
        if hasattr(self, "_koharu_layout_model") and self._koharu_layout_model is not None:
            logger.info("[Modular] [VRAM] Unloading Koharu Layout HighRes from VRAM...")
            del self._koharu_layout_model
            self._koharu_layout_model = None
        if hasattr(self, "_manga_ocr_ar") and self._manga_ocr_ar is not None:
            logger.info("[Modular] [VRAM] Unloading Manga-OCR AR from VRAM...")
            try:
                self._manga_ocr_ar.pool.shutdown(wait=False)
            except Exception:
                pass
            del self._manga_ocr_ar
            self._manga_ocr_ar = None
        if hasattr(self, "_hayai_model") and self._hayai_model is not None:
            logger.info("[Modular] [VRAM] Unloading Hayai OCR v2.7 from VRAM...")
            del self._hayai_model
            self._hayai_model = None
            if hasattr(self, "_hayai_processor"):
                del self._hayai_processor
                self._hayai_processor = None
        if hasattr(self, "_baberu_ocr") and self._baberu_ocr is not None:
            logger.info("[Modular] [VRAM] Unloading Baberu OCR from VRAM...")
            del self._baberu_ocr
            self._baberu_ocr = None
        if hasattr(self, "_font_det_session") and self._font_det_session is not None:
            del self._font_det_session
            self._font_det_session = None
        if hasattr(self, "_ogkalu_text_model") and self._ogkalu_text_model is not None:
            logger.info("[Modular] [VRAM] Unloading Ogkalu Stable Text model from VRAM...")
            del self._ogkalu_text_model
            self._ogkalu_text_model = None
        if hasattr(self, "_ogkalu_bubble_model") and self._ogkalu_bubble_model is not None:
            logger.info("[Modular] [VRAM] Unloading Ogkalu Stable Bubble model from VRAM...")
            del self._ogkalu_bubble_model
            self._ogkalu_bubble_model = None
        if hasattr(self, "_ogkalu_rtdetr_sess") and self._ogkalu_rtdetr_sess is not None:
            logger.info("[Modular] [VRAM] Unloading Ogkalu RT-DETR v2 session...")
            del self._ogkalu_rtdetr_sess
            self._ogkalu_rtdetr_sess = None

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.info("[Modular] [VRAM] VRAM Cache cleared.")
