"""Modular OCR engine implementations and symbol fallback."""

import logging
from typing import List

import numpy as np
from PIL import Image, ImageOps

from core.model_paths import ocr_path
from core.pipeline.types import BubbleRegion

logger = logging.getLogger("core.inpainter")


def load_qwen3_vl_model(device: str = "cuda", min_pixels: int = 16 * 32 * 32, max_pixels: int = 384 * 32 * 32):
    """Load local Qwen3-VL-2B-Instruct (4-bit BNB NF4) and its AutoProcessor."""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    model_dir = ocr_path("qwen3-vl-2b-4bit")
    if not (model_dir / "model.safetensors").exists():
        logger.info("[Qwen3-VL] Local 4-bit weights missing at %s; downloading...", model_dir)
        from huggingface_hub import snapshot_download

        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id="unsloth/Qwen3-VL-2B-Instruct-bnb-4bit", local_dir=str(model_dir))

    logger.info("[Modular] [VRAM] Loading Qwen3-VL-2B-Instruct (4-bit NF4)...")
    processor = AutoProcessor.from_pretrained(
        str(model_dir),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        local_files_only=True,
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    # In transformers 5.x + Qwen3VL, `visual` sits under `model.visual`, so
    # checkpoint `llm_int8_skip_modules` ("visual") must also include "model.visual"
    # to prevent transformers from wrapping bfloat16 vision layers into Linear4bit (uint8).
    model_cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    qc = getattr(model_cfg, "quantization_config", None)
    if isinstance(qc, dict):
        skips = list(qc.get("llm_int8_skip_modules") or [])
        for extra in (
            "model.visual",
            "model.visual.merger",
            "model.visual.deepstack_merger_list",
            "model.multi_modal_projector",
        ):
            if extra not in skips:
                skips.append(extra)
        qc["llm_int8_skip_modules"] = skips

    load_kwargs = {
        "config": model_cfg,
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
        "local_files_only": True,
    }
    if str(device).startswith("cuda"):
        load_kwargs["device_map"] = "auto"

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir), **load_kwargs
    ).eval()

    # Unwrap any unquantized 2D float weights that transformers 5.x wraps as Linear4bit
    for _pname, parent in list(model.named_modules()):
        for child_name, mod in list(parent.named_children()):
            if type(mod).__name__ == "Linear4bit" and getattr(mod, "weight", None) is not None:
                w = mod.weight
                if w.ndim == 2 and w.shape[1] != 1 and w.is_floating_point():
                    lin = nn.Linear(
                        w.shape[1], w.shape[0], bias=(mod.bias is not None), device=w.device, dtype=w.dtype
                    )
                    with torch.no_grad():
                        lin.weight.copy_(w)
                        if mod.bias is not None:
                            lin.bias.copy_(mod.bias)
                    setattr(parent, child_name, lin)

    logger.info("[Modular] Qwen3-VL-2B (4-bit) loaded.")
    return model, processor


def unload_qwen3_vl_model(model=None, processor=None) -> None:
    """Release Qwen3-VL-2B references and flush CUDA cache."""
    import gc
    import torch

    if model is not None:
        del model
    if processor is not None:
        del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class OCRMixin:
    """OCR engine dispatch targets and symbol-recovery fallback for Inpainter."""

    def _fallback_symbol_ocr(self, image: Image.Image, regions: List[BubbleRegion], ocr_engine: str) -> List[BubbleRegion]:
        """Recover punctuation (!, ?, ., ~, etc.) for empty OCR regions via high-contrast crops."""
        import re

        for r in regions:
            if r.source_text and r.source_text.strip():
                continue

            x1, y1, x2, y2 = r.bbox
            pad = 15
            w_orig, h_orig = image.size
            crop_rect = (max(0, x1 - pad), max(0, y1 - pad), min(w_orig, x2 + pad), min(h_orig, y2 + pad))
            crop_pil = ImageOps.autocontrast(image.crop(crop_rect).convert("L"), cutoff=0)

            w, h = crop_pil.size
            if w > 0 and h > 0:
                crop_pil = crop_pil.resize((w * 4, h * 4), resample=Image.LANCZOS)

            def try_paddle():
                try:
                    from core.paddleocr_wrapper import get_paddle_ocr, get_ppocr_v5

                    ocr = get_ppocr_v5("en") or get_paddle_ocr("en")
                    if ocr:
                        crop_np = np.array(crop_pil.convert("RGB"))[:, :, ::-1]
                        result = ocr.ocr(crop_np, cls=False)
                        if result and result[0]:
                            return " ".join([line[1][0] for line in result[0] if line])
                except Exception as e:
                    logger.debug(f"Paddle fallback failed: {e}")
                return ""

            def try_easyocr():
                try:
                    from core.easyocr_wrapper import get_easyocr_reader

                    reader = get_easyocr_reader(["en"])
                    if reader:
                        crop_np = np.array(crop_pil.convert("RGB"))
                        results = reader.readtext(crop_np, detail=0, paragraph=False)
                        if results:
                            return " ".join(results)
                except Exception as e:
                    logger.debug(f"EasyOCR fallback failed: {e}")
                return ""

            if ocr_engine == "easyocr":
                text = try_easyocr() or try_paddle()
            else:
                text = try_paddle() or try_easyocr()

            if text:
                text = text.replace("I", "!").replace("l", "!").replace("1", "!")
                text = re.sub(
                    r"[^\!\?\.\~\·\,\;\'\"\(\)\[\]\{\}\-\—\–\¿\¡\«\»\‹\›\‽\⸘\。\、\・\！\？\：\；\「\」\『\』\【\】\《\》\〈\〉\〔\〕\❤\♡\♥\★\☆\♪\♫\✓\✔\✕\✖\✗\✘\s]",
                    "",
                    text,
                ).strip()
                if text:
                    r.source_text = text
                    r.confidence = 0.5
                    logger.info(f"[Inpainter] Symbol fallback recovered: '{r.source_text}'")

        return regions

    def _run_pororo_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Elite Ogkalu ONNX Pororo Engine (CRAFT + BrainOCR)."""
        import onnxruntime as ort

        try:
            pororo_dir = ocr_path("pororo")
            craft_path = pororo_dir / "craft.onnx"
            brain_path = pororo_dir / "brainocr.onnx"

            if not craft_path.exists() or not brain_path.exists():
                raise FileNotFoundError(f"Ogkalu Pororo models missing at: {pororo_dir}")

            if not hasattr(self, "_pororo_brain_sess"):
                sess_options = ort.SessionOptions()
                sess_options.log_severity_level = 3
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                logger.info("[Modular] [VRAM] Loading Pororo OCR models (ONNX)...")
                self._pororo_brain_sess = ort.InferenceSession(str(brain_path), sess_options, providers=providers)
                self._pororo_craft_sess = ort.InferenceSession(str(craft_path), sess_options, providers=providers)

            for region in regions:
                crop = ImageOps.expand(region.crop(image).convert("L"), border=20, fill="white")
                w, h = crop.size
                new_w = int(w * (64 / h))
                crop = crop.resize((new_w, 64), Image.LANCZOS)

                img_np = np.expand_dims(np.expand_dims(np.array(crop).astype(np.float32) / 255.0, 0), 0)
                inputs = {self._pororo_brain_sess.get_inputs()[0].name: img_np}
                _ = self._pororo_brain_sess.run(None, inputs)[0]

                try:
                    if not hasattr(np, "bool"):
                        np.bool = bool
                    if not hasattr(np, "float"):
                        np.float = float
                    if not hasattr(np, "int"):
                        np.int = int

                    import PIL.Image
                    if not hasattr(PIL.Image, "ANTIALIAS"):
                        PIL.Image.ANTIALIAS = PIL.Image.LANCZOS
                    if not hasattr(PIL.Image, "Resampling"):
                        class MockResampling:
                            LANCZOS = PIL.Image.LANCZOS
                        PIL.Image.Resampling = MockResampling

                    import torchvision.models.vgg
                    if not hasattr(torchvision.models.vgg, "model_urls"):
                        torchvision.models.vgg.model_urls = {
                            "vgg16_bn": "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth"
                        }

                    import prrocr
                    if not hasattr(self, "_prrocr_engine"):
                        self._prrocr_engine = prrocr.ocr(
                            lang="ja" if self.cfg.get("source_lang") == "jpn_Jpan" else "ko"
                        )
                    region.source_text = " ".join(self._prrocr_engine(np.array(region.crop(image))))
                except Exception as e:
                    logger.warning(f"[Pororo] Decoder failed: {e}")
                    region.source_text = ""
            return regions
        except Exception as e:
            logger.error(f"[Pororo] Elite Engine failed: {e}")
            raise

    @staticmethod
    def _prepare_ocr_crop(
        image: Image.Image, region: BubbleRegion, expand_px: int = 4, border: int = 10
    ) -> Image.Image:
        """
        Crop *region* with slight context expansion and pad with its border median color
        so edge glyphs are not clipped when resized by vision OCR models.
        """
        img_w, img_h = image.size
        cx1 = max(0, region.x - expand_px)
        cy1 = max(0, region.y - expand_px)
        cx2 = min(img_w, region.x + region.w + expand_px)
        cy2 = min(img_h, region.y + region.h + expand_px)
        if cx2 <= cx1 or cy2 <= cy1:
            return ImageOps.expand(region.crop(image).convert("RGB"), border=border, fill="white")

        crop_pil = image.crop((cx1, cy1, cx2, cy2)).convert("RGB")
        crop_np = np.array(crop_pil)
        edge_pixels = np.concatenate(
            [crop_np[0, :], crop_np[-1, :], crop_np[:, 0], crop_np[:, -1]], axis=0
        )
        fill_color = tuple(int(c) for c in np.median(edge_pixels, axis=0))
        return ImageOps.expand(crop_pil, border=border, fill=fill_color)

    def _build_line_aware_crops(
        self, image: Image.Image, regions: List[BubbleRegion], expand_px: int = 4, border: int = 10
    ) -> tuple:
        """
        Build OCR crops for *regions*, expanding multi-line horizontal prose blocks into
        per-line crops so single-bubble manga OCR models never truncate or collapse.
        Returns (crops, region_slices) where region_slices maps each region index to (start, end).
        """
        crops = []
        region_slices = []
        for region in regions:
            prose_lines = getattr(region, "_prose_lines", None)
            start = len(crops)
            if prose_lines:
                for lx1, ly1, lx2, ly2 in prose_lines:
                    line_reg = BubbleRegion(
                        x=lx1, y=ly1, w=max(1, lx2 - lx1), h=max(1, ly2 - ly1), source_text=""
                    )
                    crops.append(self._prepare_ocr_crop(image, line_reg, expand_px=expand_px, border=border))
            else:
                crops.append(self._prepare_ocr_crop(image, region, expand_px=expand_px, border=border))
            region_slices.append((start, len(crops)))
        return crops, region_slices

    @staticmethod
    def _join_prose_lines(lines: List[str]) -> str:
        """Join OCR'd horizontal lines into natural prose without fusing Latin words or bullets."""
        cleaned = [ln.strip() for ln in lines if ln and ln.strip()]
        if not cleaned:
            return ""
        if len(cleaned) == 1:
            return cleaned[0]
        out = cleaned[0]
        for nxt in cleaned[1:]:
            prev_ch = out[-1]
            nxt_ch = nxt[0]
            is_cjk_prev = ("\u3040" <= prev_ch <= "\u30ff") or ("\u4e00" <= prev_ch <= "\u9fff") or (
                "\u3000" <= prev_ch <= "\u303f"
            ) or prev_ch in "！？：；・〜ー"
            is_cjk_nxt = ("\u3040" <= nxt_ch <= "\u30ff") or ("\u4e00" <= nxt_ch <= "\u9fff") or (
                "\u3000" <= nxt_ch <= "\u303f"
            ) or nxt_ch in "！？：；・〜ー"
            is_bullet_break = nxt_ch in "■●◆▪※<" or prev_ch == ">"
            is_short_heading = len(cleaned[0]) <= 10 and out == cleaned[0] and prev_ch not in "、。,.!?！？…」』"
            if is_bullet_break or is_short_heading or not (is_cjk_prev and is_cjk_nxt):
                out += " " + nxt
            else:
                out += nxt
        return out

    def _run_manga_ocr_on_regions(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """High-quality Japanese OCR via manga-ocr."""
        if not self._mocr_model:
            from manga_ocr import MangaOcr

            model_path = ocr_path("manga-ocr-base")
            logger.info("[Modular] [VRAM] Loading MangaOCR model...")
            self._mocr_model = MangaOcr(str(model_path) if model_path.exists() else None)
            logger.info("[Modular] MangaOCR loaded.")

        crops, slices = self._build_line_aware_crops(image, regions, expand_px=4, border=16)
        for region, (s_i, e_i) in zip(regions, slices):
            try:
                line_texts = [self._mocr_model(c) for c in crops[s_i:e_i]]
                region.source_text = self._join_prose_lines(line_texts)
                region.confidence = 0.85 if region.source_text and region.source_text.strip() else 0.0
            except Exception as e:
                logger.warning(f"[MangaOCR] Failed: {e}")
        return regions

    def _run_manga_ocr_ar(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Autoregressive Japanese Manga OCR (muscgab/manga-ocr-ar-experimental)."""
        if not regions:
            return regions

        model_dir = ocr_path("manga-ocr-ar-experimental")
        infer_path = model_dir / "infer.py"
        if not infer_path.exists() or not (model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"manga-ocr-ar-experimental missing at {model_dir}")

        if not hasattr(self, "_manga_ocr_ar") or self._manga_ocr_ar is None:
            import importlib.util

            spec = importlib.util.spec_from_file_location("manga_ocr_ar_infer", str(infer_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            logger.info("[Modular] [VRAM] Loading Manga-OCR AR (experimental, JPN)...")
            self._manga_ocr_ar = mod.MangaOCR(path=model_dir, device=self.device, fast=False)

        crops, slices = self._build_line_aware_crops(image, regions, expand_px=4, border=10)
        texts = self._manga_ocr_ar(crops, batch_size=min(32, max(1, len(crops))))
        for region, (s_i, e_i) in zip(regions, slices):
            region.source_text = self._join_prose_lines(texts[s_i:e_i])
            region.confidence = 0.90 if region.source_text else 0.0
        return regions

    def _ensure_hayai_loaded(self) -> None:
        """Lazy-load Hayai OCR v2.7 Supernova model and processor."""
        if hasattr(self, "_hayai_model") and self._hayai_model is not None:
            return
        model_dir = ocr_path("hayai-ocr-v2.7-supernova")
        if not (model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"hayai-ocr-v2.7-supernova missing at {model_dir}")

        from transformers import AutoModel, AutoProcessor

        logger.info("[Modular] [VRAM] Loading Hayai OCR v2.7 Supernova (JPN/CHN/KOR/ENG)...")
        self._hayai_model = (
            AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
            .to(self.device)
            .eval()
        )
        self._hayai_processor = AutoProcessor.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )

    def _run_hayai_batch_crops(self, crops: List[Image.Image], max_tokens: int) -> List[str]:
        """Run Hayai OCR on a list of pre-built crops and return normalized strings."""
        if not crops:
            return []
        import re
        import unicodedata

        use_cuda_graph = str(self.device).startswith("cuda")
        texts = self._hayai_model.ocr(
            crops,
            self._hayai_processor,
            max_patches="auto",
            batch_size=min(32, max(1, len(crops))),
            escalate=False,
            max_new_tokens=max_tokens,
            use_cuda_graph=use_cuda_graph,
        )
        if isinstance(texts, str):
            texts = [texts]
        return [
            re.sub(r"[\r\n\t]+", " ", unicodedata.normalize("NFKC", str(raw or ""))).strip()
            for raw in texts
        ]

    def _run_hayai_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Hayai OCR v2.7 Supernova (JPN / CHN / KOR / ENG)."""
        if not regions:
            return regions
        img_np = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
        non_blank = [r for r in regions if not self._is_blank_region_np(img_np, *r.bbox)]
        for r in regions:
            if r not in non_blank:
                r.source_text = ""
                r.confidence = 0.0
        if not non_blank:
            return regions
        self._ensure_hayai_loaded()
        crops, slices = self._build_line_aware_crops(image, non_blank, expand_px=4, border=10)
        max_tokens = 256 if any(max(r.w, r.h) > 350 and not getattr(r, "_prose_lines", None) for r in non_blank) else 128
        norm_texts = self._run_hayai_batch_crops(crops, max_tokens=max_tokens)

        for region, (s_i, e_i) in zip(non_blank, slices):
            joined = self._join_prose_lines(norm_texts[s_i:e_i])
            region.source_text = joined
            region.confidence = 0.92 if joined else 0.0
        return regions

    def run_hayai_ocr_batch(self, items: list, progress_callback=None) -> None:
        """
        Run Hayai OCR v2.7 globally across [(image, regions), ...] in GPU batches.
        Groups short regions (max_new_tokens=128) separately from huge regions (256),
        and reports smooth crop-level progress if *progress_callback* is provided.
        """
        if not items:
            return
        self._ensure_hayai_loaded()

        # Collect crops grouped by max_tokens bucket: 128 vs 256
        buckets = {128: [], 256: []}  # token_limit -> [(region, crops_list)]
        for image, regions in items:
            if image is None or not regions:
                continue
            img_np = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
            active_regions = []
            for r in regions:
                if self._is_blank_region_np(img_np, *r.bbox):
                    r.source_text = ""
                    r.confidence = 0.0
                else:
                    active_regions.append(r)
            if not active_regions:
                continue
            crops, slices = self._build_line_aware_crops(image, active_regions, expand_px=4, border=10)
            for region, (s_i, e_i) in zip(active_regions, slices):
                reg_crops = crops[s_i:e_i]
                tok = 256 if (max(region.w, region.h) > 350 and not getattr(region, "_prose_lines", None)) else 128
                buckets[tok].append((region, reg_crops))

        prepared_buckets = []
        total_crops = 0
        for tok_limit, entries in buckets.items():
            if not entries:
                continue
            flat_crops = []
            entry_slices = []
            for region, reg_crops in entries:
                s_i = len(flat_crops)
                flat_crops.extend(reg_crops)
                entry_slices.append((region, s_i, len(flat_crops)))
            if flat_crops:
                prepared_buckets.append((tok_limit, flat_crops, entry_slices))
                total_crops += len(flat_crops)

        if not total_crops:
            return

        done_crops = 0
        chunk_size = 32
        if progress_callback:
            progress_callback(0, total_crops)

        for tok_limit, flat_crops, entry_slices in prepared_buckets:
            norm_texts = []
            for start in range(0, len(flat_crops), chunk_size):
                chunk = flat_crops[start : start + chunk_size]
                norm_texts.extend(self._run_hayai_batch_crops(chunk, max_tokens=tok_limit))
                done_crops += len(chunk)
                if progress_callback:
                    progress_callback(done_crops, total_crops)

            for region, s_i, e_i in entry_slices:
                joined = self._join_prose_lines(norm_texts[s_i:e_i])
                region.source_text = joined
                region.confidence = 0.92 if joined else 0.0

    def _run_baberu_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Baberu OCR v1.2 (genshiai-daichi/baberu-ocr — JPN / CHN / ENG, ONNX)."""
        if not regions:
            return regions

        model_dir = ocr_path("baberu-ocr")
        infer_path = model_dir / "onnx_infer.py"
        onnx_dir = model_dir / "onnx"
        tokenizer_dir = model_dir / "tokenizer"
        required_files = [
            infer_path,
            onnx_dir / "vision_fp16.onnx",
            onnx_dir / "decoder_prefill_int8.onnx",
            onnx_dir / "decoder_step_int8.onnx",
            tokenizer_dir / "vocab.json",
        ]
        missing = [str(p) for p in required_files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"baberu-ocr ONNX files missing: {missing}")

        if not hasattr(self, "_baberu_ocr") or self._baberu_ocr is None:
            import importlib.util

            spec = importlib.util.spec_from_file_location("baberu_ocr_onnx_infer", str(infer_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            logger.info("[Modular] Loading Baberu OCR v1.2 ONNX (JPN/CHN/ENG)...")
            self._baberu_ocr = mod.BaberuOnnxOCR(onnx_dir, tokenizer_dir, vision="vision_fp16.onnx")

        crops, slices = self._build_line_aware_crops(image, regions, expand_px=4, border=10)
        for region, (s_i, e_i) in zip(regions, slices):
            line_texts = [(self._baberu_ocr(c) or "").strip() for c in crops[s_i:e_i]]
            region.source_text = self._join_prose_lines(line_texts)
            region.confidence = 0.90 if region.source_text else 0.0
        return regions

    @staticmethod
    def needs_vlm_ocr(image: Image.Image, region: BubbleRegion, source_lang: str = "") -> bool:
        """
        Return True if a region's PP-OCRv5 result is missing, low-confidence,
        stylized/dense, or has comic-font OCR quirks and should be refined by Qwen3-VL.
        """
        import re

        txt = (region.source_text or "").strip()
        area = int(region.w * region.h)

        # Skip tiny free-floating SFX / artwork noise (never worth a VLM call)
        if region.bubble_id == -1 and area < 35000:
            if not txt:
                return area >= 8000
            words = txt.split()
            if len(txt) <= 14 and len(words) <= 2 and "?" not in txt:
                return False

        if not txt:
            return True

        conf = float(getattr(region, "confidence", 0.0))
        conf_thresh = 0.95 if region.bubble_id >= 0 else 0.90
        if conf < conf_thresh:
            return True

        # UI stat boxes or fused multi-digit stat strings
        if "BWH" in txt or "Status" in txt or re.search(r"\d{4,}", txt):
            return True

        # Large dense prose / multi-column boxes (e.g. epilogues)
        if area > 100000 or len(txt) >= 120:
            return True

        # Free-floating multi-word stylized/tilted titles & boxes
        if region.bubble_id == -1 and len(txt) >= 15:
            return True

        # Known comic-font swap patterns, stray artifacts, fused words, or broken punctuation
        if re.search(
            r"\bM[1/]\b|[ÃÀ]|^\s*[:;][A-ZÁÉÍÓÚÜÑ]|[A-Za-zÁÉÍÓÚÜÑ]{16,}|"
            r"(?:^|\s)[14/|\\](?:\s|$)|[a-z][A-Z]|[A-ZÁÉÍÓÚÜÑ]{4,}-[A-ZÁÉÍÓÚÜÑ]{4,}|"
            r"\b[A-Z]{2,}\.\s+[A-Z]{2,}",
            txt,
        ):
            return True
        if re.search(
            r"\b(?:LNA|LINA|MLY|MLIY|LN|AUNQLE|DESPLES|SLJET\w*|VOLUPTOSA|NUINCA|WUCHO|YLINA|LYNA|ESTOX|LHHH|UHHH|QHE|QL[AEIOUÉÁ]|"
            r"CHID|SHEN|SHF|OCIO|EPILOG|EPILUG|CENERAL|CRANO|GRANO|OBIET|RESHLT|PHDE|DIBLJ|ALIN|JEJET)\w*",
            txt,
        ):
            return True

        # Spanish sentence missing opening ¿/¡ when ending in ? or ! (only multi-word)
        sl = (source_lang or "").lower()
        if ("spa" in sl or sl == "es") and " " in txt:
            if ("?" in txt and "¿" not in txt) or ("!" in txt and "¡" not in txt):
                return True

        return False

    def run_qwen_vl_batch(self, page_items: List[tuple], progress_callback=None) -> None:
        """
        Run Qwen3-VL-2B-Instruct (4-bit BNB NF4) globally across [(image, regions), ...]
        sorted by crop area for maximum GPU speed and ~1.7GB VRAM usage.
        """
        flat_entries = []  # (image, region)
        for image, regions in page_items:
            if image is None or not regions:
                continue
            for region in regions:
                flat_entries.append((image, region))

        if not flat_entries:
            return

        import re
        import torch

        if not hasattr(self, "_qwen3_vl_model") or self._qwen3_vl_model is None:
            self._qwen3_vl_model, self._qwen3_vl_processor = load_qwen3_vl_model(
                device=str(self.device),
                min_pixels=16 * 32 * 32,
                max_pixels=384 * 32 * 32,
            )

        src_lang = (self.cfg.get("source_lang_override") or self.cfg.get("source_lang") or "").lower()
        lang_tag = ""
        if "spa" in src_lang or src_lang == "es":
            lang_tag = " Spanish/English"
        elif "jpn" in src_lang or "ja" in src_lang:
            lang_tag = " Japanese"
        elif "zho" in src_lang or "zh" in src_lang:
            lang_tag = " Chinese"
        elif "kor" in src_lang or "ko" in src_lang:
            lang_tag = " Korean"

        prompt = (
            f"Transcribe the exact{lang_tag} text shown in this image crop. "
            "Preserve accents, case, and symbols (→, :). Join hyphenated line-breaks. "
            "If there is no readable text, output NONE."
        )

        from PIL import Image as _PILImage
        from core.paddleocr_wrapper import _extract_clean_bubble_crop

        crops = []
        for im, reg in flat_entries:
            c = _extract_clean_bubble_crop(im, reg, expand_px=2)
            # Upscale tiny crops / short UI stat strips 2x so thin '→', '@', and 'U' strokes are sharp
            if (c.width < 110 or c.height < 110) and (c.width * c.height * 4 <= 380000):
                c = c.resize((c.width * 2, c.height * 2), resample=_PILImage.LANCZOS)
            crops.append(c)
        processor = self._qwen3_vl_processor
        model = self._qwen3_vl_model

        # Keep small/normal bubbles batched; run huge prose boxes individually
        indexed = sorted(enumerate(crops), key=lambda t: t[1].width * t[1].height)
        small_items = [(idx, c) for idx, c in indexed if (c.width * c.height) <= 160000]
        large_items = [(idx, c) for idx, c in indexed if (c.width * c.height) > 160000]
        batch_size = int(self.cfg.get("qwen_vl_batch_size", 10))
        batches = [small_items[s : s + batch_size] for s in range(0, len(small_items), batch_size)]
        batches.extend([[item] for item in large_items])
        model_device = next(model.parameters()).device
        total_crops = len(flat_entries)
        done_crops = 0
        if progress_callback and total_crops > 0:
            progress_callback(0, total_crops)

        for batch in batches:
            batch_indices = [idx for idx, _ in batch]
            batch_imgs = [crop for _, crop in batch]
            batch_msgs = [
                [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": prompt}]}]
                for crop in batch_imgs
            ]

            texts_in = [
                processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                for msg in batch_msgs
            ]
            inputs = processor(
                text=texts_in,
                images=batch_imgs,
                padding=True,
                return_tensors="pt",
            ).to(model_device)

            max_area = max(c.width * c.height for c in batch_imgs)
            if max_area > 350000:
                max_tok = 480
            elif max_area > 90000:
                max_tok = 220
            elif max_area < 28000:
                max_tok = 48
            else:
                max_tok = 112

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_tok,
                    do_sample=False,
                    use_cache=True,
                    repetition_penalty=1.08,
                    no_repeat_ngram_size=5,
                )

            prompt_len = inputs["input_ids"].shape[1]
            out_ids = generated_ids[:, prompt_len:]
            decoded = processor.batch_decode(
                out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            for flat_idx, raw_txt in zip(batch_indices, decoded):
                txt = (raw_txt or "").strip()
                txt = re.sub(r"^```[^\n]*\n?|```$", "", txt).strip()
                if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
                    if txt.count('"') == 2 and not txt.endswith('."'):
                        txt = txt[1:-1].strip()
                low = txt.lower().strip("[](). ")
                if low in ("empty", "blank", "none", "n/a") or any(
                    p in low for p in ("no hay texto", "there is no text", "no readable text", "no text in", "imagen proporcionada")
                ):
                    txt = ""
                elif not re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}|[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", txt) and txt.count("-") >= 3:
                    # Drop looping clock/dash/punctuation hallucinations on narrow blank crops
                    txt = ""
                _im, region = flat_entries[flat_idx]
                region.source_text = txt
                region.confidence = 0.94 if txt else 0.0
            done_crops += len(batch)
            if progress_callback and total_crops > 0:
                progress_callback(done_crops, total_crops)

    def _run_qwen3_vl_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Qwen3-VL-2B-Instruct (4-bit BNB NF4) — Fast context-aware multilingual comic OCR."""
        if not regions:
            return regions
        self.run_qwen_vl_batch([(image, regions)])
        return regions

    def _run_hybrid_qwen3_vl_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Hybrid OCR: fast PP-OCRv5 ONNX first, escalating only hard/uncertain bubbles to Qwen3-VL-2B."""
        if not regions:
            return regions
        from core.paddleocr_wrapper import run_paddle_ocr_on_regions

        regions = run_paddle_ocr_on_regions(image, regions, self.cfg, use_v5=True)
        src_lang = self.cfg.get("source_lang_override") or self.cfg.get("source_lang") or ""
        hard_regions = [r for r in regions if self.needs_vlm_ocr(image, r, source_lang=src_lang)]
        if hard_regions:
            self.run_qwen_vl_batch([(image, hard_regions)])
        return regions
