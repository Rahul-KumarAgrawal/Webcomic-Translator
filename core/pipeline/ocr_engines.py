"""Modular OCR engine implementations and symbol fallback."""

import logging
from typing import List

import numpy as np
from PIL import Image, ImageOps

from core.model_paths import ocr_path
from core.pipeline.types import BubbleRegion

logger = logging.getLogger("core.inpainter")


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
                    from core.paddleocr_wrapper import get_paddle_ocr

                    ocr = get_paddle_ocr("en")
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

    def _run_manga_ocr_on_regions(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """High-quality Japanese OCR via manga-ocr."""
        if not self._mocr_model:
            from manga_ocr import MangaOcr

            model_path = ocr_path("manga-ocr-base")
            logger.info("[Modular] [VRAM] Loading MangaOCR model...")
            self._mocr_model = MangaOcr(str(model_path) if model_path.exists() else None)
            logger.info("[Modular] MangaOCR loaded.")

        for region in regions:
            try:
                crop = self._prepare_ocr_crop(image, region, expand_px=4, border=16)
                region.source_text = self._mocr_model(crop)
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

        crops = [self._prepare_ocr_crop(image, region, expand_px=4, border=10) for region in regions]
        texts = self._manga_ocr_ar(crops, batch_size=min(32, max(1, len(crops))))
        for region, text in zip(regions, texts):
            region.source_text = (text or "").strip()
            region.confidence = 0.90 if region.source_text else 0.0
        return regions

    def _run_hayai_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Hayai OCR v2.7 Supernova (JPN / CHN / KOR / ENG)."""
        if not regions:
            return regions

        model_dir = ocr_path("hayai-ocr-v2.7-supernova")
        if not (model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"hayai-ocr-v2.7-supernova missing at {model_dir}")

        if not hasattr(self, "_hayai_model") or self._hayai_model is None:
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

        import re
        import unicodedata

        crops = [self._prepare_ocr_crop(image, region, expand_px=4, border=10) for region in regions]
        use_cuda_graph = str(self.device).startswith("cuda")
        texts = self._hayai_model.ocr(
            crops,
            self._hayai_processor,
            max_patches="auto",
            batch_size=min(32, max(1, len(crops))),
            escalate=False,
            max_new_tokens=128,
            use_cuda_graph=use_cuda_graph,
        )
        if isinstance(texts, str):
            texts = [texts]

        for region, raw_text in zip(regions, texts):
            txt = unicodedata.normalize("NFKC", str(raw_text or ""))
            txt = re.sub(r"[\r\n\t]+", " ", txt).strip()
            region.source_text = txt
            region.confidence = 0.92 if txt else 0.0
        return regions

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

        for region in regions:
            crop = self._prepare_ocr_crop(image, region, expand_px=4, border=10)
            txt = (self._baberu_ocr(crop) or "").strip()
            region.source_text = txt
            region.confidence = 0.90 if txt else 0.0
        return regions
