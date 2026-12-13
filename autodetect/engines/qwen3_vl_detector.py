import io
import json
import logging
import re

import numpy as np
from PIL import Image

from autodetect.base import BaseDetector
from core.model_paths import ocr_path

logger = logging.getLogger("autodetect.local_qwen3_vl")


class LocalQwen3VLDetector(BaseDetector):
    """Offline language detector powered by local Qwen3-VL-2B-Instruct (4-bit)."""

    name = "local_qwen3_vl"
    model = "qwen3-vl-2b-4bit"

    def __init__(self):
        super().__init__()
        self.name = type(self).name
        self.model = type(self).model
        self.requires_api_key = False
        self.is_free = True
        self._vl_model = None
        self._vl_processor = None

    def _ensure_loaded(self):
        if self._vl_model is not None and self._vl_processor is not None:
            return
        import torch
        from core.pipeline.ocr_engines import load_qwen3_vl_model

        device = "cuda" if torch.cuda.is_available() else "cpu"
        self._vl_model, self._vl_processor = load_qwen3_vl_model(
            device=device,
            min_pixels=16 * 32 * 32,
            max_pixels=512 * 32 * 32,
        )

    def unload(self):
        if self._vl_model is not None or self._vl_processor is not None:
            from core.pipeline.ocr_engines import unload_qwen3_vl_model

            model, proc = self._vl_model, self._vl_processor
            self._vl_model = None
            self._vl_processor = None
            unload_qwen3_vl_model(model, proc)

    @staticmethod
    def _extract_candidate_views(img: Image.Image) -> list:
        """Split very tall webtoon strips into crisp tiles; keep standard pages whole."""
        w, h = img.size
        if h <= w * 2.2:
            return [img]

        tile_h = min(h, max(900, int(w * 1.6)))
        if tile_h >= h:
            return [img]

        # Sample top, middle, and lower-middle sections to keep text legible without excessive downscaling
        positions = [0, max(0, (h - tile_h) // 2), max(0, h - tile_h)]
        seen_y = set()
        views = []
        for y1 in positions:
            if y1 in seen_y:
                continue
            seen_y.add(y1)
            crop = img.crop((0, y1, w, min(h, y1 + tile_h)))
            if float(np.std(np.asarray(crop))) < 8.0:
                continue
            views.append(crop)

        return views or [img.crop((0, 0, w, tile_h))]

    @staticmethod
    def _infer_script_fallback(text: str) -> list:
        if not text:
            return []
        has_kana = bool(re.search(r"[\u3040-\u30ff\u31f0-\u31ff]", text))
        has_hangul = bool(re.search(r"[\u1100-\u11ff\uac00-\ud7af]", text))
        has_han = bool(re.search(r"[\u4e00-\u9fff]", text))
        if has_kana:
            return [{"name": "Japanese", "iso_code": "ja", "script": "Kana", "confidence": "medium", "evidence": text[:40]}]
        if has_hangul:
            return [{"name": "Korean", "iso_code": "ko", "script": "Hangul", "confidence": "medium", "evidence": text[:40]}]
        if has_han:
            return [{"name": "Chinese", "iso_code": "zh-cn", "script": "Han", "confidence": "medium", "evidence": text[:40]}]
        return []

    def _parse_response(self, raw_text: str) -> dict:
        cleaned = (raw_text or "").strip()
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.IGNORECASE).strip()

        parsed = None
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
            except json.JSONDecodeError:
                parsed = None

        if not isinstance(parsed, dict):
            fallback_langs = self._infer_script_fallback(cleaned)
            return {
                "languages": fallback_langs,
                "hasText": bool(fallback_langs),
                "transcription": cleaned[:120] if fallback_langs else "",
                "summary": "Parsed from raw Qwen3-VL output",
                "engine": self.name,
            }

        languages = parsed.get("languages")
        if not isinstance(languages, list):
            languages = []
        transcription = str(parsed.get("transcription") or "").strip()
        has_text = bool(parsed.get("hasText", bool(languages)))

        if has_text and not languages and transcription:
            languages = self._infer_script_fallback(transcription)

        return {
            "languages": languages,
            "hasText": bool(has_text and languages),
            "transcription": transcription,
            "summary": str(parsed.get("summary") or "").strip(),
            "engine": self.name,
        }

    def _detect_view(self, view: Image.Image) -> dict:
        import torch

        prompt = (
            "Analyze the image and detect the primary language of the visible comic or speech-bubble text. "
            "First read the most legible text, then identify the language from the actual letters, "
            "characters, diacritics, and script shown (distinguish Japanese kana/kanji, Korean hangul, "
            "Simplified Chinese, Traditional Chinese, English, Spanish, etc.). "
            "If there is no readable dialogue or text, set hasText to false and languages to []. "
            "Return ONLY valid JSON with this exact structure:\n"
            '{"hasText": true, "transcription": "short sample of readable text", '
            '"languages": [{"name": "Language Name", "iso_code": "ja/ko/zh-cn/zh-tw/en/es", '
            '"script": "Script Name", "confidence": "high/medium/low", "evidence": "short text sample"}], '
            '"summary": "brief description"}'
        )

        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": view},
                    {"type": "text", "text": prompt},
                ],
            }
        ]
        text_in = self._vl_processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        model_device = next(self._vl_model.parameters()).device
        inputs = self._vl_processor(
            text=[text_in],
            images=[view],
            padding=True,
            return_tensors="pt",
        ).to(model_device)

        with torch.inference_mode():
            generated_ids = self._vl_model.generate(
                **inputs,
                max_new_tokens=180,
                do_sample=False,
                use_cache=True,
            )

        prompt_len = inputs["input_ids"].shape[1]
        out_ids = generated_ids[:, prompt_len:]
        decoded = self._vl_processor.batch_decode(
            out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
        raw_out = decoded[0] if decoded else ""
        return self._parse_response(raw_out)

    def detect(self, image_bytes: bytes) -> dict:
        try:
            self._ensure_loaded()
            with Image.open(io.BytesIO(image_bytes)) as im:
                rgb_img = im.convert("RGB")
                views = self._extract_candidate_views(rgb_img)

            last_result = None
            for view in views:
                result = self._detect_view(view)
                last_result = result
                if result.get("hasText") and result.get("languages"):
                    return result

            return last_result or {
                "languages": [],
                "hasText": False,
                "summary": "No readable text found",
                "engine": self.name,
            }
        except Exception as e:
            logger.warning("Local Qwen3-VL detection failed: %s", e)
            return {
                "languages": [],
                "hasText": False,
                "summary": f"Error: {str(e)}",
                "engine": self.name,
                "error": str(e),
            }

    def test_connection(self) -> bool:
        model_dir = ocr_path("qwen3-vl-2b-4bit")
        if not (model_dir / "model.safetensors").exists():
            return False
        try:
            import torch  # noqa: F401
            from transformers import Qwen3VLForConditionalGeneration  # noqa: F401
            return True
        except Exception:
            return False
