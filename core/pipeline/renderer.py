"""Text rendering, font style detection, auto-sizing, and emoji fallback."""

import logging
import os
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.model_paths import ROOT_DIR, font_path as resolve_font_model_path
from core.pipeline.types import BubbleRegion

logger = logging.getLogger("core.inpainter")


class RendererMixin:
    """Font style analysis, color contrast, and text drawing helpers for Inpainter."""

    def _run_yuzumarker_font_detection(self, image: Image.Image, region: BubbleRegion) -> str:
        """Use Yuzumarker ONNX model to detect font style from a crop."""
        if not hasattr(self, "_font_det_session") or self._font_det_session is None:
            try:
                import onnxruntime as ort

                model_path = resolve_font_model_path("font-detection", "font-detector_int8.onnx")
                if not model_path.exists():
                    model_path = resolve_font_model_path("font-detection", "font-detector.onnx")
                if not model_path.exists():
                    print("\n" + "!" * 60)
                    print("⚠️  WARNING: Yuzumarker font model missing! Falling back...")
                    print("Please run: .\\runtime\\python\\python.exe scripts/download_new_models.py")
                    print("!" * 60 + "\n")
                    return "default"
                self._font_det_session = ort.InferenceSession(
                    str(model_path), providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
                )
                logger.info("[Modular] Yuzumarker font detection loaded.")
            except Exception as e:
                logger.error("[Modular] Failed to load Yuzumarker font detection: %s", e)
                return "default"

        try:
            import cv2

            crop = np.array(region.crop(image).convert("RGB"))
            crop = cv2.resize(crop, (512, 512)).astype(np.float32) / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            crop = np.expand_dims(((crop - mean) / std).transpose(2, 0, 1), 0).astype(np.float32)

            outputs = self._font_det_session.run(None, {self._font_det_session.get_inputs()[0].name: crop})
            idx = int(np.argmax(outputs[0]))
            style_map = {0: "normal", 1: "bold", 2: "italic", 3: "handwritten", 4: "sfx"}
            return style_map.get(idx, "default")
        except Exception as e:
            logger.warning("[Yuzumarker] Font detection failed: %s", e)
            return "default"

    def render_text(self, image: Image.Image, regions: List[BubbleRegion]) -> Image.Image:
        """Draw translated text into each bubble region using region.font_cfg."""
        result = image.copy()
        draw = ImageDraw.Draw(result)

        if self.cfg.get("font_detection_engine", "default") == "yuzumarker":
            for region in regions:
                if region.translated_text:
                    detected_style = self._run_yuzumarker_font_detection(image, region)
                    region.font_style = detected_style
                    logger.debug("[Yuzumarker] Region style: %s", detected_style)

        for region in regions:
            if not region.translated_text:
                continue
            font_cfg = region.font_cfg
            color = font_cfg.get("color", "auto")
            size_setting = font_cfg.get("size", "auto")
            font_path = font_cfg.get("family", None)

            font_size = (
                self._auto_font_size(region, region.translated_text, font_path)
                if size_setting == "auto"
                else int(size_setting)
            )

            bg_color = self._detect_bubble_bg_color(result, region)
            if color == "auto":
                color = "#FFFFFF" if self._is_dark_background(bg_color) else "#000000"

            if region.bubble_id != -1:
                outline_color = f"#{bg_color[0]:02X}{bg_color[1]:02X}{bg_color[2]:02X}"
            else:
                outline_color = "#000000" if color.upper() in ("#FFFFFF", "#FFF", "WHITE") else "#FFFFFF"

            font = self._load_font(font_path, font_size)
            self._draw_text_in_bubble(draw, region, region.translated_text, font, color, outline_color)

        return result

    def _detect_bubble_bg_color(self, image: Image.Image, region: BubbleRegion) -> tuple:
        """Detect the dominant RGB inside an already-inpainted bubble region."""
        x1, y1, x2, y2 = region.bbox
        img_w, img_h = image.size
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)

        w, h = x2 - x1, y2 - y1
        if w < 2 or h < 2:
            return (255, 255, 255)

        margin_x = max(1, int(w * 0.2))
        margin_y = max(1, int(h * 0.2))
        inner_x1, inner_y1 = x1 + margin_x, y1 + margin_y
        inner_x2, inner_y2 = x2 - margin_x, y2 - margin_y

        if inner_x2 <= inner_x1 or inner_y2 <= inner_y1:
            return tuple(image.getpixel(((x1 + x2) // 2, (y1 + y2) // 2)))[:3]

        inner_pixels = np.array(image)[inner_y1:inner_y2, inner_x1:inner_x2].reshape(-1, 3)
        return tuple(np.median(inner_pixels, axis=0).astype(int))

    @staticmethod
    def _is_dark_background(bg_color: tuple) -> bool:
        r, g, b = bg_color[:3]
        return (0.299 * r + 0.587 * g + 0.114 * b) < 128

    def _load_font(self, font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
        try:
            if font_path and Path(font_path).exists():
                return ImageFont.truetype(str(font_path), size)
        except Exception:
            pass

        for fp in (
            "C:/Windows/Fonts/Arial.ttf",
            "C:/Windows/Fonts/Calibri.ttf",
            "C:/Windows/Fonts/Verdana.ttf",
            "C:/Windows/Fonts/Tahoma.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ):
            try:
                if Path(fp).exists():
                    return ImageFont.truetype(fp, size)
            except Exception:
                continue
        return ImageFont.load_default()

    def _auto_font_size(self, region: BubbleRegion, text: str, font_path: Optional[str]) -> int:
        """Binary-search largest font size fitting all words & wrapped lines inside region."""
        padding = 6
        max_w = max(region.w - padding * 2, 10)
        max_h = max(region.h - padding * 2, 10)
        words = text.split() or [text]

        lo, hi = 8, 48
        best = lo
        tmp_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))

        while lo <= hi:
            mid = (lo + hi) // 2
            font = self._load_font(font_path, mid)
            emoji_font = self._load_emoji_font(mid)

            longest_word_w = max((self._get_mixed_textlength(w, font, emoji_font, tmp_draw) for w in words), default=0)
            if longest_word_w > max_w:
                hi = mid - 1
                continue

            wrap_lines: List[str] = []
            current = ""
            for word in words:
                test = (current + " " + word).strip()
                if self._get_mixed_textlength(test, font, emoji_font, tmp_draw) <= max_w:
                    current = test
                else:
                    if current:
                        wrap_lines.append(current)
                    current = word
            if current:
                wrap_lines.append(current)

            if len(wrap_lines) * (mid + 2) <= max_h:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1

        return best

    def _wrap_text(
        self, text: str, font: ImageFont.FreeTypeFont, max_w: int, draw: ImageDraw.ImageDraw
    ) -> List[str]:
        words = text.split()
        lines: List[str] = []
        current = ""

        for word in words:
            test = (current + " " + word).strip()
            if draw.textlength(test, font=font) <= max_w:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word

        if current:
            lines.append(current)
        return lines or [text]

    def _load_emoji_font(self, size: int) -> ImageFont.FreeTypeFont:
        fallbacks = [
            str(ROOT_DIR / "fonts" / "Arial-Unicode-Regular.ttf"),
            "C:/Windows/Fonts/seguiemj.ttf",
            "C:/Windows/Fonts/symbola.ttf",
            "C:/Windows/Fonts/arialuni.ttf",
            "C:/Windows/Fonts/msgothic.ttc",
            "seguiemj.ttf",
            "symbola.ttf",
            "arialuni.ttf",
        ]
        for f in fallbacks:
            try:
                if os.path.exists(f) or not os.path.isabs(f):
                    return ImageFont.truetype(f, size)
            except Exception:
                continue
        return ImageFont.load_default()

    def _is_emoji(self, char: str) -> bool:
        if char in "♥♡❤💔❣🖤💕💞💓💗💖💘💝✨💢⭐🌟💫💨💦💧🔥💨💤":
            return True
        code = ord(char)
        if 0x2600 <= code <= 0x26FF or 0x2700 <= code <= 0x27BF:
            return True
        return code > 0x2000

    def _draw_mixed_line(
        self,
        draw: ImageDraw.ImageDraw,
        x: int,
        y: int,
        line: str,
        primary_font: ImageFont.FreeTypeFont,
        emoji_font: ImageFont.FreeTypeFont,
        color: str,
        outline_color: str,
    ) -> None:
        current_x = x
        for char in line:
            use_emoji = self._is_emoji(char)
            if not use_emoji:
                try:
                    if primary_font.getmask(char).getbbox() is None:
                        use_emoji = True
                except Exception:
                    use_emoji = True

            font = emoji_font if use_emoji else primary_font
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                draw.text((current_x + dx, y + dy), char, font=font, fill=outline_color)
            draw.text((current_x, y), char, font=font, fill=color)
            current_x += int(draw.textlength(char, font=font))

    def _get_mixed_textlength(
        self,
        text: str,
        primary_font: ImageFont.FreeTypeFont,
        emoji_font: ImageFont.FreeTypeFont,
        draw: ImageDraw.ImageDraw,
    ) -> float:
        total = 0.0
        for char in text:
            use_emoji = self._is_emoji(char)
            if not use_emoji:
                try:
                    if primary_font.getmask(char).getbbox() is None:
                        use_emoji = True
                except Exception:
                    use_emoji = True
            font = emoji_font if use_emoji else primary_font
            total += draw.textlength(char, font=font)
        return total

    def _draw_text_in_bubble(
        self,
        draw: ImageDraw.ImageDraw,
        region: BubbleRegion,
        text: str,
        font: ImageFont.FreeTypeFont,
        color: str,
        outline_color: str = None,
    ) -> None:
        padding = 6
        max_w = max(region.w - padding * 2, 10)
        font_size = font.size if hasattr(font, "size") else 12
        emoji_font = self._load_emoji_font(font_size)

        words = text.split()
        lines: List[str] = []
        current = ""
        for word in words:
            test = (current + " " + word).strip()
            if self._get_mixed_textlength(test, font, emoji_font, draw) <= max_w:
                current = test
            else:
                if current:
                    lines.append(current)
                current = word
        if current:
            lines.append(current)

        line_h = font_size + 2
        total_h = len(lines) * line_h
        start_y = region.y + (region.h - total_h) // 2
        bubble_left = region.x + padding
        bubble_right = region.x + region.w - padding

        if outline_color is None:
            outline_color = "#000000" if color.upper() in ("#FFFFFF", "#FFF", "WHITE") else "#FFFFFF"

        for i, line in enumerate(lines):
            y = start_y + i * line_h
            line_w = int(self._get_mixed_textlength(line, font, emoji_font, draw))
            x = max(bubble_left, min(region.x + (region.w - line_w) // 2, bubble_right - line_w))
            self._draw_mixed_line(draw, x, y, line, font, emoji_font, color, outline_color)
