"""Text rendering, font style detection, auto-sizing, and emoji fallback."""

import logging
import os
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.model_paths import ROOT_DIR, font_path as resolve_font_model_path
from core.pipeline.types import BubbleRegion

logger = logging.getLogger("core.inpainter")
_FONT_TLS = threading.local()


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

        # Count regions sharing the same bubble polygon (e.g. figure-8 or split-panel bubbles)
        mask_counts: dict = {}
        for region in regions:
            if region.translated_text and region.mask_pts is not None and len(region.mask_pts) >= 3:
                mkey = (len(region.mask_pts), tuple(int(v) for v in region.mask_pts[0]))
                mask_counts[mkey] = mask_counts.get(mkey, 0) + 1

        active_regions = [r for r in regions if r.translated_text]
        for region in regions:
            if not region.translated_text:
                continue
            font_cfg = region.font_cfg
            color = font_cfg.get("color", "auto")
            size_setting = font_cfg.get("size", "auto")
            font_path = font_cfg.get("family", None)

            is_shared_mask = False
            if region.mask_pts is not None and len(region.mask_pts) >= 3:
                mkey = (len(region.mask_pts), tuple(int(v) for v in region.mask_pts[0]))
                is_shared_mask = mask_counts.get(mkey, 1) > 1

            other_regions = [r for r in active_regions if r is not region]
            row_spans = self._build_bubble_row_spans(
                region, use_full_bubble=not is_shared_mask, other_regions=other_regions
            )
            font_size = (
                self._auto_font_size(region, region.translated_text, font_path, row_spans=row_spans)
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
            self._draw_text_in_bubble(
                draw, region, region.translated_text, font, color, outline_color, row_spans=row_spans
            )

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

        inner_pixels = np.array(image.crop((inner_x1, inner_y1, inner_x2, inner_y2))).reshape(-1, 3)
        return tuple(np.median(inner_pixels, axis=0).astype(int))

    @staticmethod
    def _is_dark_background(bg_color: tuple) -> bool:
        r, g, b = bg_color[:3]
        return (0.299 * r + 0.587 * g + 0.114 * b) < 128

    def _load_font(self, font_path: Optional[str], size: int) -> ImageFont.FreeTypeFont:
        cache = getattr(_FONT_TLS, "fonts", None)
        if cache is None:
            cache = {}
            _FONT_TLS.fonts = cache
        key = ("primary", font_path or "", int(size))
        if key in cache:
            return cache[key]

        loaded = None
        if font_path and Path(font_path).exists():
            try:
                loaded = ImageFont.truetype(str(font_path), size)
            except Exception:
                loaded = None

        if loaded is None:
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
                        loaded = ImageFont.truetype(fp, size)
                        break
                except Exception:
                    continue

        if loaded is None:
            loaded = ImageFont.load_default()
        cache[key] = loaded
        return loaded

    @staticmethod
    def _build_bubble_row_spans(
        region: BubbleRegion,
        use_full_bubble: bool = True,
        other_regions: Optional[List[BubbleRegion]] = None,
    ) -> Optional[dict]:
        """Compute eroded interior (left_x, right_x) spans per local row y inside region.mask_pts."""
        if region.mask_pts is None or len(region.mask_pts) < 3 or region.w <= 8 or region.h <= 8:
            return None
        try:
            import cv2

            pts = np.asarray(region.mask_pts, dtype=np.int32).reshape(-1, 2)
            if use_full_bubble:
                base_x = int(np.min(pts[:, 0]))
                base_y = int(np.min(pts[:, 1]))
                bw = int(np.max(pts[:, 0])) - base_x + 1
                bh = int(np.max(pts[:, 1])) - base_y + 1
            else:
                base_x, base_y, bw, bh = region.x, region.y, region.w, region.h

            if bw <= 8 or bh <= 8:
                return None

            local_pts = pts - np.array([base_x, base_y], dtype=np.int32)
            poly_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [local_pts], 255)

            # Prevent overlapping/merged bubble masks from spilling text into neighboring bubbles
            if use_full_bubble and other_regions:
                ax1, ay1, ax2, ay2 = region.x, region.y, region.x + region.w, region.y + region.h
                base_x2, base_y2 = base_x + bw, base_y + bh
                for other in other_regions:
                    ox1, oy1, ox2, oy2 = other.x, other.y, other.x + other.w, other.y + other.h
                    if other.mask_pts is not None and len(other.mask_pts) >= 3:
                        opts = np.asarray(other.mask_pts, dtype=np.int32).reshape(-1, 2)
                        omx1, omy1 = int(np.min(opts[:, 0])), int(np.min(opts[:, 1]))
                        omx2, omy2 = int(np.max(opts[:, 0])) + 1, int(np.max(opts[:, 1])) + 1
                    else:
                        omx1, omy1, omx2, omy2 = ox1, oy1, ox2, oy2
                    if omx1 >= base_x2 or omx2 <= base_x or omy1 >= base_y2 or omy2 <= base_y:
                        continue

                    # Exclude the rival region's own detected text box
                    rx1 = max(0, ox1 - base_x)
                    ry1 = max(0, oy1 - base_y)
                    rx2 = min(bw, ox2 - base_x)
                    ry2 = min(bh, oy2 - base_y)
                    if rx2 > rx1 and ry2 > ry1:
                        poly_mask[ry1:ry2, rx1:rx2] = 0

                    # Clip along the Voronoi midpoint between the two text boxes across the neighbor's overlap span
                    h_gap = max(ox1 - ax2, ax1 - ox2)
                    v_gap = max(oy1 - ay2, ay1 - oy2)
                    cy1 = max(0, omy1 - base_y)
                    cy2 = min(bh, omy2 - base_y)
                    cx1 = max(0, omx1 - base_x)
                    cx2 = min(bw, omx2 - base_x)
                    if h_gap >= v_gap and cy2 > cy1:
                        cut_x = (
                            (ax2 + ox1) // 2
                            if ox1 >= ax2
                            else ((ax1 + ox2) // 2 if ax1 >= ox2 else (ax1 + ax2 + ox1 + ox2) // 4)
                        )
                        lx_cut = cut_x - base_x
                        if (ox1 + ox2) >= (ax1 + ax2):
                            if 0 <= lx_cut < bw:
                                poly_mask[cy1:cy2, lx_cut:] = 0
                        elif 0 < lx_cut <= bw:
                            poly_mask[cy1:cy2, :lx_cut] = 0
                    elif v_gap > h_gap and cx2 > cx1:
                        cut_y = (
                            (ay2 + oy1) // 2
                            if oy1 >= ay2
                            else ((ay1 + oy2) // 2 if ay1 >= oy2 else (ay1 + ay2 + oy1 + oy2) // 4)
                        )
                        ly_cut = cut_y - base_y
                        if (oy1 + oy2) >= (ay1 + ay2):
                            if 0 <= ly_cut < bh:
                                poly_mask[ly_cut:, cx1:cx2] = 0
                        elif 0 < ly_cut <= bh:
                            poly_mask[:ly_cut, cx1:cx2] = 0
            erode_px = max(4, min(9, int(min(bw, bh) * 0.045)))
            k = erode_px * 2 + 1
            interior = cv2.erode(
                poly_mask,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
                borderType=cv2.BORDER_CONSTANT,
                borderValue=0,
            )
            if np.max(interior) == 0:
                interior = cv2.erode(
                    poly_mask, np.ones((5, 5), np.uint8), borderType=cv2.BORDER_CONSTANT, borderValue=0
                )
            if np.max(interior) == 0:
                return None

            min_usable_w = max(14, int(bw * 0.22))
            spans = []
            for ry in range(bh):
                xs = np.flatnonzero(interior[ry] > 0)
                if len(xs) == 0:
                    spans.append(None)
                    continue
                lx, rx = int(xs[0]), int(xs[-1]) + 1
                spans.append((lx, rx) if (rx - lx) >= min_usable_w else None)

            usable_ys = [ry for ry, sp in enumerate(spans) if sp is not None]
            if len(usable_ys) < max(10, int(bh * 0.2)):
                return None
            return {
                "base_x": base_x,
                "base_y": base_y,
                "width": bw,
                "height": bh,
                "top": usable_ys[0],
                "bottom": usable_ys[-1] + 1,
                "rows": spans,
            }
        except Exception:
            return None

    def _layout_text_in_region(
        self,
        region: BubbleRegion,
        text: str,
        font: ImageFont.FreeTypeFont,
        emoji_font: ImageFont.FreeTypeFont,
        draw: ImageDraw.ImageDraw,
        row_spans: Optional[dict] = None,
        force_all: bool = False,
        allow_top_fallback: bool = True,
    ) -> tuple:
        """
        Wrap and place text lines inside *region* (or full bubble polygon via *row_spans*).
        Returns (fits: bool, placements: List[Tuple[str, int, int]]) with (line, x, y).
        """
        padding = 6
        font_size = font.size if hasattr(font, "size") else 12
        line_h = max(font_size + 2, int(round(font_size * 1.12)))
        words = text.split() or [text]

        if row_spans is not None:
            base_x = row_spans["base_x"]
            base_y = row_spans["base_y"]
            top_ry = row_spans["top"]
            bot_ry = row_spans["bottom"]
            rows = row_spans["rows"]
        else:
            base_x = region.x
            base_y = region.y
            top_ry = padding
            bot_ry = max(padding + 10, region.h - padding)
            default_span = (padding, max(padding + 10, region.w - padding))
            rows = [default_span] * region.h

        usable_h = max(10, bot_ry - top_ry)

        def _band_span(ry0: int, ry1: int) -> tuple:
            c0 = max(top_ry, min(ry0, bot_ry - 1))
            c1 = max(c0 + 1, min(ry1, bot_ry))
            valid = [rows[r] for r in range(c0, c1) if r < len(rows) and rows[r] is not None]
            if not valid:
                return (padding, max(padding + 10, (row_spans["width"] - padding) if row_spans else (region.w - padding)))
            return (max(s[0] for s in valid), min(s[1] for s in valid))

        def _wrap_from(start_ry: int) -> tuple:
            lines_out = []
            cur_ry = start_ry
            idx = 0
            all_fit = True
            while idx < len(words):
                if cur_ry + line_h > bot_ry:
                    if not force_all:
                        return False, lines_out
                    all_fit = False
                lx, rx = _band_span(cur_ry, cur_ry + line_h)
                avail_w = rx - lx
                if avail_w < 8:
                    if not force_all:
                        return False, lines_out
                    all_fit = False
                    avail_w = max(8, avail_w)

                word_w = self._get_mixed_textlength(words[idx], font, emoji_font, draw)
                if word_w > avail_w:
                    if not force_all:
                        return False, lines_out
                    all_fit = False

                line = words[idx]
                idx += 1
                while idx < len(words):
                    cand = line + " " + words[idx]
                    if self._get_mixed_textlength(cand, font, emoji_font, draw) <= avail_w:
                        line = cand
                        idx += 1
                    else:
                        break
                lines_out.append((line, lx, rx, cur_ry))
                cur_ry += line_h
            return all_fit, lines_out

        # Pass 1: estimate line count around vertical center, then Pass 2 centers neatly
        mid_span = _band_span(top_ry + usable_h // 4, top_ry + (3 * usable_h) // 4)
        mid_w = max(10, mid_span[1] - mid_span[0])
        est_lines = 1
        cur_w_line = ""
        for w in words:
            cand = (cur_w_line + " " + w).strip()
            if self._get_mixed_textlength(cand, font, emoji_font, draw) <= mid_w:
                cur_w_line = cand
            else:
                if cur_w_line:
                    est_lines += 1
                cur_w_line = w

        start_ry = max(top_ry, top_ry + (usable_h - est_lines * line_h) // 2)
        fits, placed = _wrap_from(start_ry)
        if not fits:
            step = max(8, line_h // 2)
            if allow_top_fallback:
                lo_ry, hi_ry = top_ry, bot_ry
            else:
                # Stay inside the central 80% of tall bubbles so text never crams into top/bottom tips
                edge_margin = int(usable_h * 0.10) if usable_h >= line_h * 4 else 0
                lo_ry = min(start_ry, top_ry + edge_margin)
                hi_ry = max(start_ry + 1, bot_ry - edge_margin)
            offsets = []
            max_delta = max(start_ry - lo_ry, hi_ry - start_ry)
            for d in range(step, max_delta + step, step):
                if start_ry - d >= lo_ry:
                    offsets.append(start_ry - d)
                if start_ry + d < hi_ry:
                    offsets.append(start_ry + d)
            if allow_top_fallback and lo_ry not in offsets:
                offsets.append(lo_ry)
            best_partial = (fits, placed)
            mid_ry = top_ry + usable_h * 0.5
            max_center_shift = usable_h * 0.18
            for cand_ry in offsets:
                fits2, placed2 = _wrap_from(cand_ry)
                if fits2:
                    if not allow_top_fallback and placed2:
                        block_mid = (placed2[0][3] + placed2[-1][3] + line_h) * 0.5
                        if (placed2[-1][3] + line_h) > hi_ry or abs(block_mid - mid_ry) > max_center_shift:
                            continue
                    fits, placed = fits2, placed2
                    break
                if allow_top_fallback and len(placed2) > len(best_partial[1]):
                    best_partial = (fits2, placed2)
            else:
                if allow_top_fallback:
                    fits, placed = best_partial
        if fits and placed:
            actual_h = len(placed) * line_h
            centered_ry = max(top_ry, top_ry + (usable_h - actual_h) // 2)
            if abs(centered_ry - placed[0][3]) >= line_h // 2:
                fits2, placed2 = _wrap_from(centered_ry)
                if fits2:
                    placed = placed2

        out = []
        for line, lx, rx, ry in placed:
            lw = int(self._get_mixed_textlength(line, font, emoji_font, draw))
            local_x = lx + ((rx - lx) - lw) // 2
            if not force_all:
                local_x = max(lx, min(local_x, rx - lw))
            out.append((line, base_x + local_x, base_y + ry))
        return fits, out

    def _search_fitting_font_size(
        self,
        region: BubbleRegion,
        text: str,
        font_path: Optional[str],
        row_spans: Optional[dict],
        tmp_draw: ImageDraw.ImageDraw,
        allow_top_fallback: bool,
    ) -> Optional[int]:
        """Binary-search largest font size in [8, 84] that fits under the given placement mode."""
        lo, hi = 8, 84
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            font = self._load_font(font_path, mid)
            emoji_font = self._load_emoji_font(mid)
            fits, _ = self._layout_text_in_region(
                region,
                text,
                font,
                emoji_font,
                tmp_draw,
                row_spans=row_spans,
                force_all=False,
                allow_top_fallback=allow_top_fallback,
            )
            if fits:
                best = mid
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    def _auto_font_size(
        self,
        region: BubbleRegion,
        text: str,
        font_path: Optional[str],
        row_spans: Optional[dict] = None,
    ) -> int:
        """Binary-search largest font size fitting all words & wrapped lines inside region/polygon, preferring centered fit."""
        tmp_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        if row_spans is None:
            row_spans = self._build_bubble_row_spans(region)

        best_centered = self._search_fitting_font_size(
            region, text, font_path, row_spans, tmp_draw, allow_top_fallback=False
        )
        best_any = self._search_fitting_font_size(
            region, text, font_path, row_spans, tmp_draw, allow_top_fallback=True
        )
        if best_centered is not None and (
            best_any is None or (best_centered >= 11 and best_centered >= int(best_any * 0.65))
        ):
            return best_centered
        return best_any if best_any is not None else 8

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
        cache = getattr(_FONT_TLS, "fonts", None)
        if cache is None:
            cache = {}
            _FONT_TLS.fonts = cache
        key = ("emoji", "", int(size))
        if key in cache:
            return cache[key]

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
        loaded = None
        for f in fallbacks:
            try:
                if os.path.exists(f) or not os.path.isabs(f):
                    loaded = ImageFont.truetype(f, size)
                    break
            except Exception:
                continue
        if loaded is None:
            loaded = ImageFont.load_default()
        cache[key] = loaded
        return loaded

    def _is_emoji(self, char: str) -> bool:
        if char in "♥♡❤💔❣🖤💕💞💓💗💖💘💝✨💢⭐🌟💫💨💦💧🔥💨💤":
            return True
        code = ord(char)
        if 0x2600 <= code <= 0x26FF or 0x2700 <= code <= 0x27BF:
            return True
        return code > 0x2000

    def _needs_emoji_font(self, char: str, primary_font: ImageFont.FreeTypeFont) -> bool:
        if self._is_emoji(char):
            return True
        code = ord(char)
        if 32 <= code <= 126:
            return False
        try:
            return primary_font.getmask(char).getbbox() is None
        except Exception:
            return True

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
        if not any(ord(c) > 126 or self._is_emoji(c) for c in line):
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                draw.text((x + dx, y + dy), line, font=primary_font, fill=outline_color)
            draw.text((x, y), line, font=primary_font, fill=color)
            return

        current_x = x
        for char in line:
            font = emoji_font if self._needs_emoji_font(char, primary_font) else primary_font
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
        if not any(ord(c) > 126 or self._is_emoji(c) for c in text):
            return float(draw.textlength(text, font=primary_font))
        total = 0.0
        for char in text:
            font = emoji_font if self._needs_emoji_font(char, primary_font) else primary_font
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
        row_spans: Optional[dict] = None,
    ) -> None:
        font_size = font.size if hasattr(font, "size") else 12
        emoji_font = self._load_emoji_font(font_size)
        if row_spans is None:
            row_spans = self._build_bubble_row_spans(region)

        fits, placements = self._layout_text_in_region(
            region, text, font, emoji_font, draw, row_spans=row_spans, force_all=False
        )
        if not fits:
            # Never drop words if polygon/box is slightly tighter than text: force all words
            fits_fallback, placements_fallback = self._layout_text_in_region(
                region, text, font, emoji_font, draw, row_spans=row_spans, force_all=True
            )
            if placements_fallback:
                placements = placements_fallback
            else:
                _, placements = self._layout_text_in_region(
                    region, text, font, emoji_font, draw, row_spans=None, force_all=True
                )

        if outline_color is None:
            outline_color = "#000000" if color.upper() in ("#FFFFFF", "#FFF", "WHITE") else "#FFFFFF"

        for line, x, y in placements:
            self._draw_mixed_line(draw, x, y, line, font, emoji_font, color, outline_color)
