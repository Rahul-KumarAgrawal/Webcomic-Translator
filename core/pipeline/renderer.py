"""Text rendering, font style detection, auto-sizing, and emoji fallback."""

import logging
import os
import threading
from pathlib import Path
from typing import List, Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from core.model_paths import ROOT_DIR, font_path as resolve_font_model_path
from core.pipeline.types import BubbleRegion, filter_similar_seed_labels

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

        active_regions = [r for r in regions if r.translated_text]
        floating_style = str(self.cfg.get("floating_text_style", "default") or "default").strip().lower()
        need_gray = (floating_style == "box_border") or any(r.mask_pts is not None for r in active_regions)
        img_gray_arr = np.mean(np.asarray(result).astype(np.float32), axis=2) if need_gray else None
        for region in regions:
            if not region.translated_text:
                continue
            font_cfg = region.font_cfg
            color = font_cfg.get("color", "auto")
            size_setting = font_cfg.get("size", "auto")
            font_path = font_cfg.get("family", None)

            other_regions = [r for r in active_regions if r is not region]
            content_mode = str(self.cfg.get("content_mode", "auto") or "auto").strip().lower()

            # Rotated rounded-rect bubble from Phase 1.5 continuous SAM 2.1 Small fallback:
            # draw crisp 2x supersampled border + centered horizontal text, rotated together.
            rbox = getattr(region, "rotated_box", None)
            if isinstance(rbox, dict) and rbox.get("w") and rbox.get("h"):
                bw_r = max(16, int(round(float(rbox["w"]))))
                bh_r = max(16, int(round(float(rbox["h"]))))
                cx_r = float(rbox["cx"])
                cy_r = float(rbox["cy"])
                ang_r = float(rbox.get("angle", 0.0))
                rad_r = max(8, int(rbox.get("radius", 14)))
                lw_r = max(2, int(rbox.get("border_w", 4)))
                bg_c = tuple(int(v) for v in rbox.get("bg_color", [255, 255, 255]))[:3]
                is_dark_r = self._is_dark_background(bg_c)
                border_rgba = (255, 255, 255, 255) if is_dark_r else (15, 15, 15, 255)
                if color == "auto":
                    txt_color = "#FFFFFF" if is_dark_r else "#0F0F0F"
                else:
                    txt_color = color
                sc = 2
                ov = Image.new("RGBA", (bw_r * sc, bh_r * sc), (0, 0, 0, 0))
                od = ImageDraw.Draw(ov)
                half_lw = (lw_r * sc) // 2
                od.rounded_rectangle(
                    [half_lw, half_lw, bw_r * sc - half_lw - 1, bh_r * sc - half_lw - 1],
                    radius=rad_r * sc,
                    fill=(bg_c[0], bg_c[1], bg_c[2], 255),
                    outline=border_rgba,
                    width=lw_r * sc,
                )
                pad_in = max(10, lw_r + 6)
                avail_w = max(16, bw_r - pad_in * 2) * sc
                avail_h = max(16, bh_r - pad_in * 2) * sc
                start_sz = int(min(max(14, bw_r * 0.24), max(14, bh_r * 0.24))) if size_setting == "auto" else int(size_setting)
                chosen_lines = [region.translated_text]
                chosen_font = self._load_font(font_path, max(10, start_sz) * sc)
                chosen_emoji = self._load_emoji_font(max(10, start_sz) * sc)
                chosen_lh = int(round(max(10, start_sz) * sc * 1.15))
                words_r = region.translated_text.split()
                for try_sz in range(max(10, start_sz), 7, -1):
                    tf = self._load_font(font_path, try_sz * sc)
                    te = self._load_emoji_font(try_sz * sc)
                    lines_r = []
                    cur_ln = ""
                    for wd in words_r:
                        cand = f"{cur_ln} {wd}".strip()
                        if self._get_mixed_textlength(cand, tf, te, od) <= avail_w or not cur_ln:
                            cur_ln = cand
                        else:
                            lines_r.append(cur_ln)
                            cur_ln = wd
                    if cur_ln:
                        lines_r.append(cur_ln)
                    max_lw_r = max((self._get_mixed_textlength(ln, tf, te, od) for ln in lines_r), default=0)
                    lh_r = int(round(try_sz * sc * 1.15))
                    if max_lw_r <= avail_w and lh_r * len(lines_r) <= avail_h:
                        chosen_lines, chosen_font, chosen_emoji, chosen_lh = lines_r, tf, te, lh_r
                        break
                total_th = chosen_lh * len(chosen_lines)
                y_cur = (bh_r * sc - total_th) * 0.5
                for ln in chosen_lines:
                    lw_txt = self._get_mixed_textlength(ln, chosen_font, chosen_emoji, od)
                    x_cur = (bw_r * sc - lw_txt) * 0.5
                    self._draw_mixed_line(
                        od, int(round(x_cur)), int(round(y_cur)), ln, chosen_font, chosen_emoji, txt_color,
                        f"#{bg_c[0]:02X}{bg_c[1]:02X}{bg_c[2]:02X}", stroke_width=1,
                    )
                    y_cur += chosen_lh
                ov_ds = ov.resize((bw_r, bh_r), Image.LANCZOS)
                rot = ov_ds.rotate(ang_r, expand=True, resample=Image.BICUBIC)
                res_rgba = result.convert("RGBA")
                res_rgba.alpha_composite(
                    rot,
                    (int(round(cx_r - rot.width * 0.5)), int(round(cy_r - rot.height * 0.5))),
                )
                result = res_rgba.convert("RGB")
                draw = ImageDraw.Draw(result)
                continue

            row_spans = self._build_bubble_row_spans(
                region,
                use_full_bubble=True,
                other_regions=other_regions,
                img_w=result.width,
                img_gray=img_gray_arr,
                content_mode=content_mode,
            )
            font_size = (
                self._auto_font_size(
                    region,
                    region.translated_text,
                    font_path,
                    row_spans=row_spans,
                    content_mode=content_mode,
                    allow_row_spans_rebuild=False,
                )
                if size_setting == "auto"
                else int(size_setting)
            )

            bg_color = self._detect_bubble_bg_color(result, region)
            is_floating = (
                getattr(region, "bubble_id", -1) == -1
                and region.mask_pts is None
                and not getattr(region, "is_bubble_text", False)
            )
            if is_floating and floating_style == "box_border":
                cleaned_info = getattr(region, "_box_border_cleaned", None)
                if cleaned_info is not None:
                    bg_color = cleaned_info[4]
                elif min(bg_color) >= 195:
                    bg_color = (255, 255, 255)
                elif max(bg_color) <= 45:
                    bg_color = (0, 0, 0)

            if color == "auto":
                color = "#FFFFFF" if self._is_dark_background(bg_color) else "#000000"

            if region.bubble_id != -1:
                outline_color = f"#{bg_color[0]:02X}{bg_color[1]:02X}{bg_color[2]:02X}"
                stroke_w = 1
            else:
                outline_color = "#000000" if color.upper() in ("#FFFFFF", "#FFF", "WHITE") else "#FFFFFF"
                if is_floating and floating_style in ("opencv_outline", "lama_outline", "aot_outline"):
                    stroke_w = max(2, min(4, int(round(font_size * 0.14))))
                else:
                    stroke_w = 1

            draw_box_border = is_floating and floating_style == "box_border"
            if draw_box_border and img_gray_arr is not None:
                if self._has_enclosing_box_border(img_gray_arr, region.x, region.y, region.x + region.w, region.y + region.h):
                    draw_box_border = False
                elif getattr(region, "_box_border_cleaned", None) is None and self._is_inside_existing_speech_bubble(
                    img_gray_arr, region, other_regions=other_regions, img_rgb=np.asarray(result)
                ):
                    draw_box_border = False

            box_x_bounds = None
            box_y_bounds = None
            if draw_box_border and other_regions:
                lim_lx, lim_rx = None, None
                lim_ty, lim_by = None, None
                r_cx_b = region.x + region.w * 0.5
                r_cy_b = region.y + region.h * 0.5
                for o in other_regions:
                    v_ov = min(region.y + region.h, o.y + o.h) - max(region.y, o.y)
                    if v_ov <= 0:
                        continue
                    if getattr(o, "bubble_id", -1) != -1 or o.mask_pts is not None:
                        continue
                    h_ov = min(region.x + region.w, o.x + o.w) - max(region.x, o.x)
                    o_cx_b = o.x + o.w * 0.5
                    o_cy_b = o.y + o.h * 0.5
                    # Stacked pair with slight vertical overlap (e.g. p24 bottom-left): split vertically at midpoint.
                    if h_ov > 0 and v_ov <= min(region.h, o.h) * 0.25 and v_ov < h_ov:
                        mid_y = int(round((max(region.y, o.y) + min(region.y + region.h, o.y + o.h)) * 0.5))
                        if o_cy_b < r_cy_b:
                            cand_t = mid_y + 2
                            lim_ty = cand_t if lim_ty is None else max(lim_ty, cand_t)
                        else:
                            cand_b = mid_y - 2
                            lim_by = cand_b if lim_by is None else min(lim_by, cand_b)
                    elif o_cx_b < r_cx_b:
                        cand_l = int(round(((o.x + o.w) + region.x) * 0.5)) + 2
                        lim_lx = cand_l if lim_lx is None else max(lim_lx, cand_l)
                    else:
                        cand_r = int(round(((region.x + region.w) + o.x) * 0.5)) - 2
                        lim_rx = cand_r if lim_rx is None else min(lim_rx, cand_r)
                if lim_lx is not None or lim_rx is not None:
                    box_x_bounds = (lim_lx, lim_rx)
                if lim_ty is not None or lim_by is not None:
                    box_y_bounds = (lim_ty, lim_by)

            font = self._load_font(font_path, font_size)
            self._draw_text_in_bubble(
                draw,
                region,
                region.translated_text,
                font,
                color,
                outline_color,
                row_spans=row_spans,
                stroke_width=stroke_w,
                box_border=draw_box_border,
                box_bg_color=bg_color,
                img_size=result.size,
                font_path=font_path,
                box_x_bounds=box_x_bounds,
                box_y_bounds=box_y_bounds,
                allow_row_spans_rebuild=False,
                base_image=result,
                other_regions=other_regions,
            )

        return result

    @staticmethod
    def _should_use_rect_box_border(w: float, h: float) -> bool:
        """Default fallback shape is tight rounded rectangle; _choose_min_area_box_shape picks oval when strictly smaller."""
        return True

    @staticmethod
    def _box_border_rect_radius(w: int, h: int) -> int:
        return max(6, min(14, int(round(min(max(1, w), max(1, h)) * 0.14))))

    @staticmethod
    def _choose_min_area_box_shape(
        img_np: np.ndarray, region: BubbleRegion, fx1: int, fy1: int, fx2: int, fy2: int
    ) -> tuple:
        """
        Compare the tight rounded rectangle covering *(fx1, fy1, fx2, fy2)* against the smallest
        axis-aligned oval covering the actual detected text strokes (+6px pad), and return
        `("oval" | "rect", (ox1, oy1, ox2, oy2))` with whichever has smaller area.
        """
        import cv2

        img_h, img_w = img_np.shape[:2]
        rx1, ry1 = max(2, fx1), max(2, fy1)
        rx2, ry2 = min(img_w - 3, fx2), min(img_h - 3, fy2)
        rw, rh = max(1, rx2 - rx1), max(1, ry2 - ry1)
        rad = RendererMixin._box_border_rect_radius(rw, rh)
        rect_area = float(rw * rh) - (4.0 - float(np.pi)) * float(rad * rad)

        # Detect original text strokes inside region.bbox to test if an oval wraps them in strictly less area
        sx1, sy1 = max(0, region.x), max(0, region.y)
        sx2, sy2 = min(img_w, region.x + region.w), min(img_h, region.y + region.h)
        if sx2 - sx1 >= 12 and sy2 - sy1 >= 12:
            patch = cv2.cvtColor(img_np[sy1:sy2, sx1:sx2], cv2.COLOR_RGB2GRAY)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (19, 19))
            dd = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, k).astype(np.int16) - patch.astype(np.int16)
            dl = patch.astype(np.int16) - cv2.morphologyEx(patch, cv2.MORPH_OPEN, k).astype(np.int16)
            stroke = ((dd > 45) | (dl > 45)).astype(np.uint8)
            stroke = cv2.morphologyEx(stroke, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
            n_c, lbl, st, _ = cv2.connectedComponentsWithStats(stroke, connectivity=8)
            clean = np.zeros_like(stroke)
            for ci in range(1, n_c):
                if st[ci, cv2.CC_STAT_AREA] >= 10:
                    clean[lbl == ci] = 255
            ys, xs = np.where(clean > 0)
            if len(xs) >= 20:
                pad = 6.0
                cx = (float(xs.min()) + float(xs.max())) * 0.5
                cy = (float(ys.min()) + float(ys.max())) * 0.5
                hw = max(8.0, (float(xs.max()) - float(xs.min())) * 0.5 + pad)
                hh = max(8.0, (float(ys.max()) - float(ys.min())) * 0.5 + pad)
                dx = np.abs(xs.astype(np.float32) - cx) + pad
                dy = np.abs(ys.astype(np.float32) - cy) + pad
                best_area = float("inf")
                best_ab = (hw, hh)
                base_ratio = hw / max(1.0, hh)
                for mult in np.linspace(0.65, 1.55, 19):
                    ratio = base_ratio * float(mult)
                    b_req = float(np.max(np.sqrt((dx / ratio) ** 2 + dy ** 2)))
                    a_req = b_req * ratio
                    area_e = float(np.pi) * a_req * b_req
                    if area_e < best_area:
                        best_area = area_e
                        best_ab = (a_req, b_req)
                ox1 = max(2, int(np.floor(sx1 + cx - best_ab[0])))
                oy1 = max(2, int(np.floor(sy1 + cy - best_ab[1])))
                ox2 = min(img_w - 3, int(np.ceil(sx1 + cx + best_ab[0])))
                oy2 = min(img_h - 3, int(np.ceil(sy1 + cy + best_ab[1])))
                # Choose oval only when it is strictly smaller in area AND doesn't flare wildly past the text bbox
                if (
                    best_area < rect_area
                    and ox1 >= rx1 - 12
                    and ox2 <= rx2 + 12
                    and oy1 >= ry1 - 12
                    and oy2 <= ry2 + 12
                ):
                    return "oval", (ox1, oy1, max(ox1 + 2, ox2), max(oy1 + 2, oy2))
        return "rect", (rx1, ry1, max(rx1 + 2, rx2), max(ry1 + 2, ry2))

    @staticmethod
    def _compute_bubble_tilt_deg(
        region: BubbleRegion,
        row_spans: Optional[dict] = None,
        other_regions: Optional[List[BubbleRegion]] = None,
    ) -> float:
        """
        Return the tilt angle (in PIL CCW degrees, positive = top leans left / bottom right)
        from the original Japanese text strokes (*region.text_tilt_deg*), with short-fragment
        sibling inheritance inside the same shared bubble, falling back to *region.text_mask_pts*
        for legacy sessions without *text_tilt_deg*. Never depends on the bubble polygon shape.
        """
        raw_tilt = getattr(region, "text_tilt_deg", None)
        if raw_tilt is not None:
            raw_tilt_f = float(raw_tilt)
            if abs(raw_tilt_f) >= 5.0:
                return max(-20.0, min(20.0, raw_tilt_f))
            # Short fragments (e.g. 'ちょっ' next to 'いや...これは...ッ' & 'と...ッ') may lack enough
            # ink rows for a standalone projection peak; inherit only from slanted siblings in same bubble.
            bid = getattr(region, "bubble_id", -1)
            src_len = len((getattr(region, "source_text", "") or "").strip())
            if bid != -1 and other_regions and src_len <= 5:
                sib_tilts = [
                    float(getattr(o, "text_tilt_deg", 0.0) or 0.0)
                    for o in other_regions
                    if getattr(o, "bubble_id", -1) == bid
                    and abs(float(getattr(o, "text_tilt_deg", 0.0) or 0.0)) >= 6.0
                ]
                if sib_tilts and (all(t > 0 for t in sib_tilts) or all(t < 0 for t in sib_tilts)):
                    return max(-20.0, min(20.0, float(np.median(sib_tilts))))
            return 0.0

        tpts = getattr(region, "text_mask_pts", None)
        if tpts is None or len(tpts) < 4:
            return 0.0
        try:
            import cv2

            tp = np.asarray(tpts, dtype=np.int32).reshape(-1, 2)
            tx1, ty1 = int(tp[:, 0].min()), int(tp[:, 1].min())
            tx2, ty2 = int(tp[:, 0].max()) + 1, int(tp[:, 1].max()) + 1
            tw, th = tx2 - tx1, ty2 - ty1
            if tw < 12 or th < 40:
                return 0.0
            tm = np.zeros((th, tw), dtype=np.uint8)
            cv2.fillPoly(tm, [tp - np.array([tx1, ty1], dtype=np.int32)], 255)
            tys, txs = np.where(tm > 0)
            if len(txs) < 40:
                return 0.0
            tc = np.column_stack([txs - txs.mean(), tys - tys.mean()]).astype(np.float32)
            te, _ = np.linalg.eigh(np.cov(tc, rowvar=False))
            aspect = float(np.sqrt(max(1.0, te[1]) / max(1.0, te[0])))
            if aspect < 1.8:
                return 0.0

            # Measure both left and right edge slopes across the central 70% of rows so
            # upright multi-column text with uneven column heights stays at 0.0 deg.
            ls, rs, ys = [], [], []
            for ry in range(int(th * 0.15), int(th * 0.85)):
                cols = np.where(tm[ry] > 0)[0]
                if len(cols) >= 4:
                    ls.append(float(cols[0]))
                    rs.append(float(cols[-1]))
                    ys.append(float(ry))
            if len(ys) < 20:
                return 0.0
            y_arr = np.asarray(ys, dtype=np.float32)
            ym = float(y_arr.mean())
            denom = float(np.sum((y_arr - ym) ** 2))
            if denom <= 1.0:
                return 0.0
            l_arr = np.asarray(ls, dtype=np.float32)
            r_arr = np.asarray(rs, dtype=np.float32)
            la = float(np.degrees(np.arctan(float(np.sum((l_arr - l_arr.mean()) * (y_arr - ym)) / denom))))
            ra = float(np.degrees(np.arctan(float(np.sum((r_arr - r_arr.mean()) * (y_arr - ym)) / denom))))
            if la * ra <= 0 or min(abs(la), abs(ra)) < 6.5:
                return 0.0
            avg = (la + ra) * 0.5
            if not (7.5 <= abs(avg) <= 32.0):
                return 0.0
            mag = min(18.0, abs(avg))
            return mag if avg > 0 else -mag
        except Exception:
            return 0.0

    @staticmethod
    def _compute_box_border_oval_bbox(
        x1: int, y1: int, x2: int, y2: int, img_size: Optional[tuple] = None
    ) -> tuple:
        """Compute a smooth oval (ellipse) bbox enclosing rectangle *(x1, y1, x2, y2)* with margin."""
        rw = max(1.0, float(x2 - x1))
        rh = max(1.0, float(y2 - y1))
        cx = (x1 + x2) * 0.5
        cy = (y1 + y2) * 0.5
        half_w, half_h = rw * 0.5, rh * 0.5
        # Keep all 4 corners of (x1, y1, x2, y2) strictly inside the ellipse (r^2 <= 0.86)
        # while capping extra length on ultra-tall/wide strips so the oval stays sleek.
        if rh >= rw:
            extra_y = max(24.0, min(90.0, rh * 0.24))
            ry = half_h + extra_y
            rem = max(0.20, 0.86 - (half_h / ry) ** 2)
            rx = max(half_w + 18.0, min(half_w * 1.9, half_w / (rem ** 0.5)))
        else:
            extra_x = max(24.0, min(90.0, rw * 0.24))
            rx = half_w + extra_x
            rem = max(0.20, 0.86 - (half_w / rx) ** 2)
            ry = max(half_h + 18.0, min(half_h * 1.9, half_h / (rem ** 0.5)))
        ox1 = int(round(cx - rx))
        oy1 = int(round(cy - ry))
        ox2 = int(round(cx + rx))
        oy2 = int(round(cy + ry))
        if img_size is not None:
            img_w, img_h = img_size
            ox1 = max(2, ox1)
            oy1 = max(2, oy1)
            ox2 = min(img_w - 3, ox2)
            oy2 = min(img_h - 3, oy2)
        return ox1, oy1, max(ox1 + 2, ox2), max(oy1 + 2, oy2)

    @staticmethod
    def _has_enclosing_box_border(gray: np.ndarray, rx1: int, ry1: int, rx2: int, ry2: int) -> bool:
        """
        Return True when at least 3 sides of an existing dark rectangular narration-box border
        closely frame a clean uniform interior (ignoring wide panel frames over artwork/speed lines).
        """
        img_h, img_w = gray.shape[:2]
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 12 or rh < 12:
            return False

        # Must sit on a genuinely uniform light/white or dark/black narration box interior
        patch = gray[max(0, ry1) : min(img_h, ry2), max(0, rx1) : min(img_w, rx2)]
        if patch.size == 0:
            return False
        med = float(np.median(patch))
        is_uniform_light = med >= 210.0 and float(np.mean(patch >= 205.0)) >= 0.60
        is_uniform_dark = med <= 40.0 and float(np.mean(patch <= 45.0)) >= 0.60
        if not (is_uniform_light or is_uniform_dark):
            return False

        reach = 48
        sides = 0
        # For a light/white box the enclosing border is dark (< 105); for a dark/black box it must
        # be light (> 150) so a solid dark bar/panel background does not count as its own border.
        def _is_border_px(arr: np.ndarray) -> np.ndarray:
            return (arr < 105) if is_uniform_light else (arr > 150)

        # Ignore wide full-panel horizontal borders extending far beyond a narrow floating text box
        def _is_wide_panel_row(row_y: int) -> bool:
            if rw >= 0.60 * img_w:
                return False
            return float(np.mean(_is_border_px(gray[row_y, :]))) >= 0.75

        # Top horizontal line across [rx1:rx2]
        ty0, ty1 = max(0, ry1 - reach), max(0, ry1)
        if ty1 - ty0 >= 2:
            covs = np.mean(_is_border_px(gray[ty0:ty1, max(0, rx1) : min(img_w, rx2)]), axis=1)
            best_i = int(np.argmax(covs))
            if float(covs[best_i]) >= 0.80 and not _is_wide_panel_row(ty0 + best_i):
                sides += 1
        # Bottom horizontal line across [rx1:rx2]
        by0, by1 = min(img_h, ry2), min(img_h, ry2 + reach)
        if by1 - by0 >= 2:
            covs = np.mean(_is_border_px(gray[by0:by1, max(0, rx1) : min(img_w, rx2)]), axis=1)
            best_i = int(np.argmax(covs))
            if float(covs[best_i]) >= 0.80 and not _is_wide_panel_row(by0 + best_i):
                sides += 1
        # Left vertical line across [ry1:ry2]
        lx0, lx1 = max(0, rx1 - reach), max(0, rx1)
        if lx1 - lx0 >= 2 and float(np.max(np.mean(_is_border_px(gray[max(0, ry1) : min(img_h, ry2), lx0:lx1]), axis=0))) >= 0.80:
            sides += 1
        # Right vertical line across [ry1:ry2]
        rx0, rx1_b = min(img_w, rx2), min(img_w, rx2 + reach)
        if rx1_b - rx0 >= 2 and float(np.max(np.mean(_is_border_px(gray[max(0, ry1) : min(img_h, ry2), rx0:rx1_b]), axis=0))) >= 0.80:
            sides += 1
        return sides >= 3

    @staticmethod
    def _is_inside_existing_speech_bubble(
        gray: np.ndarray,
        region: BubbleRegion,
        other_regions: Optional[List[BubbleRegion]] = None,
        img_rgb: Optional[np.ndarray] = None,
    ) -> bool:
        """
        Return True when a seemingly 'floating' text block actually sits inside an existing
        light/white speech bubble (e.g. spiky shout bubble, edge-clipped bubble, or shared
        bubble whose mask was missing/stripped) so we do NOT stamp a box_border inside it.
        """
        img_h, img_w = gray.shape[:2]
        rx1 = max(0, min(img_w - 1, region.x))
        ry1 = max(0, min(img_h - 1, region.y))
        rx2 = max(rx1 + 1, min(img_w, region.x + region.w))
        ry2 = max(ry1 + 1, min(img_h, region.y + region.h))
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 10 or rh < 10:
            return False

        # Only suppress box_border when the region already sits on a clean white speech-bubble interior
        # (reject light-gray artwork, speed lines, window panes, vivid colored glow, or white clothing inside panels).
        patch = gray[ry1:ry2, rx1:rx2]
        if float(np.median(patch)) < 215.0 or float(np.mean(patch >= 220.0)) < 0.55:
            return False
        if img_rgb is not None and img_rgb.ndim == 3 and img_rgb.shape[:2] == gray.shape[:2]:
            rgb_p = img_rgb[ry1:ry2, rx1:rx2]
            non_ink_mask = patch >= 150.0
            if int(np.sum(non_ink_mask)) >= 16:
                ni_rgb = rgb_p[non_ink_mask]
                sat = np.max(ni_rgb, axis=1).astype(np.int16) - np.min(ni_rgb, axis=1).astype(np.int16)
                if float(np.percentile(sat, 75)) > 35.0 or float(np.mean(sat > 30)) > 0.25:
                    return False

        # Check 1: Shares an uninterrupted bright white interior directly with a nearby in-bubble region
        if other_regions:
            rcx, rcy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
            for o in other_regions:
                if getattr(o, "bubble_id", -1) == -1 and o.mask_pts is None:
                    continue
                ocx, ocy = o.x + o.w * 0.5, o.y + o.h * 0.5
                dist = float(np.hypot(ocx - rcx, ocy - rcy))
                max_gap = max(rw, rh, o.w, o.h) * 1.4
                if dist > max_gap:
                    continue
                # Sample line segment between the outer facing edges (skip interiors that may have drawn text)
                gx_gap = max(o.x - rx2, rx1 - (o.x + o.w))
                gy_gap = max(o.y - ry2, ry1 - (o.y + o.h))
                if max(gx_gap, gy_gap) <= 60:
                    # Check gap strip between boxes is clean light white with no dark dividing panel line
                    if gy_gap >= gx_gap and gy_gap >= 0:
                        top_r, bot_r = (region, o) if ry1 <= o.y else (o, region)
                        sy1 = max(0, min(img_h - 1, top_r.y + top_r.h))
                        sy2 = max(sy1 + 1, min(img_h, bot_r.y))
                        sx1 = max(0, max(rx1, o.x))
                        sx2 = min(img_w, min(rx2, o.x + o.w))
                    else:
                        lft_r, rgt_r = (region, o) if rx1 <= o.x else (o, region)
                        sx1 = max(0, min(img_w - 1, lft_r.x + lft_r.w))
                        sx2 = max(sx1 + 1, min(img_w, rgt_r.x))
                        sy1 = max(0, max(ry1, o.y))
                        sy2 = min(img_h, min(ry2, o.y + o.h))
                    if sx2 > sx1 and sy2 > sy1:
                        gap_strip = gray[sy1:sy2, sx1:sx2]
                        if float(np.min(gap_strip)) >= 145.0 and float(np.mean(gap_strip >= 200.0)) >= 0.85:
                            return True

        # Check 2: 8-direction ray-cast from outer rim of region for enclosing dark spiky/curved bubble outline
        # (rays hitting a page edge while staying pure white count as clipped-bubble side when paired with dark top/bottom).
        max_reach = min(280, max(120, int(max(rw, rh) * 1.4)))
        cx_m = (rx1 + rx2) * 0.5
        cy_m = (ry1 + ry2) * 0.5
        dirs = [
            (0.0, -1.0, cx_m, float(ry1 - 1)),       # up
            (0.0, 1.0, cx_m, float(ry2)),            # down
            (-1.0, 0.0, float(rx1 - 1), cy_m),       # left
            (1.0, 0.0, float(rx2), cy_m),            # right
            (-0.707, -0.707, float(rx1), float(ry1)),
            (0.707, -0.707, float(rx2 - 1), float(ry1)),
            (-0.707, 0.707, float(rx1), float(ry2 - 1)),
            (0.707, 0.707, float(rx2 - 1), float(ry2 - 1)),
        ]
        outline_hits = 0
        clipped_side_hits = 0
        cardinal_hits = 0
        solid_dark_wall_hits = 0
        for idx_d, (dx, dy, sx, sy) in enumerate(dirs):
            hit_dark = False
            hit_edge = False
            stayed_white = True
            # Start just outside bbox so we don't hit rendered text inside region itself
            for step in range(4, max_reach, 3):
                px = int(round(sx + dx * step))
                py = int(round(sy + dy * step))
                if px < 0 or px >= img_w or py < 0 or py >= img_h:
                    if stayed_white:
                        hit_edge = True
                    break
                val = float(gray[py, px])
                if val < 115.0:
                    # Must hit a real dark outline (not isolated tiny speck): check small 3x3 minimum
                    y0, y1 = max(0, py - 1), min(img_h, py + 2)
                    x0, x1 = max(0, px - 1), min(img_w, px + 2)
                    if float(np.mean(gray[y0:y1, x0:x1] < 130.0)) >= 0.30:
                        hit_dark = True
                        # Distinguish a solid dark panel wall from a thin (2-8px) bubble outline
                        wall_dark = 0
                        for w_step in range(step + 6, min(step + 26, max_reach + 26), 4):
                            wx = int(round(sx + dx * w_step))
                            wy = int(round(sy + dy * w_step))
                            if 0 <= wx < img_w and 0 <= wy < img_h and float(gray[wy, wx]) < 115.0:
                                wall_dark += 1
                        if wall_dark >= 4:
                            solid_dark_wall_hits += 1
                        break
                elif val < 185.0:
                    stayed_white = False
            if hit_dark and stayed_white:
                outline_hits += 1
                if idx_d < 4:
                    cardinal_hits += 1
            elif hit_edge and idx_d in (2, 3):
                clipped_side_hits += 1

        enclosed = (
            outline_hits >= 6
            or (cardinal_hits >= 3 and outline_hits >= 5)
            or ((cardinal_hits + clipped_side_hits) >= 4 and outline_hits >= 4)
        )
        if not enclosed:
            return False

        # On a solid dark background (not a thin bubble outline), reject lumpy white text-glow halos
        # so floating text over dark panels still gets a clean box_border bubble.
        if solid_dark_wall_hits >= 5:
            import cv2

            pad_h = 32
            hx1, hy1 = max(0, rx1 - pad_h), max(0, ry1 - pad_h)
            hx2, hy2 = min(img_w, rx2 + pad_h), min(img_h, ry2 + pad_h)
            w_bin = (gray[hy1:hy2, hx1:hx2] >= 200.0).astype(np.uint8) * 255
            cnts, _ = cv2.findContours(w_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                big = max(cnts, key=cv2.contourArea)
                area = float(cv2.contourArea(big))
                perim = float(cv2.arcLength(big, True))
                if area >= 100.0 and perim >= 1.0:
                    circ = (4.0 * np.pi * area) / (perim * perim)
                    if circ < 0.55:
                        return False
        return True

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
    def _same_bubble_mask(m1, m2) -> bool:
        if m1 is None or m2 is None or len(m1) != len(m2) or len(m1) < 3:
            return False
        return tuple(int(v) for v in m1[0]) == tuple(int(v) for v in m2[0])

    @staticmethod
    def _clamp_interior_to_panel_borders(
        interior: np.ndarray,
        img_gray: Optional[np.ndarray],
        base_x: int,
        base_y: int,
        region: BubbleRegion,
    ) -> np.ndarray:
        """
        Zero out any part of *interior* that crosses a continuous dark horizontal or vertical
        panel border lying outside *region.bbox* (prevents clipped bubbles from spilling into
        white gutters or neighboring panels when a coarse mask overshoots a thin border line).
        """
        if img_gray is None or interior is None or not np.any(interior > 0):
            return interior
        bh, bw = interior.shape[:2]
        gh, gw = img_gray.shape[:2]
        rx1 = max(0, int(region.x))
        ry1 = max(0, int(region.y))
        rx2 = min(gw, int(region.x + region.w))
        ry2 = min(gh, int(region.y + region.h))
        if rx2 <= rx1 or ry2 <= ry1:
            return interior

        # Dark/black speech bubbles and narration boxes have dark interiors (< 100);
        # never treat their own fill (or a solid dark panel background) as a thin panel border wall.
        core_patch = img_gray[ry1:ry2, rx1:rx2]
        if core_patch.size == 0 or float(np.median(core_patch)) < 120.0:
            return interior

        # Probe slightly wider than the mask so we only treat true panel borders (spanning past the box) as walls
        x_lo = max(0, min(base_x, rx1) - 24)
        x_hi = min(gw, max(base_x + bw, rx2) + 24)
        y_lo = max(0, min(base_y, ry1) - 24)
        y_hi = min(gh, max(base_y + bh, ry2) + 24)

        top_margin = min(10, max(2, region.h // 8))
        bot_margin = min(10, max(2, region.h // 8))
        lft_margin = min(10, max(2, region.w // 8))
        rgt_margin = min(10, max(2, region.w // 8))

        def _is_panel_line_h(y_abs: int, far_dir: int) -> bool:
            row = img_gray[y_abs, x_lo:x_hi]
            if row.size < 20 or float(np.mean(row < 100.0)) < 0.65:
                return False
            # Distinguish a thin panel border from a solid black background on the far side
            fy1 = y_abs + far_dir * 8
            fy2 = y_abs + far_dir * 16
            lo_f, hi_f = max(0, min(fy1, fy2)), min(gh, max(fy1, fy2) + 1)
            if hi_f > lo_f:
                far_band = img_gray[lo_f:hi_f, x_lo:x_hi]
                if far_band.size >= 20 and float(np.mean(far_band >= 105.0)) < 0.25:
                    return False
            return True

        def _is_panel_line_v(x_abs: int, far_dir: int) -> bool:
            col = img_gray[y_lo:y_hi, x_abs]
            if col.size < 20 or float(np.mean(col < 100.0)) < 0.65:
                return False
            fx1 = x_abs + far_dir * 8
            fx2 = x_abs + far_dir * 16
            lo_f, hi_f = max(0, min(fx1, fx2)), min(gw, max(fx1, fx2) + 1)
            if hi_f > lo_f:
                far_band = img_gray[y_lo:y_hi, lo_f:hi_f]
                if far_band.size >= 20 and float(np.mean(far_band >= 105.0)) < 0.25:
                    return False
            return True

        # Top panel border above region core
        if base_y < ry1 + top_margin:
            y_start = max(0, base_y)
            y_end = min(gh, ry1 + top_margin)
            wall_y = None
            for y_abs in range(y_end - 1, y_start - 1, -1):
                if _is_panel_line_h(y_abs, -1):
                    wall_y = y_abs
                    break
            if wall_y is not None:
                cut = min(bh, max(0, (wall_y + 4) - base_y))
                if cut > 0 and cut < bh - 12:
                    interior[:cut, :] = 0

        # Bottom panel border below region core
        if base_y + bh > ry2 - bot_margin:
            y_start = max(0, ry2 - bot_margin)
            y_end = min(gh, base_y + bh)
            wall_y = None
            for y_abs in range(y_start, y_end):
                if _is_panel_line_h(y_abs, 1):
                    wall_y = y_abs
                    break
            if wall_y is not None:
                cut = max(0, min(bh, (wall_y - 3) - base_y))
                if cut > 12 and cut < bh:
                    interior[cut:, :] = 0

        # Left panel border left of region core
        if base_x < rx1 + lft_margin:
            x_start = max(0, base_x)
            x_end = min(gw, rx1 + lft_margin)
            wall_x = None
            for x_abs in range(x_end - 1, x_start - 1, -1):
                if _is_panel_line_v(x_abs, -1):
                    wall_x = x_abs
                    break
            if wall_x is not None:
                cut = min(bw, max(0, (wall_x + 4) - base_x))
                if cut > 0 and cut < bw - 12:
                    interior[:, :cut] = 0

        # Right panel border right of region core
        if base_x + bw > rx2 - rgt_margin:
            x_start = max(0, rx2 - rgt_margin)
            x_end = min(gw, base_x + bw)
            wall_x = None
            for x_abs in range(x_start, x_end):
                if _is_panel_line_v(x_abs, 1):
                    wall_x = x_abs
                    break
            if wall_x is not None:
                cut = max(0, min(bw, (wall_x - 3) - base_x))
                if cut > 12 and cut < bw:
                    interior[:, cut:] = 0

        return interior

    @staticmethod
    def _cut_unowned_figure8_lobes(
        interior: np.ndarray,
        region: BubbleRegion,
        base_x: int,
        base_y: int,
        img_w: Optional[int] = None,
        img_h: Optional[int] = None,
    ) -> np.ndarray:
        """Trim secondary figure-8 lobes that contain no detected text region across a narrow waist."""
        import cv2

        bh, bw = interior.shape[:2]
        if bw < 50 or bh < 50 or np.max(interior) == 0:
            return interior
        bin_m = (interior > 0).astype(np.uint8) * 255
        cnts, _ = cv2.findContours(bin_m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        fp = np.zeros_like(bin_m)
        if cnts:
            cv2.drawContours(fp, cnts, -1, 255, cv2.FILLED)
        else:
            fp = bin_m

        pad_t = 80 if base_y <= 2 else 1
        pad_b = 80 if (img_h is not None and base_y + bh >= img_h - 2) else 1
        pad_l = 80 if base_x <= 2 else 1
        pad_r = 80 if (img_w is not None and base_x + bw >= img_w - 2) else 1
        if pad_t == 1 and pad_b == 1 and pad_l == 1 and pad_r == 1:
            mp = cv2.copyMakeBorder(fp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
        else:
            mp = cv2.copyMakeBorder(fp, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)
            if pad_t == 1:
                mp[0, :] = 0
            if pad_b == 1:
                mp[-1, :] = 0
            if pad_l == 1:
                mp[:, 0] = 0
            if pad_r == 1:
                mp[:, -1] = 0

        dt = cv2.distanceTransform(mp, cv2.DIST_L2, 5)[pad_t : pad_t + bh, pad_l : pad_l + bw]
        max_dt = float(np.max(dt))
        if max_dt < 24.0:
            return interior
        k_pk = max(35, (min(bw, bh) // 5) | 1)
        loc_max = cv2.dilate(dt, np.ones((k_pk, k_pk), np.uint8))
        pks_y, pks_x = np.where((dt == loc_max) & (dt >= max(24.0, 0.25 * max_dt)))

        rx1 = max(0, region.x - base_x)
        ry1 = max(0, region.y - base_y)
        rx2 = min(bw, region.x + region.w - base_x)
        ry2 = min(bh, region.y + region.h - base_y)
        if rx2 <= rx1 or ry2 <= ry1:
            return interior
        reg_dt = float(np.max(dt[ry1:ry2, rx1:rx2]))
        if reg_dt < 18.0:
            return interior
        rcx = max(float(rx1), min(float(rx2 - 1), region.x + region.w * 0.5 - base_x))
        rcy = max(float(ry1), min(float(ry2 - 1), region.y + region.h * 0.5 - base_y))

        unowned_peaks = []
        cands = sorted(
            [(float(dt[py, px]), int(px), int(py)) for py, px in zip(pks_y, pks_x)],
            reverse=True,
        )
        for pr, px, py in cands:
            if any((px - ox) ** 2 + (py - oy) ** 2 < (k_pk * 0.5) ** 2 for ox, oy in unowned_peaks):
                continue
            dx_out = max(rx1 - px, 0, px - rx2)
            dy_out = max(ry1 - py, 0, py - ry2)
            if float(dx_out * dx_out + dy_out * dy_out) ** 0.5 < max(24.0, pr * 0.45):
                continue
            n_steps = max(20, int(((px - rcx) ** 2 + (py - rcy) ** 2) ** 0.5))
            xs = np.clip(np.round(np.linspace(rcx, px, n_steps)).astype(int), 0, bw - 1)
            ys = np.clip(np.round(np.linspace(rcy, py, n_steps)).astype(int), 0, bh - 1)
            saddle = float(np.min(dt[ys, xs]))
            if 0.0 < saddle <= 0.72 * min(pr, reg_dt):
                unowned_peaks.append((px, py))

        if not unowned_peaks:
            return interior

        gy_l = np.arange(bh, dtype=np.int32)[:, None]
        gx_l = np.arange(bw, dtype=np.int32)[None, :]
        d2_reg = (
            np.maximum(0, np.maximum(rx1 - gx_l, gx_l - rx2)) ** 2
            + np.maximum(0, np.maximum(ry1 - gy_l, gy_l - ry2)) ** 2
        )
        out = interior.copy()
        for px, py in unowned_peaks:
            d2_pk = (gx_l - px) ** 2 + (gy_l - py) ** 2
            cut = cv2.dilate((d2_pk < d2_reg).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            out[cut] = 0

        n_cc, lbl_cc = cv2.connectedComponents((out > 0).astype(np.uint8), connectivity=8)
        if n_cc > 2:
            seed_ids = [int(l) for l in np.unique(lbl_cc[ry1:ry2, rx1:rx2]) if l > 0]
            if seed_ids:
                out = np.isin(lbl_cc, seed_ids).astype(np.uint8) * 255
        return out if np.max(out) > 0 else interior

    @staticmethod
    def _build_bubble_row_spans(
        region: BubbleRegion,
        use_full_bubble: bool = True,
        other_regions: Optional[List[BubbleRegion]] = None,
        img_w: Optional[int] = None,
        img_gray: Optional[np.ndarray] = None,
        content_mode: str = "auto",
    ) -> Optional[dict]:
        """Compute eroded interior (left_x, right_x) spans per local row y inside region.mask_pts."""
        if region.mask_pts is None or len(region.mask_pts) < 3 or region.w <= 8 or region.h <= 8:
            # Allow tall narrow mask-less vertical Japanese text columns (e.g. dark-bg whispers & SFX)
            # to expand horizontally instead of forcing single-word horizontal English into 55px.
            # Never blindly widen speech bubbles (which have enclosing borders we must stay inside).
            is_true_bubble = getattr(region, "bubble_id", -1) != -1 or getattr(region, "is_bubble_text", False)
            if (
                not is_true_bubble
                and region.mask_pts is None
                and region.h >= region.w * 1.35
                and region.w < 120
                and (
                    img_gray is None
                    or not RendererMixin._is_inside_existing_speech_bubble(
                        img_gray, region, other_regions=other_regions
                    )
                )
            ):
                target_w = min(max(region.w * 2, 140), int(region.h * 0.72))
                cx = region.x + region.w * 0.5
                lx = int(round(cx - target_w * 0.5))
                rx = int(round(cx + target_w * 0.5))
                if img_w is not None:
                    lx = max(6, lx)
                    rx = min(img_w - 6, rx)
                if other_regions:
                    for o in other_regions:
                        if min(region.y + region.h, o.y + o.h) - max(region.y, o.y) <= 0:
                            continue
                        ocx = o.x + o.w * 0.5
                        is_o_floating = getattr(o, "bubble_id", -1) == -1 and o.mask_pts is None
                        if ocx < cx:
                            if is_o_floating:
                                mid_x = int(round(((o.x + o.w) + region.x) * 0.5))
                                lx = max(lx, min(region.x, mid_x + 22))
                            else:
                                lx = max(lx, o.x + o.w + 24)
                        else:
                            if is_o_floating:
                                mid_x = int(round(((region.x + region.w) + o.x) * 0.5))
                                rx = min(rx, max(region.x + region.w, mid_x - 22))
                            else:
                                rx = min(rx, o.x - 24)
                if rx - lx > region.w + 8:
                    bw = rx - lx
                    bh = region.h
                    pad = 6
                    rows = [(pad, max(pad + 10, bw - pad))] * bh
                    return {
                        "base_x": lx,
                        "base_y": region.y,
                        "width": bw,
                        "height": bh,
                        "top": pad,
                        "bottom": max(pad + 10, bh - pad),
                        "rows": rows,
                    }
            return None
        try:
            import cv2

            pts = np.asarray(region.mask_pts, dtype=np.int32).reshape(-1, 2)
            if use_full_bubble:
                base_x = min(int(np.min(pts[:, 0])), int(region.x))
                base_y = min(int(np.min(pts[:, 1])), int(region.y))
                base_x2_u = max(int(np.max(pts[:, 0])) + 1, int(region.x + region.w))
                base_y2_u = max(int(np.max(pts[:, 1])) + 1, int(region.y + region.h))
                bw = base_x2_u - base_x
                bh = base_y2_u - base_y
            else:
                base_x, base_y, bw, bh = region.x, region.y, region.w, region.h

            if bw <= 8 or bh <= 8:
                return None

            local_pts = pts - np.array([base_x, base_y], dtype=np.int32)
            poly_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(poly_mask, [local_pts], 255)

            max_erode = 10 if content_mode == "manhwa" else 12
            erode_px = max(3, min(max_erode, int(round(min(bw, bh) * 0.06))))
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

            # Refine light/white bubbles against the real clean interior in img_gray:
            # trims coarse 640px mask overshoots past outlines AND recovers sides clipped off a wide box.
            if img_gray is not None and use_full_bubble and getattr(region, "bubble_id", -1) != -1:
                gh, gw = img_gray.shape[:2]
                px1 = max(0, base_x)
                py1 = max(0, base_y)
                px2 = min(gw, base_x + bw)
                py2 = min(gh, base_y + bh)
                rx0 = max(px1, min(px2 - 1, region.x))
                ry0 = max(py1, min(py2 - 1, region.y))
                rx1 = max(rx0 + 1, min(px2, region.x + region.w))
                ry1 = max(ry0 + 1, min(py2, region.y + region.h))
                r_patch = img_gray[ry0:ry1, rx0:rx1]
                if r_patch.size > 0 and float(np.median(r_patch)) >= 185.0 and float(np.mean(r_patch >= 150.0)) >= 0.65:
                    union_mask = poly_mask.copy()
                    union_mask[
                        max(0, region.y - base_y) : min(bh, region.y + region.h - base_y),
                        max(0, region.x - base_x) : min(bw, region.x + region.w - base_x),
                    ] = 255
                    g_sub = img_gray[py1:py2, px1:px2]
                    u_sub = union_mask[py1 - base_y : py2 - base_y, px1 - base_x : px2 - base_x]
                    clean_bin = ((g_sub >= 145.0) & (u_sub > 0)).astype(np.uint8)
                    ek = max(3, min(erode_px, 10)) * 2 + 1
                    clean_bin = cv2.erode(clean_bin, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)))
                    n_cl, lbl_cl = cv2.connectedComponents(clean_bin, connectivity=8)
                    if n_cl > 1:
                        i_sub = interior[py1 - base_y : py2 - base_y, px1 - base_x : px2 - base_x]
                        p_sub = poly_mask[py1 - base_y : py2 - base_y, px1 - base_x : px2 - base_x]
                        seed_sub = lbl_cl[ry0 - py1 : ry1 - py1, rx0 - px1 : rx1 - px1]
                        ins_sx = max(0, min(6, (rx1 - rx0) // 8))
                        ins_sy = max(0, min(6, (ry1 - ry0) // 8))
                        sy_a = (ry0 - py1) + ins_sy
                        sy_b = max(sy_a + 1, (ry1 - py1) - ins_sy)
                        sx_a = (rx0 - px1) + ins_sx
                        sx_b = max(sx_a + 1, (rx1 - px1) - ins_sx)
                        seed_roi = lbl_cl[sy_a:sy_b, sx_a:sx_b]
                        i_roi = i_sub[sy_a:sy_b, sx_a:sx_b] > 0
                        p_roi = p_sub[sy_a:sy_b, sx_a:sx_b] > 0
                        seed_ids = [int(l) for l in np.unique(seed_roi[i_roi]) if l > 0] if np.any(i_roi) else []
                        if not seed_ids and np.any(p_roi):
                            seed_ids = [int(l) for l in np.unique(seed_roi[p_roi]) if l > 0]
                        if not seed_ids:
                            seed_ids = [int(l) for l in np.unique(seed_roi) if l > 0]
                        if not seed_ids:
                            seed_ids = [int(l) for l in np.unique(seed_sub) if l > 0]
                        seed_ids = filter_similar_seed_labels(lbl_cl, g_sub, seed_ids, min_area_frac=0.20, luma_tol=20.0)
                        if seed_ids:
                            real_int = np.isin(lbl_cl, seed_ids).astype(np.uint8) * 255
                            reg_mask_area = max(1, int(np.sum(i_sub[ry0 - py1 : ry1 - py1, rx0 - px1 : rx1 - px1] > 0)))
                            kept_area = int(np.sum(real_int[ry0 - py1 : ry1 - py1, rx0 - px1 : rx1 - px1] > 0))
                            if kept_area >= 0.50 * reg_mask_area:
                                new_interior = np.zeros_like(interior)
                                new_interior[py1 - base_y : py2 - base_y, px1 - base_x : px2 - base_x] = real_int
                                interior = new_interior

                                # Safe bounded interior expansion: if mask_pts stopped short of the real dark
                                # bubble outline (e.g. tight around original narrow vertical text), expand strictly
                                # into contiguous clean white interior pixels enclosed on all sides.
                                pad_exp_x = min(140, max(48, int(round(bw * 0.90))))
                                pad_exp_y = min(90, max(36, int(round(bh * 0.60))))
                                ex1 = max(0, base_x - pad_exp_x)
                                ey1 = max(0, base_y - pad_exp_y)
                                ex2 = min(gw, base_x + bw + pad_exp_x)
                                ey2 = min(gh, base_y + bh + pad_exp_y)
                                exp_thresh = 192.0 if float(np.median(r_patch)) >= 215.0 else 172.0
                                orig_at_top = base_y <= 4
                                orig_at_bot = (base_y + bh) >= (gh - 4)
                                orig_at_lft = base_x <= 4
                                orig_at_rgt = (base_x + bw) >= (gw - 4)

                                def _extract_exp_interior(x0: int, y0: int, x1: int, y1: int):
                                    eg = img_gray[y0:y1, x0:x1]
                                    ee = cv2.erode(
                                        (eg >= exp_thresh).astype(np.uint8),
                                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ek, ek)),
                                    )
                                    n_ec, lbl_ec = cv2.connectedComponents(ee, connectivity=8)
                                    if n_ec <= 1:
                                        return None, (False, False, False, False)
                                    # Seed ONLY from the already-validated bubble `interior` (never raw bbox corners)
                                    iy0 = max(0, base_y - y0)
                                    ix0 = max(0, base_x - x0)
                                    iy1 = min(y1 - y0, base_y + bh - y0)
                                    ix1 = min(x1 - x0, base_x + bw - x0)
                                    int_sub = interior[
                                        max(0, y0 - base_y) : max(0, y0 - base_y) + (iy1 - iy0),
                                        max(0, x0 - base_x) : max(0, x0 - base_x) + (ix1 - ix0),
                                    ]
                                    int_slice = lbl_ec[iy0:iy1, ix0:ix1][int_sub > 0]
                                    int_labels = int_slice[int_slice > 0]
                                    if int_labels.size == 0:
                                        return None, (False, False, False, False)
                                    uniq_l, cnt_l = np.unique(int_labels, return_counts=True)
                                    best_lbl = int(uniq_l[int(np.argmax(cnt_l))])
                                    ei = (lbl_ec == best_lbl).astype(np.uint8) * 255
                                    eh_l, ew_l = ei.shape
                                    flags = (
                                        (not orig_at_top or y0 > 0) and bool(np.any(ei[0, :] > 0)),
                                        (not orig_at_bot or y1 < gh) and bool(np.any(ei[eh_l - 1, :] > 0)),
                                        (not orig_at_lft or x0 > 0) and bool(np.any(ei[:, 0] > 0)),
                                        (not orig_at_rgt or x1 < gw) and bool(np.any(ei[:, ew_l - 1] > 0)),
                                    )
                                    return ei, flags

                                if (ex2 - ex1) > bw + 4 or (ey2 - ey1) > bh + 4:
                                    e_int, (t_top, t_bot, t_lft, t_rgt) = _extract_exp_interior(ex1, ey1, ex2, ey2)
                                    if e_int is not None:
                                        # If a large oval extends slightly past pad_exp, widen once up to 220px
                                        if (t_top or t_bot or t_lft or t_rgt) and (int(t_top) + int(t_bot) + int(t_lft) + int(t_rgt)) <= 2:
                                            nex1 = max(0, ex1 - (80 if t_lft else 0))
                                            ney1 = max(0, ey1 - (60 if t_top else 0))
                                            nex2 = min(gw, ex2 + (80 if t_rgt else 0))
                                            ney2 = min(gh, ey2 + (60 if t_bot else 0))
                                            if (nex1, ney1, nex2, ney2) != (ex1, ey1, ex2, ey2):
                                                e_int2, flags2 = _extract_exp_interior(nex1, ney1, nex2, ney2)
                                                if e_int2 is not None:
                                                    ex1, ey1, ex2, ey2 = nex1, ney1, nex2, ney2
                                                    e_int = e_int2
                                                    t_top, t_bot, t_lft, t_rgt = flags2
                                        # Reject if expanded interior leaks past outer edges or flares wide past an open/spiky rim
                                        touches_outer = t_top or t_bot or t_lft or t_rgt
                                        if not touches_outer:
                                            eh_e, ew_e = e_int.shape
                                            exp_area = int(np.sum(e_int > 0))
                                            cur_area = max(1, int(np.sum(interior > 0)))
                                            cur_row_w = np.sum(interior > 0, axis=1)
                                            exp_row_w = np.sum(e_int > 0, axis=1)
                                            max_cur_w = int(np.max(cur_row_w)) if np.any(cur_row_w) else bw
                                            max_exp_w = int(np.max(exp_row_w)) if np.any(exp_row_w) else ew_e
                                            if cur_area * 1.04 < exp_area <= cur_area * 2.5 and max_exp_w <= max(bw, int(round(max_cur_w * 1.55))):
                                                # Re-anchor coordinate frame so downstream neck-pinch & Voronoi align cleanly
                                                ox_shift = base_x - ex1
                                                oy_shift = base_y - ey1
                                                new_poly = np.zeros((eh_e, ew_e), dtype=np.uint8)
                                                new_poly[oy_shift : oy_shift + bh, ox_shift : ox_shift + bw] = poly_mask
                                                poly_mask = new_poly
                                                interior = e_int
                                                base_x, base_y, bw, bh = ex1, ey1, ew_e, eh_e
                elif r_patch.size > 0:
                    # Dark/colored stat boxes or gradient bubbles where mask_pts cut diagonally through region.bbox:
                    # recover uncovered non-border pixels inside region.bbox so wrapped text isn't pinched sideways.
                    reg_ly0 = max(0, ry0 - base_y)
                    reg_ly1 = min(bh, ry1 - base_y)
                    reg_lx0 = max(0, rx0 - base_x)
                    reg_lx1 = min(bw, rx1 - base_x)
                    if reg_ly1 > reg_ly0 and reg_lx1 > reg_lx0:
                        reg_cov = float(np.mean(poly_mask[reg_ly0:reg_ly1, reg_lx0:reg_lx1] > 0))
                        if reg_cov < 0.94:
                            reg_box_m = np.zeros_like(interior)
                            reg_box_m[reg_ly0:reg_ly1, reg_lx0:reg_lx1] = 255
                            # If the upper/detected mask reaches wider inside the same panel band without a frame border,
                            # allow text across that full clean header span and trim narrow downward lobes past region.bbox.
                            band_xs = np.flatnonzero(np.any(interior[max(0, reg_ly0 - 16) : reg_ly1] > 0, axis=0))
                            if len(band_xs) >= 16:
                                span_lx = min(reg_lx0, int(band_xs[0]))
                                span_rx = max(reg_lx1, int(band_xs[-1]) + 1)
                                top_y = max(0, reg_ly0 - 12)
                                reg_box_m[top_y:reg_ly1, span_lx:span_rx] = 255
                            reg_box_m = cv2.erode(reg_box_m, np.ones((9, 9), np.uint8))
                            g_sub = img_gray[py1:py2, px1:px2]
                            # Exclude dark outer outlines (< 40) connected to the exterior outside region.bbox
                            non_border = np.ones_like(interior, dtype=bool)
                            if np.any(g_sub < 40.0):
                                dark_b = (g_sub < 40.0).astype(np.uint8)
                                n_db, lbl_db = cv2.connectedComponents(dark_b, connectivity=8)
                                if n_db > 1:
                                    r_box_sub = np.zeros_like(dark_b, dtype=bool)
                                    r_box_sub[ry0 - py1 : ry1 - py1, rx0 - px1 : rx1 - px1] = True
                                    ext_db = [int(l) for l in np.unique(lbl_db[~r_box_sub]) if l > 0]
                                    if ext_db:
                                        ext_m = np.isin(lbl_db, ext_db)
                                        non_border[py1 - base_y : py2 - base_y, px1 - base_x : px2 - base_x][ext_m] = False
                            interior[(reg_box_m > 0) & non_border] = 255
                            if reg_ly1 + 8 < bh:
                                interior[reg_ly1 + 8 :, :] = 0
            # Always clamp interior strictly inside continuous panel borders (even if mask refinement fell back)
            interior = RendererMixin._clamp_interior_to_panel_borders(interior, img_gray, base_x, base_y, region)
            has_shared_same_mask = bool(
                use_full_bubble
                and other_regions
                and any(
                    o is not region and RendererMixin._same_bubble_mask(region.mask_pts, o.mask_pts)
                    for o in other_regions
                )
            )
            if use_full_bubble and not has_shared_same_mask:
                gh_u = img_gray.shape[0] if img_gray is not None else None
                gw_u = img_w if img_w is not None else (img_gray.shape[1] if img_gray is not None else None)
                interior = RendererMixin._cut_unowned_figure8_lobes(interior, region, base_x, base_y, gw_u, gh_u)

            if np.max(interior) == 0:
                return None

            # Strip thin horizontal speech-bubble tails so text stays inside the rounded bubble body
            if bh >= 60:
                tail_open_h = min(56, max(24, int(min(bh, max(region.h, 80)) * 0.22)))
                opened = cv2.morphologyEx(
                    interior,
                    cv2.MORPH_OPEN,
                    np.ones((tail_open_h, 1), dtype=np.uint8),
                    borderType=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                if np.max(opened) > 0:
                    interior = opened

            # Partition shared figure-8 / stepped bubbles cleanly and avoid overlapping neighbor bubbles
            if use_full_bubble and other_regions:
                same_group = [
                    r for r in [region] + list(other_regions) if RendererMixin._same_bubble_mask(region.mask_pts, r.mask_pts)
                ]
                diff_others = [r for r in other_regions if not RendererMixin._same_bubble_mask(region.mask_pts, r.mask_pts)]

                base_x2, base_y2 = base_x + bw, base_y + bh
                ax1, ay1, ax2, ay2 = region.x, region.y, region.x + region.w, region.y + region.h
                acx, acy = region.x + region.w * 0.5, region.y + region.h * 0.5
                gy_grid = None
                gx_grid = None
                d2_self = None
                d2_center_self = None

                def _ensure_dist_grids():
                    nonlocal gy_grid, gx_grid, d2_self, d2_center_self
                    if d2_self is None:
                        gy_grid = (base_y + np.arange(bh, dtype=np.int32))[:, None]
                        gx_grid = (base_x + np.arange(bw, dtype=np.int32))[None, :]
                        d2_self = (
                            np.maximum(0, np.maximum(ax1 - gx_grid, gx_grid - ax2)) ** 2
                            + np.maximum(0, np.maximum(ay1 - gy_grid, gy_grid - ay2)) ** 2
                        )
                        d2_center_self = (gx_grid - acx) ** 2 + (gy_grid - acy) ** 2

                def _voronoi_cut_mask(o) -> np.ndarray:
                    _ensure_dist_grids()
                    ox1, oy1, ox2, oy2 = o.x, o.y, o.x + o.w, o.y + o.h
                    ocx, ocy = o.x + o.w * 0.5, o.y + o.h * 0.5
                    d2_oth = (
                        np.maximum(0, np.maximum(ox1 - gx_grid, gx_grid - ox2)) ** 2
                        + np.maximum(0, np.maximum(oy1 - gy_grid, gy_grid - oy2)) ** 2
                    )
                    d2_center_oth = (gx_grid - ocx) ** 2 + (gy_grid - ocy) ** 2
                    # Symmetric Voronoi cut by nearest text box (center-distance tie-break), with 2px seam margin
                    cut = (d2_oth < d2_self) | ((d2_oth == d2_self) & (d2_center_oth <= d2_center_self))
                    return cv2.dilate(cut.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0

                partitioned_2d = False
                if len(same_group) > 1:
                    is_wide_landscape = bw > bh * 1.15 and bw >= 240
                    ordered = sorted(same_group, key=lambda r: (r.y + r.h * 0.5, -(r.x + r.w * 0.5)))
                    strictly_vertical_stack = not is_wide_landscape
                    if strictly_vertical_stack:
                        for idx in range(len(ordered) - 1):
                            a, b = ordered[idx], ordered[idx + 1]
                            v_overlap = min(a.y + a.h, b.y + b.h) - max(a.y, b.y)
                            h_overlap = min(a.x + a.w, b.x + b.w) - max(a.x, b.x)
                            dy = (b.y + b.h * 0.5) - (a.y + a.h * 0.5)
                            dx = abs((b.x + b.w * 0.5) - (a.x + a.w * 0.5))
                            if (
                                v_overlap > min(a.h, b.h) * 0.20
                                or dy <= dx * 1.80
                                or h_overlap < min(a.w, b.w) * 0.45
                            ):
                                strictly_vertical_stack = False
                                break

                    if not strictly_vertical_stack:
                        # Only use a pure vertical neck cut when two bubbles are genuinely side-by-side
                        # horizontally; diagonal/overlapping figure-8 lobes use 2D Voronoi so neither lobe
                        # creeps vertically into the other or gets its own horizontal width sliced off.
                        used_neck_cut = False
                        if len(same_group) == 2:
                            lr, rr = sorted(same_group, key=lambda r: r.x + r.w * 0.5)
                            l_cx, l_cy = lr.x + lr.w * 0.5, lr.y + lr.h * 0.5
                            r_cx, r_cy = rr.x + rr.w * 0.5, rr.y + rr.h * 0.5
                            h_ov = min(lr.x + lr.w, rr.x + rr.w) - max(lr.x, rr.x)
                            v_ov = min(lr.y + lr.h, rr.y + rr.h) - max(lr.y, rr.y)
                            is_horiz_pair = (
                                abs(r_cx - l_cx) >= max(24, abs(r_cy - l_cy) * 1.80)
                                and h_ov < min(lr.w, rr.w) * 0.45
                                and v_ov > min(lr.h, rr.h) * 0.20
                            )
                            if is_horiz_pair:
                                x_lo = max(
                                    int(round(l_cx - base_x)) + 4,
                                    int(round(min(lr.x + lr.w, rr.x) - base_x)) - 8,
                                )
                                x_hi = min(
                                    int(round(r_cx - base_x)) - 4,
                                    int(round(max(lr.x + lr.w, rr.x) - base_x)) + 8,
                                )
                                if x_hi <= x_lo:
                                    x_lo = max(0, int(round(l_cx - base_x)) + 4)
                                    x_hi = min(bw - 1, int(round(r_cx - base_x)) - 4)
                                if x_hi > x_lo + 4:
                                    col_heights = np.sum(interior[:, x_lo : x_hi + 1] > 0, axis=0)
                                    min_h_col = int(np.min(col_heights))
                                    cand_cols = np.flatnonzero(col_heights == min_h_col)
                                    mid_x_est = ((l_cx + r_cx) * 0.5 - base_x) - x_lo
                                    best_col = min(cand_cols, key=lambda cc: abs(float(cc) - mid_x_est))
                                    neck_x = x_lo + int(best_col)
                                    seam_pad = 4
                                    if region is lr:
                                        if neck_x - seam_pad < bw:
                                            interior[:, max(0, neck_x - seam_pad) :] = 0
                                    else:
                                        if neck_x + seam_pad > 0:
                                            interior[:, : min(bw, neck_x + seam_pad)] = 0
                                    used_neck_cut = True
                        partitioned_2d = True
                        if not used_neck_cut:
                            for o in same_group:
                                if o is not region:
                                    interior[_voronoi_cut_mask(o)] = 0
                    else:
                        # Partition vertically stacked figure-8 bubbles at the true narrowest pinch row (neck)
                        # between adjacent lobes so horizontal English gets the full width of EACH bubble lobe.
                        ys_all = np.flatnonzero(np.any(interior > 0, axis=1))
                        if len(ys_all) > 0:
                            y_top, y_bot = int(ys_all[0]), int(ys_all[-1]) + 1
                            my_idx = next(idx for idx, r in enumerate(ordered) if r is region)
                            cys = [r.y + r.h * 0.5 - base_y for r in ordered]
                            n_grp = len(ordered)
                            row_widths = np.sum(interior > 0, axis=1)
                            cuts = [y_top]
                            min_band = max(24, int((y_bot - y_top) * 0.18))
                            for idx in range(n_grp - 1):
                                a_r, b_r = ordered[idx], ordered[idx + 1]
                                a_bot_l = int(round(a_r.y + a_r.h - base_y))
                                b_top_l = int(round(b_r.y - base_y))
                                search_lo = max(cuts[-1] + min_band, min(a_bot_l, b_top_l) - 10)
                                search_hi = min(y_bot - (n_grp - 1 - idx) * min_band, max(a_bot_l, b_top_l) + 10)
                                if search_hi > search_lo + 4:
                                    band_w = row_widths[search_lo : search_hi + 1]
                                    min_bw = int(np.min(band_w))
                                    cand_rows = np.flatnonzero(band_w == min_bw)
                                    # Prefer narrowest row closest to midpoint between text boxes
                                    mid_est = (cys[idx] + cys[idx + 1]) * 0.5 - search_lo
                                    best_c = int(min(cand_rows, key=lambda cr: abs(float(cr) - mid_est)))
                                    has_interior_pinch = (
                                        0 < best_c < len(band_w) - 1
                                        and min_bw <= min(int(band_w[0]), int(band_w[-1])) - 2
                                    )
                                    if has_interior_pinch or b_top_l <= a_bot_l + 4:
                                        cut_y = search_lo + best_c
                                    else:
                                        # Smooth unpinched oval with a clean gap: split inside the gap
                                        # rather than clamping to the narrowest top/bottom search edge.
                                        gap_cut = int(round(a_bot_l * 0.25 + b_top_l * 0.75))
                                        cut_y = max(search_lo, min(b_top_l - 4, gap_cut))
                                else:
                                    if abs(cys[idx + 1] - cys[idx]) >= 24:
                                        cut_y = int(round((cys[idx] + cys[idx + 1]) * 0.5))
                                    else:
                                        cut_y = y_top + int(round((y_bot - y_top) * (idx + 1) / n_grp))
                                    min_b = cuts[-1] + min_band
                                    max_b = y_bot - (n_grp - 1 - idx) * min_band
                                    cut_y = max(min_b, min(max_b, cut_y))
                                cuts.append(cut_y)
                            cuts.append(y_bot)
                            band_y1 = cuts[my_idx] + (4 if my_idx > 0 else 0)
                            band_y2 = cuts[my_idx + 1] - (4 if my_idx + 1 < n_grp else 0)
                            if band_y1 > 0:
                                interior[:band_y1, :] = 0
                            if band_y2 < bh:
                                interior[band_y2:, :] = 0

                any_other_overlaps_mask = False
                for other in diff_others:
                    ox1, oy1, ox2, oy2 = other.x, other.y, other.x + other.w, other.y + other.h
                    # Partition overlapping multi-bubble zones strictly by nearest text box
                    om_pts = getattr(other, "mask_pts", None)
                    if om_pts is not None and len(om_pts) >= 3:
                        op = np.asarray(om_pts, dtype=np.int32).reshape(-1, 2)
                        omx1, omy1 = int(np.min(op[:, 0])), int(np.min(op[:, 1]))
                        omx2, omy2 = int(np.max(op[:, 0])) + 1, int(np.max(op[:, 1])) + 1
                    else:
                        op = None
                        omx1, omy1, omx2, omy2 = ox1 - 24, oy1 - 24, ox2 + 24, oy2 + 24

                    ix1, iy1 = max(base_x, omx1), max(base_y, omy1)
                    ix2, iy2 = min(base_x2, omx2), min(base_y2, omy2)
                    if ix2 > ix1 and iy2 > iy1:
                        any_other_overlaps_mask = True
                        partitioned_2d = True
                        ocx_l = int(round(other.x + other.w * 0.5)) - base_x
                        ocy_l = int(round(other.y + other.h * 0.5)) - base_y
                        other_in_self_poly = (
                            0 <= ocx_l < bw and 0 <= ocy_l < bh and poly_mask[ocy_l, ocx_l] > 0
                        )
                        boxes_overlap = max(ax1, ox1) < min(ax2, ox2) and max(ay1, oy1) < min(ay2, oy2)
                        if op is not None and not other_in_self_poly and not boxes_overlap:
                            _ensure_dist_grids()
                            d2_oth = (
                                np.maximum(0, np.maximum(ox1 - gx_grid, gx_grid - ox2)) ** 2
                                + np.maximum(0, np.maximum(oy1 - gy_grid, gy_grid - oy2)) ** 2
                            )
                            oth_mask = np.zeros((bh, bw), dtype=np.uint8)
                            cv2.fillPoly(oth_mask, [op - np.array([base_x, base_y], dtype=np.int32)], 255)
                            cut_oth = (oth_mask > 0) & (d2_oth <= d2_self + 36)
                            ocx_w, ocy_w = other.x + other.w * 0.5, other.y + other.h * 0.5
                            h_ov_d = min(ax2, ox2) - max(ax1, ox1)
                            v_ov_d = min(ay2, oy2) - max(ay1, oy1)
                            if (
                                abs(acx - ocx_w) >= max(24, min(region.w, other.w) * 0.60)
                                and abs(acx - ocx_w) >= abs(acy - ocy_w) * 1.80
                                and h_ov_d < min(region.w, other.w) * 0.45
                                and v_ov_d > min(region.h, other.h) * 0.20
                            ):
                                mid_x = (acx + ocx_w) * 0.5
                                x_cut = (gx_grid >= mid_x - 3) if acx < ocx_w else (gx_grid <= mid_x + 3)
                                cut_oth = cut_oth | ((oth_mask > 0) & x_cut)
                            interior[cut_oth] = 0
                        else:
                            # Shared/swallowed bubble or overlapping text boxes: partition cleanly by Voronoi without dead zones
                            interior[_voronoi_cut_mask(other)] = 0
                            continue

                    if ox1 >= base_x2 or ox2 <= base_x or oy1 >= base_y2 or oy2 <= base_y:
                        continue
                    rx1 = max(0, ox1 - base_x - 3)
                    ry1 = max(0, oy1 - base_y - 3)
                    rx2 = min(bw, ox2 - base_x + 3)
                    ry2 = min(bh, oy2 - base_y + 3)
                    if rx2 > rx1 and ry2 > ry1:
                        interior[ry1:ry2, rx1:rx2] = 0

                # Keep only connected component(s) touching `region` so Voronoi cuts never leave stray islands in another lobe
                if partitioned_2d and np.max(interior) > 0:
                    n_cc, lbl_cc = cv2.connectedComponents((interior > 0).astype(np.uint8), connectivity=8)
                    if n_cc > 2:
                        rx_l0 = max(0, min(bw - 1, region.x - base_x))
                        ry_l0 = max(0, min(bh - 1, region.y - base_y))
                        rx_l1 = max(rx_l0 + 1, min(bw, region.x + region.w - base_x))
                        ry_l1 = max(ry_l0 + 1, min(bh, region.y + region.h - base_y))
                        seed_ids = [int(l) for l in np.unique(lbl_cc[ry_l0:ry_l1, rx_l0:rx_l1]) if l > 0]
                        if seed_ids:
                            interior = np.isin(lbl_cc, seed_ids).astype(np.uint8) * 255

                # Note: `interior` is already refined to the real bubble/box via `clean_bin` and partitioned
                # via Voronoi + connected-component filtering above, so do NOT clamp tall boxes down to `region.bbox`.

            # Always clamp interior strictly inside continuous panel borders (even if mask refinement fell back)
            interior = RendererMixin._clamp_interior_to_panel_borders(interior, img_gray, base_x, base_y, region)
            has_shared_same_mask = bool(
                use_full_bubble
                and other_regions
                and any(
                    o is not region and RendererMixin._same_bubble_mask(region.mask_pts, o.mask_pts)
                    for o in other_regions
                )
            )
            if use_full_bubble and not has_shared_same_mask:
                gh_u = img_gray.shape[0] if img_gray is not None else None
                gw_u = img_w if img_w is not None else (img_gray.shape[1] if img_gray is not None else None)
                interior = RendererMixin._cut_unowned_figure8_lobes(interior, region, base_x, base_y, gw_u, gh_u)

            if np.max(interior) == 0:
                return None

            min_usable_w = max(14, int(min(bw, max(40, region.w)) * 0.35))
            rx_lo_reg = region.x - base_x
            rx_hi_reg = (region.x + region.w) - base_x
            spans = []
            for ry in range(bh):
                row_b = interior[ry] > 0
                if not np.any(row_b):
                    spans.append(None)
                    continue
                # Pick the longest contiguous white run (never bridging across concave gaps or stray mask flaps)
                padded = np.concatenate(([False], row_b, [False]))
                edges = np.flatnonzero(padded[1:] != padded[:-1])
                best_run = None
                best_ov_w = -1
                best_any = None
                best_any_w = -1
                for k_r in range(0, len(edges), 2):
                    s_x, e_x = int(edges[k_r]), int(edges[k_r + 1])
                    rw = e_x - s_x
                    if rw < min_usable_w:
                        continue
                    if rw > best_any_w:
                        best_any_w = rw
                        best_any = (s_x, e_x)
                    ov = min(e_x, rx_hi_reg) - max(s_x, rx_lo_reg)
                    if ov > 0 and rw > best_ov_w:
                        best_ov_w = rw
                        best_run = (s_x, e_x)
                spans.append(best_run if best_run is not None else best_any)

            usable_ys = [ry for ry, sp in enumerate(spans) if sp is not None]
            if len(usable_ys) < max(10, int(min(bh, region.h) * 0.25)):
                return None

            # Trim one-sided corner-clip slivers at top/bottom poles (e.g. tilted rectangles or ragged
            # scroll corners) so the first/last line doesn't snap sideways relative to the rest.
            u_h = usable_ys[-1] - usable_ys[0] + 1
            pole_lim = max(18, int(u_h * 0.14))
            ref_top_idx = next((y for y in usable_ys if y >= usable_ys[0] + pole_lim), usable_ys[len(usable_ys) // 2])
            ref_bot_idx = next(
                (y for y in reversed(usable_ys) if y <= usable_ys[-1] - pole_lim), usable_ys[len(usable_ys) // 2]
            )
            rt_lx, rt_rx = spans[ref_top_idx]
            rt_w = max(1, rt_rx - rt_lx)
            rt_cx = (rt_lx + rt_rx) * 0.5
            for y in list(usable_ys):
                if y >= ref_top_idx:
                    break
                lx, rx = spans[y]
                rw = rx - lx
                rcx = (lx + rx) * 0.5
                is_asym_pole = rw < 0.72 * rt_w and abs(rcx - rt_cx) > 0.10 * rt_w
                if is_asym_pole or (
                    ((lx - rt_lx) > 0.20 * rt_w and (rt_rx - rx) < 0.08 * rt_w)
                    or ((rt_rx - rx) > 0.20 * rt_w and (lx - rt_lx) < 0.08 * rt_w)
                ):
                    spans[y] = None
            rb_lx, rb_rx = spans[ref_bot_idx]
            rb_w = max(1, rb_rx - rb_lx)
            rb_cx = (rb_lx + rb_rx) * 0.5
            for y in reversed(list(usable_ys)):
                if y <= ref_bot_idx:
                    break
                if spans[y] is None:
                    continue
                lx, rx = spans[y]
                rw = rx - lx
                rcx = (lx + rx) * 0.5
                is_asym_pole = rw < 0.72 * rb_w and abs(rcx - rb_cx) > 0.10 * rb_w
                if is_asym_pole or (
                    ((lx - rb_lx) > 0.20 * rb_w and (rb_rx - rx) < 0.08 * rb_w)
                    or ((rb_rx - rx) > 0.20 * rb_w and (lx - rb_lx) < 0.08 * rb_w)
                ):
                    spans[y] = None

            usable_ys = [ry for ry, sp in enumerate(spans) if sp is not None]
            if len(usable_ys) < max(10, int(min(bh, region.h) * 0.25)):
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

    def _split_long_word(
        self,
        tok: str,
        avail_w: float,
        font: ImageFont.FreeTypeFont,
        emoji_font: ImageFont.FreeTypeFont,
        draw: ImageDraw.ImageDraw,
        min_len: int = 10,
    ) -> Optional[tuple]:
        """Split a long word vertically with a hyphen when a single token bottlenecks a tall box."""
        letters_only = tok.strip(".,!?;:\"'()[]")
        if len(letters_only) < min_len or len(tok) < 8:
            return None
        # Find the longest prefix tok[:k] + '-' that fits inside avail_w with >= 4 chars on each side
        max_k = 0
        for k in range(4, len(tok) - 3):
            if self._get_mixed_textlength(tok[:k] + "-", font, emoji_font, draw) <= avail_w:
                max_k = k
            else:
                break
        if max_k < 4:
            return None
        # Prefer a clean syllable boundary near max_k (vowel -> single consonant -> vowel, or double consonant),
        # and avoid slicing inside consonant digraphs (e.g. "gh", "th", "ch", "sh").
        vowels = set("aeiouyAEIOUY")
        digraphs = {"ch", "sh", "th", "ph", "wh", "gh", "ck", "qu", "ng"}
        best_k = max_k
        for k in range(max_k, max(3, max_k - 4), -1):
            pair = tok[k - 1 : k + 1].lower()
            if pair in digraphs:
                continue
            if k + 1 < len(tok) and tok[k - 1] in vowels and tok[k] not in vowels and (
                tok[k + 1] in vowels or tok[k] == tok[k + 1]
            ):
                best_k = k
                break
        else:
            if tok[best_k - 1 : best_k + 1].lower() in digraphs and best_k > 4:
                best_k -= 1
        return tok[:best_k] + "-", tok[best_k:]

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
        allow_word_split: bool = False,
        min_split_len: int = 10,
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
            seam_range = getattr(region, "_seam_y_range", None)
            if seam_range is not None:
                keep_top, keep_bottom = seam_range
                seam_pad = 8
                cand_top = max(top_ry, (int(keep_top) + seam_pad) - base_y)
                cand_bot = min(bot_ry, (int(keep_bottom) - seam_pad) - base_y)
                if cand_bot - cand_top >= max(24, int(region.h * 0.55)):
                    top_ry, bot_ry = cand_top, cand_bot
            default_span = (padding, max(padding + 10, region.w - padding))
            rows = [default_span] * region.h

        usable_h = max(10, bot_ry - top_ry)

        def _band_span(ry0: int, ry1: int) -> tuple:
            c0 = max(top_ry, min(ry0, bot_ry - 1))
            c1 = max(c0 + 1, min(ry1, bot_ry))
            valid = [rows[r] for r in range(c0, c1) if r < len(rows) and rows[r] is not None]
            if not valid:
                if row_spans is not None:
                    return (0, 0)
                return (padding, max(padding + 10, region.w - padding))
            lx = max(s[0] for s in valid)
            rx = min(s[1] for s in valid)
            if row_spans is not None and (rx - lx) > 40:
                lx += 2
                rx -= 2
            return (lx, rx)

        def _wrap_from(start_ry: int) -> tuple:
            lines_out = []
            cur_ry = start_ry
            work_items = [(w, False) for w in words]
            idx = 0
            all_fit = True
            while idx < len(work_items):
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

                tok, no_sp = work_items[idx]
                word_w = self._get_mixed_textlength(tok, font, emoji_font, draw)
                if word_w > avail_w and "-" in tok and len(tok) > 3:
                    parts = tok.split("-")
                    split_parts = [(p + "-", True) for p in parts[:-1] if p] + (
                        [(parts[-1], no_sp)] if parts[-1] else []
                    )
                    if len(split_parts) > 1:
                        work_items[idx : idx + 1] = split_parts
                        tok, no_sp = work_items[idx]
                        word_w = self._get_mixed_textlength(tok, font, emoji_font, draw)
                if word_w > avail_w and allow_word_split:
                    split_pair = self._split_long_word(
                        tok, avail_w, font, emoji_font, draw, min_len=min_split_len
                    )
                    if split_pair is not None:
                        work_items[idx : idx + 1] = [(split_pair[0], True), (split_pair[1], no_sp)]
                        tok, no_sp = work_items[idx]
                        word_w = self._get_mixed_textlength(tok, font, emoji_font, draw)
                if word_w > avail_w:
                    if not force_all:
                        return False, lines_out
                    all_fit = False

                line = tok
                prev_no_sp = no_sp
                idx += 1
                while idx < len(work_items):
                    nxt_tok, nxt_no_sp = work_items[idx]
                    sep = "" if prev_no_sp else " "
                    cand = line + sep + nxt_tok
                    if self._get_mixed_textlength(cand, font, emoji_font, draw) <= avail_w:
                        line = cand
                        prev_no_sp = nxt_no_sp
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
            best_score = (
                len(placed),
                -(max(0, (placed[-1][3] + line_h) - bot_ry) if placed else 0),
            )
            mid_ry = top_ry + usable_h * 0.5
            max_center_shift = usable_h * 0.24
            for cand_ry in offsets:
                fits2, placed2 = _wrap_from(cand_ry)
                if fits2:
                    if not allow_top_fallback and placed2:
                        block_mid = (placed2[0][3] + placed2[-1][3] + line_h) * 0.5
                        if (placed2[-1][3] + line_h) > hi_ry or abs(block_mid - mid_ry) > max_center_shift:
                            continue
                    fits, placed = fits2, placed2
                    break
                if allow_top_fallback:
                    cand_score = (
                        len(placed2),
                        -(max(0, (placed2[-1][3] + line_h) - bot_ry) if placed2 else 0),
                    )
                    if cand_score > best_score:
                        best_score = cand_score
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

        # Anti-orphan balanced line wrap: if >=2 lines fit and the last line is much shorter
        # than the widest line (ugly single-word orphan), rebalance lines for natural bubble fill.
        has_split_hyphen = allow_word_split and any(ln.endswith("-") for ln, _, _, _ in placed)
        if fits and len(placed) >= 2 and len(words) >= 3 and not has_split_hyphen:
            target_n = len(placed)
            line_widths = [self._get_mixed_textlength(ln, font, emoji_font, draw) for ln, _, _, _ in placed]
            max_lw = max(line_widths) if line_widths else 1.0
            last_lw = line_widths[-1] if line_widths else 1.0
            if max_lw > 40 and last_lw < 0.42 * max_lw:
                total_w = sum(line_widths)
                bal_cap = max(last_lw + 1, (total_w / target_n) * 1.18)
                if bal_cap < max_lw * 0.92:
                    bal_lines = []
                    cur_ry_b = placed[0][3]
                    b_idx = 0
                    bal_ok = True
                    while b_idx < len(words):
                        if cur_ry_b + line_h > bot_ry:
                            bal_ok = False
                            break
                        lx, rx = _band_span(cur_ry_b, cur_ry_b + line_h)
                        eff_w = min(float(rx - lx), bal_cap if len(bal_lines) < target_n - 1 else float(rx - lx))
                        if self._get_mixed_textlength(words[b_idx], font, emoji_font, draw) > rx - lx:
                            bal_ok = False
                            break
                        line = words[b_idx]
                        b_idx += 1
                        while b_idx < len(words):
                            cand = line + " " + words[b_idx]
                            if self._get_mixed_textlength(cand, font, emoji_font, draw) <= eff_w:
                                line = cand
                                b_idx += 1
                            else:
                                break
                        bal_lines.append((line, lx, rx, cur_ry_b))
                        cur_ry_b += line_h
                    if bal_ok and len(bal_lines) == target_n:
                        new_last = self._get_mixed_textlength(bal_lines[-1][0], font, emoji_font, draw)
                        if new_last > last_lw * 1.15:
                            placed = bal_lines

        common_cx = None
        if row_spans is not None and len(placed) > 1:
            mids = sorted((lx + rx) * 0.5 for _, lx, rx, _ in placed)
            common_cx = mids[len(mids) // 2]

        out = []
        for line, lx, rx, ry in placed:
            lw = int(self._get_mixed_textlength(line, font, emoji_font, draw))
            if common_cx is not None:
                target_x = int(round(common_cx - lw * 0.5))
                local_x = max(lx, min(rx - lw, target_x)) if (rx - lx) >= lw else lx + ((rx - lx) - lw) // 2
            else:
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
        allow_word_split: bool = False,
        max_size: int = 84,
        min_split_len: int = 10,
    ) -> Optional[int]:
        """Binary-search largest font size in [6, max_size] that fits under the given placement mode."""
        lo, hi = 6, max_size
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
                allow_word_split=allow_word_split,
                min_split_len=min_split_len,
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
        content_mode: str = "auto",
        allow_row_spans_rebuild: bool = True,
    ) -> int:
        """Binary-search largest font size fitting all words & wrapped lines inside region/polygon, preferring centered fit."""
        tmp_draw = ImageDraw.Draw(Image.new("RGB", (1, 1)))
        if row_spans is None and allow_row_spans_rebuild:
            row_spans = self._build_bubble_row_spans(region, content_mode=content_mode)

        best_centered = self._search_fitting_font_size(
            region, text, font_path, row_spans, tmp_draw, allow_top_fallback=False
        )
        best_any = self._search_fitting_font_size(
            region, text, font_path, row_spans, tmp_draw, allow_top_fallback=True
        )
        center_ratio = 0.82 if content_mode == "manga" else 0.85
        if best_centered is not None and (
            best_any is None or (best_centered >= 8 and best_centered >= int(best_any * center_ratio))
        ):
            whole_size = best_centered
        else:
            whole_size = best_any if best_any is not None else 6

        region._allow_word_split = False
        # If a tall box has a long unhyphenated bottleneck word, allow clean hyphenation to grow vertically
        min_split_len = 8 if (content_mode == "manga" and whole_size < 14) else (9 if content_mode == "manga" else 10)
        region._min_split_len = min_split_len
        has_long_word = any(len(w.strip(".,!?;:\"'()[]")) >= min_split_len for w in text.split())
        if has_long_word:
            scale_cap = 2.6 if whole_size <= 12 else (1.8 if whole_size <= 18 else 1.45)
            cap_size = min(84, max(whole_size + 5, int(round(whole_size * scale_cap))))
            if cap_size > whole_size:
                split_centered = self._search_fitting_font_size(
                    region, text, font_path, row_spans, tmp_draw,
                    allow_top_fallback=False, allow_word_split=True, max_size=cap_size,
                    min_split_len=min_split_len,
                )
                split_any = self._search_fitting_font_size(
                    region, text, font_path, row_spans, tmp_draw,
                    allow_top_fallback=True, allow_word_split=True, max_size=cap_size,
                    min_split_len=min_split_len,
                )
                split_size = split_centered if (
                    split_centered is not None
                    and (split_any is None or (split_centered >= 8 and split_centered >= int(split_any * center_ratio)))
                ) else (split_any or whole_size)
                # Only hyphenate words when it meaningfully rescues readability (not to squeeze 2-3px onto already large text)
                min_gain = 2 if whole_size <= 11 else (3 if whole_size < 18 else 4)
                if split_size >= whole_size + min_gain and split_size >= int(round(whole_size * 1.18)):
                    region._allow_word_split = True
                    return split_size
        return whole_size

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
        stroke_width: int = 1,
    ) -> None:
        if stroke_width > 1:
            if not any(ord(c) > 126 or self._is_emoji(c) for c in line):
                draw.text(
                    (x, y), line, font=primary_font, fill=color, stroke_width=stroke_width, stroke_fill=outline_color
                )
                return

            current_x = x
            for char in line:
                font = emoji_font if self._needs_emoji_font(char, primary_font) else primary_font
                draw.text(
                    (current_x, y),
                    char,
                    font=font,
                    fill=color,
                    stroke_width=stroke_width,
                    stroke_fill=outline_color,
                )
                current_x += int(draw.textlength(char, font=font))
            return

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
        stroke_width: int = 1,
        box_border: bool = False,
        box_bg_color: tuple = (255, 255, 255),
        img_size: Optional[tuple] = None,
        font_path: Optional[str] = None,
        box_x_bounds: Optional[tuple] = None,
        box_y_bounds: Optional[tuple] = None,
        allow_row_spans_rebuild: bool = True,
        base_image: Optional[Image.Image] = None,
        other_regions: Optional[List[BubbleRegion]] = None,
    ) -> None:
        font_size = font.size if hasattr(font, "size") else 12
        emoji_font = self._load_emoji_font(font_size)
        if row_spans is None and allow_row_spans_rebuild:
            row_spans = self._build_bubble_row_spans(region)

        allow_split = bool(getattr(region, "_allow_word_split", False))
        min_split_len = int(getattr(region, "_min_split_len", 10))
        fits, placements = self._layout_text_in_region(
            region, text, font, emoji_font, draw, row_spans=row_spans, force_all=False,
            allow_word_split=allow_split, min_split_len=min_split_len,
        )
        if not fits and font_size > 6:
            # Step down font size cleanly inside row_spans BEFORE ever allowing force_all overflow
            # so words NEVER creep across a connected-bubble seam or outline.
            for try_sz in range(font_size - 1, 5, -1):
                try_font = self._load_font(font_path, try_sz)
                try_emoji = self._load_emoji_font(try_sz)
                f_try, p_try = self._layout_text_in_region(
                    region,
                    text,
                    try_font,
                    try_emoji,
                    draw,
                    row_spans=row_spans,
                    force_all=False,
                    allow_top_fallback=True,
                    allow_word_split=True,
                    min_split_len=min_split_len,
                )
                if f_try and p_try:
                    font = try_font
                    font_size = try_sz
                    emoji_font = try_emoji
                    fits, placements = True, p_try
                    break
        if not fits:
            # Last-ditch safeguard: keep every word, staying strictly inside row_spans envelope if present
            fits_fallback, placements_fallback = self._layout_text_in_region(
                region, text, font, emoji_font, draw, row_spans=row_spans, force_all=True,
                allow_word_split=True, min_split_len=min_split_len,
            )
            if placements_fallback:
                placements = placements_fallback
            else:
                _, placements = self._layout_text_in_region(
                    region, text, font, emoji_font, draw, row_spans=None, force_all=True,
                    allow_word_split=True, min_split_len=min_split_len,
                )

        # Strictly clamp each line inside its own row_spans bounds (BOTH horizontally AND vertically)
        # so no line creeps into a neighbor bubble or across a panel border.
        if row_spans is not None and placements:
            rs_bx = row_spans["base_x"]
            rs_by = row_spans["base_y"]
            rs_rows = row_spans["rows"]
            rs_top = row_spans["top"]
            rs_bot = row_spans["bottom"]
            abs_top = rs_by + rs_top
            abs_bot = rs_by + rs_bot
            lh = max(font_size + 2, int(round(font_size * 1.12)))
            # Shift entire block vertically if any line escaped above abs_top or below abs_bot
            min_y = min(py for _, _, py in placements)
            max_y = max(py + lh for _, _, py in placements)
            shift_y = 0
            if max_y > abs_bot:
                shift_y -= (max_y - abs_bot)
            if min_y + shift_y < abs_top:
                shift_y += (abs_top - (min_y + shift_y))
            if shift_y != 0:
                placements = [(line, lx, ly + shift_y) for line, lx, ly in placements]
            clamped_rs = []
            for line, lx, ly in placements:
                ly = max(abs_top, min(ly, max(abs_top, abs_bot - lh)))
                lw = int(self._get_mixed_textlength(line, font, emoji_font, draw))
                r0 = max(rs_top, min(rs_bot - 1, ly - rs_by))
                r1 = max(r0 + 1, min(rs_bot, r0 + lh))
                valid_r = [rs_rows[r] for r in range(r0, r1) if r < len(rs_rows) and rs_rows[r] is not None]
                if valid_r:
                    span_lx = rs_bx + max(s[0] for s in valid_r)
                    span_rx = rs_bx + min(s[1] for s in valid_r)
                    if span_rx - span_lx >= lw:
                        lx = max(span_lx, min(lx, span_rx - lw))
                    else:
                        lx = span_lx + ((span_rx - span_lx) - lw) // 2
                clamped_rs.append((line, lx, ly))
            placements = clamped_rs

        if img_size is not None and placements:
            img_w, img_h = img_size
            clamped = []
            for line, lx, ly in placements:
                lw = int(self._get_mixed_textlength(line, font, emoji_font, draw))
                lx = max(6, min(lx, max(6, img_w - lw - 6)))
                ly = max(4, min(ly, max(4, img_h - font_size - 6)))
                clamped.append((line, lx, ly))
            placements = clamped

        if box_border and placements:
            line_h = max(font_size + 2, int(round(font_size * 1.12)))
            min_tx = min(px for _, px, _ in placements)
            min_ty = min(py for _, _, py in placements)
            max_tx = max(px + int(self._get_mixed_textlength(line, font, emoji_font, draw)) for line, px, _ in placements)
            max_ty = max(py + line_h for _, _, py in placements)

            cleaned_info = getattr(region, "_box_border_cleaned", None)
            use_rect = getattr(region, "_box_border_shape", None) == "rect" or (
                getattr(region, "_box_border_shape", None) is None
                and self._should_use_rect_box_border(region.w, region.h)
            )
            if use_rect:
                if cleaned_info is not None:
                    cx1, cy1, cx2, cy2, fill_tuple = cleaned_info
                else:
                    cx1, cy1, cx2, cy2 = region.x - 4, region.y - 4, region.x + region.w + 4, region.y + region.h + 4
                    fill_tuple = box_bg_color
                pad_bx = max(6, int(round(font_size * 0.30)))
                pad_by = max(5, int(round(font_size * 0.25)))
                bx1 = min(cx1, min_tx - pad_bx)
                by1 = min(cy1, min_ty - pad_by)
                bx2 = max(cx2, max_tx + pad_bx)
                by2 = max(cy2, max_ty + pad_by)
            else:
                if cleaned_info is not None:
                    cx1, cy1, cx2, cy2, fill_tuple = cleaned_info
                else:
                    cx1, cy1, cx2, cy2 = self._compute_box_border_oval_bbox(
                        region.x - 4, region.y - 4, region.x + region.w + 4, region.y + region.h + 4, img_size
                    )
                    fill_tuple = box_bg_color
                tx1, ty1, tx2, ty2 = self._compute_box_border_oval_bbox(
                    min_tx - 6, min_ty - 4, max_tx + 6, max_ty + 4, img_size
                )
                bx1 = min(cx1, tx1)
                by1 = min(cy1, ty1)
                bx2 = max(cx2, tx2)
                by2 = max(cy2, ty2)
            if box_x_bounds is not None:
                lim_lx, lim_rx = box_x_bounds
                if lim_lx is not None:
                    bx1 = max(bx1, lim_lx)
                if lim_rx is not None:
                    bx2 = min(bx2, lim_rx)
                bx2 = max(bx1 + 2, bx2)
            if box_y_bounds is not None:
                lim_ty, lim_by = box_y_bounds
                if lim_ty is not None:
                    by1 = max(by1, lim_ty)
                if lim_by is not None:
                    by2 = min(by2, lim_by)
                by2 = max(by1 + 2, by2)
            if img_size is not None:
                img_w, img_h = img_size
                bx1 = max(2, bx1)
                by1 = max(2, by1)
                bx2 = min(img_w - 3, bx2)
                by2 = min(img_h - 3, by2)
            bw_box = max(1, bx2 - bx1)
            bh_box = max(1, by2 - by1)
            # Authentic comic speech-bubble border: sleek oval for normal bubbles, rounded rect for long/tall banners.
            border_w = max(3, min(6, int(round(min(bw_box, bh_box) * 0.035))))
            fill_hex = f"#{fill_tuple[0]:02X}{fill_tuple[1]:02X}{fill_tuple[2]:02X}"
            border_hex = "#FFFFFF" if self._is_dark_background(fill_tuple) else "#0F0F0F"
            if use_rect:
                bubble_radius = self._box_border_rect_radius(bw_box, bh_box)
                draw.rounded_rectangle(
                    [bx1, by1, bx2, by2],
                    radius=bubble_radius,
                    fill=fill_hex,
                    outline=border_hex,
                    width=border_w,
                )
            else:
                draw.ellipse(
                    [bx1, by1, bx2, by2],
                    fill=fill_hex,
                    outline=border_hex,
                    width=border_w,
                )
            # Re-center text block inside the final drawn shape (keeps edge-clamped shapes balanced).
            dx_c = int(round(((bx1 + bx2) - (min_tx + max_tx)) * 0.5))
            dy_c = int(round(((by1 + by2) - (min_ty + max_ty)) * 0.5))
            if dx_c or dy_c:
                placements = [(line, px + dx_c, py + dy_c) for line, px, py in placements]
            # If neighbor clamping shrank the box tighter than the text, step down font once so text stays inside.
            if (max_tx - min_tx) > max(1, (bx2 - bx1) - 8) or (max_ty - min_ty) > max(1, (by2 - by1) - 8):
                avail_w = max(8, (bx2 - bx1) - 8)
                avail_h = max(8, (by2 - by1) - 8)
                sub_reg = BubbleRegion(
                    bx1 + 4, by1 + 4, avail_w, avail_h, region.source_text, translated_text=text
                )
                for try_sz in range(font_size - 1, 5, -1):
                    tf = self._load_font(font_path, try_sz)
                    te = self._load_emoji_font(try_sz)
                    f_ok, p_ok = self._layout_text_in_region(
                        sub_reg, text, tf, te, draw, row_spans=None, force_all=False,
                        allow_top_fallback=True, allow_word_split=True, min_split_len=min_split_len,
                    )
                    if f_ok and p_ok:
                        font, font_size, emoji_font, placements = tf, try_sz, te, p_ok
                        break
            outline_color = fill_hex
            stroke_width = 1

        if outline_color is None:
            outline_color = "#000000" if color.upper() in ("#FFFFFF", "#FFF", "WHITE") else "#FFFFFF"

        # Slightly tilt rendered text to match genuinely slanted speech bubbles (p36),
        # only when every rotated pixel stays strictly inside the bubble polygon.
        if (
            not box_border
            and base_image is not None
            and placements
            and getattr(region, "bubble_id", -1) != -1
            and region.mask_pts is not None
        ):
            tilt_deg = self._compute_bubble_tilt_deg(region, row_spans=row_spans, other_regions=other_regions)
            if abs(tilt_deg) >= 5.0:
                try:
                    import cv2

                    lh_t = max(font_size + 2, int(round(font_size * 1.12)))
                    min_x_t = min(px for _, px, _ in placements) - 6
                    min_y_t = min(py for _, _, py in placements) - 6
                    max_x_t = max(
                        px + int(self._get_mixed_textlength(line, font, emoji_font, draw)) for line, px, _ in placements
                    ) + 6
                    max_y_t = max(py + lh_t for _, _, py in placements) + 6
                    tw_o = max(4, max_x_t - min_x_t)
                    th_o = max(4, max_y_t - min_y_t)
                    ov = Image.new("RGBA", (tw_o, th_o), (0, 0, 0, 0))
                    od = ImageDraw.Draw(ov)
                    for line, lx, ly in placements:
                        self._draw_mixed_line(
                            od, lx - min_x_t, ly - min_y_t, line, font, emoji_font, color, outline_color,
                            stroke_width=stroke_width,
                        )
                    img_w, img_h = base_image.size
                    poly_m = np.zeros((img_h, img_w), dtype=np.uint8)
                    pts_p = np.asarray(region.mask_pts, dtype=np.int32).reshape(-1, 2)
                    cv2.fillPoly(poly_m, [pts_p], 255)
                    poly_er = cv2.erode(poly_m, np.ones((5, 5), np.uint8))
                    if not np.any(poly_er):
                        poly_er = poly_m
                    tcx = (min_x_t + max_x_t) * 0.5
                    tcy = (min_y_t + max_y_t) * 0.5
                    for scale in (1.0, 0.70, 0.45):
                        ang_try = tilt_deg * scale
                        rot = ov.rotate(ang_try, expand=True, resample=Image.BICUBIC)
                        rx = int(round(tcx - rot.width * 0.5))
                        ry = int(round(tcy - rot.height * 0.5))
                        if rx < 0 or ry < 0 or rx + rot.width > img_w or ry + rot.height > img_h:
                            continue
                        rot_a = np.asarray(rot)[:, :, 3] > 80
                        if not np.any(rot_a):
                            continue
                        if np.all(poly_er[ry : ry + rot.height, rx : rx + rot.width][rot_a] > 0):
                            base_image.paste(rot, (rx, ry), rot)
                            return
                except Exception:
                    pass

        for line, x, y in placements:
            self._draw_mixed_line(
                draw, x, y, line, font, emoji_font, color, outline_color, stroke_width=stroke_width
            )
