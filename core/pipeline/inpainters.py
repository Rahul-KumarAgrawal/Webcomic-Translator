"""Modular inpainting engines (LaMa, AOT, Ogkalu Dynamic LaMa, PanelCleaner, Solid)."""

import logging
import threading
from typing import List, Optional

import numpy as np
from PIL import Image

from core.model_paths import inpaint_path
from core.pipeline.types import (
    BubbleRegion,
    close_clipped_edge_bays,
    erode_roi_mask,
    filter_similar_seed_labels,
    mask_covers_box,
)

logger = logging.getLogger("core.inpainter")


class InpaintMixin:
    """Inpainting dispatch and region cleaning helpers for Inpainter."""

    def _resolve_mask_shrink_px(self, width: int, height: int, min_auto: int = 3, max_auto: int = 6) -> int:
        """Return configurable mask shrink pixels (or automatic edge inset when set to 0)."""
        try:
            cfg_shrink = int(self.cfg.get("mask_shrink_px", 0) or 0)
        except (TypeError, ValueError):
            cfg_shrink = 0
        if cfg_shrink > 0:
            return max(1, min(12, cfg_shrink))
        return max(min_auto, min(max_auto, int(min(max(1, width), max(1, height)) * 0.025)))

    def _resolve_solid_bg_thresh(self, bg_color, offwhite_pad: int = 22) -> int:
        """Return color-distance tolerance around *bg_color* for solid bubble interiors."""
        try:
            raw_thresh = int(self.cfg.get("solid_bg_threshold", 22) or 22)
        except (TypeError, ValueError):
            raw_thresh = 22
        base = max(16, min(100, raw_thresh))
        return base if float(np.mean(bg_color)) >= 220.0 else min(115, base + offwhite_pad)

    @staticmethod
    def _measure_raw_ink_tilt_deg(img_np: np.ndarray, region: BubbleRegion) -> float:
        """
        Measure the true slant of the original Japanese text strokes (PIL CCW degrees,
        positive = top leans left / bottom right) BEFORE inpainting erases them, using
        vertical column-projection variance maximization (independent of bubble shape).
        """
        if getattr(region, "bubble_id", -1) == -1 or getattr(region, "rotated_box", None):
            return 0.0
        txt = (getattr(region, "source_text", "") or "").strip()
        if txt and len(txt) < 3:
            return 0.0
        try:
            import cv2

            ih, iw = img_np.shape[:2]
            x1, y1 = max(0, int(region.x)), max(0, int(region.y))
            x2, y2 = min(iw, int(region.x + region.w)), min(ih, int(region.y + region.h))
            cw, ch = x2 - x1, y2 - y1
            if cw < 16 or ch < 70 or (ch < 90 and ch < cw * 1.35):
                return 0.0
            crop = img_np[y1:y2, x1:x2]
            gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.ndim == 3 else crop
            roi = np.ones(gray.shape, dtype=bool)
            if region.mask_pts is not None and len(region.mask_pts) >= 3:
                mp = np.zeros(gray.shape, dtype=np.uint8)
                pts = np.asarray(region.mask_pts, dtype=np.int32).reshape(-1, 2) - np.array([x1, y1], dtype=np.int32)
                cv2.fillPoly(mp, [pts], 255)
                mp_er = cv2.erode(mp, np.ones((7, 7), np.uint8))
                if np.any(mp_er):
                    roi = mp_er > 0
            bg = float(np.median(gray[roi]))
            ink = ((bg - gray.astype(np.float32) > 45.0) if bg >= 128.0 else (gray.astype(np.float32) - bg > 45.0)) & roi
            u8 = ink.astype(np.uint8)
            if int(np.sum(u8)) < 80:
                return 0.0
            sc = min(1.0, 160.0 / max(ch, cw))
            small = cv2.resize(u8, (max(16, int(cw * sc)), max(16, int(ch * sc))), interpolation=cv2.INTER_AREA)
            small = (small > 0.15).astype(np.float32)
            pad = int(max(small.shape) * 0.4)
            padded = np.pad(small, pad, mode="constant")
            ph, pw = padded.shape
            center = (pw * 0.5, ph * 0.5)
            best_ang, best_score, s0 = 0.0, -1.0, 1e-6
            for deg in range(-28, 29):
                M = cv2.getRotationMatrix2D(center, float(-deg), 1.0)
                rot = cv2.warpAffine(padded, M, (pw, ph), flags=cv2.INTER_NEAREST)
                var_c = float(np.var(rot.sum(axis=0)))
                if deg == 0:
                    s0 = max(1e-6, var_c)
                if var_c > best_score:
                    best_score = var_c
                    best_ang = float(deg)
            if abs(best_ang) < 6.0 or (best_score / s0) < 1.25:
                return 0.0
            return round(max(-20.0, min(20.0, best_ang)), 2)
        except Exception:
            return 0.0

    def inpaint(self, image: Image.Image, regions: List[BubbleRegion]) -> Image.Image:
        """Remove original text from bubble regions and return a clean PIL Image."""
        if regions and any(
            getattr(r, "bubble_id", -1) != -1
            and getattr(r, "text_tilt_deg", None) is None
            and not getattr(r, "rotated_box", None)
            and not getattr(r, "skip_inpaint", False)
            for r in regions
        ):
            raw_np = np.asarray(image.convert("RGB"))
            for r in regions:
                if (
                    getattr(r, "bubble_id", -1) != -1
                    and getattr(r, "text_tilt_deg", None) is None
                    and not getattr(r, "rotated_box", None)
                    and not getattr(r, "skip_inpaint", False)
                ):
                    r.text_tilt_deg = self._measure_raw_ink_tilt_deg(raw_np, r)
        engine = self.cfg.get("inpaint_engine", "lama").lower()

        if engine == "aot":
            return self._run_aot_inpaint(image, regions)
        elif engine == "ogkalu":
            return self._run_ogkalu_inpaint(image, regions)
        elif engine == "panelcleaner":
            return self._run_panelcleaner_inpaint(image, regions)
        elif engine == "solid":
            return self._run_solid_inpaint(image, regions)

        return self._run_mit_inpaint(image, regions)

    def _run_solid_inpaint(
        self,
        image: Image.Image,
        regions: List[BubbleRegion],
        use_segmentation: bool = False,
        global_mask=None,
    ) -> Image.Image:
        """Fast vectorized solid-fill inpainting, with optional floating SFX stroke/LaMa modes."""
        if not regions:
            return image.copy()
        img_np = np.array(image).copy()
        floating_style = str(self.cfg.get("floating_text_style", "default") or "default").strip().lower()
        use_text_seg = str(self.cfg.get("text_mask_engine", "default") or "default").strip().lower() == "manga_text_seg_2025"

        # When Manga-Text-Seg-2025 is enabled on Solid Fill, ONLY run the neural model on regions that
        # actually need it: (1) free-floating text over artwork (non-box_border), or (2) solid bubbles
        # that still have any leftover high-contrast pixels after fast solid fill.
        # This keeps Solid Fill near-instant while preserving exact pixel-mask cleanup where needed.
        if floating_style in ("opencv_outline", "lama_outline", "aot_outline") or (use_text_seg and floating_style == "default"):
            sfx_regions = []
            bubble_regions = []
            for r in regions:
                if getattr(r, "skip_inpaint", False):
                    continue
                self._strip_partial_mask(img_np, r)
                if getattr(r, "bubble_id", -1) == -1 and r.mask_pts is None:
                    sfx_regions.append(r)
                else:
                    bubble_regions.append(r)
                    others = [o for o in regions if o is not r]
                    self._clean_region_np(
                        img_np, r, use_segmentation=use_segmentation, global_mask=global_mask, other_regions=others
                    )
            if use_text_seg and bubble_regions:
                dirty_bubbles = self._find_dirty_solid_bubbles(img_np, image, bubble_regions)
                if dirty_bubbles:
                    b_seg = self._generate_manga_text_seg_mask(image, dirty_bubbles, threshold=0.36, dilate_px=7)
                    if b_seg is not None:
                        self._erase_residual_seg_mask_in_bubbles(img_np, image, dirty_bubbles, b_seg, regions)
            if sfx_regions:
                ai_engine = "lama" if floating_style == "lama_outline" else ("aot" if floating_style == "aot_outline" else "none")
                res_img = self._apply_floating_stroke_clean(
                    Image.fromarray(img_np), sfx_regions, ai_engine=ai_engine, all_regions=regions
                )
                return res_img
            return Image.fromarray(img_np)

        for r in regions:
            if getattr(r, "skip_inpaint", False):
                continue
            others = [o for o in regions if o is not r]
            self._clean_region_np(
                img_np, r, use_segmentation=use_segmentation, global_mask=global_mask, other_regions=others
            )
        if use_text_seg:
            bubble_regs = [
                r for r in regions
                if not getattr(r, "skip_inpaint", False) and (r.mask_pts is not None or getattr(r, "bubble_id", -1) != -1)
            ]
            if bubble_regs:
                dirty_bubbles = self._find_dirty_solid_bubbles(img_np, image, bubble_regs)
                if dirty_bubbles:
                    b_seg = self._generate_manga_text_seg_mask(image, dirty_bubbles, threshold=0.36, dilate_px=7)
                    if b_seg is not None:
                        self._erase_residual_seg_mask_in_bubbles(img_np, image, dirty_bubbles, b_seg, regions)
        return Image.fromarray(img_np)

    def _find_dirty_solid_bubbles(
        self, img_np: np.ndarray, orig_image: Image.Image, bubble_regions: List[BubbleRegion]
    ) -> List[BubbleRegion]:
        """Fast CPU check: return only bubbles with genuine isolated leftover ink strokes after solid fill."""
        import cv2

        img_h, img_w = img_np.shape[:2]
        dirty = []
        for r in bubble_regions:
            if getattr(r, "skip_inpaint", False):
                continue
            rx1, ry1 = max(0, int(r.x)), max(0, int(r.y))
            rx2, ry2 = min(img_w, int(r.x + r.w)), min(img_h, int(r.y + r.h))
            rw, rh = rx2 - rx1, ry2 - ry1
            if rw < 14 or rh < 14:
                continue
            bg_color = self._sample_bg_color_np(img_np, r)
            patch = img_np[ry1:ry2, rx1:rx2]
            diff = np.max(np.abs(patch.astype(np.int16) - np.array(bg_color, dtype=np.int16)), axis=2)
            # Restrict check strictly INSIDE the eroded bubble polygon (never borders/spiky tips/shading!)
            if r.mask_pts is not None and len(r.mask_pts) >= 3:
                pts = np.asarray(r.mask_pts, dtype=np.int32).reshape(-1, 2) - np.array([rx1, ry1], dtype=np.int32)
                pm = np.zeros((rh, rw), dtype=np.uint8)
                cv2.fillPoly(pm, [pts], 255)
                inner = cv2.erode(pm, np.ones((9, 9), np.uint8)) > 0
            else:
                inner = np.zeros((rh, rw), dtype=bool)
                inner[4:-4, 4:-4] = True
            if not np.any(inner):
                continue
            strong_ink = ((diff > 48) & inner).astype(np.uint8)
            if int(np.sum(strong_ink)) < 45:
                continue
            # Ignore continuous outer outlines / spike tips connected to the rim
            n_c, lbl_c, stats_c, _ = cv2.connectedComponentsWithStats(strong_ink, connectivity=8)
            rim = np.zeros_like(strong_ink, dtype=bool)
            rim[:2, :] = rim[-2:, :] = rim[:, :2] = rim[:, -2:] = True
            rim_ids = {int(l) for l in np.unique(lbl_c[rim]) if l > 0}
            iso_px = sum(
                int(stats_c[li, cv2.CC_STAT_AREA])
                for li in range(1, n_c)
                if li not in rim_ids and int(stats_c[li, cv2.CC_STAT_AREA]) >= 8
            )
            if iso_px >= 45:
                dirty.append(r)
        return dirty

    @staticmethod
    def _zero_ignored_neighbors_mask(
        mask: np.ndarray,
        base_x: int,
        base_y: int,
        active_region: BubbleRegion,
        other_regions: Optional[List[BubbleRegion]],
        pad: int = 2,
    ) -> None:
        """Zero out overlapping skip_inpaint neighbor boxes in *mask* without carving out *active_region.bbox*."""
        if not other_regions:
            return
        mh, mw = mask.shape[:2]
        bx2, by2 = base_x + mw, base_y + mh
        ax1 = max(0, int(active_region.x) - base_x)
        ay1 = max(0, int(active_region.y) - base_y)
        ax2 = min(mw, int(active_region.x + active_region.w) - base_x)
        ay2 = min(mh, int(active_region.y + active_region.h) - base_y)
        saved_active = mask[ay1:ay2, ax1:ax2].copy() if (ax2 > ax1 and ay2 > ay1) else None
        changed = False
        for oth in other_regions:
            if oth is active_region or not getattr(oth, "skip_inpaint", False):
                continue
            ox1, oy1, ox2, oy2 = oth.bbox
            if ox1 >= bx2 or ox2 <= base_x or oy1 >= by2 or oy2 <= base_y:
                continue
            lx1 = max(0, ox1 - base_x - pad)
            ly1 = max(0, oy1 - base_y - pad)
            lx2 = min(mw, ox2 - base_x + pad)
            ly2 = min(mh, oy2 - base_y + pad)
            if lx2 > lx1 and ly2 > ly1:
                mask[ly1:ly2, lx1:lx2] = 0
                changed = True
        if changed and saved_active is not None:
            mask[ay1:ay2, ax1:ax2] = saved_active

    def _erase_residual_seg_mask_in_bubbles(
        self,
        img_np: np.ndarray,
        orig_image: Image.Image,
        bubble_regions: List[BubbleRegion],
        seg_mask: np.ndarray,
        all_regions: List[BubbleRegion],
    ) -> None:
        """Erase any remaining pixel-exact text strokes inside solid bubbles using *seg_mask*."""
        import cv2

        img_h, img_w = img_np.shape[:2]
        orig_np = np.asarray(orig_image if orig_image.mode == "RGB" else orig_image.convert("RGB"))
        for r in bubble_regions:
            if getattr(r, "skip_inpaint", False):
                continue
            rx1 = max(0, int(r.x))
            ry1 = max(0, int(r.y))
            rx2 = min(img_w, int(r.x + r.w))
            ry2 = min(img_h, int(r.y + r.h))
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            sm = seg_mask[ry1:ry2, rx1:rx2].copy()
            if not np.any(sm > 0):
                continue
            # Never erase inside a skip_inpaint neighbor (while protecting r's own active text box)
            self._zero_ignored_neighbors_mask(sm, rx1, ry1, r, all_regions, pad=0)
            if not np.any(sm > 0):
                continue
            bg_color = self._sample_bg_color_np(img_np, r)
            # Only fill strokes that are genuinely dark/contrasting leftovers compared to bg_color
            patch_now = img_np[ry1:ry2, rx1:rx2]
            diff = np.max(np.abs(patch_now.astype(np.int16) - np.array(bg_color, dtype=np.int16)), axis=2)
            # Protect dark outer bubble borders that touch exterior of r.bbox
            if r.mask_pts is not None and len(r.mask_pts) >= 3:
                pts = np.asarray(r.mask_pts, dtype=np.int32).reshape(-1, 2) - np.array([rx1, ry1], dtype=np.int32)
                pm = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
                cv2.fillPoly(pm, [pts], 255)
                pm_er = cv2.erode(pm, np.ones((5, 5), np.uint8))
                if np.any(pm_er > 0):
                    sm = cv2.bitwise_and(sm, pm_er)
            else:
                orig_gray = cv2.cvtColor(orig_np[ry1:ry2, rx1:rx2], cv2.COLOR_RGB2GRAY)
                if float(np.median(orig_gray)) >= 190.0:
                    dark_ol = (orig_gray < 90).astype(np.uint8)
                    n_ol, lbl_ol = cv2.connectedComponents(dark_ol, connectivity=8)
                    if n_ol > 1:
                        rim = np.zeros_like(dark_ol, dtype=bool)
                        rim[:2, :] = rim[-2:, :] = rim[:, :2] = rim[:, -2:] = True
                        ext_ids = [int(l) for l in np.unique(lbl_ol[rim]) if l > 0]
                        if ext_ids:
                            sm[np.isin(lbl_ol, ext_ids)] = 0
            target = (sm > 0) & (diff > 20)
            if np.any(target):
                patch_now[target] = bg_color

    @staticmethod
    def _mask_covers_region(
        mask_pts,
        region: BubbleRegion,
        min_span: float = 0.78,
        min_edge_frac: float = 0.25,
    ) -> bool:
        """Return True only when *mask_pts* spans enough of *region.bbox* to cover all text lines."""
        if region.w <= 0 or region.h <= 0:
            return False
        x1, y1, x2, y2 = region.bbox
        return mask_covers_box(mask_pts, x1, y1, x2, y2, min_span=min_span, min_edge_frac=min_edge_frac)

    @staticmethod
    def _is_clean_uniform_bubble_mask(img_np: np.ndarray, mask_pts) -> bool:
        """Return True when *mask_pts* encloses a clean uniform light or dark bubble interior."""
        import cv2

        if mask_pts is None or len(mask_pts) < 3:
            return False
        img_h, img_w = img_np.shape[:2]
        pts = np.asarray(mask_pts, dtype=np.int32).reshape(-1, 2)
        px1 = max(0, int(pts[:, 0].min()))
        py1 = max(0, int(pts[:, 1].min()))
        px2 = min(img_w, int(pts[:, 0].max()) + 1)
        py2 = min(img_h, int(pts[:, 1].max()) + 1)
        if px2 - px1 < 8 or py2 - py1 < 8:
            return False
        m = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        cv2.fillPoly(m, [pts - np.array([px1, py1], dtype=np.int32)], 255)
        er = cv2.erode(m, np.ones((5, 5), np.uint8))
        if np.max(er) == 0:
            er = m
        in_px = img_np[py1:py2, px1:px2][er > 0]
        if len(in_px) < 20:
            return False
        luma = np.mean(in_px, axis=1)
        med_all = float(np.median(luma))
        if med_all >= 150.0:
            non_ink = in_px[luma > 100]
            if len(non_ink) < 20:
                return False
            bg = np.median(non_ink, axis=0)
            if float(np.mean(bg)) < 195.0 or float(np.max(bg) - np.min(bg)) > 22.0:
                return False
        elif med_all <= 75.0:
            non_ink = in_px[luma < 140]
            if len(non_ink) < 20:
                return False
            bg = np.median(non_ink, axis=0)
            if float(np.mean(bg)) > 55.0 or float(np.max(bg) - np.min(bg)) > 22.0:
                return False
        else:
            return False
        ni_dist = np.max(np.abs(non_ink.astype(np.int16) - bg.astype(np.int16)), axis=1)
        return float(np.mean(ni_dist > 28)) <= 0.12

    @staticmethod
    def _is_jagged_mask(mask_pts) -> bool:
        """Return True when polygon circularity is low (<0.30), typical of spiky bubbles or false artwork."""
        import cv2

        if mask_pts is None or len(mask_pts) < 3:
            return False
        pts = np.asarray(mask_pts, dtype=np.int32).reshape(-1, 2)
        if len(pts) < 3:
            return False
        area = abs(cv2.contourArea(pts))
        perim = max(1.0, cv2.arcLength(pts, True))
        return (4.0 * np.pi * area) / (perim * perim) < 0.30

    @staticmethod
    def _is_fake_artwork_mask(img_np: np.ndarray, mask_pts) -> bool:
        """Return True when a jagged (<0.30 circularity) mask encloses non-uniform colored artwork without bubble tint."""
        import cv2

        if not InpaintMixin._is_jagged_mask(mask_pts):
            return False
        img_h, img_w = img_np.shape[:2]
        pts = np.asarray(mask_pts, dtype=np.int32).reshape(-1, 2)
        px1 = max(0, int(pts[:, 0].min()))
        py1 = max(0, int(pts[:, 1].min()))
        px2 = min(img_w, int(pts[:, 0].max()) + 1)
        py2 = min(img_h, int(pts[:, 1].max()) + 1)
        if px2 - px1 < 8 or py2 - py1 < 8:
            return False
        pad = 4
        ox1, oy1 = max(0, px1 - pad), max(0, py1 - pad)
        ox2, oy2 = min(img_w, px2 + pad), min(img_h, py2 + pad)
        m = np.zeros((oy2 - oy1, ox2 - ox1), dtype=np.uint8)
        cv2.fillPoly(m, [pts - np.array([ox1, oy1], dtype=np.int32)], 255)
        er = cv2.erode(m, np.ones((7, 7), np.uint8))
        if np.max(er) == 0:
            er = m
        patch_o = img_np[oy1:oy2, ox1:ox2]
        in_px = patch_o[er > 0]
        if len(in_px) < 20:
            return False
        bg = np.median(in_px, axis=0)
        luma = np.mean(in_px, axis=1)
        non_ink = in_px[luma > 100] if float(np.mean(bg)) > 120.0 else in_px[luma < 150]
        if len(non_ink) < 20:
            return False
        # Reject giant jagged masks (>= 8% of page) filled with substantial mid-gray artwork shading
        # (e.g. YOLO11m-seg grabbing an entire open white manga panel + chest/background shading),
        # and narrower very-jagged masks (>= 5% of page, circularity < 0.20) dominated by gray shading
        # (e.g. grabbing speedlines/panel background around tall floating text).
        area_pts = float(cv2.contourArea(pts))
        page_frac = area_pts / float(max(1, img_h * img_w))
        mid_gray_frac = float(np.mean((luma >= 120.0) & (luma <= 220.0)))
        if page_frac >= 0.08 and mid_gray_frac >= 0.12:
            return True
        perim_pts = float(cv2.arcLength(pts, True))
        circ_pts = (4.0 * float(np.pi) * area_pts) / (perim_pts * perim_pts) if perim_pts > 0.0 else 0.0
        if page_frac >= 0.05 and circ_pts < 0.20 and mid_gray_frac >= 0.28:
            return True

        # Preserve real monochrome spiky starburst bubbles (pure white/cream interior + crisp dark spikes):
        # anti-aliased gray spike tips must NOT trigger a false "fake artwork" rejection.
        if float(np.mean(bg)) >= 210.0:
            pure_white_frac = float(np.mean(np.min(in_px, axis=1) >= 225))
            dark_spike_frac = float(np.mean(luma <= 85))
            sat_vals = np.max(non_ink, axis=1) - np.min(non_ink, axis=1)
            if pure_white_frac >= 0.45 and dark_spike_frac >= 0.04 and float(np.percentile(sat_vals, 85)) <= 22.0:
                return False
        ni_dist = np.max(np.abs(non_ink.astype(np.int16) - bg.astype(np.int16)), axis=1)
        frac_nonuniform = float(np.mean(ni_dist > 28))
        if frac_nonuniform <= 0.22:
            return False

        # Real spiky translucent bubbles (e.g. white/tinted overlay on skin/wall) differ visibly
        # in lightness or color from the immediate exterior ring outside the polygon outline.
        out_ring = cv2.dilate(m, np.ones((11, 11), np.uint8)) - cv2.dilate(m, np.ones((3, 3), np.uint8))
        out_px = patch_o[out_ring > 0]
        if len(out_px) >= 20:
            in_med = np.median(non_ink, axis=0)
            out_med = np.median(out_px, axis=0)
            luma_lift = float(np.mean(in_med) - np.mean(out_med))
            rgb_diff = float(np.max(np.abs(in_med.astype(np.int16) - out_med.astype(np.int16))))
            in_sat = float(np.max(in_med) - np.min(in_med))
            if luma_lift >= 10.0 or (
                rgb_diff >= 16.0 and frac_nonuniform <= 0.42 and (luma_lift >= -8.0 or in_sat >= 24.0)
            ):
                return False
        return True

    def _strip_partial_mask(self, img_np: np.ndarray, region: BubbleRegion) -> None:
        """Clear partial, fake-artwork, or maskless mixed-artwork bubble claims."""
        img_h, img_w = img_np.shape[:2]
        x1, y1 = max(0, region.x), max(0, region.y)
        x2, y2 = min(img_w, region.x + region.w), min(img_h, region.y + region.h)

        if region.mask_pts is None:
            if getattr(region, "bubble_id", -1) == -1 and not getattr(region, "is_bubble_text", False):
                return
            if x2 > x1 and y2 > y1:
                patch_np = img_np[y1:y2, x1:x2]
                edge_bg = self._sample_bg_color_np(img_np, region)
                if self._is_floating_patch_uniform(patch_np, img_np, region, edge_bg):
                    return
                _, cmask = self._extract_constrained_bubble_fill(patch_np, img_np, region)
                if cmask is not None:
                    return
            region.bubble_id = -1
            region.is_bubble_text = False
            return

        is_fake = self._is_fake_artwork_mask(img_np, region.mask_pts)
        is_bad = is_fake or (not self._mask_covers_region(region.mask_pts, region))
        if not is_bad:
            return
        # Keep genuine clean monochrome oval/pill/starburst bubble masks when _mask_covers_region
        # only slightly rejects tapered tips or minor bbox overshoot.
        if (
            not is_fake
            and self._mask_covers_region(region.mask_pts, region, min_span=0.60, min_edge_frac=0.10)
            and self._is_clean_uniform_bubble_mask(img_np, region.mask_pts)
        ):
            return
        is_uniform_bubble = False
        if (
            x2 > x1
            and y2 > y1
            and (getattr(region, "is_bubble_text", False) or getattr(region, "bubble_id", -1) != -1)
        ):
            edge_bg = self._sample_bg_color_np(img_np, region)
            is_uniform_bubble = self._is_floating_patch_uniform(
                img_np[y1:y2, x1:x2], img_np, region, edge_bg
            )
        region.mask_pts = None
        if is_uniform_bubble:
            region.bubble_id = max(0, getattr(region, "bubble_id", 0))
            region.is_bubble_text = True
        else:
            region.bubble_id = -1
            region.is_bubble_text = False

    def _clean_floating_regions_only(
        self,
        cached_image: Image.Image,
        orig_image: Image.Image,
        regions: List[BubbleRegion],
        include_regions: List[BubbleRegion] = None,
        all_regions: Optional[List[BubbleRegion]] = None,
    ) -> Image.Image:
        """Re-clean free-floating (or repaired) regions from *orig_image* onto *cached_image*."""
        target_ids = {id(r) for r in include_regions} if include_regions else set()
        floating_regions = [
            r
            for r in regions
            if not getattr(r, "skip_inpaint", False)
            and (
                (getattr(r, "bubble_id", -1) == -1 and getattr(r, "mask_pts", None) is None)
                or id(r) in target_ids
            )
        ]
        if not floating_regions:
            return cached_image

        ctx_regions = all_regions if all_regions is not None else regions
        floating_style = str(self.cfg.get("floating_text_style", "default") or "default").strip().lower()
        is_outline = floating_style in ("opencv_outline", "lama_outline", "aot_outline")

        if cached_image.mode != "RGB":
            cached_image = cached_image.convert("RGB")
        if orig_image.mode != "RGB":
            orig_image = orig_image.convert("RGB")
        if orig_image.size != cached_image.size:
            orig_image = orig_image.resize(cached_image.size, Image.LANCZOS)

        img_np = np.array(cached_image).copy()
        orig_np = np.array(orig_image)
        img_h, img_w = img_np.shape[:2]
        orig_h, orig_w = orig_np.shape[:2]
        for r in floating_regions:
            pad = 6 if (is_outline and getattr(r, "bubble_id", -1) == -1 and r.mask_pts is None) else 4
            x1 = max(0, r.x - pad)
            y1 = max(0, r.y - pad)
            x2 = min(img_w, orig_w, r.x + r.w + pad)
            y2 = min(img_h, orig_h, r.y + r.h + pad)
            if x2 > x1 and y2 > y1:
                # Never paste original ink back over an overlapping skip_inpaint region unless r itself owns it
                patch_dst = img_np[y1:y2, x1:x2]
                patch_src = orig_np[y1:y2, x1:x2]
                ignored_hits = [
                    o for o in ctx_regions
                    if o is not r
                    and getattr(o, "skip_inpaint", False)
                    and o.x < x2 and (o.x + o.w) > x1 and o.y < y2 and (o.y + o.h) > y1
                ]
                if not ignored_hits:
                    patch_dst[:] = patch_src
                else:
                    copy_m = np.ones((y2 - y1, x2 - x1), dtype=bool)
                    for o in ignored_hits:
                        ox1 = max(0, o.x - x1)
                        oy1 = max(0, o.y - y1)
                        ox2 = min(x2 - x1, o.x + o.w - x1)
                        oy2 = min(y2 - y1, o.y + o.h - y1)
                        if ox2 > ox1 and oy2 > oy1:
                            copy_m[oy1:oy2, ox1:ox2] = False
                    ax1, ay1 = max(0, r.x - x1), max(0, r.y - y1)
                    ax2, ay2 = min(x2 - x1, r.x + r.w - x1), min(y2 - y1, r.y + r.h - y1)
                    if ax2 > ax1 and ay2 > ay1:
                        copy_m[ay1:ay2, ax1:ax2] = True
                    patch_dst[copy_m] = patch_src[copy_m]

        if is_outline:
            ai_engine = "lama" if floating_style == "lama_outline" else ("aot" if floating_style == "aot_outline" else "none")
            sfx_list = [r for r in floating_regions if getattr(r, "bubble_id", -1) == -1 and r.mask_pts is None]
            other_list = [r for r in floating_regions if r not in sfx_list]
            for r in other_list:
                self._clean_region_np(img_np, r, other_regions=[o for o in ctx_regions if o is not r])
            if sfx_list:
                return self._apply_floating_stroke_clean(
                    Image.fromarray(img_np), sfx_list, ai_engine=ai_engine, all_regions=ctx_regions
                )
            return Image.fromarray(img_np)
        for r in floating_regions:
            self._clean_region_np(img_np, r, other_regions=[o for o in ctx_regions if o is not r])
        return Image.fromarray(img_np)

    @staticmethod
    def _is_floating_patch_uniform(
        patch_np: np.ndarray, full_img_np: np.ndarray, region: BubbleRegion, edge_bg: tuple
    ) -> bool:
        """Return True when floating text sits on a plain uniform single-color background."""
        ph, pw = patch_np.shape[:2]
        if ph < 8 or pw < 8:
            return True
        b = min(2, ph // 2, pw // 2)
        border_mask = np.zeros((ph, pw), dtype=bool)
        border_mask[:b, :] = True
        border_mask[-b:, :] = True
        border_mask[:, :b] = True
        border_mask[:, -b:] = True
        border_px = patch_np[border_mask].astype(np.float32)
        if len(border_px) == 0:
            return True
        if float(np.max(np.std(border_px, axis=0))) > 12.0:
            return False
        edge_dist = np.max(np.abs(border_px - np.array(edge_bg, dtype=np.float32)), axis=1)
        if float(np.mean(edge_dist > 25.0)) > 0.05:
            return False
        return True

    @staticmethod
    def _extract_floating_stroke_mask(patch_np: np.ndarray, dilate_k: int = 9) -> np.ndarray:
        """Extract tight text-stroke mask inside a floating SFX patch while preserving long artwork lines."""
        import cv2

        gray = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
        ph, pw = gray.shape
        if ph < 4 or pw < 4:
            return np.zeros((ph, pw), dtype=np.uint8)

        cy1, cy2 = int(ph * 0.2), max(int(ph * 0.2) + 1, int(ph * 0.8))
        cx1, cx2 = int(pw * 0.2), max(int(pw * 0.2) + 1, int(pw * 0.8))
        core_luma = float(np.median(gray[cy1:cy2, cx1:cx2]))

        if core_luma >= 100.0:
            raw = (gray < 95).astype(np.uint8) * 255
        else:
            raw = (gray > 170).astype(np.uint8) * 255

        n_l, lbl, stats, _ = cv2.connectedComponentsWithStats(raw, connectivity=8)
        if n_l <= 1:
            return np.zeros((ph, pw), dtype=np.uint8)

        kept = np.zeros_like(raw)
        dropped_any = False
        for l in range(1, n_l):
            cx0, cy0, cw, ch, _ = stats[l]
            touches = (cx0 <= 1) or (cy0 <= 1) or (cx0 + cw >= pw - 1) or (cy0 + ch >= ph - 1)
            if touches and (ch > ph * 0.45 or cw > pw * 0.55):
                dropped_any = True
                continue
            kept[lbl == l] = 255

        if dropped_any and np.max(kept) == 0:
            kept[cy1:cy2, cx1:cx2] = raw[cy1:cy2, cx1:cx2]

        if np.max(kept) == 0:
            return kept
        return cv2.dilate(kept, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_k, dilate_k)))

    def _apply_floating_stroke_clean(
        self,
        image: Image.Image,
        sfx_regions: List[BubbleRegion],
        ai_engine: str = "none",
        pre_seg_mask: Optional[np.ndarray] = None,
        all_regions: Optional[List[BubbleRegion]] = None,
    ) -> Image.Image:
        """Clean floating text regions via tight stroke / Manga-Text-Seg-2025 mask + Telea, AOT, or Ogkalu LaMa."""
        import cv2

        img_np = np.array(image).copy()
        img_h, img_w = img_np.shape[:2]
        sfx_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        fallback_regions = []
        use_ai = ai_engine in ("lama", "aot")
        seg_mask_all = pre_seg_mask
        if seg_mask_all is None and str(self.cfg.get("text_mask_engine", "default") or "default").strip().lower() == "manga_text_seg_2025":
            seg_mask_all = self._generate_manga_text_seg_mask(image, sfx_regions, threshold=0.36, dilate_px=7)

        for r in sfx_regions:
            pad = 6
            x1, y1 = max(0, r.x - pad), max(0, r.y - pad)
            x2, y2 = min(img_w, r.x + r.w + pad), min(img_h, r.y + r.h + pad)
            if x2 <= x1 or y2 <= y1:
                continue
            patch_np = img_np[y1:y2, x1:x2]
            edge_bg = self._sample_bg_color_np(img_np, r)
            is_uniform = self._is_floating_patch_uniform(patch_np, img_np, r, edge_bg)
            if seg_mask_all is not None:
                s_mask = seg_mask_all[y1:y2, x1:x2]
                if np.any(s_mask > 0):
                    if is_uniform:
                        # Exact pixel fill on uniform background: zero box, zero Telea blur!
                        patch_np[s_mask > 0] = edge_bg
                        continue
                    sfx_mask[y1:y2, x1:x2] = cv2.bitwise_or(sfx_mask[y1:y2, x1:x2], s_mask)
                    continue
            if use_ai and is_uniform:
                fallback_regions.append(r)
                continue
            s_mask = self._extract_floating_stroke_mask(patch_np, dilate_k=9)
            if np.max(s_mask) == 0:
                if use_ai:
                    s_mask[pad : max(pad + 1, patch_np.shape[0] - pad), pad : max(pad + 1, patch_np.shape[1] - pad)] = 255
                else:
                    fallback_regions.append(r)
                    continue
            sfx_mask[y1:y2, x1:x2] = cv2.bitwise_or(sfx_mask[y1:y2, x1:x2], s_mask)

        ctx_regions = all_regions if all_regions is not None else sfx_regions
        for r in fallback_regions:
            self._clean_region_np(img_np, r, other_regions=[o for o in ctx_regions if o is not r])

        out_img = Image.fromarray(img_np)
        if np.max(sfx_mask) == 0:
            return out_img

        if ai_engine == "aot":
            patch_fn = self._get_aot_patch_fn()
            if patch_fn is not None:
                return self._inpaint_by_patches(out_img, sfx_mask, patch_fn, context_pad=48)
            logger.warning("[Floating Text] AOT model unavailable; falling back to OpenCV Telea.")
        elif ai_engine == "lama":
            patch_fn = self._get_ogkalu_patch_fn()
            if patch_fn is not None:
                return self._inpaint_by_patches(out_img, sfx_mask, patch_fn, context_pad=48)
            logger.warning("[Floating Text] Ogkalu LaMa unavailable; falling back to OpenCV Telea.")

        return self._inpaint_by_patches(
            out_img, sfx_mask, lambda ip, mp: cv2.inpaint(ip, mp, 6, cv2.INPAINT_TELEA), context_pad=24
        )

    @staticmethod
    def _extract_inpaint_patches(
        img_w: int, img_h: int, mask: np.ndarray, context_pad: int = 48
    ) -> list:
        """Return disjoint padded (x1, y1, x2, y2) patches covering all non-zero mask regions."""
        import cv2

        num_lbls, _, stats, _ = cv2.connectedComponentsWithStats(
            (mask > 0).astype(np.uint8), connectivity=8
        )
        if num_lbls <= 1:
            return []

        boxes = []
        for i in range(1, num_lbls):
            x, y, w, h, _ = stats[i]
            boxes.append([
                max(0, int(x) - context_pad),
                max(0, int(y) - context_pad),
                min(img_w, int(x + w) + context_pad),
                min(img_h, int(y + h) + context_pad),
            ])

        # Iteratively merge overlapping boxes
        merged = True
        while merged and len(boxes) > 1:
            merged = False
            next_boxes = []
            while boxes:
                cur = boxes.pop(0)
                rest = []
                for other in boxes:
                    if cur[0] <= other[2] and cur[2] >= other[0] and cur[1] <= other[3] and cur[3] >= other[1]:
                        cur = [
                            min(cur[0], other[0]),
                            min(cur[1], other[1]),
                            max(cur[2], other[2]),
                            max(cur[3], other[3]),
                        ]
                        merged = True
                    else:
                        rest.append(other)
                next_boxes.append(cur)
                boxes = rest
            boxes = next_boxes

        patch_area = sum((b[2] - b[0]) * (b[3] - b[1]) for b in boxes)
        if patch_area >= 0.65 * img_w * img_h or (len(boxes) > 3 and img_w * img_h <= 1024 * 1024):
            return [(0, 0, img_w, img_h)]
        return [tuple(b) for b in boxes]

    def _inpaint_by_patches(
        self, image: Image.Image, mask: np.ndarray, patch_fn, context_pad: int = 48
    ) -> Image.Image:
        """Run *patch_fn(img_patch, mask_patch)* only on dirty patches and composite onto full page."""
        original_full = np.array(image)
        patches = self._extract_inpaint_patches(
            image.width, image.height, mask, context_pad=context_pad
        )
        if not patches:
            return image

        result_full = original_full.copy()
        for px1, py1, px2, py2 in patches:
            img_patch = original_full[py1:py2, px1:px2]
            mask_patch = mask[py1:py2, px1:px2]
            if np.max(mask_patch) == 0:
                continue
            out_patch = patch_fn(img_patch, mask_patch)
            mask_3ch = (mask_patch[:, :, np.newaxis] / 255.0).astype(np.float32)
            blended = img_patch * (1.0 - mask_3ch) + out_patch * mask_3ch
            result_full[py1:py2, px1:px2] = np.clip(blended, 0, 255).astype(np.uint8)

        return Image.fromarray(result_full)

    def _generate_precise_text_mask(self, image: Image.Image, regions: List[BubbleRegion]) -> np.ndarray:
        """Generate a precise text mask via ComicTextDetector intersected with region boxes."""
        import cv2
        from core.panelcleaner_wrapper import PanelCleanerPipeline

        np_img = np.array(image)
        pipeline = PanelCleanerPipeline(device=self.device)
        ctd_mask = pipeline.detect_text_mask(np_img)

        mask = np.zeros((image.height, image.width), dtype=np.uint8)
        for r in regions:
            pad = 6
            x1 = max(0, r.x - pad)
            y1 = max(0, r.y - pad)
            x2 = min(image.width, r.x + r.w + pad)
            y2 = min(image.height, r.y + r.h + pad)
            region_mask = ctd_mask[y1:y2, x1:x2]
            mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], region_mask)

        return mask

    @staticmethod
    def _convert_bn_to_gn(module) -> None:
        """Convert BatchNorm2d layers in decoder to GroupNorm (exact architecture of Manga-Text-Segmentation-2025)."""
        import torch.nn as nn

        for name, child in module.named_children():
            if isinstance(child, nn.BatchNorm2d):
                num_channels = child.num_features
                num_groups = 8
                if num_channels < num_groups or num_channels % num_groups != 0:
                    for i in range(min(num_channels, 8), 1, -1):
                        if num_channels % i == 0:
                            num_groups = i
                            break
                    else:
                        num_groups = 1
                setattr(module, name, nn.GroupNorm(num_groups=num_groups, num_channels=num_channels))
            else:
                InpaintMixin._convert_bn_to_gn(child)

    def _get_manga_text_seg_model(self, auto_download: bool = True):
        """Lazy-load a-b-c-x-y-z/Manga-Text-Segmentation-2025 (UNet++ EfficientNetV2 pixel text mask)."""
        if not hasattr(self, "_text_seg_lock"):
            self._text_seg_lock = threading.Lock()
        with self._text_seg_lock:
            if getattr(self, "_manga_text_seg_model", None) is not None:
                return self._manga_text_seg_model

            from pathlib import Path
            import torch

            model_dir = inpaint_path("manga-text-seg-2025")
            weights_path = model_dir / "model.pth"
            if not weights_path.exists():
                if not auto_download:
                    return None
                try:
                    from huggingface_hub import hf_hub_download

                    model_dir.mkdir(parents=True, exist_ok=True)
                    logger.info("[Manga-Text-Seg-2025] Downloading model.pth from HuggingFace...")
                    weights_path = Path(
                        hf_hub_download(
                            repo_id="a-b-c-x-y-z/Manga-Text-Segmentation-2025",
                            filename="model.pth",
                            local_dir=str(model_dir),
                        )
                    )
                except Exception as e:
                    logger.warning("[Manga-Text-Seg-2025] Model missing and download failed (%s).", e)
                    return None

            try:
                import segmentation_models_pytorch as smp

                net = smp.UnetPlusPlus(
                    encoder_name="tu-efficientnetv2_rw_m",
                    encoder_weights=None,
                    in_channels=3,
                    classes=1,
                    activation=None,
                    decoder_attention_type="scse",
                )
                self._convert_bn_to_gn(net.decoder)
                state_dict = torch.load(str(weights_path), map_location=self.device, weights_only=True)
                net.load_state_dict(state_dict, strict=True)
                net.to(self.device)
                use_cuda = str(self.device).startswith("cuda") and torch.cuda.is_available()
                if use_cuda:
                    net.half()
                    self._manga_text_seg_dtype = torch.float16
                else:
                    self._manga_text_seg_dtype = torch.float32
                net.eval()
                self._manga_text_seg_norm = (
                    torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=self._manga_text_seg_dtype).view(1, 3, 1, 1),
                    torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=self._manga_text_seg_dtype).view(1, 3, 1, 1),
                )
                self._manga_text_seg_model = net
                mode_tag = "fp16" if use_cuda else "fp32"
                print(f"[Manga-Text-Seg-2025] Loaded pixel text mask model on {self.device} ({mode_tag})")
                logger.info("[Modular] [VRAM] Loaded Manga-Text-Segmentation-2025 on %s (%s)", self.device, mode_tag)
                return net
            except Exception as e:
                logger.error("[Manga-Text-Seg-2025] Failed to load model: %s", e)
                self._manga_text_seg_model = None
                return None

    def _generate_manga_text_seg_mask(
        self,
        image: Image.Image,
        regions: List[BubbleRegion],
        threshold: float = 0.45,
        dilate_px: int = 5,
    ) -> Optional[np.ndarray]:
        """Generate a pixel-exact letter mask using batched FP16 Manga-Text-Segmentation-2025."""
        net = self._get_manga_text_seg_model(auto_download=True)
        if net is None:
            return None

        import cv2
        import torch

        img_rgb = image if image.mode == "RGB" else image.convert("RGB")
        img_np = np.asarray(img_rgb)
        img_h, img_w = img_np.shape[:2]
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        dtype = getattr(self, "_manga_text_seg_dtype", torch.float32)
        if hasattr(self, "_manga_text_seg_norm"):
            mean, std = self._manga_text_seg_norm
        else:
            mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=dtype).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=dtype).view(1, 3, 1, 1)

        ctx_pad = 16
        keep_pad = 6
        kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_px, dilate_px)) if dilate_px > 1 else None

        # Collect valid region crops and bucket by similar padded dimensions to minimize padding waste
        items = []
        for r in regions:
            if getattr(r, "skip_inpaint", False):
                continue
            rx1 = max(0, int(r.x))
            ry1 = max(0, int(r.y))
            rx2 = min(img_w, int(r.x + r.w))
            ry2 = min(img_h, int(r.y + r.h))
            if rx2 <= rx1 or ry2 <= ry1:
                continue
            cx1 = max(0, rx1 - ctx_pad)
            cy1 = max(0, ry1 - ctx_pad)
            cx2 = min(img_w, rx2 + ctx_pad)
            cy2 = min(img_h, ry2 + ctx_pad)
            patch = img_np[cy1:cy2, cx1:cx2]
            ph, pw = patch.shape[:2]
            if ph < 8 or pw < 8:
                continue
            pad_h = ((ph + 31) // 32) * 32
            pad_w = ((pw + 31) // 32) * 32
            items.append((rx1, ry1, rx2, ry2, cx1, cy1, patch, ph, pw, pad_h, pad_w))

        if not items:
            return mask

        items.sort(key=lambda it: (it[9] * it[10], it[10], it[9]))
        max_bs = 8
        max_batch_px = 1_600_000
        batches = []
        cur = []
        cur_h = 0
        cur_w = 0
        for it in items:
            nh, nw = it[9], it[10]
            new_h = max(cur_h, nh)
            new_w = max(cur_w, nw)
            min_area = cur[0][9] * cur[0][10] if cur else nh * nw
            if cur and (
                len(cur) >= max_bs
                or (len(cur) + 1) * new_h * new_w > max_batch_px
                or (new_h * new_w) > min_area * 3.0
            ):
                batches.append((cur, cur_h, cur_w))
                cur = [it]
                cur_h, cur_w = nh, nw
            else:
                cur.append(it)
                cur_h, cur_w = new_h, new_w
        if cur:
            batches.append((cur, cur_h, cur_w))

        # Pack padded CPU batch arrays outside the GPU lock (ImageNet mean RGB pads to ~0.0 after norm)
        packed_batches = []
        for b_items, bh, bw in batches:
            batch_np = np.empty((len(b_items), bh, bw, 3), dtype=np.uint8)
            batch_np[...] = (124, 116, 104)
            for bi, it in enumerate(b_items):
                batch_np[bi, : it[7], : it[8]] = it[6]
            packed_batches.append((b_items, batch_np))

        # Lock only the GPU forward pass so parallel Phase 3 threads don't thrash VRAM or block CPU post-proc
        if not hasattr(self, "_text_seg_lock"):
            self._text_seg_lock = threading.Lock()

        batch_outputs = []
        with self._text_seg_lock, torch.inference_mode():
            for b_items, batch_np in packed_batches:
                bt = torch.from_numpy(batch_np).to(self.device).permute(0, 3, 1, 2).to(dtype=dtype)
                bt = (bt / 255.0 - mean) / std
                probs = net(bt).sigmoid()
                batch_outputs.append((b_items, (probs > threshold).cpu().numpy()))

        # Post-process dilation and mask merge concurrently outside the GPU lock
        for b_items, bin_all in batch_outputs:
            bin_u8 = bin_all.astype(np.uint8) * 255
            for bi, (rx1, ry1, rx2, ry2, cx1, cy1, _patch, _ph, _pw, _pad_h, _pad_w) in enumerate(b_items):
                # Crop strictly to region box (+ small anti-alias margin) so nearby art/borders aren't masked
                kx1 = max(0, rx1 - keep_pad)
                ky1 = max(0, ry1 - keep_pad)
                kx2 = min(img_w, rx2 + keep_pad)
                ky2 = min(img_h, ry2 + keep_pad)
                sub_m = bin_u8[bi, 0, ky1 - cy1 : ky2 - cy1, kx1 - cx1 : kx2 - cx1]
                if kernel_d is not None and np.any(sub_m):
                    sub_m = cv2.dilate(sub_m, kernel_d, iterations=1)
                mask[ky1:ky2, kx1:kx2] = cv2.bitwise_or(mask[ky1:ky2, kx1:kx2], sub_m)

        return mask

    def _build_inpaint_mask(
        self,
        image: Image.Image,
        regions: List[BubbleRegion],
        use_segmentation: bool = False,
        dilate_px: int = 0,
    ) -> np.ndarray:
        """Build a binary uint8 (H, W) inpaint mask, respecting SAM / Manga-Text-Seg-2025 masks and image bounds."""
        import cv2

        if self.cfg.get("use_sam_masks", False):
            from core.sam_wrapper import generate_bubble_mask_from_regions, unload_sam

            mask = generate_bubble_mask_from_regions(np.array(image), regions)
            unload_sam()
            return mask

        text_mask_engine = str(self.cfg.get("text_mask_engine", "default") or "default").strip().lower()
        if text_mask_engine == "manga_text_seg_2025":
            seg_mask = self._generate_manga_text_seg_mask(image, regions)
            if seg_mask is not None:
                if dilate_px > 0 and np.max(seg_mask) > 0:
                    seg_mask = cv2.dilate(seg_mask, np.ones((dilate_px, dilate_px), np.uint8), iterations=1)
                return seg_mask

        if use_segmentation:
            return self._generate_precise_text_mask(image, regions)

        img_h, img_w = image.height, image.width
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        img_np_full = np.array(image)
        for r in regions:
            if getattr(r, "skip_inpaint", False):
                continue
            if r.mask_pts is not None and len(r.mask_pts) >= 3 and self._mask_covers_region(r.mask_pts, r):
                pts = np.asarray(r.mask_pts, dtype=np.int32).reshape(-1, 2)
                bx1 = max(0, int(np.min(pts[:, 0])))
                by1 = max(0, int(np.min(pts[:, 1])))
                bx2 = min(img_w, int(np.max(pts[:, 0])) + 1)
                by2 = min(img_h, int(np.max(pts[:, 1])) + 1)
                if bx2 > bx1 and by2 > by1:
                    poly_roi = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
                    cv2.fillPoly(poly_roi, [pts - np.array([bx1, by1], dtype=np.int32)], 255)
                    erode_px = self._resolve_mask_shrink_px(r.w, r.h, min_auto=2, max_auto=5)
                    k = erode_px * 2 + 1
                    poly_roi = erode_roi_mask(
                        poly_roi,
                        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)),
                        bx1,
                        by1,
                        bx2,
                        by2,
                        img_w,
                        img_h,
                    )
                    # Snap polygon strictly inside real dark bubble outline so AI inpainting never creeps out
                    poly_roi = self._clip_mask_to_bubble_outline(
                        img_np_full[by1:by2, bx1:bx2], poly_roi, r, bx1, by1, img_size=(img_w, img_h)
                    )
                    if np.max(poly_roi) > 0:
                        mask[by1:by2, bx1:bx2] = cv2.bitwise_or(mask[by1:by2, bx1:bx2], poly_roi)
                        # Zero-leftover-text guarantee: ensure high-contrast interior glyphs inside r.bbox are masked
                        rx1 = max(0, r.x)
                        ry1 = max(0, r.y)
                        rx2 = min(img_w, r.x + r.w)
                        ry2 = min(img_h, r.y + r.h)
                        if rx2 > rx1 and ry2 > ry1:
                            g_ink = self._extract_residual_text_ink_mask(img_np_full, rx1, ry1, rx2, ry2)
                            if g_ink is not None and np.any(g_ink):
                                mask[ry1:ry2, rx1:rx2] = cv2.bitwise_or(mask[ry1:ry2, rx1:rx2], g_ink)
                        continue
            t_pts = getattr(r, "text_mask_pts", None)
            if t_pts is not None and len(t_pts) >= 3:
                pts = np.asarray(t_pts, dtype=np.int32).reshape(-1, 2)
                pw = int(np.max(pts[:, 0]) - np.min(pts[:, 0]))
                ph = int(np.max(pts[:, 1]) - np.min(pts[:, 1]))
                if pw >= 0.7 * max(1, r.w) and ph >= 0.7 * max(1, r.h):
                    tx1 = max(0, int(np.min(pts[:, 0])) - 5)
                    ty1 = max(0, int(np.min(pts[:, 1])) - 5)
                    tx2 = min(img_w, int(np.max(pts[:, 0])) + 6)
                    ty2 = min(img_h, int(np.max(pts[:, 1])) + 6)
                    if tx2 > tx1 and ty2 > ty1:
                        t_roi = np.zeros((ty2 - ty1, tx2 - tx1), dtype=np.uint8)
                        cv2.fillPoly(t_roi, [pts - np.array([tx1, ty1], dtype=np.int32)], 255)
                        t_roi = cv2.dilate(t_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                        mask[ty1:ty2, tx1:tx2] = cv2.bitwise_or(mask[ty1:ty2, tx1:tx2], t_roi)
                        continue
            x1 = max(0, r.x)
            y1 = max(0, r.y)
            x2 = min(img_w, r.x + r.w)
            y2 = min(img_h, r.y + r.h)
            if x2 > x1 and y2 > y1:
                patch_np = img_np_full[y1:y2, x1:x2]
                _, constrained_mask = self._extract_constrained_bubble_fill(patch_np, img_np_full, r)
                if constrained_mask is not None and np.max(constrained_mask) > 0:
                    mask[y1:y2, x1:x2] = cv2.bitwise_or(mask[y1:y2, x1:x2], constrained_mask)
                else:
                    mask[y1:y2, x1:x2] = 255

        if dilate_px > 0 and np.max(mask) > 0:
            kernel = np.ones((dilate_px, dilate_px), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)

        return mask

    def _run_panelcleaner_inpaint(
        self, image: Image.Image, regions: List[BubbleRegion], use_segmentation: bool = False
    ) -> Image.Image:
        """Use PanelCleaner's LaMa model for inpainting (patch-cropped for speed & VRAM)."""
        try:
            from core.panelcleaner_wrapper import PanelCleanerPipeline

            mask = self._build_inpaint_mask(image, regions, use_segmentation=use_segmentation)
            if np.max(mask) == 0:
                return image

            pipeline = PanelCleanerPipeline(device=self.device)
            res = self._inpaint_by_patches(image, mask, pipeline.inpaint_lama, context_pad=48)
            logger.info("[PanelCleaner] Inpainting complete.")
            return res
        except Exception as exc:
            logger.warning("[PanelCleaner] Inpainting failed (%s). Falling back to Solid Fill.", exc)
            return self._run_solid_inpaint(image, regions, use_segmentation=use_segmentation)

    def _get_onnx_patch_fn(
        self, model_path, sess_attr: str, lock_attr: str, log_tag: str, aot_norm: bool = False
    ):
        """Return thread-safe cached ONNX inpainting patch callable for AOT or Dynamic LaMa."""
        if not model_path.exists():
            return None

        try:
            import cv2
            import onnxruntime as ort

            lock = getattr(self, lock_attr, None)
            if lock is None:
                lock = threading.Lock()
                setattr(self, lock_attr, lock)

            with lock:
                sess = getattr(self, sess_attr, None)
                if sess is None:
                    providers = [
                        ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC"}),
                        "CPUExecutionProvider",
                    ]
                    logger.info("[%s] [VRAM] Loading ONNX Engine...", log_tag)
                    sess_options = ort.SessionOptions()
                    sess_options.log_severity_level = 3
                    sess = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)
                    setattr(self, sess_attr, sess)

                inp_name = sess.get_inputs()[0].name
                mask_name = sess.get_inputs()[1].name
                out_name = sess.get_outputs()[0].name

            def _onnx_patch(img_patch: np.ndarray, mask_patch: np.ndarray) -> np.ndarray:
                orig_h, orig_w = img_patch.shape[:2]
                MAX_DIM = 2048
                if max(orig_h, orig_w) > MAX_DIM:
                    scale = MAX_DIM / max(orig_h, orig_w)
                    new_h, new_w = int(orig_h * scale), int(orig_w * scale)
                    img_np_orig = np.array(Image.fromarray(img_patch).resize((new_w, new_h), Image.LANCZOS))
                    mask_np_orig = cv2.resize(mask_patch, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                    h, w = new_h, new_w
                else:
                    img_np_orig = img_patch
                    mask_np_orig = mask_patch
                    h, w = orig_h, orig_w

                pad_h = (64 - h % 64) % 64
                pad_w = (64 - w % 64) % 64
                img_np = img_np_orig.astype(np.float32) / 255.0
                mask_np = mask_np_orig.astype(np.float32) / 255.0
                if pad_h > 0 or pad_w > 0:
                    img_np = np.pad(img_np, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                    mask_np = np.pad(mask_np, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)

                if aot_norm:
                    img_tensor = (img_np * 2.0 - 1.0).transpose(2, 0, 1)[np.newaxis].astype(np.float32)
                    mask_tensor = mask_np[np.newaxis, np.newaxis].astype(np.float32)
                    img_tensor = img_tensor * (1.0 - mask_tensor)
                else:
                    img_tensor = img_np.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
                    mask_tensor = mask_np[np.newaxis, np.newaxis].astype(np.float32)

                with lock:
                    out_tensor = sess.run([out_name], {inp_name: img_tensor, mask_name: mask_tensor})[0]
                if pad_h > 0 or pad_w > 0:
                    out_tensor = out_tensor[:, :, :h, :w]

                decoded = (out_tensor[0].transpose(1, 2, 0) + 1.0) / 2.0 if aot_norm else out_tensor[0].transpose(1, 2, 0)
                out_img = np.clip(decoded * 255.0, 0, 255).astype(np.uint8)
                if out_img.shape[0] != orig_h or out_img.shape[1] != orig_w:
                    out_img = cv2.resize(out_img, (orig_w, orig_h), interpolation=cv2.INTER_LANCZOS4)
                return out_img

            return _onnx_patch
        except Exception as exc:
            logger.error("[%s] Session init failed: %s", log_tag, exc)
            return None

    def _get_aot_patch_fn(self):
        """Return cached AOT-GAN ONNX patch callable, or None if missing/unavailable."""
        return self._get_onnx_patch_fn(
            inpaint_path("aot-inpainting", "aot.onnx"),
            "_aot_inpaint_sess",
            "_aot_lock",
            "AOT",
            aot_norm=True,
        )

    def _get_ogkalu_patch_fn(self):
        """Return cached Ogkalu Dynamic LaMa patch callable, or None if model missing/unavailable."""
        return self._get_onnx_patch_fn(
            inpaint_path("ogkalu-lama", "lama-manga-dynamic.onnx"),
            "_ogkalu_inpaint_sess",
            "_ogkalu_lock",
            "Ogkalu Inpaint",
            aot_norm=False,
        )

    def _run_aot_inpaint(
        self, image: Image.Image, regions: List[BubbleRegion], use_segmentation: bool = False
    ) -> Image.Image:
        """Use AOT-GAN ONNX model for high-detail inpainting (cached session + patch crops)."""
        aot_model_path = inpaint_path("aot-inpainting", "aot.onnx")
        if not aot_model_path.exists():
            logger.warning("[AOT] Model not found at %s. Falling back to Solid Fill.", aot_model_path)
            return self._run_solid_inpaint(image, regions, use_segmentation=use_segmentation)

        try:
            mask = self._build_inpaint_mask(image, regions, use_segmentation=use_segmentation)
            if np.max(mask) == 0:
                return image

            _aot_patch = self._get_aot_patch_fn()
            if _aot_patch is None:
                return self._run_solid_inpaint(image, regions, use_segmentation=use_segmentation)

            res = self._inpaint_by_patches(image, mask, _aot_patch, context_pad=48)
            logger.info("[AOT] Inpainting complete via AOT-GAN ONNX.")
            return res
        except Exception as exc:
            logger.warning("[AOT] Inpainting failed (%s). Falling back to Solid Fill.", exc)
            return self._run_solid_inpaint(image, regions, use_segmentation=use_segmentation)

    def _run_ogkalu_inpaint(
        self, image: Image.Image, regions: List[BubbleRegion], use_segmentation: bool = False
    ) -> Image.Image:
        """Elite Ogkalu Dynamic LaMa ONNX Inpainting Engine (patch-cropped for speed & VRAM)."""
        model_path = inpaint_path("ogkalu-lama", "lama-manga-dynamic.onnx")
        if not model_path.exists():
            logger.warning("[Ogkalu Inpaint] Model not found at %s. Falling back to Solid Fill.", model_path)
            print("\n" + "!" * 60)
            print("⚠️  WARNING: Ogkalu LaMa model missing!")
            print(f"Please download lama-manga-dynamic.onnx and place it in: {model_path.parent}")
            print("!" * 60 + "\n")
            return self._run_solid_inpaint(image, regions, use_segmentation=use_segmentation)

        try:
            import numpy as _np

            mask = self._build_inpaint_mask(image, regions, use_segmentation=use_segmentation, dilate_px=5)
            if _np.max(mask) == 0:
                return image

            _ogkalu_patch = self._get_ogkalu_patch_fn()
            if _ogkalu_patch is None:
                return self._run_solid_inpaint(image, regions, use_segmentation=use_segmentation)

            res = self._inpaint_by_patches(image, mask, _ogkalu_patch, context_pad=48)
            logger.info("[Ogkalu Inpaint] Inpainting complete.")
            return res
        except Exception as exc:
            logger.error("[Ogkalu Inpaint] Failed: %s", exc)
            return self._run_solid_inpaint(image, regions, use_segmentation=use_segmentation)

    def _run_mit_inpaint(self, image: Image.Image, regions: List[BubbleRegion]) -> Image.Image:
        """Inpaint (erase) text from bubble regions via MIT LaMa/inpainting."""
        try:
            import asyncio
            from manga_translator.config import Inpainter as MITInpainter, InpainterConfig
            from manga_translator.inpainting import dispatch as dispatch_inpainting

            inpainter_key = self._mit_cfg.get("inpainter", "default")
            try:
                inp_enum = MITInpainter(inpainter_key)
            except (ValueError, KeyError):
                inp_enum = MITInpainter.default

            np_img = np.array(image)
            mask = self._build_inpaint_mask(image, regions)

            inp_cfg = InpainterConfig(inpainter=inp_enum)

            async def _inpaint():
                return await dispatch_inpainting(
                    inp_enum,
                    np_img,
                    mask,
                    inp_cfg,
                    inpainting_size=inp_cfg.inpainting_size,
                    device=self.device,
                    verbose=False,
                )

            cleaned = asyncio.run(_inpaint())
            return Image.fromarray(cleaned)
        except Exception as exc:
            logger.warning("MIT inpaint failed (%s), using smart-fill fallback.", exc)
            np_res = np.array(image).copy()
            use_segmentation = self.cfg.get("use_segmentation", False)
            for r in regions:
                if getattr(r, "skip_inpaint", False):
                    continue
                self._clean_region_np(
                    np_res, r, use_segmentation=use_segmentation, other_regions=[o for o in regions if o is not r]
                )
            return Image.fromarray(np_res)

    @staticmethod
    def _has_flat_mask_edge(mask_pts, img_h: int = 100000) -> bool:
        """Return True when a polygon has a flat horizontal edge strictly inside the image (likely chunk-cut)."""
        if mask_pts is None or len(mask_pts) < 4:
            return False
        pts = np.asarray(mask_pts, dtype=np.int32).reshape(-1, 2)
        bx1, by1 = int(pts[:, 0].min()), int(pts[:, 1].min())
        bx2, by2 = int(pts[:, 0].max()) + 1, int(pts[:, 1].max()) + 1
        bw = max(1, bx2 - bx1)
        top_xs = pts[np.abs(pts[:, 1] - by1) <= 1, 0]
        bot_xs = pts[np.abs(pts[:, 1] - (by2 - 1)) <= 1, 0]
        flat_top = by1 > 4 and len(top_xs) >= 2 and (int(top_xs.max()) - int(top_xs.min())) >= 0.35 * bw
        flat_bot = by2 < img_h - 4 and len(bot_xs) >= 2 and (int(bot_xs.max()) - int(bot_xs.min())) >= 0.35 * bw
        return flat_top or flat_bot

    @staticmethod
    def _bbox_overlap_ratio(ax1: int, ay1: int, ax2: int, ay2: int, bx1: int, by1: int, bx2: int, by2: int) -> float:
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        if ix2 <= ix1 or iy2 <= iy1:
            return 0.0
        inter = float((ix2 - ix1) * (iy2 - iy1))
        min_area = float(max(1, min((ax2 - ax1) * (ay2 - ay1), (bx2 - bx1) * (by2 - by1))))
        return inter / min_area

    @staticmethod
    def _heal_flat_mask(
        img_np: np.ndarray, region: BubbleRegion, other_regions: Optional[List[BubbleRegion]] = None
    ) -> bool:
        """If *region.mask_pts* was cut flat right across text by a chunk boundary, re-extract the full polygon."""
        import cv2

        if region.mask_pts is None or len(region.mask_pts) < 4:
            return False
        img_h, img_w = img_np.shape[:2]
        pts = np.asarray(region.mask_pts, dtype=np.int32).reshape(-1, 2)
        bx1 = max(0, int(np.min(pts[:, 0])))
        by1 = max(0, int(np.min(pts[:, 1])))
        bx2 = min(img_w, int(np.max(pts[:, 0])) + 1)
        by2 = min(img_h, int(np.max(pts[:, 1])) + 1)
        bw, bh = bx2 - bx1, by2 - by1
        if bw <= 4 or bh <= 4:
            return False

        # Only heal when the text box itself was truncated along the exact flat mask seam.
        flat_top = by1 > 4 and abs(region.y - by1) <= 8
        flat_bot = by2 < img_h - 4 and abs((region.y + region.h) - by2) <= 8
        if not (flat_top or flat_bot):
            return False

        local_pts = pts - np.array([bx1, by1], dtype=np.int32)
        poly_mask = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(poly_mask, [local_pts], 255)
        flat_top = flat_top and float(np.mean(poly_mask[0, :] > 0)) >= 0.35
        flat_bot = flat_bot and float(np.mean(poly_mask[-1, :] > 0)) >= 0.35
        if not (flat_top or flat_bot):
            return False

        in_px_pre = img_np[by1:by2, bx1:bx2][poly_mask > 0]
        if len(in_px_pre) < 20:
            return False
        pre_bg = np.median(in_px_pre, axis=0).astype(np.int16)

        others = [o for o in (other_regions or []) if o is not region]
        need_expand = False
        nb_y1, nb_y2 = by1, by2
        rcy = region.y + region.h * 0.5
        if flat_top:
            top_cols = poly_mask[0, :] > 0
            if np.any(top_cols):
                strip_y0 = max(0, by1 - 16)
                strip_px = img_np[strip_y0:by1, bx1:bx2][:, top_cols]
                row_diff = np.max(np.abs(img_np[by1 - 2, bx1:bx2][top_cols].astype(np.int16) - pre_bg), axis=1)
                strip_diff = (
                    np.max(np.abs(strip_px.astype(np.int16) - pre_bg), axis=2) if strip_px.size else np.empty((0, 0))
                )
                has_clipped_ink = strip_diff.size > 0 and int(np.sum(strip_diff >= 55)) >= 12 and float(np.mean(strip_diff >= 55)) >= 0.015
                if float(np.mean(row_diff <= 35)) >= 0.45 and has_clipped_ink:
                    cand_y1 = max(0, by1 - max(260, int(bh * 0.65)))
                    for o in others:
                        if min(bx2, o.x + o.w) - max(bx1, o.x) > 10 and (o.y + o.h * 0.5) < rcy:
                            cand_y1 = max(cand_y1, o.y + o.h + 4)
                    if cand_y1 <= by1 - 12:
                        nb_y1 = cand_y1
                        need_expand = True
        if flat_bot:
            bot_cols = poly_mask[-1, :] > 0
            if np.any(bot_cols):
                strip_y1 = min(img_h, by2 + 16)
                strip_px = img_np[by2:strip_y1, bx1:bx2][:, bot_cols]
                row_diff = np.max(np.abs(img_np[by2 + 1, bx1:bx2][bot_cols].astype(np.int16) - pre_bg), axis=1)
                strip_diff = (
                    np.max(np.abs(strip_px.astype(np.int16) - pre_bg), axis=2) if strip_px.size else np.empty((0, 0))
                )
                has_clipped_ink = strip_diff.size > 0 and int(np.sum(strip_diff >= 55)) >= 12 and float(np.mean(strip_diff >= 55)) >= 0.015
                if float(np.mean(row_diff <= 35)) >= 0.45 and has_clipped_ink:
                    cand_y2 = min(img_h, by2 + max(260, int(bh * 0.65)))
                    for o in others:
                        if min(bx2, o.x + o.w) - max(bx1, o.x) > 10 and (o.y + o.h * 0.5) > rcy:
                            cand_y2 = min(cand_y2, o.y - 4)
                    if cand_y2 >= by2 + 12:
                        nb_y2 = cand_y2
                        need_expand = True
        if not need_expand:
            return False

        from core.pipeline.detectors import DetectorMixin

        healed_poly = DetectorMixin._extract_rtdetr_bubble_poly(img_np, bx1, nb_y1, bx2, nb_y2)
        if healed_poly is None or len(healed_poly) < 3:
            return False
        new_pts = np.asarray(healed_poly, dtype=np.int32).reshape(-1, 2)
        nx1, ny1 = int(np.min(new_pts[:, 0])), int(np.min(new_pts[:, 1]))
        nx2, ny2 = int(np.max(new_pts[:, 0])) + 1, int(np.max(new_pts[:, 1])) + 1
        # Never accept a "healed" polygon that drifted off the actual text region (e.g. into a white gutter above a panel).
        rcy_chk = region.y + region.h * 0.5
        if not (ny1 <= rcy_chk <= ny2) or not InpaintMixin._mask_covers_region(new_pts.tolist(), region):
            return False
        for o in others:
            if InpaintMixin._bbox_overlap_ratio(nx1, ny1, nx2, ny2, o.x, o.y, o.x + o.w, o.y + o.h) > 0.15:
                return False

        region.mask_pts = new_pts.tolist()
        new_by1 = max(0, ny1)
        new_by2 = min(img_h, ny2)
        if flat_top and region.y > new_by1:
            shift_up = min(48, region.y - new_by1)
            region.y -= shift_up
            region.h += shift_up
        if flat_bot and (region.y + region.h) < new_by2:
            shift_dn = min(48, new_by2 - (region.y + region.h))
            region.h += shift_dn
        return True

    @staticmethod
    def _clean_smooth_gradient_bubble_np(
        img_np: np.ndarray, region: BubbleRegion, pts: np.ndarray, bg_color: tuple
    ) -> None:
        """Erase text strokes inside smooth radial/linear gradient bubbles while preserving the gradient."""
        import cv2

        img_h, img_w = img_np.shape[:2]
        bx1 = max(0, min(int(np.min(pts[:, 0])), region.x - 8))
        by1 = max(0, min(int(np.min(pts[:, 1])), region.y - 8))
        bx2 = min(img_w, max(int(np.max(pts[:, 0])) + 1, region.x + region.w + 8))
        by2 = min(img_h, max(int(np.max(pts[:, 1])) + 1, region.y + region.h + 8))
        bw, bh = bx2 - bx1, by2 - by1
        if bw <= 4 or bh <= 4:
            return

        poly = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(poly, [pts - np.array([bx1, by1], dtype=np.int32)], 255)
        tbox = np.zeros((bh, bw), dtype=np.uint8)
        tx1 = max(0, region.x - bx1 - 6)
        ty1 = max(0, region.y - by1 - 6)
        tx2 = min(bw, region.x + region.w - bx1 + 6)
        ty2 = min(bh, region.y + region.h - by1 + 6)
        if tx2 <= tx1 or ty2 <= ty1:
            return
        tbox[ty1:ty2, tx1:tx2] = 255

        patch = img_np[by1:by2, bx1:bx2]
        maxc = np.max(patch, axis=2)
        minc = np.min(patch, axis=2)
        bg_max = int(np.percentile(maxc[poly > 0], 50)) if np.any(poly > 0) else int(max(bg_color))

        # Protect only the outer bubble rim border connected outside both poly and tbox
        # (never bleed into dark charcoal/shaded bubble interiors deep inside poly).
        ext_zone = (poly == 0) & (tbox == 0)
        rim_zone = (poly == 0) | (cv2.erode(poly, np.ones((15, 15), np.uint8)) == 0)
        border_pix = ((maxc < 42) if bg_max >= 55 else (minc > 180)).astype(np.uint8)
        ext_border = np.zeros((bh, bw), dtype=bool)
        n_d, lbl_d = cv2.connectedComponents(border_pix & rim_zone.astype(np.uint8), connectivity=8)
        if n_d > 1 and np.any(ext_zone):
            ext_ids = [int(l) for l in np.unique(lbl_d[ext_zone]) if l > 0]
            if ext_ids:
                ext_border = cv2.dilate(np.isin(lbl_d, ext_ids).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

        allowed = (poly > 0) & (~ext_border)
        tbox_allowed = allowed & (tbox > 0)
        if not np.any(tbox_allowed):
            return

        k_sz = max(23, min(39, (min(tx2 - tx1, ty2 - ty1) // 6) | 1))
        k_bg = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
        bg_close = cv2.morphologyEx(patch, cv2.MORPH_CLOSE, k_bg)
        bg_open = cv2.morphologyEx(patch, cv2.MORPH_OPEN, k_bg)
        diff_dark = np.max(np.clip(bg_close.astype(np.int16) - patch.astype(np.int16), 0, 255), axis=2)
        diff_light = np.max(np.clip(patch.astype(np.int16) - bg_open.astype(np.int16), 0, 255), axis=2)

        dark_cnt = int(np.sum(diff_dark[tbox_allowed] > 28))
        light_cnt = int(np.sum(diff_light[tbox_allowed] > 28))
        if light_cnt > 2 * dark_cnt and light_cnt >= 20:
            diff = diff_light
        elif dark_cnt >= 20 and light_cnt >= int(0.35 * dark_cnt):
            diff = np.maximum(diff_dark, diff_light)
        elif dark_cnt >= 20:
            diff = diff_dark
        else:
            diff = np.maximum(diff_dark, diff_light)

        core = ((diff > 20) & tbox_allowed).astype(np.uint8) * 255
        if not np.any(core):
            return
        core = cv2.morphologyEx(core, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        # Hysteresis captures colored outer glow / soft anti-aliased fringe connected near core strokes
        halo_cand = ((diff > 11) & tbox_allowed).astype(np.uint8) * 255
        core_near = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        stroke = cv2.bitwise_or(core, cv2.bitwise_and(halo_cand, core_near))
        dil_sz = 7 if k_sz < 29 else 9
        stroke = cv2.dilate(stroke, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_sz, dil_sz)))
        stroke[~allowed] = 0
        if not np.any(stroke):
            return

        # Continuous-weight pull-push pyramid interpolation cleanly reconstructs gradients, rays, and brushed textures
        m_bool = stroke > 0
        valid_f = ((~m_bool) & (~ext_border)).astype(np.float32)
        if float(np.sum(valid_f)) < 16.0:
            valid_f = (~m_bool).astype(np.float32)
        patch_f = patch.astype(np.float32)
        v_cur = patch_f * valid_f[:, :, None]
        w_cur = valid_f.copy()
        pyr_v = [v_cur]
        pyr_w = [w_cur]
        while min(w_cur.shape[:2]) >= 12 and len(pyr_w) < 6:
            v_cur = cv2.pyrDown(v_cur)
            w_cur = cv2.pyrDown(w_cur)
            pyr_v.append(v_cur)
            pyr_w.append(w_cur)

        w_top = pyr_w[-1]
        safe_top = np.where(w_top > 1e-4, w_top, 1.0)[:, :, None]
        clean_px = patch_f[valid_f > 0.5]
        fallback_rgb = np.median(clean_px, axis=0) if len(clean_px) > 0 else np.array(bg_color, dtype=np.float32)
        recon = np.where(w_top[:, :, None] > 1e-4, pyr_v[-1] / safe_top, fallback_rgb.reshape(1, 1, 3))
        if np.any(w_top <= 0.25):
            miss_top = w_top <= 0.25
            for _ in range(10):
                sm = cv2.GaussianBlur(recon, (5, 5), 0)
                recon[miss_top] = sm[miss_top]

        for lvl in range(len(pyr_w) - 2, 0, -1):
            wl = pyr_w[lvl]
            th, tw = wl.shape[:2]
            up = cv2.pyrUp(recon, dstsize=(tw, th))
            safe_w = np.where(wl > 1e-4, wl, 1.0)[:, :, None]
            lvl_rgb = pyr_v[lvl] / safe_w
            alpha = np.clip((wl - 0.15) / 0.85, 0.0, 1.0)[:, :, None]
            recon = alpha * lvl_rgb + (1.0 - alpha) * up

        up0 = cv2.pyrUp(recon, dstsize=(bw, bh))
        cur = patch_f.copy()
        cur[m_bool] = up0[m_bool]
        for _ in range(8):
            sm = cv2.GaussianBlur(cur, (5, 5), 0)
            cur[m_bool] = sm[m_bool]
        img_np[by1:by2, bx1:bx2] = np.clip(cur, 0, 255).astype(np.uint8)

    @staticmethod
    def _clip_mask_to_bubble_outline(
        patch_np: np.ndarray,
        poly_mask: np.ndarray,
        region: BubbleRegion,
        bx1: int,
        by1: int,
        img_size: Optional[tuple] = None,
    ) -> np.ndarray:
        """
        Keep *poly_mask* strictly inside the real dark bubble border by removing any rim
        overshoot that crosses a continuous dark outline connected to the exterior of *poly_mask*.
        """
        import cv2

        bh, bw = poly_mask.shape[:2]
        if bh < 16 or bw < 16 or not np.any(poly_mask > 0):
            return poly_mask
        gray = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY) if patch_np.ndim == 3 else patch_np
        # Only tighten bright/light bubbles where dark outlines clearly define the boundary
        inner_px = gray[poly_mask > 0]
        if len(inner_px) < 30 or float(np.median(inner_px)) < 155.0:
            return poly_mask

        rx1 = max(0, min(bw - 1, region.x - bx1))
        ry1 = max(0, min(bh - 1, region.y - by1))
        rx2 = max(rx1 + 1, min(bw, region.x + region.w - bx1))
        ry2 = max(ry1 + 1, min(bh, region.y + region.h - by1))

        # Detect dark or colored bubble outlines touching the outer edge or exterior of the raw polygon.
        # Close 1-3px bright slits between dense radial spikes (strictly outside region.bbox interior)
        # so hairy/spiky bubble borders act as a continuous barrier.
        sat_p = np.max(patch_np, axis=2).astype(np.int16) - np.min(patch_np, axis=2).astype(np.int16)
        inner_med = float(np.median(inner_px))
        if inner_med >= 220.0:
            dark_ol = ((gray < 155) | ((gray < 195) & (sat_p >= 18))).astype(np.uint8)
        else:
            dark_ol = (gray < 118).astype(np.uint8)
        outside_txt = np.ones((bh, bw), dtype=bool)
        pad_in_x = min(4, max(0, (rx2 - rx1) // 6))
        pad_in_y = min(4, max(0, (ry2 - ry1) // 6))
        outside_txt[
            ry1 + pad_in_y : max(ry1 + pad_in_y, ry2 - pad_in_y),
            rx1 + pad_in_x : max(rx1 + pad_in_x, rx2 - pad_in_x),
        ] = False
        dark_ext_closed = cv2.morphologyEx(
            (dark_ol & outside_txt).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)
        )
        dark_barrier = np.where(outside_txt, np.maximum(dark_ol, dark_ext_closed), dark_ol).astype(np.uint8)

        n_d, lbl_d = cv2.connectedComponents(dark_barrier, connectivity=8)
        if n_d <= 1:
            return poly_mask
        rim_seed = poly_mask == 0
        if img_size is not None:
            iw, ih = int(img_size[0]), int(img_size[1])
            if by1 > 0:
                rim_seed[0, :] = True
            if by1 + bh < ih:
                rim_seed[-1, :] = True
            if bx1 > 0:
                rim_seed[:, 0] = True
            if bx1 + bw < iw:
                rim_seed[:, -1] = True
        if not np.any(rim_seed):
            return poly_mask
        ext_ids = [int(l) for l in np.unique(lbl_d[rim_seed]) if l > 0]
        if not ext_ids:
            return poly_mask
        ext_dark = np.isin(lbl_d, ext_ids).astype(np.uint8) * 255
        # Only keep pixels inside poly_mask that are not ext_dark and remain connected to region center
        # (never leaking outside the closed dark outline barrier).
        cand = ((poly_mask > 0) & (ext_dark == 0)).astype(np.uint8) * 255
        n_c, lbl_c = cv2.connectedComponents(cand, connectivity=8)
        if n_c <= 2:
            return cand if np.any(cand) else poly_mask
        # Inset seed box slightly so corner pixels spilling outside the bubble curve don't seed exterior panels
        ins_x = max(0, min(6, (rx2 - rx1) // 8))
        ins_y = max(0, min(6, (ry2 - ry1) // 8))
        seed_roi = lbl_c[
            ry1 + ins_y : max(ry1 + ins_y + 1, ry2 - ins_y),
            rx1 + ins_x : max(rx1 + ins_x + 1, rx2 - ins_x),
        ]
        seed_ids = [int(l) for l in np.unique(seed_roi) if l > 0]
        if not seed_ids:
            seed_ids = [int(l) for l in np.unique(lbl_c[ry1:ry2, rx1:rx2]) if l > 0]
        if not seed_ids:
            return poly_mask
        seed_ids = filter_similar_seed_labels(lbl_c, gray, seed_ids, min_area_frac=0.15, luma_tol=25.0)
        kept = np.isin(lbl_c, seed_ids).astype(np.uint8) * 255
        # Fill internal text holes enclosed inside kept interior so glyphs themselves stay masked
        cnts, _ = cv2.findContours(kept, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return poly_mask
        filled = np.zeros_like(kept)
        cv2.drawContours(filled, cnts, -1, 255, cv2.FILLED)
        filled = cv2.bitwise_and(filled, poly_mask)
        # Keep only if we preserve enough of region.bbox (avoid over-trimming broken-outline bubbles)
        orig_cov = max(1, int(np.sum(poly_mask[ry1:ry2, rx1:rx2] > 0)))
        new_cov = int(np.sum(filled[ry1:ry2, rx1:rx2] > 0))
        if new_cov < 0.72 * orig_cov:
            return poly_mask
        return filled

    @staticmethod
    def _extract_residual_text_ink_mask(
        img_np: np.ndarray, rx1: int, ry1: int, rx2: int, ry2: int
    ) -> Optional[np.ndarray]:
        """
        Return a dilated mask of isolated high-contrast text glyphs strictly inside (rx1, ry1, rx2, ry2)
        while excluding any continuous dark outline or artwork that extends past the padded box.
        """
        import cv2

        img_h, img_w = img_np.shape[:2]
        rw, rh = rx2 - rx1, ry2 - ry1
        if rw < 6 or rh < 6:
            return None
        pad = 8
        px1, py1 = max(0, rx1 - pad), max(0, ry1 - pad)
        px2, py2 = min(img_w, rx2 + pad), min(img_h, ry2 + pad)
        p_rgb = img_np[py1:py2, px1:px2]
        p_gray = cv2.cvtColor(p_rgb, cv2.COLOR_RGB2GRAY) if p_rgb.ndim == 3 else p_rgb
        box_gray = p_gray[ry1 - py1 : ry2 - py1, rx1 - px1 : rx2 - px1]
        bg_med = float(np.median(box_gray))
        if bg_med >= 120.0:
            fg = (p_gray < min(165.0, bg_med - 38.0)).astype(np.uint8)
        else:
            fg = (p_gray > max(115.0, bg_med + 38.0)).astype(np.uint8)
        n_c, lbl_c = cv2.connectedComponents(fg, connectivity=8)
        if n_c <= 1:
            return None
        far_mask = np.ones_like(fg, dtype=bool)
        far_mask[ry1 - py1 : ry2 - py1, rx1 - px1 : rx2 - px1] = False
        ext_ids = {int(l) for l in np.unique(lbl_c[far_mask]) if l > 0}
        sub_lbl = lbl_c[ry1 - py1 : ry2 - py1, rx1 - px1 : rx2 - px1]
        glyphs = np.zeros((rh, rw), dtype=np.uint8)
        for lid in np.unique(sub_lbl):
            if lid > 0 and int(lid) not in ext_ids:
                glyphs[sub_lbl == lid] = 255
        if not np.any(glyphs):
            return None
        glyphs = cv2.dilate(glyphs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        # Ensure dilation never creeps back onto exterior border components
        if ext_ids:
            ext_sub = np.isin(sub_lbl, list(ext_ids))
            glyphs[ext_sub] = 0
        return glyphs

    def _clean_region_np(
        self,
        img_np: np.ndarray,
        region: BubbleRegion,
        use_segmentation: bool = False,
        global_mask=None,
        other_regions: Optional[List[BubbleRegion]] = None,
    ) -> None:
        """Inpaint a single region directly inside *img_np* (H, W, 3) uint8, staying inside bubbles."""
        import cv2

        img_h, img_w = img_np.shape[:2]

        # Rotated rounded-rect bubble built by Phase 1.5 continuous SAM 2.1 Small fallback:
        # clean strictly inside the unbordered rotated shape (border is drawn in render_text so
        # bg_cache never accumulates double borders on Review UI re-renders).
        rbox = getattr(region, "rotated_box", None)
        if isinstance(rbox, dict) and rbox.get("w") and rbox.get("h"):
            from PIL import Image, ImageDraw

            bw_r = max(16, int(round(float(rbox["w"]))))
            bh_r = max(16, int(round(float(rbox["h"]))))
            cx_r = float(rbox["cx"])
            cy_r = float(rbox["cy"])
            ang_r = float(rbox.get("angle", 0.0))
            rad_r = max(8, int(rbox.get("radius", 14)))
            bg_c = tuple(int(v) for v in rbox.get("bg_color", [255, 255, 255]))[:3]
            ov = Image.new("L", (bw_r * 2, bh_r * 2), 0)
            ImageDraw.Draw(ov).rounded_rectangle(
                [0, 0, bw_r * 2 - 1, bh_r * 2 - 1],
                radius=rad_r * 2,
                fill=255,
            )
            ov_ds = ov.resize((bw_r, bh_r), Image.LANCZOS)
            rot = ov_ds.rotate(ang_r, expand=True, resample=Image.BICUBIC)
            rx_p = int(round(cx_r - rot.width * 0.5))
            ry_p = int(round(cy_r - rot.height * 0.5))
            rot_np = np.asarray(rot)
            sx0, sy0 = max(0, -rx_p), max(0, -ry_p)
            dx0, dy0 = max(0, rx_p), max(0, ry_p)
            dx1, dy1 = min(img_w, rx_p + rot.width), min(img_h, ry_p + rot.height)
            if dx1 > dx0 and dy1 > dy0:
                alpha_m = rot_np[sy0 : sy0 + (dy1 - dy0), sx0 : sx0 + (dx1 - dx0)] > 127
                img_np[dy0:dy1, dx0:dx1][alpha_m] = np.array(bg_c, dtype=np.uint8)
            return

        # Check BEFORE _strip_partial_mask (which could discard the cloud mask and trigger box_border
        # white fill!): if mask_pts latched onto a lumpy white cloud/halo glow around dark text inside
        # a solid black narration box, restore the outer black color instead of painting the halo white.
        if region.mask_pts is not None and len(region.mask_pts) >= 3:
            pts_h = np.asarray(region.mask_pts, dtype=np.int32).reshape(-1, 2)
            hx1 = max(0, int(np.min(pts_h[:, 0])))
            hy1 = max(0, int(np.min(pts_h[:, 1])))
            hx2 = min(img_w, int(np.max(pts_h[:, 0])) + 1)
            hy2 = min(img_h, int(np.max(pts_h[:, 1])) + 1)
            if hx2 - hx1 > 8 and hy2 - hy1 > 8:
                pm_h = np.zeros((hy2 - hy1, hx2 - hx1), dtype=np.uint8)
                cv2.fillPoly(pm_h, [pts_h - np.array([hx1, hy1], dtype=np.int32)], 255)
                halo_dark_bg = self._detect_outer_dark_box_around_white_halo(
                    img_np, pm_h, hx1, hy1, inner_k=7, outer_k=21, min_outer_dark=0.80
                )
                if halo_dark_bg is not None:
                    pad_h = 10
                    px1_h, py1_h = max(0, hx1 - pad_h), max(0, hy1 - pad_h)
                    px2_h, py2_h = min(img_w, hx2 + pad_h), min(img_h, hy2 + pad_h)
                    hm = np.zeros((py2_h - py1_h, px2_h - px1_h), dtype=np.uint8)
                    hm[hy1 - py1_h : hy2 - py1_h, hx1 - px1_h : hx2 - px1_h] = pm_h
                    hm_dil = cv2.dilate(hm, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                    p_patch_h = img_np[py1_h:py2_h, px1_h:px2_h]
                    p_gray_h = cv2.cvtColor(p_patch_h, cv2.COLOR_RGB2GRAY)
                    fringe_thr = max(20, int(max(halo_dark_bg)) + 12)
                    hm_clean = (hm > 0) | ((hm_dil > 0) & (p_gray_h > fringe_thr))
                    p_patch_h[hm_clean] = np.array(halo_dark_bg, dtype=np.uint8)
                    rx1_h, ry1_h = max(0, region.x), max(0, region.y)
                    rx2_h, ry2_h = min(img_w, region.x + region.w), min(img_h, region.y + region.h)
                    if rx2_h > rx1_h and ry2_h > ry1_h:
                        rp_h = img_np[ry1_h:ry2_h, rx1_h:rx2_h]
                        rg_h = cv2.cvtColor(rp_h, cv2.COLOR_RGB2GRAY)
                        rp_h[rg_h > fringe_thr] = np.array(halo_dark_bg, dtype=np.uint8)
                    region.mask_pts = None
                    return

        self._strip_partial_mask(img_np, region)

        if region.mask_pts is not None and len(region.mask_pts) >= 3:
            pts = np.asarray(region.mask_pts, dtype=np.int32).reshape(-1, 2)
            bx1 = max(0, int(np.min(pts[:, 0])))
            by1 = max(0, int(np.min(pts[:, 1])))
            bx2 = min(img_w, int(np.max(pts[:, 0])) + 1)
            by2 = min(img_h, int(np.max(pts[:, 1])) + 1)
            bw, bh = bx2 - bx1, by2 - by1

            if bw > 4 and bh > 4:
                local_pts = pts - np.array([bx1, by1], dtype=np.int32)
                poly_mask = np.zeros((bh, bw), dtype=np.uint8)
                cv2.fillPoly(poly_mask, [local_pts], 255)

                erode_px = self._resolve_mask_shrink_px(bw, bh, min_auto=3, max_auto=6)
                ksize = erode_px * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
                eroded = erode_roi_mask(poly_mask, kernel, bx1, by1, bx2, by2, img_w, img_h)
                if np.max(eroded) == 0:
                    eroded = erode_roi_mask(poly_mask, np.ones((3, 3), np.uint8), bx1, by1, bx2, by2, img_w, img_h)
                if np.max(eroded) == 0:
                    eroded = poly_mask

                patch_np = img_np[by1:by2, bx1:bx2]
                text_mask = np.zeros((bh, bw), dtype=np.uint8)
                tx1 = max(0, region.x - bx1)
                ty1 = max(0, region.y - by1)
                tx2 = min(bw, region.x + region.w - bx1)
                ty2 = min(bh, region.y + region.h - by1)
                if tx2 > tx1 and ty2 > ty1:
                    text_mask[ty1:ty2, tx1:tx2] = 255

                ring_pixels = patch_np[(eroded > 0) & (text_mask == 0)]
                if len(ring_pixels) >= 20:
                    bg_color = tuple(int(c) for c in np.median(ring_pixels, axis=0))
                else:
                    inside_pixels = patch_np[eroded > 0]
                    if len(inside_pixels) > 0:
                        bg_color = tuple(int(c) for c in np.median(inside_pixels, axis=0))
                    else:
                        bg_color = self._sample_bg_color_np(img_np, region)

                # Detect semi-transparent / non-solid bubbles (underlying art lines or two-tone bg show through).
                # Exclude a 2px halo around dark ink strokes so anti-aliased text halos in tight white
                # narration boxes never trigger a false-positive translucent classification.
                is_translucent = False
                if np.any(eroded > 0):
                    is_light_est = float(np.mean(bg_color)) > 120.0
                    gray_p = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
                    if is_light_est:
                        ink_bin = gray_p < 155
                        if min(bg_color) >= 225 and np.any(text_mask > 0):
                            c_dist_bg = np.max(
                                np.abs(patch_np.astype(np.int16) - np.array(bg_color, dtype=np.int16)),
                                axis=2,
                            )
                            ink_bin = ink_bin | ((text_mask > 0) & (c_dist_bg > 28))
                    else:
                        ink_bin = gray_p > 105
                    ink_halo = cv2.dilate(ink_bin.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                    pure_bg_px = patch_np[(eroded > 0) & (~ink_halo)]
                    if len(pure_bg_px) >= 20:
                        ni_dist = np.max(
                            np.abs(pure_bg_px.astype(np.int16) - np.array(bg_color, dtype=np.int16)),
                            axis=1,
                        )
                        translucent_thresh = 0.10 if min(bg_color) >= 245 else 0.075
                        is_translucent = float(np.mean(ni_dist > 22)) > translucent_thresh
                    # Non-white tinted/frosted light bubbles (e.g. skin/wall showing through at bg < 246)
                    # are treated as translucent so they fill uniformly with a single clean bubble tone.
                    if not is_translucent and min(bg_color) > 45 and max(bg_color) < 246:
                        is_translucent = True

                    # Guard against false-positive translucent classification when a coarse bubble polygon
                    # overshoots a solid white speech bubble onto a gray panel or colored artwork.
                    if is_translucent and min(bg_color) >= 235 and tx2 > tx1 and ty2 > ty1:
                        solid_t = self._extract_solid_interior_in_eroded(
                            patch_np,
                            eroded,
                            text_mask,
                            bg_color,
                            self._resolve_solid_bg_thresh(bg_color, offwhite_pad=22),
                            ink_halo,
                            tx1,
                            ty1,
                            tx2,
                            ty2,
                        )
                        if solid_t is not None:
                            is_translucent = False

                def _blend_patch_mask(fill_m: np.ndarray, fill_rgb: tuple, blur_k: tuple = (3, 3)) -> None:
                    blurred_m = cv2.GaussianBlur(fill_m.astype(np.float32), blur_k, 0)
                    alpha_m = np.where(fill_m > 0, np.clip(blurred_m, 0, 255) / 255.0, 0.0)[:, :, np.newaxis]
                    rgb_arr = np.array(fill_rgb, dtype=np.float32).reshape(1, 1, 3)
                    img_np[by1:by2, bx1:bx2] = np.clip(
                        patch_np.astype(np.float32) * (1.0 - alpha_m) + rgb_arr * alpha_m, 0, 255
                    ).astype(np.uint8)

                if is_translucent:
                    ring_lap90 = 99.0
                    non_ink_eroded = (eroded > 0) & (~ink_halo)
                    ring_stat_mask = (eroded > 0) & (text_mask == 0)
                    # If the outer ring is narrow/empty (tight mask around a radial glow/gradient),
                    # measure span & smoothness across all non-ink pixels inside the bubble.
                    if int(np.sum(ring_stat_mask)) < max(20, int(0.25 * max(1, int(np.sum(eroded > 0))))) and int(np.sum(non_ink_eroded)) >= 20:
                        ring_stat_mask = non_ink_eroded
                    elif int(np.sum(ring_stat_mask)) < 20 and np.any(eroded > 0):
                        ring_stat_mask = non_ink_eroded
                    if int(np.sum(ring_stat_mask)) >= 20:
                        ring_stat_px = patch_np[ring_stat_mask]
                        ring_span = float(
                            np.max(np.percentile(ring_stat_px, 95, axis=0) - np.percentile(ring_stat_px, 5, axis=0))
                        )
                        lap_mag = np.max(np.abs(cv2.Laplacian(cv2.medianBlur(patch_np, 5), cv2.CV_32F)), axis=2)
                        ring_lap90 = float(np.percentile(lap_mag[ring_stat_mask], 90))
                        bg_sat = max(bg_color) - min(bg_color)
                        bg_mean = float(np.mean(bg_color))
                        # Never misclassify thick brush-ink monochrome SFX bursts as smooth gradient bubbles:
                        # heavy black brush strokes pull median bg_color down to mid-gray and smear into a gray box.
                        er_gray_px = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)[eroded > 0]
                        er_dark_frac = float(np.mean(er_gray_px < 100)) if er_gray_px.size > 0 else 0.0
                        er_white_frac = float(np.mean(er_gray_px >= 235)) if er_gray_px.size > 0 else 0.0
                        is_heavy_ink_mono = bg_sat <= 15 and er_dark_frac >= 0.18
                        is_smooth_gradient = (
                            not is_heavy_ink_mono
                            and ring_lap90 <= 18.0
                            and ring_span >= 25.0
                            and (
                                bg_mean < 120.0
                                or bg_sat >= 55
                                or (min(bg_color) < 185 and ring_span >= 65.0 and ring_lap90 <= 10.0)
                                or (min(bg_color) < 235 and ring_span >= 25.0 and ring_lap90 <= 6.5)
                            )
                        )
                        if is_smooth_gradient:
                            # Guard against solid white bubbles whose coarse mask overshot across a thin
                            # outline onto a flat gray/beige/tinted panel (medianBlur erases thin outlines -> lap90≈0).
                            if bg_sat <= 60 and tx2 > tx1 and ty2 > ty1 and np.any(eroded > 0):
                                g_cand = pure_bg_px if len(pure_bg_px) >= 20 else patch_np[eroded > 0]
                                if len(g_cand) >= 20 and float(np.mean(np.min(g_cand, axis=1) >= 235)) >= 0.35:
                                    g_luma = np.mean(g_cand, axis=1)
                                    g_bright = g_cand[g_luma >= float(np.percentile(g_luma, 65))]
                                    if len(g_bright) >= 10:
                                        w_bg = tuple(int(c) for c in np.median(g_bright, axis=0))
                                        if min(w_bg) >= 235 and (max(w_bg) - min(w_bg)) <= 15:
                                            solid_g = self._extract_solid_interior_in_eroded(
                                                patch_np,
                                                eroded,
                                                text_mask,
                                                w_bg,
                                                self._resolve_solid_bg_thresh(w_bg, offwhite_pad=22),
                                                ink_halo,
                                                tx1,
                                                ty1,
                                                tx2,
                                                ty2,
                                                min_cov=0.70,
                                            )
                                            if solid_g is not None:
                                                self._zero_ignored_neighbors_mask(
                                                    solid_g, bx1, by1, region, other_regions, pad=2
                                                )
                                                _blend_patch_mask(solid_g, w_bg)
                                                return
                            self._clean_smooth_gradient_bubble_np(img_np, region, pts, bg_color)
                            return

                    # Pick ONE clean uniform fill color (avoid Telea multi-color smears and avoid picking
                    # dark artwork showing behind part of a translucent bubble).
                    cand_px = (
                        pure_bg_px
                        if np.any(eroded > 0) and len(pure_bg_px) >= 20
                        else patch_np[eroded > 0]
                    )
                    if len(cand_px) >= 20 and float(np.mean(bg_color)) >= 120.0:
                        luma_c = np.mean(cand_px, axis=1)
                        # Use the brighter half of non-ink background pixels so translucent bubbles over
                        # mixed light skin + dark door/hair resolve to one clean light veil color.
                        hi_thresh = float(np.percentile(luma_c, 65))
                        bright_px = cand_px[luma_c >= hi_thresh]
                        if len(bright_px) >= 10:
                            bg_color = tuple(int(c) for c in np.median(bright_px, axis=0))

                    # Faint/soft/cloud light speech bubbles (no sharp colored artwork showing through):
                    # fill the FULL bubble interior smoothly so it looks like ONE single bubble instead
                    # of stamping a sharp rectangular patch around only the original text box.
                    bg_sat_f = max(bg_color) - min(bg_color)
                    bg_mean_f = float(np.mean(bg_color))
                    pure_white_frac = float(np.mean(np.min(cand_px, axis=1) >= 220)) if len(cand_px) >= 10 else 0.0
                    is_soft_faint_bubble = (
                        bg_mean_f >= 195.0
                        and bg_sat_f <= 25
                        and (ring_lap90 <= 24.0 or pure_white_frac >= 0.35)
                    )

                    if tx2 > tx1 and ty2 > ty1:
                        # Protect outer bubble outlines strictly inside rim_zone only:
                        # never trace dark connected artwork (legs/fingers/hair) inward across text_mask.
                        rim_zone = (poly_mask > 0) & (erode_roi_mask(poly_mask, np.ones((21, 21), np.uint8), bx1, by1, bx2, by2, img_w, img_h) == 0)
                        sat_rim = np.max(patch_np, axis=2).astype(np.int16) - np.min(patch_np, axis=2).astype(np.int16)
                        ol_px = (gray_p < 95) | ((bg_mean_f >= 220.0) & ((gray_p < 155) | ((gray_p < 195) & (sat_rim >= 18))))
                        outline_cand = (ol_px & (rim_zone > 0)).astype(np.uint8)
                        n_ol, lbl_ol, stats_ol, _ = cv2.connectedComponentsWithStats(
                            outline_cand, connectivity=8
                        )
                        outline_barrier = np.zeros_like(eroded)
                        outside_txt_rim = (rim_zone > 0) & (text_mask == 0)
                        for li in range(1, n_ol):
                            if stats_ol[li, cv2.CC_STAT_AREA] >= 12:
                                comp = lbl_ol == li
                                if np.any(comp & outside_txt_rim):
                                    outline_barrier[comp] = 255
                        if np.any(outline_barrier):
                            outline_barrier = cv2.morphologyEx(
                                outline_barrier, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)
                            )
                            outline_barrier = cv2.dilate(outline_barrier, np.ones((3, 3), np.uint8))

                        text_fill = cv2.dilate(text_mask, np.ones((3, 3), np.uint8))
                        # Allow open-interior holes inside text_fill where a detector polygon had a
                        # sawtooth notch, while still stopping strictly at any real dark outline_barrier.
                        allowed = (((eroded > 0) | (text_fill > 0)) & (outline_barrier == 0)).astype(np.uint8)
                        n_al, lbl_al = cv2.connectedComponents(allowed, connectivity=8)
                        inside_outline = allowed * 255
                        if n_al > 1:
                            ins_x = max(0, min(8, (tx2 - tx1) // 6))
                            ins_y = max(0, min(8, (ty2 - ty1) // 6))
                            seed_al = lbl_al[
                                ty1 + ins_y : max(ty1 + ins_y + 1, ty2 - ins_y),
                                tx1 + ins_x : max(tx1 + ins_x + 1, tx2 - ins_x),
                            ]
                            seed_ids = [int(l) for l in np.unique(seed_al) if l > 0]
                            if len(seed_ids) > 1 and bg_mean_f >= 195.0:
                                seed_ids = filter_similar_seed_labels(
                                    lbl_al, gray_p, seed_ids, min_area_frac=0.15, luma_tol=25.0, ref_luma=bg_mean_f
                                )
                            if seed_ids:
                                reachable = np.isin(lbl_al, seed_ids).astype(np.uint8) * 255
                                if int(np.sum(reachable & (text_mask > 0))) >= 0.25 * max(
                                    1, int(np.sum(text_mask > 0))
                                ):
                                    inside_outline = reachable

                        if is_soft_faint_bubble:
                            # If bright_px upgraded bg_color from an exterior gray ring to a true solid white
                            # bubble, constrain fill strictly to that white interior so outlines & gray panels stay intact.
                            solid_s = None
                            if min(bg_color) >= 235:
                                solid_s = self._extract_solid_interior_in_eroded(
                                    patch_np,
                                    eroded,
                                    text_mask,
                                    bg_color,
                                    self._resolve_solid_bg_thresh(bg_color, offwhite_pad=22),
                                    ink_halo,
                                    tx1,
                                    ty1,
                                    tx2,
                                    ty2,
                                    min_cov=0.70,
                                )
                            if solid_s is not None:
                                fill_mask = solid_s
                                is_translucent = False
                            else:
                                # Fill the WHOLE faint/cloud bubble seamlessly as one single bubble!
                                fill_mask = cv2.bitwise_and(eroded, inside_outline)
                                if not np.any(fill_mask):
                                    fill_mask = eroded
                            self._zero_ignored_neighbors_mask(fill_mask, bx1, by1, region, other_regions, pad=2)
                        else:
                            fill_mask = cv2.bitwise_and(text_fill, inside_outline)
                            if not np.any(fill_mask):
                                fill_mask = cv2.bitwise_and(eroded, inside_outline)
                            if not np.any(fill_mask):
                                fill_mask = eroded
                    else:
                        fill_mask = eroded
                    _blend_patch_mask(fill_mask, bg_color, blur_k=(7, 7) if is_soft_faint_bubble else (3, 3))
                else:
                    fill_mask = eroded
                    if tx2 > tx1 and ty2 > ty1:
                        color_dist = np.max(
                            np.abs(patch_np.astype(np.int16) - np.array(bg_color, dtype=np.int16)),
                            axis=2,
                        )
                        # Tight threshold for bright white bubbles so thin black outlines never bleed into light exterior
                        bg_thresh = self._resolve_solid_bg_thresh(bg_color, offwhite_pad=22)
                        bg_like = ((eroded > 0) & (color_dist <= bg_thresh)).astype(np.uint8)
                        num_lbls, lbl_map = cv2.connectedComponents(bg_like, connectivity=8)
                        if num_lbls > 1:
                            # Inset seed box slightly so corner pixels outside the bubble curve don't seed exterior labels
                            ins_x = max(0, min(6, (tx2 - tx1) // 8))
                            ins_y = max(0, min(6, (ty2 - ty1) // 8))
                            seed_lbls = lbl_map[ty1 + ins_y : max(ty1 + ins_y + 1, ty2 - ins_y), tx1 + ins_x : max(tx1 + ins_x + 1, tx2 - ins_x)]
                            unique_lbls = [int(l) for l in np.unique(seed_lbls) if l > 0]
                            if not unique_lbls:
                                unique_lbls = [int(l) for l in np.unique(lbl_map[ty1:ty2, tx1:tx2]) if l > 0]
                            if len(unique_lbls) > 1:
                                gray_s = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
                                luma_tol = 12.0 if min(bg_color) >= 240 else 22.0
                                unique_lbls = filter_similar_seed_labels(
                                    lbl_map, gray_s, unique_lbls, min_area_frac=0.15, luma_tol=luma_tol
                                )
                            if unique_lbls:
                                if len(unique_lbls) == 1:
                                    interior = (lbl_map == unique_lbls[0]).astype(np.uint8) * 255
                                else:
                                    lut = np.zeros(num_lbls, dtype=np.uint8)
                                    for l in unique_lbls:
                                        lut[l] = 255
                                    interior = lut[lbl_map]
                                interior = close_clipped_edge_bays(
                                    interior,
                                    by1 == 0 or float(np.mean(poly_mask[0, :] > 0)) >= 0.35,
                                    by2 >= img_h or float(np.mean(poly_mask[-1, :] > 0)) >= 0.35,
                                    bx1 == 0,
                                    bx2 >= img_w,
                                )
                                contours, _ = cv2.findContours(
                                    interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                                )
                                if contours:
                                    filled = np.zeros_like(interior)
                                    cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)
                                    filled = cv2.bitwise_and(filled, eroded)
                                    text_area = max(1, int(np.sum(text_mask > 0)))
                                    covered = int(np.sum((filled > 0) & (text_mask > 0)))
                                    if covered >= 0.65 * text_area:
                                        fill_mask = filled

                    # Snap solid fill strictly inside the real dark bubble outline so coarse masks never creep out
                    fill_mask = self._clip_mask_to_bubble_outline(
                        patch_np, fill_mask, region, bx1, by1, img_size=(img_w, img_h)
                    )

                    # Recover leftover text strokes inside (eroded & text_mask) that faint scan tints
                    # (e.g. pale-pink white-out diff ~31-32 vs solid_bg_threshold=30) carved out of solid fill,
                    # and on smooth pure-white bubbles also recover thin border-touching glyph stubs (e.g. 哥/是).
                    if min(bg_color) >= 220 and tx2 > tx1 and ty2 > ty1 and np.any(eroded > 0):
                        gray_rec = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
                        uncov_t = (eroded > 0) & (text_mask > 0) & (fill_mask == 0)
                        if np.any(uncov_t & (gray_rec < 165)):
                            rim_rec = poly_mask == 0
                            if by1 > 0:
                                rim_rec[0, :] = True
                            if by2 < img_h:
                                rim_rec[-1, :] = True
                            if bx1 > 0:
                                rim_rec[:, 0] = True
                            if bx2 < img_w:
                                rim_rec[:, -1] = True
                            dark_rec = (gray_rec < 155).astype(np.uint8)
                            nd_r, ld_r = cv2.connectedComponents(dark_rec, connectivity=8)
                            ext_ids_r = [int(l) for l in np.unique(ld_r[rim_rec]) if l > 0] if nd_r > 1 else []
                            ext_dark_r = np.isin(ld_r, ext_ids_r) if ext_ids_r else np.zeros_like(dark_rec, dtype=bool)
                            iso_ink_r = uncov_t & (dark_rec > 0) & (~ext_dark_r)
                            if np.any(iso_ink_r):
                                iso_dil = cv2.dilate(
                                    iso_ink_r.astype(np.uint8) * 255,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)),
                                )
                                ext_prot = cv2.dilate(ext_dark_r.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
                                iso_dil[(eroded == 0) | ext_prot] = 0
                                fill_mask = np.maximum(fill_mask, iso_dil)
                            # Smooth pure-white oval: recover thin glyph strokes inside eroded & text_mask
                            # even if their tip barely touches the bubble's black border (skip thick hair/walls).
                            if min(bg_color) >= 240 and not self._is_jagged_mask(region.mask_pts):
                                deep_er = erode_roi_mask(
                                    poly_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), bx1, by1, bx2, by2, img_w, img_h
                                )
                                stub_zone = (deep_er > 0) & (text_mask > 0) & (fill_mask == 0) & (dark_rec > 0)
                                if np.any(stub_zone):
                                    stroke_dt = cv2.distanceTransform(dark_rec, cv2.DIST_L2, 5)
                                    thin_stub = stub_zone & (stroke_dt <= 4.5)
                                    if np.any(thin_stub):
                                        stub_dil = cv2.dilate(
                                            thin_stub.astype(np.uint8) * 255,
                                            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
                                        )
                                        stub_dil[deep_er == 0] = 0
                                        fill_mask = np.maximum(fill_mask, stub_dil)

                    # Do not let cleaning a bubble creep into a neighbor bubble that is marked skip_inpaint
                    # (while protecting this active region's own text box from overlapping ignored duplicates)
                    self._zero_ignored_neighbors_mask(fill_mask, bx1, by1, region, other_regions, pad=2)

                    _blend_patch_mask(fill_mask, bg_color)

                # Safety net: if mask_pts missed part of region.bbox (e.g., partial/clipped
                # bubble contour), also clean any uncovered interior of region.bbox so raw
                # source text is never left visible behind translated text.
                rx1 = max(0, region.x)
                ry1 = max(0, region.y)
                rx2 = min(img_w, region.x + region.w)
                ry2 = min(img_h, region.y + region.h)
                if rx2 > rx1 and ry2 > ry1:
                    covered_box = np.zeros((ry2 - ry1, rx2 - rx1), dtype=np.uint8)
                    ix1, iy1 = max(rx1, bx1), max(ry1, by1)
                    ix2, iy2 = min(rx2, bx2), min(ry2, by2)
                    if ix2 > ix1 and iy2 > iy1:
                        covered_box[iy1 - ry1 : iy2 - ry1, ix1 - rx1 : ix2 - rx1] = (
                            fill_mask[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1] > 0
                        ).astype(np.uint8) * 255
                    uncovered = covered_box == 0
                    safe_interior = None
                    ext_outline_u = None
                    if int(np.sum(uncovered)) > 16:
                        r_patch = img_np[ry1:ry2, rx1:rx2]
                        if is_translucent:
                            r_gray = cv2.cvtColor(r_patch, cv2.COLOR_RGB2GRAY)
                            r_lmg = cv2.medianBlur(r_gray, 31)
                            r_lmrgb = cv2.medianBlur(r_patch, 31)
                            r_drgb = np.max(np.abs(r_patch.astype(np.int16) - r_lmrgb.astype(np.int16)), axis=2)
                            is_light_bg = float(np.mean(bg_color)) >= 120.0
                            if is_light_bg:
                                r_dt = np.maximum(95, np.minimum(145, r_lmg.astype(np.int16) - 24))
                                r_raw = (r_gray < r_dt) | (r_drgb > 26)
                            else:
                                r_lt = np.minimum(165, np.maximum(130, r_lmg.astype(np.int16) + 22))
                                r_raw = (r_gray > r_lt) | (r_drgb > 26)

                            flat_top_seam = (
                                by1 > 4
                                and float(np.mean(poly_mask[0, :] > 0)) >= 0.20
                                and abs(ry1 - by1) <= 8
                            )
                            flat_bot_seam = (
                                by2 < img_h - 4
                                and float(np.mean(poly_mask[-1, :] > 0)) >= 0.20
                                and abs(ry2 - by2) <= 8
                            )
                            raw_u = (uncovered & r_raw).astype(np.uint8) * 255
                            if np.any(raw_u):
                                # Detect continuous bubble outlines / panel lines extending well outside region.bbox
                                pad_m = 14
                                px1 = max(0, rx1 - pad_m)
                                py1 = max(0, ry1 - pad_m)
                                px2 = min(img_w, rx2 + pad_m)
                                py2 = min(img_h, ry2 + pad_m)
                                p_rgb_u = img_np[py1:py2, px1:px2]
                                p_gray = cv2.cvtColor(p_rgb_u, cv2.COLOR_RGB2GRAY)
                                if min(bg_color) >= 220:
                                    p_sat_u = np.max(p_rgb_u, axis=2).astype(np.int16) - np.min(p_rgb_u, axis=2).astype(np.int16)
                                    p_dark = ((p_gray < 155) | ((p_gray < 195) & (p_sat_u >= 18))).astype(np.uint8)
                                else:
                                    p_dark = (p_gray < 95).astype(np.uint8)
                                in_rbox = np.zeros_like(p_dark, dtype=bool)
                                in_rbox[ry1 - py1 : ry2 - py1, rx1 - px1 : rx2 - px1] = True
                                margin_far = np.ones_like(p_dark, dtype=bool)
                                m_pad = 8
                                mx0 = max(0, rx1 - m_pad - px1)
                                my0 = max(0, ry1 - m_pad - py1)
                                mx1 = min(px2 - px1, rx2 + m_pad - px1)
                                my1 = min(py2 - py1, ry2 + m_pad - py1)
                                margin_far[my0:my1, mx0:mx1] = False
                                if flat_top_seam:
                                    margin_far[: max(0, ry1 - py1), :] = False
                                if flat_bot_seam:
                                    margin_far[min(py2 - py1, ry2 - py1) :, :] = False
                                n_pd, lbl_pd = cv2.connectedComponents(p_dark, connectivity=8)
                                ext_outline_box = np.zeros_like(raw_u)
                                if n_pd > 1 and np.any(margin_far):
                                    ext_ids = [int(l) for l in np.unique(lbl_pd[margin_far]) if l > 0]
                                    if ext_ids:
                                        ext_full = np.isin(lbl_pd, ext_ids).astype(np.uint8) * 255
                                        ext_outline_box = ext_full[
                                            ry1 - py1 : ry2 - py1, rx1 - px1 : rx2 - px1
                                        ]
                                        ext_outline_box = cv2.dilate(
                                            ext_outline_box, np.ones((3, 3), np.uint8)
                                        )

                                # Preserve long edge-spanning panel borders and external bubble outlines
                                rh_u, rw_u = raw_u.shape
                                n_ru, lbl_ru, stats_ru, _ = cv2.connectedComponentsWithStats(raw_u, connectivity=8)
                                clean_u = np.zeros_like(raw_u)
                                for li in range(1, n_ru):
                                    cx_u, cy_u, cw_u, ch_u, ca_u = stats_ru[li]
                                    touches_u = cx_u <= 1 or cy_u <= 1 or (cx_u + cw_u) >= rw_u - 1 or (cy_u + ch_u) >= rh_u - 1
                                    is_long_border = touches_u and (
                                        (cw_u >= rw_u * 0.70 and ch_u <= 10)
                                        or (ch_u >= rh_u * 0.70 and cw_u <= 10)
                                    )
                                    comp_u = lbl_ru == li
                                    ext_overlap = int(np.sum(comp_u & (ext_outline_box > 0)))
                                    is_mostly_ext = ext_overlap >= max(6, int(0.65 * ca_u))
                                    if not is_long_border and not is_mostly_ext and ca_u >= 4:
                                        clean_u[comp_u] = 255
                                if np.any(clean_u):
                                    clean_u = cv2.dilate(clean_u, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
                                    clean_u[~uncovered] = 0
                                    if np.any(ext_outline_box):
                                        clean_u[ext_outline_box > 0] = 0
                                    if np.any(clean_u):
                                        r_patch[clean_u > 0] = bg_color
                        else:
                            # Solid bubble uncovered lobe: ONLY fill pixels connected inside bg_like interior
                            # without crossing any rim-connected dark bubble outline or panel border.
                            r_dist = np.max(
                                np.abs(r_patch.astype(np.int16) - np.array(bg_color, dtype=np.int16)),
                                axis=2,
                            )
                            bg_thresh_u = self._resolve_solid_bg_thresh(bg_color, offwhite_pad=18)
                            # Keep pure-white bubbles tight so very light gray panels (e.g. 235 vs 254) never bleed in
                            if min(bg_color) >= 245:
                                bg_thresh_u = min(bg_thresh_u, 14)
                            ext_outline_u = self._build_ext_outline_barrier(
                                img_np, rx1, ry1, rx2, ry2, pad_m=14, allow_colored=(min(bg_color) >= 220)
                            )
                            bg_like_box = ((r_dist <= bg_thresh_u) & (ext_outline_u == 0)).astype(np.uint8) * 255
                            # Allow only a tiny 1-2px step strictly inside the outline barrier (never jumping a 3px border)
                            covered_safe = ((covered_box > 0) & (ext_outline_u == 0)).astype(np.uint8) * 255
                            covered_bridge = (
                                cv2.dilate(covered_safe, np.ones((5, 5), np.uint8))
                                if np.any(covered_safe > 0)
                                else covered_safe
                            )
                            bridge_seeds = (covered_safe > 0) | (
                                (covered_bridge > 0) & (bg_like_box > 0) & (ext_outline_u == 0)
                            )
                            seed_union = (bridge_seeds | (bg_like_box > 0)).astype(np.uint8) * 255
                            seed_union[ext_outline_u > 0] = 0
                            n_u, lbl_u = cv2.connectedComponents(seed_union, connectivity=8)
                            safe_interior = np.zeros_like(covered_box)
                            if n_u > 1 and np.any(bridge_seeds):
                                touching = [int(l) for l in np.unique(lbl_u[bridge_seeds]) if l > 0]
                                if touching:
                                    comp_u = np.isin(lbl_u, touching).astype(np.uint8) * 255
                                    comp_u = close_clipped_edge_bays(
                                        comp_u, ry1 == 0, ry2 >= img_h, rx1 == 0, rx2 >= img_w
                                    )
                                    u_contours, _ = cv2.findContours(
                                        comp_u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                                    )
                                    if u_contours:
                                        cv2.drawContours(safe_interior, u_contours, -1, 255, cv2.FILLED)
                                    safe_interior[ext_outline_u > 0] = 0
                            fill_u = (safe_interior > 0) & uncovered
                            if np.any(fill_u):
                                r_patch[fill_u] = bg_color
                            # Bridge narrow glyph-sized inward notches where text (e.g. colored 'A' in 'Arisa'
                            # or 'e' near a narration box border) touches the outline inside poly_mask,
                            # using zero-padded morphology + full-polygon erosion so box borders at rx1/rx2 stay intact.
                            if (
                                (not is_translucent)
                                and min(bg_color) >= 220
                                and np.any(safe_interior > 0)
                            ):
                                pad_nc = 8
                                si_pad = cv2.copyMakeBorder(
                                    safe_interior, pad_nc, pad_nc, pad_nc, pad_nc, cv2.BORDER_CONSTANT, value=0
                                )
                                nc_pad = cv2.morphologyEx(
                                    si_pad,
                                    cv2.MORPH_CLOSE,
                                    cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)),
                                )
                                notch_closed = nc_pad[pad_nc:-pad_nc, pad_nc:-pad_nc]
                                poly_er_full = erode_roi_mask(
                                    poly_mask, np.ones((7, 7), np.uint8), bx1, by1, bx2, by2, img_w, img_h
                                )
                                poly_inner = np.zeros_like(safe_interior, dtype=bool)
                                if ix2 > ix1 and iy2 > iy1:
                                    poly_inner[iy1 - ry1 : iy2 - ry1, ix1 - rx1 : ix2 - rx1] = (
                                        poly_er_full[iy1 - by1 : iy2 - by1, ix1 - bx1 : ix2 - bx1] > 0
                                    )
                                notch_cand = (notch_closed > 0) & (safe_interior == 0) & poly_inner
                                if np.any(notch_cand):
                                    n_nc, lbl_nc, st_nc, _ = cv2.connectedComponentsWithStats(
                                        notch_cand.astype(np.uint8), connectivity=8
                                    )
                                    clean_notch = np.zeros_like(safe_interior)
                                    for ni in range(1, n_nc):
                                        nw = int(st_nc[ni, cv2.CC_STAT_WIDTH])
                                        nh = int(st_nc[ni, cv2.CC_STAT_HEIGHT])
                                        na = int(st_nc[ni, cv2.CC_STAT_AREA])
                                        if 4 <= na <= 650 and min(nw, nh) <= 24:
                                            clean_notch[lbl_nc == ni] = 255
                                    if np.any(clean_notch):
                                        self._zero_ignored_neighbors_mask(
                                            clean_notch, rx1, ry1, region, other_regions, pad=2
                                        )
                                        r_patch[clean_notch > 0] = bg_color
                                        safe_interior[clean_notch > 0] = 255
                    else:
                        safe_interior = None
                    # Final zero-leftover-text pass for solid bubbles: catch any isolated interior ink stroke
                    # left inside region.bbox (e.g. thick punctuation/tail glyphs right inside the bubble rim)
                    # without ever touching connected exterior outlines or panel borders.
                    if (not is_translucent) or float(np.mean(bg_color)) >= 195.0:
                        res_ink = self._extract_residual_text_ink_mask(img_np, rx1, ry1, rx2, ry2)
                        if res_ink is not None and np.any(res_ink):
                            if not is_translucent:
                                base_res = (covered_box > 0) | (safe_interior > 0) if safe_interior is not None else (covered_box > 0)
                                allowed_res = cv2.dilate(base_res.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
                                if ext_outline_u is not None:
                                    allowed_res &= ext_outline_u == 0
                                res_ink[~allowed_res] = 0
                            self._zero_ignored_neighbors_mask(res_ink, rx1, ry1, region, other_regions, pad=2)
                            r_patch_now = img_np[ry1:ry2, rx1:rx2]
                            r_dist2 = np.max(
                                np.abs(r_patch_now.astype(np.int16) - np.array(bg_color, dtype=np.int16)),
                                axis=2,
                            )
                            target_res = (res_ink > 0) & (r_dist2 > 18)
                            if np.any(target_res):
                                r_patch_now[target_res] = bg_color
                    # Clean narrow vertical glyph tips (<=12px wide) that poke up to 10px across
                    # a flat split seam into an adjacent panel bar (e.g. Page 9 'ー' bottom tip).
                    if (
                        is_translucent
                        and by2 < img_h - 4
                        and float(np.mean(poly_mask[-1, :] > 0)) >= 0.20
                        and abs(ry2 - by2) <= 8
                        and ry2 + 2 < img_h
                    ):
                        sy1, sy2 = max(0, ry2 - 2), min(img_h, ry2 + 28)
                        sp = img_np[sy1:sy2, rx1:rx2]
                        sg = cv2.cvtColor(sp, cv2.COLOR_RGB2GRAY)
                        s_dark = (sg < 70).astype(np.uint8)
                        n_sd, lbl_sd, st_sd, _ = cv2.connectedComponentsWithStats(s_dark, connectivity=8)
                        tip_m = np.zeros_like(s_dark, dtype=np.uint8)
                        for si in range(1, n_sd):
                            sx, sy, sw, sh, sa = st_sd[si]
                            if sy <= 6 and sw <= 12 and sh <= 22 and sa >= 4 and (sy + sh) < (sy2 - sy1):
                                tip_m[lbl_sd == si] = 255
                        if np.any(tip_m):
                            tip_m = cv2.dilate(tip_m, np.ones((3, 3), np.uint8))
                            img_np[sy1:sy2, rx1:rx2] = cv2.inpaint(sp, tip_m, 3, cv2.INPAINT_TELEA)
                return

        floating_style = str(self.cfg.get("floating_text_style", "default") or "default").strip().lower()

        # Maskless region inside a solid black/dark narration box where dark text has a white halo/glow:
        # erase the white halo + text cleanly back to the surrounding dark box color (so renderer draws white text).
        maskless_halo_bg = self._detect_maskless_dark_box_white_halo(img_np, region)
        if maskless_halo_bg is not None:
            rx1_h, ry1_h = max(0, region.x), max(0, region.y)
            rx2_h, ry2_h = min(img_w, region.x + region.w), min(img_h, region.y + region.h)
            pad_h = 4
            fx1_h, fy1_h = max(0, rx1_h - pad_h), max(0, ry1_h - pad_h)
            fx2_h, fy2_h = min(img_w, rx2_h + pad_h), min(img_h, ry2_h + pad_h)
            if fx2_h > fx1_h and fy2_h > fy1_h:
                rp_h = img_np[fy1_h:fy2_h, fx1_h:fx2_h]
                rg_h = cv2.cvtColor(rp_h, cv2.COLOR_RGB2GRAY)
                fringe_thr = max(20, int(max(maskless_halo_bg)) + 12)
                rp_h[rg_h > fringe_thr] = np.array(maskless_halo_bg, dtype=np.uint8)
                if getattr(region, "bubble_id", -1) == -1 and floating_style == "box_border":
                    region._box_border_cleaned = (fx1_h, fy1_h, fx2_h, fy2_h, maskless_halo_bg)
            return

        in_existing_bubble = False
        if floating_style == "box_border" and getattr(region, "bubble_id", -1) == -1 and region.mask_pts is None:
            in_existing_bubble = self._is_region_in_existing_bubble(img_np, region, other_regions=other_regions)
            x1, y1, x2, y2 = region.bbox
            pad = 4
            fx1 = max(0, x1 - pad)
            fy1 = max(0, y1 - pad)
            fx2 = min(img_w, x2 + pad)
            fy2 = min(img_h, y2 + pad)
            if in_existing_bubble:
                if hasattr(region, "_box_border_cleaned"):
                    delattr(region, "_box_border_cleaned")
            else:
                if fx2 > fx1 and fy2 > fy1:
                    self._paint_box_border_patch(img_np, region, fx1, fy1, fx2, fy2)
                return

        # If no bubble polygon is attached (free-floating or unsegmented angled bubble),
        # use the oriented text segmentation polygon only when it covers the full region box.
        t_mask_pts = getattr(region, "text_mask_pts", None)
        if not in_existing_bubble and t_mask_pts is not None and len(t_mask_pts) >= 3:
            pts = np.asarray(t_mask_pts, dtype=np.int32).reshape(-1, 2)
            pw = int(np.max(pts[:, 0]) - np.min(pts[:, 0]))
            ph = int(np.max(pts[:, 1]) - np.min(pts[:, 1]))
            if pw >= 0.7 * max(1, region.w) and ph >= 0.7 * max(1, region.h):
                pad = 6
                tx1 = max(0, min(region.x, int(np.min(pts[:, 0]))) - pad)
                ty1 = max(0, min(region.y, int(np.min(pts[:, 1]))) - pad)
                tx2 = min(img_w, max(region.x + region.w, int(np.max(pts[:, 0])) + 1) + pad)
                ty2 = min(img_h, max(region.y + region.h, int(np.max(pts[:, 1])) + 1) + pad)
                tw, th = tx2 - tx1, ty2 - ty1
                if tw > 4 and th > 4:
                    local_pts = pts - np.array([tx1, ty1], dtype=np.int32)
                    raw_poly = np.zeros((th, tw), dtype=np.uint8)
                    cv2.fillPoly(raw_poly, [local_pts], 255)
                    fill_mask = cv2.dilate(raw_poly, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
                    ring = cv2.dilate(fill_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) - fill_mask
                    patch_np = img_np[ty1:ty2, tx1:tx2]
                    ring_pixels = patch_np[ring > 0]
                    bg_color = (
                        tuple(int(c) for c in np.median(ring_pixels, axis=0))
                        if len(ring_pixels) >= 15
                        else self._sample_bg_color_np(img_np, region)
                    )
                    # Guard against thick white cloud halos around black text inside a solid black box
                    if min(bg_color) >= 165:
                        halo_dark_bg = self._detect_outer_dark_box_around_white_halo(
                            img_np, fill_mask, tx1, ty1, inner_k=11, outer_k=29, min_outer_dark=0.78, check_shape=False
                        )
                        if halo_dark_bg is not None:
                            bg_color = halo_dark_bg
                            fill_mask = cv2.dilate(fill_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
                    blurred = cv2.GaussianBlur(fill_mask.astype(np.float32), (5, 5), 0)
                    alpha = np.where(fill_mask > 0, np.clip(blurred, 0, 255) / 255.0, 0.0)[:, :, np.newaxis]
                    bg_arr = np.array(bg_color, dtype=np.float32).reshape(1, 1, 3)
                    blended = patch_np.astype(np.float32) * (1.0 - alpha) + bg_arr * alpha
                    img_np[ty1:ty2, tx1:tx2] = np.clip(blended, 0, 255).astype(np.uint8)
                    return

        x1, y1, x2, y2 = region.bbox
        pad = 4
        fx1 = max(0, x1 - pad)
        fy1 = max(0, y1 - pad)
        fx2 = min(img_w, x2 + pad)
        fy2 = min(img_h, y2 + pad)

        patch_w = fx2 - fx1
        patch_h = fy2 - fy1
        if patch_w <= 0 or patch_h <= 0:
            return

        patch_np_u8 = img_np[fy1:fy2, fx1:fx2]

        if use_segmentation and global_mask is not None:
            bg_color = self._sample_bg_color_np(img_np, region)
            patch_mask_np = global_mask[fy1:fy2, fx1:fx2].astype(np.float32)
            mask_np = cv2.GaussianBlur(patch_mask_np, (3, 3), 0)
        else:
            if in_existing_bubble:
                safe_bg, safe_mask = self._extract_existing_bubble_safe_mask(patch_np_u8)
                if safe_mask is not None and np.any(safe_mask > 0):
                    bg_color = safe_bg
                    blurred = cv2.GaussianBlur(safe_mask.astype(np.float32), (3, 3), 0)
                    mask_np = np.where(safe_mask > 0, np.clip(blurred, 0, 255), 0.0)
                else:
                    bg_color, constrained_mask = self._extract_constrained_bubble_fill(patch_np_u8, img_np, region)
                    if constrained_mask is not None:
                        blurred = cv2.GaussianBlur(constrained_mask.astype(np.float32), (3, 3), 0)
                        mask_np = np.where(constrained_mask > 0, np.clip(blurred, 0, 255), 0.0)
                    elif floating_style == "box_border":
                        # Never silently leave raw source text uncleaned behind translated text
                        self._paint_box_border_patch(img_np, region, fx1, fy1, fx2, fy2)
                        return
                    else:
                        return
            else:
                bg_color, constrained_mask = self._extract_constrained_bubble_fill(patch_np_u8, img_np, region)
                if constrained_mask is not None:
                    blurred = cv2.GaussianBlur(constrained_mask.astype(np.float32), (3, 3), 0)
                    mask_np = np.where(constrained_mask > 0, np.clip(blurred, 0, 255), 0.0)
                else:
                    mask_np = np.full((patch_h, patch_w), 255.0, dtype=np.float32)
                    feather = min(6, patch_w // 2, patch_h // 2)
                    for i in range(feather):
                        alpha_val = 255.0 * (i / 6.0)
                        mask_np[i, i : patch_w - i] = alpha_val
                        mask_np[patch_h - 1 - i, i : patch_w - i] = alpha_val
                        mask_np[i : patch_h - i, i] = alpha_val
                        mask_np[i : patch_h - i, patch_w - 1 - i] = alpha_val
                    mask_np = cv2.GaussianBlur(mask_np, (5, 5), 0)

        alpha = (np.clip(mask_np, 0, 255) / 255.0)[:, :, np.newaxis]
        bg_arr = np.array(bg_color, dtype=np.float32).reshape(1, 1, 3)
        patch_np = patch_np_u8.astype(np.float32)
        img_np[fy1:fy2, fx1:fx2] = np.clip(patch_np * (1.0 - alpha) + bg_arr * alpha, 0, 255).astype(np.uint8)

    def _paint_box_border_patch(
        self, img_np: np.ndarray, region: BubbleRegion, fx1: int, fy1: int, fx2: int, fy2: int
    ) -> None:
        """Oval-fill the enclosing speech-bubble patch and record `_box_border_cleaned` for border drawing."""
        import cv2
        from core.pipeline.renderer import RendererMixin

        edge_bg = self._sample_bg_color_np(img_np, region)
        if min(edge_bg) >= 195:
            edge_bg = (255, 255, 255)
        elif max(edge_bg) <= 45:
            edge_bg = (0, 0, 0)
        elif max(edge_bg) <= 110:
            # Tilted dark bars can contaminate the axis-aligned rim sample with adjacent art;
            # snap to pure black when the interior is overwhelmingly solid black.
            img_h, img_w = img_np.shape[:2]
            patch = img_np[max(0, region.y) : min(img_h, region.y + region.h), max(0, region.x) : min(img_w, region.x + region.w)]
            if patch.size > 0:
                p_max = np.max(patch, axis=2)
                if float(np.median(p_max)) <= 25.0 and float(np.mean(p_max <= 45)) >= 0.60:
                    edge_bg = (0, 0, 0)
        img_h, img_w = img_np.shape[:2]
        shape_name, (ox1, oy1, ox2, oy2) = RendererMixin._choose_min_area_box_shape(
            img_np, region, fx1, fy1, fx2, fy2
        )
        if shape_name == "rect":
            # Tight rounded rectangle hiding the full original text box with minimal excess area.
            rw_r, rh_r = max(1, ox2 - ox1), max(1, oy2 - oy1)
            rad = RendererMixin._box_border_rect_radius(rw_r, rh_r)
            from PIL import ImageDraw
            rm = Image.new("L", (rw_r, rh_r), 0)
            ImageDraw.Draw(rm).rounded_rectangle([0, 0, rw_r - 1, rh_r - 1], radius=rad, fill=255)
            shape_mask = np.asarray(rm)
        else:
            oval_w = max(1, ox2 - ox1)
            oval_h = max(1, oy2 - oy1)
            # Fill strictly inside the min-area oval so no square corners stick out past the border.
            shape_mask = np.zeros((oval_h, oval_w), dtype=np.uint8)
            cv2.ellipse(
                shape_mask,
                (oval_w // 2, oval_h // 2),
                (max(1, oval_w // 2), max(1, oval_h // 2)),
                0,
                0,
                360,
                255,
                -1,
            )
        patch_dst = img_np[oy1:oy2, ox1:ox2]
        patch_dst[shape_mask > 0] = np.array(edge_bg, dtype=np.uint8)
        region._box_border_cleaned = (ox1, oy1, ox2, oy2, edge_bg)
        region._box_border_shape = shape_name

    @classmethod
    def _detect_maskless_dark_box_white_halo(
        cls, img_np: np.ndarray, region: BubbleRegion
    ) -> Optional[tuple]:
        """Detect white-haloed dark text inside a solid black box when detector/segmenter returned no mask."""
        import cv2

        img_h, img_w = img_np.shape[:2]
        rx1, ry1 = max(0, int(region.x)), max(0, int(region.y))
        rx2, ry2 = min(img_w, int(region.x + region.w)), min(img_h, int(region.y + region.h))
        if rx2 - rx1 < 8 or ry2 - ry1 < 8:
            return None

        box_gray = cv2.cvtColor(img_np[ry1:ry2, rx1:rx2], cv2.COLOR_RGB2GRAY)
        if float(np.mean(box_gray < 120)) < 0.03 or float(np.mean(box_gray >= 165)) < 0.12:
            return None

        bright_m = cv2.morphologyEx(
            (box_gray >= 165).astype(np.uint8) * 255,
            cv2.MORPH_CLOSE,
            np.ones((7, 7), np.uint8),
        )
        return cls._detect_outer_dark_box_around_white_halo(
            img_np, bright_m, rx1, ry1, inner_k=5, outer_k=19, min_outer_dark=0.78, check_shape=True
        )

    @staticmethod
    def _detect_outer_dark_box_around_white_halo(
        img_np: np.ndarray,
        mask_2d: np.ndarray,
        bx1: int,
        by1: int,
        inner_k: int = 7,
        outer_k: int = 21,
        min_outer_dark: float = 0.80,
        check_shape: bool = True,
    ) -> Optional[tuple]:
        """
        Return the surrounding dark-box RGB (e.g. (0, 0, 0)) when *mask_2d* is actually a white
        cloud/outline halo around dark text sitting inside a solid black narration box
        (distinguishing it from smooth white oval/figure-8 bubbles on dark backgrounds).
        """
        import cv2

        if mask_2d is None or not np.any(mask_2d > 0):
            return None
        mh, mw = mask_2d.shape[:2]
        img_h, img_w = img_np.shape[:2]

        is_smooth_candidate = False
        if check_shape:
            cnts, _ = cv2.findContours((mask_2d > 0).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                return None
            big = max(cnts, key=cv2.contourArea)
            area = float(cv2.contourArea(big))
            perim = float(cv2.arcLength(big, True))
            if area < 100.0 or perim < 1.0:
                return None
            circ = (4.0 * np.pi * area) / (perim * perim)
            hull = cv2.convexHull(big)
            hull_area = max(1.0, float(cv2.contourArea(hull)))
            hull_perim = max(1.0, float(cv2.arcLength(hull, True)))
            solidity = area / hull_area
            convexity = hull_perim / perim
            # Dense multi-column white halos can pack into higher solidity/circularity than single-column
            # halos; mark high-roundness candidates so we verify tight glyph-halo distance below.
            if circ >= 0.58 or solidity >= 0.90:
                if circ >= 0.72 and solidity >= 0.965 and convexity >= 0.94:
                    return None
                is_smooth_candidate = True

        pad = outer_k // 2 + 2
        px1 = max(0, bx1 - pad)
        py1 = max(0, by1 - pad)
        px2 = min(img_w, bx1 + mw + pad)
        py2 = min(img_h, by1 + mh + pad)
        full_m = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        full_m[by1 - py1 : by1 - py1 + mh, bx1 - px1 : bx1 - px1 + mw] = (mask_2d > 0).astype(np.uint8) * 255

        inner_d = cv2.dilate(full_m, np.ones((inner_k, inner_k), np.uint8)) > 0
        outer_d = cv2.dilate(full_m, np.ones((outer_k, outer_k), np.uint8)) > 0
        outer_band = outer_d & (~inner_d)
        if int(np.sum(outer_band)) < 30:
            return None

        patch = img_np[py1:py2, px1:px2]
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY)
        if float(np.mean(gray[outer_band] < 40)) < min_outer_dark:
            return None
        if float(np.median(gray[outer_band])) > 25.0:
            return None

        # Verify mask actually contains dark text strokes (not a blank white shape)
        dark_px = (full_m > 0) & (gray < 120)
        ink_frac = float(np.mean(dark_px[full_m > 0]))
        if ink_frac < 0.03:
            return None

        if is_smooth_candidate:
            # A real white speech bubble has broad unmarked white space far from glyph strokes;
            # a fused multi-column white halo hugs every glyph tightly (low distance-to-ink).
            white_px = (full_m > 0) & (gray >= 165)
            if ink_frac < 0.06 or int(np.sum(white_px)) < 16:
                return None
            dist = cv2.distanceTransform((~dark_px).astype(np.uint8), cv2.DIST_L2, 5)
            w_dists = dist[white_px]
            dist_p90 = float(np.percentile(w_dists, 90)) if len(w_dists) else 999.0
            if dist_p90 > max(8.5, 0.11 * min(mh, mw)):
                return None

        return tuple(int(c) for c in np.median(patch[outer_band], axis=0))

    @staticmethod
    def _build_ext_outline_barrier(
        img_np: np.ndarray, rx1: int, ry1: int, rx2: int, ry2: int, pad_m: int = 14, allow_colored: bool = False
    ) -> np.ndarray:
        """Return uint8 mask inside (rx1:rx2, ry1:ry2) of dark/colored outlines connected outside that box."""
        import cv2

        img_h, img_w = img_np.shape[:2]
        rh, rw = ry2 - ry1, rx2 - rx1
        if rh <= 0 or rw <= 0:
            return np.zeros((max(0, rh), max(0, rw)), dtype=np.uint8)
        px1, py1 = max(0, rx1 - pad_m), max(0, ry1 - pad_m)
        px2, py2 = min(img_w, rx2 + pad_m), min(img_h, ry2 + pad_m)
        sub_rgb = img_np[py1:py2, px1:px2]
        p_gray = cv2.cvtColor(sub_rgb, cv2.COLOR_RGB2GRAY)
        if allow_colored:
            p_sat = np.max(sub_rgb, axis=2).astype(np.int16) - np.min(sub_rgb, axis=2).astype(np.int16)
            p_dark = ((p_gray < 155) | ((p_gray < 195) & (p_sat >= 18))).astype(np.uint8)
        else:
            p_dark = (p_gray < 110).astype(np.uint8)
        n_pd, lbl_pd = cv2.connectedComponents(p_dark, connectivity=8)
        if n_pd <= 1:
            return np.zeros((rh, rw), dtype=np.uint8)
        outside_box = np.ones_like(p_dark, dtype=bool)
        outside_box[ry1 - py1 : ry2 - py1, rx1 - px1 : rx2 - px1] = False
        if not np.any(outside_box):
            return np.zeros((rh, rw), dtype=np.uint8)
        ext_ids = [int(l) for l in np.unique(lbl_pd[outside_box]) if l > 0]
        if not ext_ids:
            return np.zeros((rh, rw), dtype=np.uint8)
        ext_full = np.isin(lbl_pd, ext_ids).astype(np.uint8) * 255
        ext_sub = ext_full[ry1 - py1 : ry2 - py1, rx1 - px1 : rx2 - px1]
        return cv2.dilate(ext_sub, np.ones((3, 3), np.uint8))

    @staticmethod
    def _extract_solid_interior_in_eroded(
        patch_np: np.ndarray,
        eroded: np.ndarray,
        text_mask: np.ndarray,
        bg_color: tuple,
        bg_thresh: int,
        ink_halo: np.ndarray,
        tx1: int,
        ty1: int,
        tx2: int,
        ty2: int,
        min_cov: float = 0.80,
    ) -> Optional[np.ndarray]:
        """Return filled solid interior mask inside *eroded* if *bg_color* forms a clean enclosed bubble."""
        import cv2

        c_dist = np.max(
            np.abs(patch_np.astype(np.int16) - np.array(bg_color, dtype=np.int16)),
            axis=2,
        )
        bg_like = ((eroded > 0) & (c_dist <= bg_thresh)).astype(np.uint8)
        n_t, lbl_t = cv2.connectedComponents(bg_like, connectivity=8)
        if n_t <= 1:
            return None
        ins_x = max(0, min(6, (tx2 - tx1) // 8))
        ins_y = max(0, min(6, (ty2 - ty1) // 8))
        s_roi = lbl_t[
            ty1 + ins_y : max(ty1 + ins_y + 1, ty2 - ins_y),
            tx1 + ins_x : max(tx1 + ins_x + 1, tx2 - ins_x),
        ]
        u_t = [int(l) for l in np.unique(s_roi) if l > 0]
        if not u_t:
            return None
        int_t = np.isin(lbl_t, u_t).astype(np.uint8) * 255
        cnts_t, _ = cv2.findContours(int_t, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts_t:
            return None
        solid_t = np.zeros_like(int_t)
        cv2.drawContours(solid_t, cnts_t, -1, 255, cv2.FILLED)
        solid_t = cv2.bitwise_and(solid_t, eroded)
        t_area = max(1, int(np.sum(text_mask > 0)))
        t_cov = int(np.sum((solid_t > 0) & (text_mask > 0))) / float(t_area)
        inner_nonink = (solid_t > 0) & (~ink_halo)
        if t_cov < min_cov or int(np.sum(inner_nonink)) < 20:
            return None
        inner_dist = np.max(
            np.abs(patch_np[inner_nonink].astype(np.int16) - np.array(bg_color, dtype=np.int16)),
            axis=1,
        )
        if float(np.mean(inner_dist > 22)) > 0.05:
            return None
        return solid_t

    @staticmethod
    def _is_region_in_existing_bubble(
        img_np: np.ndarray,
        region: BubbleRegion,
        other_regions: Optional[List[BubbleRegion]] = None,
    ) -> bool:
        """Return True when a maskless region already sits inside an existing bubble or box border."""
        import cv2
        from core.pipeline.renderer import RendererMixin

        gray = cv2.cvtColor(img_np, cv2.COLOR_RGB2GRAY)
        x1, y1, x2, y2 = region.bbox
        if RendererMixin._has_enclosing_box_border(gray, x1, y1, x2, y2):
            return True
        return RendererMixin._is_inside_existing_speech_bubble(
            gray, region, other_regions=other_regions, img_rgb=img_np
        )

    @staticmethod
    def _extract_existing_bubble_safe_mask(patch_np: np.ndarray) -> tuple:
        """
        Build a border-safe interior mask for a maskless region known to lie inside an existing
        light/white speech bubble (even if the text box extends past the bubble curve onto a
        gray panel). Never erases dark outlines connected to the patch rim.
        """
        import cv2

        ph, pw = patch_np.shape[:2]
        if ph < 8 or pw < 8:
            return (255, 255, 255), None

        gray = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
        rim = np.zeros((ph, pw), dtype=bool)
        rim[0, :] = rim[-1, :] = rim[:, 0] = rim[:, -1] = True

        # Protect dark bubble outlines and panel borders connected to the outer rim of the patch
        dark = (gray < 110).astype(np.uint8)
        n_d, lbl_d = cv2.connectedComponents(dark, connectivity=8)
        ext_ids = [int(l) for l in np.unique(lbl_d[rim]) if l > 0] if n_d > 1 else []
        ext_dark = np.isin(lbl_d, ext_ids) if ext_ids else np.zeros((ph, pw), dtype=bool)
        ext_protect = cv2.dilate(ext_dark.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0

        # Isolated ink strokes strictly inside the patch (text glyphs, not outer bubble borders)
        iso_ink = (dark > 0) & (~ext_dark)

        # Partition non-border space so outer gray panels stay separated from the bubble interior
        open_space = ((~ext_protect) & (gray >= 150)).astype(np.uint8)
        n_o, lbl_o, stats_o, _ = cv2.connectedComponentsWithStats(open_space, connectivity=8)
        selected = np.zeros((ph, pw), dtype=bool)
        best_bg = (255, 255, 255)
        if n_o > 1:
            iso_dil = cv2.dilate(iso_ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            best_lbl = 0
            best_score = (-1, -1.0, -1)
            for li in range(1, n_o):
                area = int(stats_o[li, cv2.CC_STAT_AREA])
                if area < 12:
                    continue
                comp = lbl_o == li
                med_luma = float(np.median(gray[comp]))
                if med_luma < 185.0:
                    continue
                ink_hits = int(np.sum(comp & iso_dil)) if np.any(iso_ink) else 0
                score = (ink_hits, med_luma, area)
                if score > best_score:
                    best_score = score
                    best_lbl = li
            if best_lbl > 0:
                comp = lbl_o == best_lbl
                comp_px = patch_np[comp]
                best_bg = tuple(int(c) for c in np.median(comp_px, axis=0))
                # If a border gap let the component spill into a differently-tinted panel,
                # restrict strictly to pixels matching the bubble's own interior tone.
                c_dist = np.max(
                    np.abs(patch_np.astype(np.int16) - np.array(best_bg, dtype=np.int16)),
                    axis=2,
                )
                tol = 32 if float(np.mean(best_bg)) >= 225.0 else 42
                tight_open = (comp & (c_dist <= tol)).astype(np.uint8)
                n_t, lbl_t, stats_t, _ = cv2.connectedComponentsWithStats(tight_open, connectivity=8)
                if n_t > 2:
                    # Keep sub-component(s) that host the isolated text glyphs (or largest bright core)
                    kept_t = []
                    if np.any(iso_ink):
                        for ti in range(1, n_t):
                            if int(stats_t[ti, cv2.CC_STAT_AREA]) >= 12 and np.any((lbl_t == ti) & iso_dil):
                                kept_t.append(ti)
                    if not kept_t:
                        largest_ti = max(range(1, n_t), key=lambda ti: int(stats_t[ti, cv2.CC_STAT_AREA]))
                        kept_t = [largest_ti]
                    selected = np.isin(lbl_t, kept_t)
                else:
                    selected = comp

        mask = np.zeros((ph, pw), dtype=np.uint8)
        if np.any(selected):
            # Fill all internal text strokes, glyph holes, and anti-aliased fringes enclosed inside
            # the bubble interior while strictly protecting the outer rim-connected outline.
            cnts, _ = cv2.findContours(selected.astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                cv2.drawContours(mask, cnts, -1, 255, cv2.FILLED)
            else:
                mask[selected] = 255
            # Also explicitly include isolated interior text glyphs so characters near the rim
            # of *selected* are never left un-erased behind translated text.
            if np.any(iso_ink):
                glyph_dil = (cv2.dilate(iso_ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~ext_protect)
                mask[glyph_dil] = 255
            mask[ext_protect] = 0
        elif np.any(iso_ink):
            # Fallback: erase only isolated interior text strokes, leaving outlines & panel untouched
            bright_px = patch_np[(gray >= 185) & (~ext_protect)]
            if len(bright_px) >= 10:
                best_bg = tuple(int(c) for c in np.median(bright_px, axis=0))
            glyph_only = (cv2.dilate(iso_ink.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0) & (~ext_protect)
            mask[glyph_only] = 255
        else:
            return best_bg, None

        if not np.any(mask):
            return best_bg, None
        return best_bg, mask

    def _extract_constrained_bubble_fill(
        self, patch_np: np.ndarray, full_img_np: np.ndarray, region: BubbleRegion
    ) -> tuple:
        """
        When *mask_pts* is missing on a spiky, jagged, or open-edge bubble, detect if
        *patch_np* crosses a bubble outline / contrasting exterior background and return
        ``(bg_color, interior_mask)`` stopping cleanly inside the bubble border.
        Returns ``(edge_bg, None)`` for normal uniform free-floating patches.
        """
        import cv2

        edge_bg = self._sample_bg_color_np(full_img_np, region)
        ph, pw = patch_np.shape[:2]
        if ph < 8 or pw < 8:
            return edge_bg, None

        border_mask = np.zeros((ph, pw), dtype=bool)
        b = min(2, ph // 2, pw // 2)
        if b > 0:
            border_mask[:b, :] = True
            border_mask[-b:, :] = True
            border_mask[:, :b] = True
            border_mask[:, -b:] = True

        cy1, cy2 = int(ph * 0.2), max(int(ph * 0.2) + 1, int(ph * 0.8))
        cx1, cx2 = int(pw * 0.2), max(int(pw * 0.2) + 1, int(pw * 0.8))
        core = patch_np[cy1:cy2, cx1:cx2]
        core_bg = tuple(int(c) for c in np.median(core.reshape(-1, 3), axis=0))

        # Fast check: if both the outer border and interior core share the same uniform
        # background (e.g. normal free-floating text on sky/solid background), keep normal feathered patch.
        edge_dist = np.max(
            np.abs(patch_np.astype(np.int16) - np.array(edge_bg, dtype=np.int16)),
            axis=2,
        )
        edge_border_diff = float(np.mean(edge_dist[border_mask] > 55)) if np.any(border_mask) else 0.0
        core_edge_diff = max(abs(core_bg[c] - edge_bg[c]) for c in range(3))
        if getattr(region, "bubble_id", -1) == -1 and edge_border_diff < 0.10 and core_edge_diff <= 45:
            return edge_bg, None

        # Detect spiky/starburst or thick-bordered light bubble: crisp bright core surrounded by dark border/spikes.
        core_luma_est = 0.299 * core_bg[0] + 0.587 * core_bg[1] + 0.114 * core_bg[2]
        patch_gray_est = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
        border_dark_ratio = float(np.mean(patch_gray_est[border_mask] < 105)) if np.any(border_mask) else 0.0
        is_dark_spiky_bubble = core_luma_est >= 200.0 and border_dark_ratio >= 0.12

        # Check outer 2px border contrast against the core background
        color_dist = np.max(
            np.abs(patch_np.astype(np.int16) - np.array(core_bg, dtype=np.int16)),
            axis=2,
        )
        border_diff_ratio = float(np.mean(color_dist[border_mask] > 55)) if np.any(border_mask) else 0.0

        if getattr(region, "bubble_id", -1) == -1 and border_diff_ratio < 0.10 and not is_dark_spiky_bubble:
            return edge_bg, None

        bg_tol = 36 if (is_dark_spiky_bubble and core_luma_est >= 230.0) else 55
        bg_like = (color_dist <= bg_tol).astype(np.uint8) * 255
        n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(bg_like, connectivity=8)
        if n_lbl <= 1:
            return edge_bg, None

        core_lbls = lbls[cy1:cy2, cx1:cx2]
        min_comp_area = max(16, int(0.08 * ph * pw))
        kept_lbls = [
            int(l) for l in np.unique(core_lbls)
            if l > 0 and int(stats[int(l), cv2.CC_STAT_AREA]) >= min_comp_area
        ]
        if not kept_lbls:
            return edge_bg, None

        comp_mask = np.isin(lbls, kept_lbls).astype(np.uint8) * 255
        contours, _ = cv2.findContours(comp_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return edge_bg, None

        filled = np.zeros((ph, pw), dtype=np.uint8)
        cv2.drawContours(filled, contours, -1, 255, cv2.FILLED)

        filled_ratio = float(np.mean(filled > 0))
        if filled_ratio < 0.18:
            return edge_bg, None

        f_ys = np.where(np.any(filled > 0, axis=1))[0]
        f_xs = np.where(np.any(filled > 0, axis=0))[0]
        if len(f_ys) == 0 or len(f_xs) == 0:
            return edge_bg, None
        span_h = (f_ys.max() - f_ys.min() + 1) / float(max(1, ph))
        span_w = (f_xs.max() - f_xs.min() + 1) / float(max(1, pw))
        min_span_req = 0.52 if is_dark_spiky_bubble else 0.80
        if span_h < min_span_req or span_w < min_span_req:
            return edge_bg, None
        # Reject if contrasting isolated text glyphs remain unmasked inside the inner region
        # (ignore dark starburst spikes connected to the outer rim).
        if ph > 12 and pw > 12:
            core_luma = core_luma_est
            patch_gray = patch_gray_est
            fg_mask = (patch_gray < 80) if core_luma >= 120 else (patch_gray > 180)
            ext_fg_ids = set()
            if is_dark_spiky_bubble:
                n_ef, lbl_ef = cv2.connectedComponents(fg_mask.astype(np.uint8), connectivity=8)
                if n_ef > 1:
                    ext_fg_ids = {int(l) for l in np.unique(lbl_ef[border_mask]) if l > 0}
                    fg_mask = (fg_mask) & (~np.isin(lbl_ef, list(ext_fg_ids)))
            uncov = np.zeros((ph, pw), dtype=np.uint8)
            uncov[4:-4, 4:-4] = ((filled[4:-4, 4:-4] == 0) & fg_mask[4:-4, 4:-4]).astype(np.uint8) * 255
            n_g, _, g_stats, _ = cv2.connectedComponentsWithStats(uncov, connectivity=8)
            glyph_cnt = 0
            for gi in range(1, n_g):
                gx, gy, gw, gh, ga = g_stats[gi]
                touches_rim = gx <= 5 or gy <= 5 or (gx + gw) >= (pw - 5) or (gy + gh) >= (ph - 5)
                if not touches_rim and 12 <= ga <= 0.05 * ph * pw:
                    glyph_cnt += 1
                    if glyph_cnt >= 2:
                        return edge_bg, None

        # If the bubble interior fills nearly the whole box (no outside leak), normal box is fine
        if filled_ratio > 0.94 and border_diff_ratio < 0.08:
            return core_bg, None

        # Trim 1px off the outer rim so anti-aliased dark outlines/spikes stay crisp
        eroded = cv2.erode(filled, np.ones((3, 3), np.uint8), iterations=1)
        if np.max(eroded) == 0:
            eroded = filled
        return core_bg, eroded

    def _sample_bg_color(self, image: Image.Image, region: BubbleRegion) -> tuple:
        """Sample dominant background RGB from region edges."""
        return self._sample_bg_color_np(np.array(image), region)

    def _sample_bg_color_np(self, np_img: np.ndarray, region: BubbleRegion) -> tuple:
        """Sample dominant background RGB from region edges directly on an (H, W, 3) array."""
        x1, y1, x2, y2 = region.bbox
        img_h, img_w = np_img.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)

        if x2 - x1 < 4 or y2 - y1 < 4:
            cx = min(max((x1 + x2) // 2, 0), img_w - 1)
            cy = min(max((y1 + y2) // 2, 0), img_h - 1)
            return tuple(int(c) for c in np_img[cy, cx, :3])

        edge_pixels = []
        border = 2

        if y1 + border <= y2:
            edge_pixels.append(np_img[y1 : y1 + border, x1:x2])
        if y2 - border >= y1:
            edge_pixels.append(np_img[y2 - border : y2, x1:x2])
        if x1 + border <= x2:
            edge_pixels.append(np_img[y1:y2, x1 : x1 + border])
        if x2 - border >= x1:
            edge_pixels.append(np_img[y1:y2, x2 - border : x2])

        if not edge_pixels:
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            return tuple(int(c) for c in np_img[cy, cx, :3])

        all_pixels = np.concatenate([p.reshape(-1, 3) for p in edge_pixels], axis=0)
        return tuple(np.median(all_pixels, axis=0).astype(int))
