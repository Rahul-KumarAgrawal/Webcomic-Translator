"""Modular inpainting engines (LaMa, AOT, Ogkalu Dynamic LaMa, PanelCleaner, Solid)."""

import logging
import threading
from typing import List, Optional

import numpy as np
from PIL import Image

from core.model_paths import inpaint_path
from core.pipeline.types import BubbleRegion, close_clipped_edge_bays

logger = logging.getLogger("core.inpainter")


class InpaintMixin:
    """Inpainting dispatch and region cleaning helpers for Inpainter."""

    def inpaint(self, image: Image.Image, regions: List[BubbleRegion]) -> Image.Image:
        """Remove original text from bubble regions and return a clean PIL Image."""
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

        if floating_style in ("opencv_outline", "lama_outline", "aot_outline"):
            sfx_regions = []
            for r in regions:
                self._strip_partial_mask(img_np, r)
                if getattr(r, "bubble_id", -1) == -1 and r.mask_pts is None:
                    sfx_regions.append(r)
                else:
                    self._clean_region_np(img_np, r, use_segmentation=use_segmentation, global_mask=global_mask)
            if sfx_regions:
                ai_engine = "lama" if floating_style == "lama_outline" else ("aot" if floating_style == "aot_outline" else "none")
                res_img = self._apply_floating_stroke_clean(
                    Image.fromarray(img_np), sfx_regions, ai_engine=ai_engine
                )
                return res_img
            return Image.fromarray(img_np)

        for r in regions:
            self._clean_region_np(img_np, r, use_segmentation=use_segmentation, global_mask=global_mask)
        return Image.fromarray(img_np)

    @staticmethod
    def _mask_covers_region(mask_pts, region: BubbleRegion, min_span: float = 0.78) -> bool:
        """Return True only when *mask_pts* spans enough of *region.bbox* to cover all text lines."""
        import cv2

        if mask_pts is None or region.w <= 0 or region.h <= 0:
            return False
        pts = np.asarray(mask_pts, dtype=np.float32)
        if pts.ndim != 2 or len(pts) < 3:
            return False
        x1, y1, x2, y2 = region.bbox
        mx1, my1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        mx2, my2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        if max(0.0, min(x2, mx2) - max(x1, mx1)) < min_span * region.w:
            return False
        if max(0.0, min(y2, my2) - max(y1, my1)) < min_span * region.h:
            return False

        sw, sh = min(64, region.w), min(64, region.h)
        scaled = pts - np.array([x1, y1], dtype=np.float32)
        scaled[:, 0] *= sw / float(region.w)
        scaled[:, 1] *= sh / float(region.h)
        m = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillPoly(m, [np.round(scaled).astype(np.int32)], 255)
        ys = np.where(np.any(m > 0, axis=1))[0]
        xs = np.where(np.any(m > 0, axis=0))[0]
        if len(ys) == 0 or len(xs) == 0:
            return False
        cov_h = (ys.max() - ys.min() + 1) / float(sh)
        cov_w = (xs.max() - xs.min() + 1) / float(sw)
        if cov_w < min_span or cov_h < min_span or float(np.mean(m > 0)) < 0.35:
            return False
        b15_y = max(1, int(sh * 0.15))
        b15_x = max(1, int(sw * 0.15))
        min_edge = min(
            float(np.mean(m[:b15_y, :] > 0)),
            float(np.mean(m[-b15_y:, :] > 0)),
            float(np.mean(m[:, :b15_x] > 0)),
            float(np.mean(m[:, -b15_x:] > 0)),
        )
        return min_edge >= 0.25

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
        """Return True when a jagged (<0.30 circularity) mask encloses non-uniform colored artwork."""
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
        m = np.zeros((py2 - py1, px2 - px1), dtype=np.uint8)
        cv2.fillPoly(m, [pts - np.array([px1, py1], dtype=np.int32)], 255)
        er = cv2.erode(m, np.ones((7, 7), np.uint8))
        if np.max(er) == 0:
            er = m
        in_px = img_np[py1:py2, px1:px2][er > 0]
        if len(in_px) < 20:
            return False
        bg = np.median(in_px, axis=0)
        luma = np.mean(in_px, axis=1)
        non_ink = in_px[luma > 100] if float(np.mean(bg)) > 120.0 else in_px[luma < 150]
        if len(non_ink) < 20:
            return False
        ni_dist = np.max(np.abs(non_ink.astype(np.int16) - bg.astype(np.int16)), axis=1)
        return float(np.mean(ni_dist > 28)) > 0.22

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

        is_bad = (not self._mask_covers_region(region.mask_pts, region)) or self._is_fake_artwork_mask(
            img_np, region.mask_pts
        )
        if not is_bad:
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
    ) -> Image.Image:
        """Re-clean free-floating (or repaired) regions from *orig_image* onto *cached_image*."""
        target_ids = {id(r) for r in include_regions} if include_regions else set()
        floating_regions = [
            r
            for r in regions
            if (getattr(r, "bubble_id", -1) == -1 and getattr(r, "mask_pts", None) is None)
            or id(r) in target_ids
        ]
        if not floating_regions:
            return cached_image

        floating_style = str(self.cfg.get("floating_text_style", "default") or "default").strip().lower()
        is_outline = floating_style in ("opencv_outline", "lama_outline", "aot_outline")

        img_np = np.array(cached_image).copy()
        orig_np = np.array(orig_image)
        img_h, img_w = img_np.shape[:2]
        for r in floating_regions:
            pad = 6 if (is_outline and getattr(r, "bubble_id", -1) == -1 and r.mask_pts is None) else 4
            x1 = max(0, r.x - pad)
            y1 = max(0, r.y - pad)
            x2 = min(img_w, r.x + r.w + pad)
            y2 = min(img_h, r.y + r.h + pad)
            if x2 > x1 and y2 > y1:
                img_np[y1:y2, x1:x2] = orig_np[y1:y2, x1:x2]

        if is_outline:
            ai_engine = "lama" if floating_style == "lama_outline" else ("aot" if floating_style == "aot_outline" else "none")
            sfx_list = [r for r in floating_regions if getattr(r, "bubble_id", -1) == -1 and r.mask_pts is None]
            other_list = [r for r in floating_regions if r not in sfx_list]
            for r in other_list:
                self._clean_region_np(img_np, r)
            if sfx_list:
                return self._apply_floating_stroke_clean(
                    Image.fromarray(img_np), sfx_list, ai_engine=ai_engine
                )
            return Image.fromarray(img_np)
        for r in floating_regions:
            self._clean_region_np(img_np, r)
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
        self, image: Image.Image, sfx_regions: List[BubbleRegion], ai_engine: str = "none"
    ) -> Image.Image:
        """Clean floating text regions via tight stroke mask + OpenCV Telea, AOT, or Ogkalu LaMa."""
        import cv2

        img_np = np.array(image).copy()
        img_h, img_w = img_np.shape[:2]
        sfx_mask = np.zeros((img_h, img_w), dtype=np.uint8)
        fallback_regions = []
        use_ai = ai_engine in ("lama", "aot")

        for r in sfx_regions:
            pad = 6
            x1, y1 = max(0, r.x - pad), max(0, r.y - pad)
            x2, y2 = min(img_w, r.x + r.w + pad), min(img_h, r.y + r.h + pad)
            if x2 <= x1 or y2 <= y1:
                continue
            patch_np = img_np[y1:y2, x1:x2]
            if use_ai:
                edge_bg = self._sample_bg_color_np(img_np, r)
                if self._is_floating_patch_uniform(patch_np, img_np, r, edge_bg):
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

        for r in fallback_regions:
            self._clean_region_np(img_np, r)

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

    def _build_inpaint_mask(
        self,
        image: Image.Image,
        regions: List[BubbleRegion],
        use_segmentation: bool = False,
        dilate_px: int = 0,
    ) -> np.ndarray:
        """Build a binary uint8 (H, W) inpaint mask, respecting SAM masks and image bounds."""
        import cv2

        if self.cfg.get("use_sam_masks", False):
            from core.sam_wrapper import generate_bubble_mask_from_regions, unload_sam

            mask = generate_bubble_mask_from_regions(np.array(image), regions)
            unload_sam()
            return mask

        if use_segmentation:
            return self._generate_precise_text_mask(image, regions)

        img_h, img_w = image.height, image.width
        mask = np.zeros((img_h, img_w), dtype=np.uint8)
        img_np_full = None
        for r in regions:
            if r.mask_pts is not None and len(r.mask_pts) >= 3 and self._mask_covers_region(r.mask_pts, r):
                pts = np.asarray(r.mask_pts, dtype=np.int32).reshape(-1, 2)
                bx1 = max(0, int(np.min(pts[:, 0])))
                by1 = max(0, int(np.min(pts[:, 1])))
                bx2 = min(img_w, int(np.max(pts[:, 0])) + 1)
                by2 = min(img_h, int(np.max(pts[:, 1])) + 1)
                if bx2 > bx1 and by2 > by1:
                    poly_roi = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
                    cv2.fillPoly(poly_roi, [pts - np.array([bx1, by1], dtype=np.int32)], 255)
                    erode_px = max(2, min(5, int(min(max(1, r.w), max(1, r.h)) * 0.025)))
                    k = erode_px * 2 + 1
                    poly_roi = cv2.erode(poly_roi, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
                    if np.max(poly_roi) > 0:
                        mask[by1:by2, bx1:bx2] = cv2.bitwise_or(mask[by1:by2, bx1:bx2], poly_roi)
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
                if img_np_full is None:
                    img_np_full = np.array(image)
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
            result = image.copy()
            use_segmentation = self.cfg.get("use_segmentation", False)
            for r in regions:
                self._clean_region(result, r, use_segmentation=use_segmentation)
            return result

    def _clean_region(
        self, image: Image.Image, region: BubbleRegion, use_segmentation: bool = False, global_mask=None
    ):
        """Inpaint a single region in-place on *image* (wrapper over vectorized _clean_region_np)."""
        img_np = np.array(image)
        self._clean_region_np(img_np, region, use_segmentation=use_segmentation, global_mask=global_mask)
        image.paste(Image.fromarray(img_np))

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

    def _clean_region_np(
        self, img_np: np.ndarray, region: BubbleRegion, use_segmentation: bool = False, global_mask=None
    ) -> None:
        """Inpaint a single region directly inside *img_np* (H, W, 3) uint8, staying inside bubbles."""
        import cv2

        img_h, img_w = img_np.shape[:2]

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

                erode_px = max(3, min(6, int(min(bw, bh) * 0.025)))
                ksize = erode_px * 2 + 1
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
                eroded = cv2.erode(poly_mask, kernel, iterations=1)
                if np.max(eroded) == 0:
                    eroded = cv2.erode(poly_mask, np.ones((3, 3), np.uint8), iterations=1)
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

                fill_mask = eroded
                if tx2 > tx1 and ty2 > ty1:
                    color_dist = np.max(
                        np.abs(patch_np.astype(np.int16) - np.array(bg_color, dtype=np.int16)),
                        axis=2,
                    )
                    bg_like = ((poly_mask > 0) & (color_dist <= 85)).astype(np.uint8)
                    num_lbls, lbl_map = cv2.connectedComponents(bg_like, connectivity=8)
                    if num_lbls > 1:
                        seed_lbls = lbl_map[ty1:ty2, tx1:tx2]
                        unique_lbls = [int(l) for l in np.unique(seed_lbls) if l > 0]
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
                                text_area = max(1, int(np.sum(text_mask > 0)))
                                covered = int(np.sum((filled > 0) & (text_mask > 0)))
                                if covered >= 0.7 * text_area:
                                    fill_mask = filled

                blurred = cv2.GaussianBlur(fill_mask.astype(np.float32), (3, 3), 0)
                alpha = np.where(fill_mask > 0, np.clip(blurred, 0, 255) / 255.0, 0.0)[:, :, np.newaxis]
                bg_arr = np.array(bg_color, dtype=np.float32).reshape(1, 1, 3)
                blended = patch_np.astype(np.float32) * (1.0 - alpha) + bg_arr * alpha
                img_np[by1:by2, bx1:bx2] = np.clip(blended, 0, 255).astype(np.uint8)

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
                    if int(np.sum(uncovered)) > 16:
                        r_patch = img_np[ry1:ry2, rx1:rx2]
                        r_dist = np.max(
                            np.abs(r_patch.astype(np.int16) - np.array(bg_color, dtype=np.int16)),
                            axis=2,
                        )
                        # Only clean uncovered strokes that sit inside the connected bubble interior,
                        # bridging across <=6px horizontal chunk seams or panel lines into bg_color lobes
                        # while never touching contrasting exterior backgrounds.
                        bg_like_box = (r_dist <= 55).astype(np.uint8) * 255
                        covered_bridge = cv2.dilate(covered_box, np.ones((15, 5), np.uint8)) if np.any(covered_box > 0) else covered_box
                        bridge_seeds = (covered_box > 0) | ((covered_bridge > 0) & (bg_like_box > 0))
                        seed_union = (bridge_seeds | (bg_like_box > 0)).astype(np.uint8) * 255
                        n_u, lbl_u = cv2.connectedComponents(seed_union, connectivity=8)
                        safe_interior = np.zeros_like(covered_box)
                        if n_u > 1 and np.any(bridge_seeds):
                            touching = set(int(l) for l in np.unique(lbl_u[bridge_seeds]) if l > 0)
                            if touching:
                                comp_u = np.isin(lbl_u, list(touching)).astype(np.uint8) * 255
                                comp_u = close_clipped_edge_bays(
                                    comp_u, ry1 == 0, ry2 >= img_h, rx1 == 0, rx2 >= img_w
                                )
                                u_contours, _ = cv2.findContours(comp_u, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                                if u_contours:
                                    cv2.drawContours(safe_interior, u_contours, -1, 255, cv2.FILLED)
                        stroke_mask = (uncovered & (safe_interior > 0) & (r_dist > 35)).astype(np.uint8) * 255
                        if np.any(stroke_mask):
                            stroke_mask = cv2.dilate(stroke_mask, np.ones((5, 5), np.uint8))
                            stroke_mask[~(uncovered & (safe_interior > 0))] = 0
                            r_patch[stroke_mask > 0] = bg_color
                return

        floating_style = str(self.cfg.get("floating_text_style", "default") or "default").strip().lower()
        if floating_style == "box_border" and getattr(region, "bubble_id", -1) == -1 and region.mask_pts is None:
            x1, y1, x2, y2 = region.bbox
            pad = 4
            fx1 = max(0, x1 - pad)
            fy1 = max(0, y1 - pad)
            fx2 = min(img_w, x2 + pad)
            fy2 = min(img_h, y2 + pad)
            if fx2 > fx1 and fy2 > fy1:
                edge_bg = self._sample_bg_color_np(img_np, region)
                if min(edge_bg) >= 195:
                    edge_bg = (255, 255, 255)
                elif max(edge_bg) <= 45:
                    edge_bg = (0, 0, 0)
                img_np[fy1:fy2, fx1:fx2] = np.array(edge_bg, dtype=np.uint8).reshape(1, 1, 3)
                region._box_border_cleaned = (fx1, fy1, fx2, fy2, edge_bg)
            return

        # If no bubble polygon is attached (free-floating or unsegmented angled bubble),
        # use the oriented text segmentation polygon only when it covers the full region box.
        t_mask_pts = getattr(region, "text_mask_pts", None)
        if t_mask_pts is not None and len(t_mask_pts) >= 3:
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

        # Check outer 2px border contrast against the core background
        color_dist = np.max(
            np.abs(patch_np.astype(np.int16) - np.array(core_bg, dtype=np.int16)),
            axis=2,
        )
        border_diff_ratio = float(np.mean(color_dist[border_mask] > 55)) if np.any(border_mask) else 0.0

        if getattr(region, "bubble_id", -1) == -1 and border_diff_ratio < 0.10:
            return edge_bg, None

        bg_like = (color_dist <= 55).astype(np.uint8) * 255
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
        if span_h < 0.80 or span_w < 0.80:
            return edge_bg, None
        # Reject if contrasting text glyphs remain unmasked inside the inner region
        if ph > 12 and pw > 12:
            core_luma = 0.299 * core_bg[0] + 0.587 * core_bg[1] + 0.114 * core_bg[2]
            patch_gray = cv2.cvtColor(patch_np, cv2.COLOR_RGB2GRAY)
            fg_mask = (patch_gray < 80) if core_luma >= 120 else (patch_gray > 180)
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

        # Trim 1px off the outer rim so anti-aliased dark outlines stay crisp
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
