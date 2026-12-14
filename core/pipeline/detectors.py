"""Text & speech-bubble detection engines and region post-processing filters."""

import logging
import re
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image

from core.model_paths import detection_path
from core.pipeline.types import BubbleRegion, close_clipped_edge_bays

logger = logging.getLogger("core.inpainter")


class DetectorMixin:
    """Detection engines and region merge/dedup/SFX filters for Inpainter."""

    def _resolve_detection_thresholds(self, default_conf: float = 0.25) -> dict:
        """Compute per-detector text/bubble thresholds across the full 0.05-0.90 slider range."""
        try:
            raw_conf = float(self.cfg.get("detection_confidence", default_conf))
        except (TypeError, ValueError):
            raw_conf = default_conf
        user_conf = max(0.05, min(0.90, raw_conf))
        return {
            "user_conf": user_conf,
            "rtdetr_text_bubble": user_conf,
            "rtdetr_text_free": min(0.95, user_conf + 0.05),
            "rtdetr_bubble": min(0.95, max(0.15, user_conf + 0.12)),
            "stable_text": user_conf,
            "stable_bubble": min(0.50, max(0.12, user_conf + 0.05)),
        }

    def _run_ogkalu_combine_detect(self, image: Image.Image) -> List[BubbleRegion]:
        """Use the Ogkalu Combine ONNX detector (CTD engine)."""
        logger.info("[Modular] Using Ogkalu Combine ONNX detector...")
        return self._run_mit_detect("", image, force_det="ctd")

    @staticmethod
    def _ensure_onnx_cuda_dlls() -> None:
        """Ensure pip-installed NVIDIA CUDA/cuDNN DLL folders are visible to ONNX Runtime."""
        import os
        import site

        if getattr(DetectorMixin, "_onnx_cuda_dlls_ready", False):
            return
        for s_path in site.getsitepackages():
            nvidia_dir = os.path.join(s_path, "nvidia")
            if not os.path.exists(nvidia_dir):
                continue
            for sub in os.listdir(nvidia_dir):
                bin_path = os.path.join(nvidia_dir, sub, "bin")
                if os.path.exists(bin_path):
                    if hasattr(os, "add_dll_directory"):
                        try:
                            os.add_dll_directory(bin_path)
                        except Exception:
                            pass
                    if bin_path not in os.environ.get("PATH", ""):
                        os.environ["PATH"] = bin_path + os.pathsep + os.environ.get("PATH", "")
        DetectorMixin._onnx_cuda_dlls_ready = True

    @staticmethod
    def _extract_rtdetr_bubble_poly(img_np: np.ndarray, bx1: int, by1: int, bx2: int, by2: int):
        """Extract the uniform speech-bubble interior polygon inside a bubble bounding box."""
        import cv2

        patch = img_np[by1:by2, bx1:bx2]
        img_h, img_w = img_np.shape[:2]
        bh, bw = patch.shape[:2]
        if bw < 12 or bh < 12:
            return None

        touches_top = by1 <= 4
        touches_bottom = by2 >= img_h - 4
        touches_left = bx1 <= 4
        touches_right = bx2 >= img_w - 4

        cy1, cy2 = int(bh * 0.25), max(int(bh * 0.25) + 1, int(bh * 0.75))
        cx1, cx2 = int(bw * 0.25), max(int(bw * 0.25) + 1, int(bw * 0.75))
        core = patch[cy1:cy2, cx1:cx2]
        bg = np.median(core.reshape(-1, 3), axis=0)
        diff = np.max(np.abs(patch.astype(np.int16) - bg.astype(np.int16)), axis=2)

        # Avoid MORPH_CLOSE before connected components: closing bridges across thin
        # 2-3px bubble outlines (white-on-white, black-on-black, or colored) and
        # merges the interior with the surrounding background.
        # Try standard diff<=24 first, then tighter (14) for faint outlines, then looser (38) for shaded/gradient fills.
        best_cnt = None
        for diff_thresh in (24, 14, 38):
            base_mask = close_clipped_edge_bays(
                (diff <= diff_thresh).astype(np.uint8) * 255,
                touches_top,
                touches_bottom,
                touches_left,
                touches_right,
            )
            # Fill only small interior text holes (< 20% of box) before erosion so contrasting glyphs
            # near the rim do not pinch off contours, without filling large bubble/box outlines.
            raw_cnts, hier = cv2.findContours(base_mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
            filled_base = base_mask.copy()
            if hier is not None and len(raw_cnts) > 0:
                max_text_hole = 0.20 * bw * bh
                for idx_c, rc in enumerate(raw_cnts):
                    if hier[0][idx_c][3] != -1 and cv2.contourArea(rc) <= max_text_hole:
                        cv2.drawContours(filled_base, [rc], -1, 255, cv2.FILLED)

            for k in (3, 5, 7):
                mask_er = cv2.erode(filled_base, np.ones((k, k), np.uint8))
                n_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(mask_er, connectivity=4)
                if n_lbl <= 1:
                    continue

                core_lbls = lbls[cy1:cy2, cx1:cx2]
                pos = core_lbls[core_lbls > 0]
                if len(pos) == 0:
                    continue
                vals, counts = np.unique(pos, return_counts=True)
                best_l = int(vals[np.argmax(counts)])
                if int(stats[best_l, cv2.CC_STAT_AREA]) < 0.12 * bw * bh:
                    continue

                unclipped_corners = 0
                if not (touches_top or touches_left) and lbls[0, 0] == best_l:
                    unclipped_corners += 1
                if not (touches_top or touches_right) and lbls[0, bw - 1] == best_l:
                    unclipped_corners += 1
                if not (touches_bottom or touches_left) and lbls[bh - 1, 0] == best_l:
                    unclipped_corners += 1
                if not (touches_bottom or touches_right) and lbls[bh - 1, bw - 1] == best_l:
                    unclipped_corners += 1
                total_corners = sum(
                    1
                    for sy, sx in ((0, 0), (0, bw - 1), (bh - 1, 0), (bh - 1, bw - 1))
                    if lbls[sy, sx] == best_l
                )
                if unclipped_corners >= 2 or total_corners >= 3:
                    continue

                comp = (lbls == best_l).astype(np.uint8) * 255
                if k > 1:
                    comp = cv2.dilate(comp, np.ones((max(3, k - 2), max(3, k - 2)), np.uint8))
                contours, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if not contours:
                    continue
                cnt = max(contours, key=cv2.contourArea)
                area = cv2.contourArea(cnt)
                max_area_ratio = 0.94 if total_corners == 0 else 0.88
                if 0.14 * bw * bh <= area <= max_area_ratio * bw * bh:
                    perim = max(1.0, cv2.arcLength(cnt, True))
                    circ = (4.0 * np.pi * area) / (perim * perim)
                    if circ < 0.30:
                        in_px = patch[comp > 0]
                        if len(in_px) >= 20:
                            luma = np.mean(in_px, axis=1)
                            bg_luma = float(np.mean(bg))
                            non_ink = in_px[luma > 100] if bg_luma > 120 else in_px[luma < 150]
                            if len(non_ink) >= 20:
                                ni_dist = np.max(
                                    np.abs(non_ink.astype(np.int16) - bg.astype(np.int16)), axis=1
                                )
                                if float(np.mean(ni_dist > 28)) > 0.22:
                                    continue
                    best_cnt = cnt
                    break
            if best_cnt is not None:
                break

        if best_cnt is None:
            return None

        eps = max(1.5, min(bw, bh) * 0.015)
        approx = cv2.approxPolyDP(best_cnt, eps, True).reshape(-1, 2)
        if len(approx) < 3:
            return None
        approx[:, 0] += bx1
        approx[:, 1] += by1
        return approx

    def _run_ogkalu_rtdetr_detect(self, image: Image.Image) -> List[BubbleRegion]:
        """Ogkalu Comic Text & Bubble Detector (RT-DETR v2 ONNX: bubble / text_bubble / text_free)."""
        logger.info("[Modular] Running Ogkalu RT-DETR v2 (Comic Text & Bubble Detector)...")
        model_path = detection_path("ogkalu-rtdetr", "detector.onnx")
        if not model_path.exists():
            alt_path = detection_path("ogkalu-rtdetr", "detector-v4-s_int8.onnx")
            if alt_path.exists():
                model_path = alt_path
            else:
                try:
                    from huggingface_hub import hf_hub_download

                    logger.info("[Ogkalu RT-DETR] Downloading detector.onnx from HuggingFace...")
                    downloaded = hf_hub_download(
                        repo_id="ogkalu/comic-text-and-bubble-detector",
                        filename="detector.onnx",
                        local_dir=str(detection_path("ogkalu-rtdetr")),
                    )
                    model_path = Path(downloaded)
                except Exception as e:
                    logger.warning("[Ogkalu RT-DETR] Model missing and auto-download failed (%s). Falling back to MIT.", e)
                    return self._run_mit_detect("", image)

        use_cuda = str(self.device).startswith("cuda") and torch.cuda.is_available()
        if not hasattr(self, "_ogkalu_rtdetr_sess") or self._ogkalu_rtdetr_sess is None:
            if use_cuda:
                self._ensure_onnx_cuda_dlls()
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.log_severity_level = 3
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]
            try:
                sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
            except Exception:
                sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
            self._ogkalu_rtdetr_sess = sess
            logger.info("[Modular] [VRAM] Loaded Ogkalu RT-DETR (%s) providers=%s", model_path.name, sess.get_providers())

        sess = self._ogkalu_rtdetr_sess
        img_rgb = image if image.mode == "RGB" else image.convert("RGB")
        img_w, img_h = img_rgb.size
        img_np = np.asarray(img_rgb)

        thresh = self._resolve_detection_thresholds(0.25)
        text_bubble_thresh = thresh["rtdetr_text_bubble"]
        text_free_thresh = thresh["rtdetr_text_free"]
        bubble_thresh = thresh["rtdetr_bubble"]
        min_thresh = min(text_bubble_thresh, text_free_thresh, bubble_thresh)

        if img_h > img_w * 1.8:
            tile_h = max(640, int(img_w * 1.5))
            stride = max(400, int(tile_h * 0.75))
            y_offsets = list(range(0, max(1, img_h - tile_h + 1), stride))
            if y_offsets[-1] + tile_h < img_h:
                y_offsets.append(max(0, img_h - tile_h))
        else:
            tile_h = img_h
            y_offsets = [0]

        cand_bubbles = []  # (score, (bx1, by1, bx2, by2))
        cand_texts = []    # (score, cid, (x1, y1, x2, y2))
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))

        import cv2
        tile_inputs = []
        tile_sizes = []
        for y_off in y_offsets:
            y_end = min(img_h, y_off + tile_h)
            tile_np = img_np if (y_off == 0 and tile_h == img_h) else img_np[y_off:y_end]
            th_orig, tw_orig = tile_np.shape[:2]
            resized_np = cv2.resize(tile_np, (640, 640), interpolation=cv2.INTER_LINEAR)
            arr = resized_np.astype(np.float32) * (1.0 / 255.0)
            tile_inputs.append(np.transpose(arr, (2, 0, 1)))
            tile_sizes.append([tw_orig, th_orig])

        batched_inp = np.ascontiguousarray(np.stack(tile_inputs, axis=0))
        batched_sizes = np.asarray(tile_sizes, dtype=np.int64)
        try:
            labels_out, boxes_out, scores_out = sess.run(
                ["labels", "boxes", "scores"],
                {"images": batched_inp, "orig_target_sizes": batched_sizes},
            )
            tile_results = list(zip(y_offsets, labels_out, boxes_out, scores_out))
        except Exception:
            tile_results = []
            for idx_t, y_off in enumerate(y_offsets):
                l_o, b_o, s_o = sess.run(
                    ["labels", "boxes", "scores"],
                    {
                        "images": np.ascontiguousarray(batched_inp[idx_t : idx_t + 1]),
                        "orig_target_sizes": batched_sizes[idx_t : idx_t + 1],
                    },
                )
                tile_results.append((y_off, l_o[0], b_o[0], s_o[0]))

        for y_off, labels_t, boxes_t, scores_t in tile_results:
            y_end = min(img_h, y_off + tile_h)
            keep_idxs = np.flatnonzero(scores_t >= min_thresh)
            for qi in keep_idxs:
                score = float(scores_t[qi])
                cid = int(labels_t[qi])
                box = boxes_t[qi]
                x1 = max(0, min(img_w - 1, int(round(float(box[0])))))
                y1 = max(0, min(img_h - 1, int(round(float(box[1]) + y_off))))
                x2 = max(x1 + 1, min(img_w, int(round(float(box[2])))))
                y2 = max(y1 + 1, min(img_h, int(round(float(box[3]) + y_off))))
                if (x2 - x1) < 6 or (y2 - y1) < 6:
                    continue

                is_clipped = (y_off > 0 and y1 <= y_off + 6) or (y_end < img_h and y2 >= y_end - 6)
                if is_clipped and ((y2 - y1) < 20 or (x2 - x1) < 20):
                    continue

                if cid == 0 and score >= bubble_thresh:
                    cand_bubbles.append((score, is_clipped, (x1, y1, x2, y2)))
                elif cid == 1 and score >= text_bubble_thresh:
                    cand_texts.append((score, cid, is_clipped, (x1, y1, x2, y2)))
                elif cid == 2 and score >= text_free_thresh:
                    cand_texts.append((score, cid, is_clipped, (x1, y1, x2, y2)))

        # Deduplicate bubbles across overlapping tiles / queries: always prefer
        # unclipped full bubbles over tile-boundary-clipped fragments.
        cand_bubbles.sort(key=lambda item: (not item[1], item[0]), reverse=True)
        kept_bubble_boxes = []  # (box, is_clipped)
        all_bubbles = []
        bubble_box_fallback = []
        for _score, b_clipped, bb in cand_bubbles:
            bb_area = max(1, (bb[2] - bb[0]) * (bb[3] - bb[1]))
            dup_b = False
            for eb, e_clipped in kept_bubble_boxes:
                if self._box_iou(bb, eb) > 0.55:
                    dup_b = True
                    break
                if b_clipped or e_clipped:
                    ix1, iy1 = max(bb[0], eb[0]), max(bb[1], eb[1])
                    ix2, iy2 = min(bb[2], eb[2]), min(bb[3], eb[3])
                    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                    eb_area = max(1, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                    if inter > 0.65 * min(bb_area, eb_area):
                        dup_b = True
                        break
            if dup_b:
                continue
            kept_bubble_boxes.append((bb, b_clipped))
            poly = self._extract_rtdetr_bubble_poly(img_np, *bb)
            if poly is not None:
                all_bubbles.append(poly)
            bubble_box_fallback.append((len(all_bubbles) - 1 if poly is not None else -1, bb, poly))

        self._last_bubble_masks = [m.astype(int).tolist() for m in all_bubbles]

        # Deduplicate text candidates across tiles: prefer unclipped boxes over
        # tile-edge-clipped halves while preventing giant mega-wrappers.
        ref_area = max(1, img_w * ref_h)
        cand_texts.sort(key=lambda item: (not item[2], item[0], 1 if item[1] == 1 else 0), reverse=True)
        kept_texts = []
        for score, cid, t_clipped, tb in cand_texts:
            tx1, ty1, tx2, ty2 = tb
            tb_area = max(1, (tx2 - tx1) * (ty2 - ty1))
            # Check if tb is a mega-wrapper covering 2+ separate unclipped regions,
            # or a giant free-floating logo/art wrapper (>8% of ref_area) enclosing a clean smaller text box.
            covered = 0
            covered_small = 0
            for _s, _c, e_clipped, eb in cand_texts:
                if e_clipped or eb == tb:
                    continue
                eb_area = max(1, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                inter_tb_eb = max(0, min(tx2, eb[2]) - max(tx1, eb[0])) * max(0, min(ty2, eb[3]) - max(ty1, eb[1]))
                if inter_tb_eb <= 0.75 * eb_area:
                    continue
                if eb_area < 0.75 * tb_area:
                    covered += 1
                if eb_area <= 0.35 * tb_area and _s >= text_free_thresh:
                    covered_small += 1
            if covered >= 2 and (tx2 - tx1) < 0.35 * img_w:
                continue
            if cid == 2 and tb_area > 0.08 * ref_area and covered_small >= 1:
                continue

            dup = False
            for _ks, _kc, eb in kept_texts:
                iou = self._box_iou(tb, eb)
                inter = max(0, min(tx2, eb[2]) - max(tx1, eb[0])) * max(0, min(ty2, eb[3]) - max(ty1, eb[1]))
                eb_area = max(1, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                if iou > 0.55 or inter > 0.75 * min(tb_area, eb_area):
                    dup = True
                    break
            if not dup:
                kept_texts.append((score, cid, tb))

        regions: List[BubbleRegion] = []
        for _score, cid, (x1, y1, x2, y2) in kept_texts:
            bubble_id, this_mask_pts = self._match_bubble_for_box(x1, y1, x2, y2, all_bubbles)
            if bubble_id == -1 and cid == 1:
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                bw_t, bh_t = max(1, x2 - x1), max(1, y2 - y1)
                best_area = float("inf")
                for b_idx, (poly_idx, bb, poly) in enumerate(bubble_box_fallback):
                    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                    if poly is None and bw > 0.96 * img_w and bh > 0.92 * ref_h:
                        continue
                    if not (bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]):
                        continue
                    if poly is not None:
                        if not self._mask_covers_box(poly, x1, y1, x2, y2):
                            continue
                    else:
                        cov_w = max(0, min(x2, bb[2]) - max(x1, bb[0])) / bw_t
                        cov_h = max(0, min(y2, bb[3]) - max(y1, bb[1])) / bh_t
                        if cov_w < 0.78 or cov_h < 0.78:
                            continue
                        patch_fb = img_np[y1:y2, x1:x2]
                        if patch_fb.shape[0] >= 8 and patch_fb.shape[1] >= 8:
                            fb_edge = np.concatenate(
                                [
                                    patch_fb[:2, :, :].reshape(-1, 3),
                                    patch_fb[-2:, :, :].reshape(-1, 3),
                                    patch_fb[:, :2, :].reshape(-1, 3),
                                    patch_fb[:, -2:, :].reshape(-1, 3),
                                ],
                                axis=0,
                            ).astype(np.float32)
                            if float(np.max(np.std(fb_edge, axis=0))) > 16.0:
                                continue
                    area = max(1, bw * bh)
                    if area < best_area:
                        best_area = area
                        bubble_id = poly_idx if poly_idx != -1 else b_idx
                        this_mask_pts = poly.astype(int).tolist() if poly is not None else None

            regions.append(
                BubbleRegion(
                    x=x1,
                    y=y1,
                    w=x2 - x1,
                    h=y2 - y1,
                    source_text="",
                    bubble_id=bubble_id,
                    mask_pts=this_mask_pts,
                    is_bubble_text=(cid == 1 and bubble_id != -1),
                )
            )

        return regions

    @staticmethod
    def _box_iou(a, b) -> float:
        ix1 = max(a[0], b[0])
        iy1 = max(a[1], b[1])
        ix2 = min(a[2], b[2])
        iy2 = min(a[3], b[3])
        inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / (area_a + area_b - inter)

    @staticmethod
    def _mask_covers_box(mask_pts, x1: int, y1: int, x2: int, y2: int, min_span: float = 0.78) -> bool:
        """Return True only when *mask_pts* covers both width/height spans of the text box."""
        import cv2

        bw = max(1, int(x2 - x1))
        bh = max(1, int(y2 - y1))
        if mask_pts is None:
            return False
        pts = np.asarray(mask_pts, dtype=np.float32)
        if pts.ndim != 2 or len(pts) < 3:
            return False

        mx1, my1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        mx2, my2 = float(pts[:, 0].max()), float(pts[:, 1].max())
        if max(0.0, min(x2, mx2) - max(x1, mx1)) < min_span * bw:
            return False
        if max(0.0, min(y2, my2) - max(y1, my1)) < min_span * bh:
            return False

        sw, sh = min(64, bw), min(64, bh)
        scaled = pts - np.array([x1, y1], dtype=np.float32)
        scaled[:, 0] *= sw / float(bw)
        scaled[:, 1] *= sh / float(bh)
        poly_i = np.round(scaled).astype(np.int32)
        m = np.zeros((sh, sw), dtype=np.uint8)
        cv2.fillPoly(m, [poly_i], 255)
        ys = np.where(np.any(m > 0, axis=1))[0]
        xs = np.where(np.any(m > 0, axis=0))[0]
        if len(ys) == 0 or len(xs) == 0:
            return False
        cov_h = (ys.max() - ys.min() + 1) / float(sh)
        cov_w = (xs.max() - xs.min() + 1) / float(sw)
        cov_area = float(np.mean(m > 0))
        if cov_w < min_span or cov_h < min_span or cov_area < 0.35:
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
    def _match_bubble_for_box(x1: int, y1: int, x2: int, y2: int, all_bubbles: list) -> tuple:
        """Match a text box to the tightest enclosing bubble polygon (smallest area first)."""
        import cv2

        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        sample_pts = [
            (x1 + w * 0.25, y1 + h * 0.25),
            (x1 + w * 0.75, y1 + h * 0.25),
            (x1 + w * 0.25, y1 + h * 0.75),
            (x1 + w * 0.75, y1 + h * 0.75),
        ]

        best_j, best_hits, best_area, best_pts = -1, -1, float("inf"), None
        for j, mask_pts in enumerate(all_bubbles):
            if len(mask_pts) <= 2:
                continue
            if not DetectorMixin._mask_covers_box(mask_pts, x1, y1, x2, y2):
                continue
            poly = mask_pts.astype(np.float32)
            center_in = cv2.pointPolygonTest(poly, (cx, cy), False) >= 0
            hits = 5 if center_in else sum(1 for pt in sample_pts if cv2.pointPolygonTest(poly, pt, False) >= 0)
            if not center_in and hits < 2:
                continue
            area = abs(cv2.contourArea(poly))
            # Prefer center-inside over 4-pt fallback, and tightest (smallest) bubble on nested/overlapping masks
            if (center_in and best_hits < 5) or (
                (center_in == (best_hits == 5)) and (hits > best_hits or (hits == best_hits and area < best_area))
            ):
                best_j = j
                best_hits = hits
                best_area = area
                best_pts = mask_pts.astype(int).tolist()
        return best_j, best_pts

    def _run_ogkalu_stable_dual_detect(self, image: Image.Image) -> List[BubbleRegion]:
        """Ogkalu Stable (YOLOv8 Dual): YOLOv8m text + YOLOv8m bubble segmentation."""
        logger.info("[Modular] Running Ogkalu Stable Dual Engine...")
        from ultralytics import YOLO
        import cv2

        stable_dir = detection_path("ogkalu-stable")
        text_path = stable_dir / "comic-text-segmenter.pt"
        bubble_path = stable_dir / "comic-speech-bubble-detector.pt"

        if not text_path.exists() or not bubble_path.exists():
            print("\n" + "!" * 60)
            print("⚠️  WARNING: Ogkalu Stable Dual models missing! Falling back to MIT Mayo...")
            print(f"Checked: {stable_dir}")
            print("Please run: .\\runtime\\python\\python.exe scripts/download_new_models.py")
            print("!" * 60 + "\n")
            return self._run_mit_detect("", image)

        thresh = self._resolve_detection_thresholds(0.20)
        conf = thresh["stable_text"]
        bubble_conf = thresh["stable_bubble"]
        use_half = str(self.device).startswith("cuda")
        try:
            if not hasattr(self, "_ogkalu_text_model") or self._ogkalu_text_model is None:
                logger.info("[Modular] [VRAM] Loading Ogkalu Stable Text model...")
                self._ogkalu_text_model = YOLO(str(text_path))
        except Exception as e:
            logger.error(f"[Ogkalu Stable Dual] Failed to load text model: {e}")
            return self._run_mit_detect("", image)

        try:
            if not hasattr(self, "_ogkalu_bubble_model") or self._ogkalu_bubble_model is None:
                logger.info("[Modular] [VRAM] Loading Ogkalu Stable Bubble model...")
                self._ogkalu_bubble_model = YOLO(str(bubble_path))
        except Exception as e:
            logger.error(f"[Ogkalu Stable Dual] Failed to load bubble model: {e}")
            self._ogkalu_bubble_model = None

        img_w, img_h = image.size
        # Tile very tall webtoon strips so small bubbles are not downscaled below recognition size
        if img_h > img_w * 1.8:
            tile_h = max(640, int(img_w * 1.5))
            stride = max(400, int(tile_h * 0.75))
            y_offsets = list(range(0, max(1, img_h - tile_h + 1), stride))
            if y_offsets[-1] + tile_h < img_h:
                y_offsets.append(max(0, img_h - tile_h))
        else:
            tile_h = img_h
            y_offsets = [0]

        raw_text_boxes = []  # (x1, y1, x2, y2, score, text_poly_or_None)
        all_bubbles = []
        bubble_bboxes = []

        for y_off in y_offsets:
            tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, min(img_h, y_off + tile_h)))

            try:
                text_res = self._ogkalu_text_model(
                    tile, verbose=False, conf=conf, imgsz=1024, device=self.device, half=use_half
                )
            except Exception as e:
                print("\n" + "!" * 60)
                print(f"⚠️  WARNING: [Ogkalu Stable Dual] Text inference failed: {e}")
                print("Falling back to MIT...")
                print("!" * 60 + "\n")
                logger.error(f"[Ogkalu Stable Dual] Text inference failed: {e}")
                return self._run_mit_detect("", image)

            if text_res:
                for r in text_res:
                    if not r.boxes:
                        continue
                    t_masks_xy = r.masks.xy if (getattr(r, "masks", None) is not None and r.masks is not None) else None
                    for idx, box in enumerate(r.boxes):
                        coords = box.xyxy[0].cpu().numpy().astype(int).tolist()
                        score = float(box.conf[0]) if box.conf is not None else 0.5
                        tb = (
                            max(0, coords[0]),
                            max(0, coords[1] + y_off),
                            min(img_w, coords[2]),
                            min(img_h, coords[3] + y_off),
                        )
                        if tb[2] <= tb[0] or tb[3] <= tb[1]:
                            continue

                        t_poly = None
                        if t_masks_xy is not None and idx < len(t_masks_xy) and len(t_masks_xy[idx]) > 2:
                            shifted_tm = t_masks_xy[idx].copy()
                            shifted_tm[:, 1] += y_off
                            t_poly = shifted_tm.astype(int).tolist()

                        # Deduplicate across overlapping strip tiles (prefer larger/non-clipped box)
                        tb_area = max(1, (tb[2] - tb[0]) * (tb[3] - tb[1]))
                        dup_idx = None
                        skip_new = False
                        for e_idx, eb in enumerate(raw_text_boxes):
                            if self._box_iou(tb, eb[:4]) > 0.55:
                                skip_new = True
                                break
                            ix1, iy1 = max(tb[0], eb[0]), max(tb[1], eb[1])
                            ix2, iy2 = min(tb[2], eb[2]), min(tb[3], eb[3])
                            inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                            eb_area = max(1, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                            if inter > 0.70 * min(tb_area, eb_area):
                                if tb_area > eb_area:
                                    dup_idx = e_idx
                                else:
                                    skip_new = True
                                break
                        if skip_new:
                            continue
                        entry = (*tb, score, t_poly)
                        if dup_idx is not None:
                            raw_text_boxes[dup_idx] = entry
                        else:
                            raw_text_boxes.append(entry)

            if self._ogkalu_bubble_model is not None:
                try:
                    bubble_res = self._ogkalu_bubble_model(
                        tile, verbose=False, conf=bubble_conf, imgsz=640, device=self.device, half=use_half
                    )
                except Exception as e:
                    logger.error(f"[Ogkalu Stable Dual] Bubble inference failed: {e}")
                    bubble_res = []
                ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
                if bubble_res:
                    for r in bubble_res:
                        if r.masks:
                            for m in r.masks.xy:
                                if len(m) <= 2:
                                    continue
                                shifted = m.copy()
                                shifted[:, 1] += y_off
                                bb = (
                                    float(shifted[:, 0].min()),
                                    float(shifted[:, 1].min()),
                                    float(shifted[:, 0].max()),
                                    float(shifted[:, 1].max()),
                                )
                                bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                                # Reject only literal full-page masks on borderless prose pages; keep large speech bubbles
                                if bw > 0.96 * img_w and bh > 0.92 * ref_h:
                                    continue
                                if not any(self._box_iou(bb, eb) > 0.6 for eb in bubble_bboxes):
                                    all_bubbles.append(shifted)
                                    bubble_bboxes.append(bb)

        self._last_bubble_masks = [m.astype(int).tolist() for m in all_bubbles]

        regions = []
        matched_bubble_ids = set()
        for x1, y1, x2, y2, _score, t_poly in raw_text_boxes:
            bubble_id, this_mask_pts = self._match_bubble_for_box(x1, y1, x2, y2, all_bubbles)
            if bubble_id != -1:
                matched_bubble_ids.add(bubble_id)

            regions.append(
                BubbleRegion(
                    x=x1,
                    y=y1,
                    w=x2 - x1,
                    h=y2 - y1,
                    source_text="",
                    bubble_id=bubble_id,
                    mask_pts=this_mask_pts,
                    text_mask_pts=t_poly,
                )
            )

        # Fallback for speech bubbles detected by bubble_model whose text was missed by text_model
        unmatched_indices = [j for j in range(len(all_bubbles)) if j not in matched_bubble_ids]
        if unmatched_indices:
            gray_img = np.array(image.convert("L"))
            for j in unmatched_indices:
                mask_pts = all_bubbles[j]
                pts = mask_pts.astype(int)
                bx1 = max(0, int(pts[:, 0].min()))
                by1 = max(0, int(pts[:, 1].min()))
                bx2 = min(img_w, int(pts[:, 0].max()))
                by2 = min(img_h, int(pts[:, 1].max()))
                bw, bh = bx2 - bx1, by2 - by1
                if bw < 16 or bh < 16:
                    continue
                if any(
                    cv2.pointPolygonTest(
                        mask_pts.astype(np.float32),
                        (r.x + r.w * 0.5, r.y + r.h * 0.5),
                        False,
                    ) >= 0
                    or (
                        max(0, min(bx2, r.x + r.w) - max(bx1, r.x))
                        * max(0, min(by2, r.y + r.h) - max(by1, r.y))
                        > 0.35 * max(1, min(bw * bh, r.w * r.h))
                    )
                    for r in regions
                ):
                    continue
                pad_x = max(2, min(8, int(bw * 0.05)))
                pad_y = max(2, min(8, int(bh * 0.05)))
                ix1, iy1 = min(bx2 - 4, bx1 + pad_x), min(by2 - 4, by1 + pad_y)
                ix2, iy2 = max(ix1 + 4, bx2 - pad_x), max(iy1 + 4, by2 - pad_y)
                # Erode polygon away from dark bubble/tail border so empty pointed tails don't trigger fallback OCR
                roi_poly = pts - np.array([bx1, by1], dtype=np.int32)
                pmask = np.zeros((bh, bw), dtype=np.uint8)
                cv2.fillPoly(pmask, [roi_poly], 255)
                er_px = max(3, min(8, int(min(bw, bh) * 0.16)))
                er_mask = cv2.erode(pmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_px * 2 + 1, er_px * 2 + 1)))
                interior_px = gray_img[by1:by2, bx1:bx2][er_mask > 0]
                if len(interior_px) < 16 or float(np.std(interior_px)) < 8.0:
                    continue
                fb = BubbleRegion(
                    x=ix1,
                    y=iy1,
                    w=ix2 - ix1,
                    h=iy2 - iy1,
                    source_text="",
                    bubble_id=j,
                    mask_pts=pts.tolist(),
                )
                fb._bubble_fallback = True
                regions.append(fb)

        return regions

    def _run_koharu_layout_detect(self, image: Image.Image) -> List[BubbleRegion]:
        """
        Koharu Layout HighRes (mayocream/koharu-layout-highres):
        RF-DETR Seg 2XL predicting 4 classes:
          0=text, 1=onomatopoeia, 2=bubble, 3=panel (Japanese manga trained).
        Optimized direct GPU inference with aspect-preserving resolution and filtered
        native-resolution mask contour extraction.
        """
        import json
        import cv2
        import torch.nn.functional as F
        from rfdetr.utilities import box_ops

        model_dir = detection_path("koharu-layout-highres")
        weights_path = model_dir / "model.safetensors"
        cfg_path = model_dir / "config.json"

        if not weights_path.exists():
            logger.warning("[Koharu Layout] model.safetensors missing at %s. Falling back to MIT.", weights_path)
            return self._run_mit_detect("", image)

        is_cuda = str(self.device).startswith("cuda")
        if not hasattr(self, "_koharu_layout_model") or self._koharu_layout_model is None:
            from safetensors.torch import load_file
            from rfdetr import RFDETRSeg2XLarge

            layout_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
            resolution = int(layout_cfg.get("resolution", 1920))
            num_select = int(layout_cfg.get("num_select", 160))
            classes_dict = layout_cfg.get("classes", {"0": "text", "1": "onomatopoeia", "2": "bubble", "3": "panel"})
            class_names = [classes_dict[str(i)] for i in range(len(classes_dict))]

            logger.info("[Modular] [VRAM] Loading Koharu Layout HighRes (RF-DETR 2XL, res=%d)...", resolution)
            rf = RFDETRSeg2XLarge(
                pretrain_weights=None,
                resolution=resolution,
                num_select=num_select,
                num_classes=len(class_names),
                positional_encoding_size=resolution // 12,
                device=self.device,
            )
            state_dict = load_file(str(weights_path))
            missing, unexpected = rf.model.model.load_state_dict(state_dict, strict=False)
            if missing or unexpected:
                logger.warning("[Koharu Layout] Partial weight load (missing=%d, unexpected=%d)", len(missing), len(unexpected))
            rf.model.class_names = class_names
            if hasattr(rf.model, "args"):
                rf.model.args.num_classes = len(class_names)
            rf.model.model.eval()
            if hasattr(rf.model.model, "export"):
                try:
                    rf.model.model.export()
                except Exception:
                    pass
            rf.model.model = rf.model.model.to(self.device)
            rf.model.device = torch.device(self.device)
            if is_cuda:
                torch.backends.cudnn.benchmark = True
                rf.model.model = rf.model.model.half()
            rf._has_warned_about_not_being_optimized_for_inference = True
            self._koharu_layout_model = rf
            self._koharu_layout_rec = layout_cfg.get("recommended_thresholds", {})

            norm_dtype = torch.float16 if is_cuda else torch.float32
            self._koharu_mean = torch.tensor([0.485, 0.456, 0.406], device=self.device, dtype=norm_dtype).view(1, 3, 1, 1)
            self._koharu_std = torch.tensor([0.229, 0.224, 0.225], device=self.device, dtype=norm_dtype).view(1, 3, 1, 1)

        rf = self._koharu_layout_model
        rec = getattr(self, "_koharu_layout_rec", {})
        thresh = self._resolve_detection_thresholds(0.25)
        user_conf = thresh["user_conf"]
        rec_text = float(rec.get("text", 0.25))
        rec_bubble = float(rec.get("bubble", 0.50))
        text_thresh = min(user_conf, rec_text) if "detection_confidence" in self.cfg else rec_text
        sfx_thresh = max(text_thresh, float(rec.get("onomatopoeia", 0.30)))
        bubble_thresh = min(rec_bubble, max(0.20, user_conf + 0.15)) if user_conf < 0.35 else rec_bubble
        min_thresh = min(text_thresh, sfx_thresh, bubble_thresh)

        img_rgb = image if image.mode == "RGB" else image.convert("RGB")
        img_w, img_h = img_rgb.size
        ps = int(getattr(rf.model_config, "patch_size", 12))
        nw = int(getattr(rf.model_config, "num_windows", 2))
        block_size = max(24, ps * nw)
        max_side_cap = min(
            int(getattr(rf.model, "resolution", 1920)),
            max(720, int(self.cfg.get("koharu_resolution", 1152))),
        )
        num_select = int(getattr(rf.model.args, "num_select", 160))

        # Tile very tall webtoon strips so width isn't downscaled below readable detail
        if img_h > img_w * 1.8:
            tile_h = max(640, int(img_w * 1.5))
            stride = max(400, int(tile_h * 0.75))
            y_offsets = list(range(0, max(1, img_h - tile_h + 1), stride))
            if y_offsets[-1] + tile_h < img_h:
                y_offsets.append(max(0, img_h - tile_h))
        else:
            tile_h = img_h
            y_offsets = [0]

        def _mask2d_to_poly(mask_2d, box, tile_w, tile_hh, y_off):
            if mask_2d is None:
                return None
            mh, mw = mask_2d.shape[:2]
            sx = mw / float(max(1, tile_w))
            sy = mh / float(max(1, tile_hh))
            rx1 = max(0, int(np.floor(box[0] * sx)) - 1)
            ry1 = max(0, int(np.floor((box[1] - y_off) * sy)) - 1)
            rx2 = min(mw, int(np.ceil(box[2] * sx)) + 2)
            ry2 = min(mh, int(np.ceil((box[3] - y_off) * sy)) + 2)
            if rx2 <= rx1 or ry2 <= ry1:
                return None
            roi = mask_2d[ry1:ry2, rx1:rx2].astype(np.uint8)
            contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None
            largest = max(contours, key=cv2.contourArea)
            if len(largest) <= 2:
                return None
            pts_f = largest.reshape(-1, 2).astype(np.float32)
            pts_f[:, 0] = np.clip((pts_f[:, 0] + rx1) / sx, 0, img_w - 1)
            pts_f[:, 1] = np.clip((pts_f[:, 1] + ry1) / sy + y_off, 0, img_h - 1)
            return np.round(pts_f).astype(int).tolist()

        def _iou(a, b):
            ix1 = max(a[0], b[0])
            iy1 = max(a[1], b[1])
            ix2 = min(a[2], b[2])
            iy2 = min(a[3], b[3])
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
            if inter <= 0:
                return 0.0
            area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
            area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
            return inter / (area_a + area_b - inter)

        bubbles = []
        bubble_bboxes = []
        text_candidates = []
        sfx_candidates = []
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
        norm_dtype = torch.float16 if is_cuda else torch.float32
        mean_t = getattr(self, "_koharu_mean", None)
        std_t = getattr(self, "_koharu_std", None)

        for y_off in y_offsets:
            tile = img_rgb if (y_off == 0 and tile_h == img_h) else img_rgb.crop((0, y_off, img_w, min(img_h, y_off + tile_h)))
            tw_orig, th_orig = tile.size
            scale = max_side_cap / float(max(tw_orig, th_orig))
            th = min(max_side_cap, max(block_size, ((int(round(th_orig * scale)) + block_size - 1) // block_size) * block_size))
            tw = min(max_side_cap, max(block_size, ((int(round(tw_orig * scale)) + block_size - 1) // block_size) * block_size))

            arr = np.array(tile, dtype=np.uint8, copy=True)
            t_in = torch.from_numpy(arr).to(self.device, non_blocking=is_cuda).permute(2, 0, 1).unsqueeze(0).to(norm_dtype) / 255.0
            if th != th_orig or tw != tw_orig:
                t_in = F.interpolate(t_in, size=(th, tw), mode="bilinear", align_corners=False)
            if mean_t is not None and std_t is not None:
                t_in = (t_in - mean_t) / std_t

            ctx_mgr = torch.autocast("cuda", dtype=torch.float16) if is_cuda else torch.inference_mode()
            with torch.inference_mode(), ctx_mgr:
                out = rf.model.model(t_in)
                if isinstance(out, tuple):
                    out_bbox, out_logits = out[0], out[1]
                    out_masks = out[2] if len(out) > 2 else None
                else:
                    out_bbox, out_logits = out["pred_boxes"], out["pred_logits"]
                    out_masks = out.get("pred_masks")

                prob = out_logits.sigmoid()
                topk_vals, topk_idx = torch.topk(prob.view(1, -1), min(num_select, prob.shape[1] * prob.shape[2]), dim=1)
                scores_t = topk_vals[0]
                k_boxes = topk_idx[0] // out_logits.shape[2]
                labels_t = topk_idx[0] % out_logits.shape[2]

                # Filter low-confidence & unused panel class (3) on GPU before copying masks
                keep = (scores_t >= min_thresh) & (labels_t != 3)
                if not keep.any():
                    continue
                k_idx = k_boxes[keep]
                kept_scores = scores_t[keep].float().cpu().numpy()
                kept_labels = labels_t[keep].cpu().numpy()
                boxes_t = box_ops.box_cxcywh_to_xyxy(out_bbox[0, k_idx])
                scale_t = torch.tensor([tw_orig, th_orig, tw_orig, th_orig], device=boxes_t.device, dtype=boxes_t.dtype)
                xyxy = (boxes_t * scale_t).float().cpu().numpy()
                masks = (out_masks[0, k_idx] > 0.0).cpu().numpy() if out_masks is not None else None

            for i in range(len(xyxy)):
                cid = int(kept_labels[i])
                score = float(kept_scores[i])
                box = xyxy[i].copy()
                box[1] += y_off
                box[3] += y_off
                mask_2d = masks[i] if masks is not None else None

                if cid == 2 and score >= bubble_thresh:
                    bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
                    if bw > 0.96 * img_w and bh > 0.92 * ref_h:
                        continue
                    if not any(self._box_iou(box, eb) > 0.6 for eb in bubble_bboxes):
                        bpts = _mask2d_to_poly(mask_2d, box, tw_orig, th_orig, y_off)
                        bubbles.append((mask_2d, bpts, box, tw_orig, th_orig, y_off))
                        bubble_bboxes.append(box)
                elif cid == 0 and score >= text_thresh:
                    t_poly = _mask2d_to_poly(mask_2d, box, tw_orig, th_orig, y_off)
                    if t_poly is not None:
                        arr_p = np.asarray(t_poly)
                        bw_box = max(1.0, float(box[2] - box[0]))
                        bh_box = max(1.0, float(box[3] - box[1]))
                        if float(arr_p[:, 0].max() - arr_p[:, 0].min()) < 0.65 * bw_box or float(arr_p[:, 1].max() - arr_p[:, 1].min()) < 0.75 * bh_box:
                            t_poly = None
                    if not any(_iou(box, tb) > 0.6 for tb, _, _, _ in text_candidates):
                        text_candidates.append((box, score, 0, t_poly))
                elif cid == 1 and score >= sfx_thresh:
                    t_poly = _mask2d_to_poly(mask_2d, box, tw_orig, th_orig, y_off)
                    if t_poly is not None:
                        arr_p = np.asarray(t_poly)
                        bw_box = max(1.0, float(box[2] - box[0]))
                        bh_box = max(1.0, float(box[3] - box[1]))
                        if float(arr_p[:, 0].max() - arr_p[:, 0].min()) < 0.65 * bw_box or float(arr_p[:, 1].max() - arr_p[:, 1].min()) < 0.75 * bh_box:
                            t_poly = None
                    if not any(_iou(box, sb) > 0.6 for sb, _, _, _ in sfx_candidates):
                        sfx_candidates.append((box, score, 1, t_poly))

        self._last_bubble_masks = [bpts for _, bpts, _, _, _, _ in bubbles if bpts is not None]

        kept = list(text_candidates)
        for sbox, sscore, scid, spoly in sfx_candidates:
            if not any(_iou(sbox, tbox) > 0.6 for tbox, _, _, _ in kept):
                kept.append((sbox, sscore, scid, spoly))

        regions = []
        for box, score, cid, t_poly in kept:
            x1 = max(0, int(round(box[0])))
            y1 = max(0, int(round(box[1])))
            x2 = min(img_w, int(round(box[2])))
            y2 = min(img_h, int(round(box[3])))
            if x2 <= x1 or y2 <= y1:
                continue

            cx = min(img_w - 1, max(0, int((x1 + x2) * 0.5)))
            cy = min(img_h - 1, max(0, int((y1 + y2) * 0.5)))

            bubble_id = -1
            this_mask_pts = None
            best_b_area = float("inf")
            for j, (bmask, bpts, bbox, tw_o, th_o, by_off) in enumerate(bubbles):
                inside = False
                if bmask is not None and by_off <= cy < (by_off + th_o):
                    mh, mw = bmask.shape[:2]
                    mcx = min(mw - 1, max(0, int(cx * mw / float(max(1, tw_o)))))
                    mcy = min(mh - 1, max(0, int((cy - by_off) * mh / float(max(1, th_o)))))
                    inside = bool(bmask[mcy, mcx])
                elif bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]:
                    inside = True
                if inside:
                    b_area = max(1.0, float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])))
                    if b_area < best_b_area:
                        best_b_area = b_area
                        bubble_id = j
                        this_mask_pts = bpts

            if cid == 1 and bubble_id == -1:
                continue

            regions.append(
                BubbleRegion(
                    x=x1,
                    y=y1,
                    w=x2 - x1,
                    h=y2 - y1,
                    source_text="",
                    bubble_id=bubble_id,
                    mask_pts=this_mask_pts,
                    text_mask_pts=t_poly,
                )
            )

        return regions

    def _run_mit_detect(self, image_path: str, image: Image.Image, force_det=None) -> List[BubbleRegion]:
        """Use manga-image-translator's detection + OCR pipeline."""
        try:
            import asyncio
            from manga_translator import MangaTranslator
            from manga_translator.config import (
                Config,
                Detector as MITDetector,
                Ocr as MITOcr,
                Renderer as MITRenderer,
                Inpainter as MITInpainter,
                Translator as MITTranslator,
            )

            params = {
                "use_gpu": self.device.startswith("cuda"),
                "verbose": False,
                "kernel_size": 3,
                "pre_dict": None,
                "post_dict": None,
            }
            translator_obj = MangaTranslator(params)

            cfg = Config()
            det_key = force_det if force_det else self._mit_cfg.get("detector", "default")
            ocr_key = self._mit_cfg.get("ocr", "48px")
            try:
                cfg.detector.detector = MITDetector(det_key)
            except (ValueError, KeyError):
                cfg.detector.detector = MITDetector.default
            try:
                cfg.ocr.ocr = MITOcr(ocr_key)
            except (ValueError, KeyError):
                cfg.ocr.ocr = MITOcr.ocr48px

            cfg.translator.translator = MITTranslator.none
            cfg.render.renderer = MITRenderer.none
            cfg.inpainter.inpainter = MITInpainter.none

            async def _detect():
                return await translator_obj.translate(image, cfg, skip_context_save=True)

            ctx = asyncio.run(_detect())

            regions = []
            text_regions = getattr(ctx, "text_regions", None) or []
            for tr in text_regions:
                xyxy = getattr(tr, "xyxy", None)
                if xyxy is None:
                    xyxy = getattr(tr, "aabb", None)
                if xyxy is None:
                    continue
                x1, y1, x2, y2 = int(xyxy[0]), int(xyxy[1]), int(xyxy[2]), int(xyxy[3])
                ocr_text = getattr(tr, "text", "") or ""
                regions.append(
                    BubbleRegion(
                        x=x1,
                        y=y1,
                        w=x2 - x1,
                        h=y2 - y1,
                        source_text=ocr_text,
                    )
                )

            regions = self._merge_nearby_regions(regions)
            logger.debug("Detected %d text regions via MIT (after merging).", len(regions))
            return regions

        except ImportError:
            logger.error("manga-image-translator is not installed. Run setup.bat to install.")
            raise
        except Exception as exc:
            import traceback

            logger.error("MIT detect failed (%s)\n%s", exc, traceback.format_exc())
            raise

    # ── Region splitting, merging, deduplication & SFX filtering ──────────────

    @staticmethod
    def _column_width_threshold(img_w: int, img_h: int) -> int:
        """Scale the single-column vertical text width threshold with page width (handling 2-page spreads)."""
        page_w = img_w * 0.5 if img_w > img_h * 1.1 else img_w
        return max(115, int(page_w * 0.12))

    def _resegment_horizontal_prose(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """
        Detect wide multi-line horizontal prose / afterword / colophon regions via DBNet line boxes
        and cluster them cleanly by paragraph, replacing clipped YOLO blocks that overlap them.
        """
        img_w, img_h = image.size
        # Only free-floating regions can be horizontal prose blocks; skip DBNet on bubble-only chunks.
        free_regs = [r for r in regions if r.bubble_id == -1]
        has_wide_free = any(r.w >= 0.30 * img_w and r.h >= 30 for r in free_regs)
        if not has_wide_free:
            return regions

        try:
            import cv2
            from core.paddleocr_wrapper import detect_text_lines_dbnet

            band_y1 = max(0, min(r.y for r in free_regs) - 250)
            band_y2 = min(img_h, max(r.y + r.h for r in free_regs) + 250)
            if band_y1 == 0 and band_y2 == img_h:
                raw_boxes = detect_text_lines_dbnet(image, cfg=self.cfg)
            else:
                band_img = image.crop((0, band_y1, img_w, band_y2))
                raw_boxes = [
                    (x1, y1 + band_y1, x2, y2 + band_y1)
                    for x1, y1, x2, y2 in detect_text_lines_dbnet(band_img, cfg=self.cfg)
                ]
        except Exception as exc:
            logger.debug("[Prose Segment] DBNet scan skipped (%s)", exc)
            return regions

        if not raw_boxes:
            return regions

        valid_bubbles = [np.asarray(m) for m in (getattr(self, "_last_bubble_masks", None) or []) if len(m) > 2]
        gray = np.array(image.convert("L"))

        lines = []
        for x1, y1, x2, y2 in raw_boxes:
            w, h = x2 - x1, y2 - y1
            if w < 4 or h < 6 or h > max(75, int(img_h * 0.065)):
                continue
            is_horiz = w >= max(24, h * 1.3)
            is_bullet = (w <= 42 and h <= 42)
            if not is_horiz and not is_bullet:
                continue
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            if any(cv2.pointPolygonTest(poly.astype(np.float32), (cx, cy), False) >= 0 for poly in valid_bubbles):
                continue
            lines.append([x1, y1, x2, y2, is_bullet])

        if not lines:
            return regions

        # 1. Merge same-row fragments (split line chunks & leading ■/• bullets)
        lines.sort(key=lambda r: (r[1], r[0]))
        merged_rows = []
        used = [False] * len(lines)
        for i in range(len(lines)):
            if used[i]:
                continue
            used[i] = True
            row_items = [lines[i]]
            changed = True
            while changed:
                changed = False
                rx1 = min(it[0] for it in row_items)
                ry1 = min(it[1] for it in row_items)
                rx2 = max(it[2] for it in row_items)
                ry2 = max(it[3] for it in row_items)
                rw, rh = rx2 - rx1, ry2 - ry1
                for j in range(len(lines)):
                    if used[j]:
                        continue
                    bx1, by1, bx2, by2, b_bullet = lines[j]
                    bh = by2 - by1
                    ov_y = min(ry2, by2) - max(ry1, by1)
                    min_h = min(rh, bh)
                    has_bullet = (rw <= 42 and rh <= 42) or b_bullet
                    max_h_ratio = 4.0 if has_bullet else 2.2
                    if ov_y < 0.40 * min_h or max(rh, bh) > max_h_ratio * max(1, min_h):
                        continue
                    h_gap = max(bx1 - rx2, rx1 - bx2)
                    if h_gap <= max(24, int(1.25 * min_h)):
                        if h_gap > 2:
                            gx1, gx2 = min(rx2, bx2), max(rx1, bx1)
                            oy1, oy2 = max(ry1, by1), min(ry2, by2)
                            band = gray[oy1:oy2, gx1:gx2]
                            ctx = gray[
                                max(0, oy1 - 4) : min(img_h, oy2 + 4),
                                max(0, min(rx1, bx1)) : min(img_w, max(rx2, bx2)),
                            ]
                            bg_est = float(np.median(ctx)) if ctx.size > 0 else 255.0
                            if band.size > 0:
                                is_dark_bg = bg_est < 128
                                line_frac = (
                                    float(np.max(np.mean(band > 160, axis=0)))
                                    if is_dark_bg
                                    else float(np.max(np.mean(band < 95, axis=0)))
                                )
                                if line_frac > 0.75:
                                    continue
                        row_items.append(lines[j])
                        used[j] = True
                        changed = True

            x1 = min(it[0] for it in row_items)
            y1 = min(it[1] for it in row_items)
            x2 = max(it[2] for it in row_items)
            y2 = max(it[3] for it in row_items)
            if (x2 - x1) >= max(24, int((y2 - y1) * 1.25)):
                merged_rows.append([x1, y1, x2, y2])

        if len(merged_rows) < 3:
            return regions
        wide_rows = [r for r in merged_rows if (r[2] - r[0]) >= 0.28 * img_w]
        if len(wide_rows) < 2:
            return regions

        med_lh = float(np.median([r[3] - r[1] for r in merged_rows]))
        merged_rows.sort(key=lambda r: (r[1], r[0]))

        small_gaps = []
        for k in range(len(merged_rows) - 1):
            a, b = merged_rows[k], merged_rows[k + 1]
            ov_x = min(a[2], b[2]) - max(a[0], b[0])
            if ov_x >= 0.3 * min(a[2] - a[0], b[2] - b[0]):
                vg = b[1] - a[3]
                if -0.3 * med_lh <= vg <= 0.55 * med_lh:
                    small_gaps.append(vg)
        typical_vg = float(np.median(small_gaps)) if small_gaps else 0.15 * med_lh
        max_para_vg = max(10.0, min(0.60 * med_lh, max(0.38 * med_lh, typical_vg * 2.2 + 5.0)))

        def _has_horiz_border(a, b) -> bool:
            gy1, gy2 = max(0, min(a[3], b[3])), min(img_h, max(a[1], b[1]))
            ox1, ox2 = max(a[0], b[0]), min(a[2], b[2])
            if gy2 - gy1 >= 2 and ox2 - ox1 >= 24:
                band = gray[gy1:gy2, ox1:ox2]
                ctx = gray[max(0, a[1]) : min(img_h, b[3]), ox1:ox2]
                bg_est = float(np.median(ctx)) if ctx.size > 0 else 255.0
                is_dark_bg = bg_est < 128
                line_frac = (
                    float(np.max(np.mean(band > 160, axis=1)))
                    if is_dark_bg
                    else float(np.max(np.mean(band < 95, axis=1)))
                )
                return line_frac > 0.70
            return False

        # 2. Cluster horizontal rows into paragraphs / logical blocks
        paragraphs = []
        cur_para = [merged_rows[0]]
        for row in merged_rows[1:]:
            prev = cur_para[-1]
            p_x1 = min(r[0] for r in cur_para)
            p_x2 = max(r[2] for r in cur_para)
            vg = row[1] - prev[3]
            ov_x = min(p_x2, row[2]) - max(p_x1, row[0])
            min_w = min(p_x2 - p_x1, row[2] - row[0])
            cur_w = row[2] - row[0]

            split = False
            if vg > max_para_vg or vg < -0.4 * med_lh or _has_horiz_border(prev, row):
                split = True
            elif ov_x < 0.25 * min_w and abs(row[0] - p_x1) > 2.5 * med_lh:
                split = True
            elif abs(row[0] - cur_para[0][0]) > 1.8 * med_lh and not (
                len(cur_para) == 1 and row[0] < cur_para[0][0]
            ):
                split = True
            elif len(cur_para) >= 2:
                base_x1 = cur_para[0][0]
                if (
                    (prev[0] - base_x1) >= 0.45 * med_lh
                    and (prev[0] - row[0]) >= 0.40 * med_lh
                    and row[0] <= base_x1 + 0.30 * med_lh
                ):
                    split = True

            if not split and len(cur_para) >= 2 and (row[0] - p_x1) >= 0.50 * med_lh and prev[2] < p_x2 - 2.0 * med_lh:
                if cur_w >= 0.45 * (p_x2 - p_x1):
                    split = True

            if split:
                paragraphs.append(cur_para)
                cur_para = [row]
            else:
                cur_para.append(row)
        if cur_para:
            paragraphs.append(cur_para)

        prose_bands = [
            p
            for p in paragraphs
            if (max(r[2] for r in p) - min(r[0] for r in p)) >= 0.28 * img_w
            and (len(p) >= 2 or (max(r[2] for r in p) - min(r[0] for r in p)) >= 0.45 * img_w)
        ]
        if not prose_bands:
            return regions

        prose_regions: List[BubbleRegion] = []
        band_ranges = [
            (
                min(r[1] for r in pb) - int(4 * med_lh),
                max(r[3] for r in pb) + int(4 * med_lh),
            )
            for pb in prose_bands
        ]
        for p in paragraphs:
            py1 = min(r[1] for r in p)
            py2 = max(r[3] for r in p)
            px1 = min(r[0] for r in p)
            px2 = max(r[2] for r in p)
            pw = px2 - px1
            in_prose_band = any(py2 >= by1 and py1 <= by2 for by1, by2 in band_ranges)
            if in_prose_band and (pw >= 0.08 * img_w or len(p) >= 2):
                pr = BubbleRegion(
                    x=px1,
                    y=py1,
                    w=pw,
                    h=py2 - py1,
                    source_text="",
                    bubble_id=-1,
                    mask_pts=None,
                )
                pr._is_prose_block = True
                pr._no_v_merge = True
                pr._prose_lines = [(int(r[0]), int(r[1]), int(r[2]), int(r[3])) for r in p]
                prose_regions.append(pr)

        if not prose_regions:
            return regions

        # Keep existing regions that do NOT overlap the cleanly segmented prose blocks
        kept_existing: List[BubbleRegion] = []
        for r in regions:
            if r.bubble_id != -1:
                kept_existing.append(r)
                continue
            r_area = max(1, r.w * r.h)
            overlaps_prose = False
            for pr in prose_regions:
                ix1 = max(r.x, pr.x)
                iy1 = max(r.y, pr.y)
                ix2 = min(r.x + r.w, pr.x + pr.w)
                iy2 = min(r.y + r.h, pr.y + pr.h)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter > 0.12 * min(r_area, max(1, pr.w * pr.h)):
                    overlaps_prose = True
                    break
            if not overlaps_prose:
                kept_existing.append(r)

        logger.info(
            "[Prose Segment] Detected %d horizontal prose blocks (replaced %d clipped regions).",
            len(prose_regions),
            len(regions) - len(kept_existing),
        )
        return kept_existing + prose_regions

    def _split_tall_regions(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Split wide multi-paragraph blocks or tall split-panel/multi-bubble stacks across clean horizontal gaps."""
        result = []
        for region in regions:
            if getattr(region, "_is_prose_block", False) or region.h < 120 or region.w < 40:
                result.append(region)
                continue

            aspect = region.h / max(region.w, 1)
            is_wide_multiblock = region.w >= 120 and aspect < 2.0 and region.bubble_id == -1
            is_tall_stack = aspect >= 2.0 and region.h >= 160
            if not is_wide_multiblock and not is_tall_stack:
                result.append(region)
                continue

            crop = image.crop((region.x, region.y, region.x + region.w, region.y + region.h))
            gray = np.array(crop.convert("L"))
            img_w, img_h = image.size
            col_w_thresh = self._column_width_threshold(img_w, img_h)
            is_narrow_col = is_tall_stack and region.w < col_w_thresh
            if is_tall_stack:
                if is_narrow_col:
                    trim = max(2, min(10, int(gray.shape[1] * 0.08)))
                elif region.bubble_id != -1:
                    trim = max(4, int(gray.shape[1] * 0.12))
                else:
                    trim = max(4, int(gray.shape[1] * 0.28))
            else:
                trim = 2 if gray.shape[1] > 40 else 0
            core_gray = gray[:, trim : gray.shape[1] - trim] if gray.shape[1] > trim * 2 + 8 else gray

            candidate_splits = []
            if is_tall_stack:
                bg_p75 = float(np.percentile(core_gray, 75))
                row_std_t = np.std(core_gray, axis=1)
                row_mean_t = np.mean(core_gray, axis=1)
                blank_row = (row_std_t < 11.0) & (row_mean_t > 180) & (np.max(core_gray < (bg_p75 - 40), axis=1) == 0)

                # 1) Large ink-free uniform gap (1-col vertical text & in-bubble text need wider gaps so punctuation/short glyphs aren't split)
                if is_narrow_col:
                    min_gap_h = max(28, int(region.w * 0.70), int(region.h * 0.07))
                elif region.bubble_id != -1:
                    min_gap_h = max(28, int(region.w * 0.45), int(region.h * 0.07))
                else:
                    min_gap_h = max(16, int(region.h * 0.035))
                gap_runs = []
                in_g, gs = False, 0
                for i, is_blank in enumerate(blank_row):
                    if is_blank and not in_g:
                        gs, in_g = i, True
                    elif not is_blank and in_g:
                        if gs > 0:
                            gap_runs.append((gs, i, i - gs))
                        in_g = False
                for gs_i, _ge_i, gl_i in gap_runs:
                    mid_i = gs_i + gl_i // 2
                    if gl_i >= min_gap_h and mid_i >= 60 and (region.h - mid_i) >= 60:
                        candidate_splits.append(mid_i)

                # 2) Continuous horizontal dark panel/box border crossing edge-to-edge with clean blank gutters on both sides
                if not candidate_splits:
                    full_dark_frac = np.mean(gray < 105, axis=1)
                    edge_w = max(2, min(4, gray.shape[1] // 10))
                    touches_both_edges = (np.min(gray[:, :edge_w], axis=1) < 120) & (np.min(gray[:, -edge_w:], axis=1) < 120)
                    mid_y0 = max(60, int(region.h * 0.20))
                    mid_y1 = min(region.h - 60, int(region.h * 0.80))
                    require_edge_border = is_narrow_col or region.bubble_id != -1
                    for y in range(mid_y0, mid_y1):
                        is_border_row = (
                            full_dark_frac[y] > 0.78 and bool(touches_both_edges[y])
                            if require_edge_border
                            else (np.mean(core_gray[y] < 105) > 0.72 and full_dark_frac[y] > 0.55)
                        )
                        if is_border_row:
                            above_blank = int(np.sum(blank_row[max(0, y - 18) : y]))
                            below_blank = int(np.sum(blank_row[y + 1 : min(region.h, y + 19)]))
                            if above_blank >= 4 and below_blank >= 4:
                                candidate_splits.append(y)
                                break
            else:
                row_std = np.std(core_gray, axis=1)
                row_mean = np.mean(core_gray, axis=1)
                gap_mask = (row_std < 15) & (row_mean > 190)

                gap_runs = []
                in_gap = False
                gap_start = 0
                for i, is_gap in enumerate(gap_mask):
                    if is_gap and not in_gap:
                        gap_start = i
                        in_gap = True
                    elif not is_gap and in_gap:
                        if gap_start > 0:
                            gap_runs.append((gap_start, i, i - gap_start))
                        in_gap = False

                if gap_runs:
                    ink_bands = []
                    in_ink = False
                    ink_start = 0
                    for i, is_gap in enumerate(gap_mask):
                        if not is_gap and not in_ink:
                            ink_start = i
                            in_ink = True
                        elif is_gap and in_ink:
                            if i - ink_start >= 4:
                                ink_bands.append((ink_start, i))
                            in_ink = False
                    if in_ink and len(gap_mask) - ink_start >= 4:
                        ink_bands.append((ink_start, len(gap_mask)))

                    if len(ink_bands) >= 4:
                        band_heights = sorted(b[1] - b[0] for b in ink_bands)
                        internal_gaps = sorted(
                            ink_bands[k + 1][0] - ink_bands[k][1] for k in range(len(ink_bands) - 1)
                        )
                        med_band_h = band_heights[len(band_heights) // 2]
                        med_gap = internal_gaps[len(internal_gaps) // 2]
                        min_gap_height = max(12, int(med_gap * 1.8), int(med_band_h * 0.75))
                        candidate_splits = [gs + gl // 2 for gs, _ge, gl in gap_runs if gl >= min_gap_height]

            if not candidate_splits:
                result.append(region)
                continue

            min_slice_h = 50 if is_tall_stack else 24
            boundaries = [0] + candidate_splits + [region.h]
            valid_slices = []
            for j in range(len(boundaries) - 1):
                sub_y = boundaries[j]
                sub_h = boundaries[j + 1] - sub_y
                if sub_h < min_slice_h:
                    continue
                sub_gray = core_gray[sub_y : sub_y + sub_h, :]
                if float(np.percentile(sub_gray, 5)) > 180 and float(np.std(sub_gray)) < 12:
                    continue
                # Trim leading/trailing blank rows so the paragraph gap is preserved between slices
                ink_rows = np.flatnonzero((np.std(sub_gray, axis=1) >= 12.0) | (np.mean(sub_gray, axis=1) <= 190.0))
                if len(ink_rows) > 0:
                    pad_trim = 3
                    t0 = max(0, int(ink_rows[0]) - pad_trim)
                    t1 = min(sub_h, int(ink_rows[-1]) + 1 + pad_trim)
                    if (t1 - t0) >= min_slice_h:
                        sub_y = sub_y + t0
                        sub_h = t1 - t0
                valid_slices.append((sub_y, sub_h))

            if len(valid_slices) <= 1:
                result.append(region)
                continue

            logger.info(
                "[Split] Multi-block region (%dx%d, aspect=%.1f) split into %d parts",
                region.w,
                region.h,
                aspect,
                len(valid_slices),
            )
            for sub_y, sub_h in valid_slices:
                sub_reg = BubbleRegion(
                    x=region.x,
                    y=region.y + sub_y,
                    w=region.w,
                    h=sub_h,
                    source_text="",
                    bubble_id=region.bubble_id,
                    mask_pts=region.mask_pts,
                    is_bubble_text=region.is_bubble_text,
                )
                sub_reg._no_v_merge = True
                if getattr(region, "_gap_fill_text", ""):
                    sub_reg._gap_fill_text = ""
                result.append(sub_reg)

        return self._split_wide_multicolumn(image, result)

    def _split_wide_multicolumn(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Split wide horizontal regions that span multiple side-by-side speech bubbles/columns."""
        out: List[BubbleRegion] = []
        for region in regions:
            if region.w < 260 or region.h < 120 or (region.w / max(region.h, 1)) < 1.25:
                out.append(region)
                continue

            crop = image.crop((region.x, region.y, region.x + region.w, region.y + region.h))
            gray = np.array(crop.convert("L")).astype(np.float32)
            trim_y = min(6, max(2, int(region.h * 0.03)))
            core = gray[trim_y : region.h - trim_y, :] if region.h > trim_y * 2 + 12 else gray

            # Row-adaptive ink mask works across two-tone gray/white backgrounds and dark backgrounds
            row_med = np.median(core, axis=1, keepdims=True)
            ink = np.abs(core - row_med) > 52.0
            col_ink_frac = np.mean(ink, axis=0)
            col_dark_frac = np.mean(core < 95.0, axis=0)

            # Column gutter: almost zero ink across the entire vertical height
            gutter_col = (col_ink_frac < 0.025) & (col_dark_frac < 0.03)
            min_gutter_w = max(14, int(region.h * 0.055))
            if getattr(region, "bubble_id", -1) != -1 and region.mask_pts is not None:
                min_gutter_w = max(22, int(region.h * 0.16))

            gutter_runs = []
            in_g, gs = False, 0
            for x_i, is_g in enumerate(gutter_col):
                if is_g and not in_g:
                    gs, in_g = x_i, True
                elif not is_g and in_g:
                    has_divider = bool(np.max(col_dark_frac[gs:x_i]) > 0.35) if x_i > gs else False
                    req_w = max(12, int(region.h * 0.055)) if has_divider else min_gutter_w
                    if gs > 0 and (x_i - gs) >= req_w:
                        gutter_runs.append((gs, x_i, x_i - gs))
                    in_g = False

            if not gutter_runs:
                out.append(region)
                continue

            # Candidate split midpoints that leave >= 80px wide slices on each side
            cand_xs = [gs + gl // 2 for gs, _ge, gl in gutter_runs if (gs + gl // 2) >= 80 and (region.w - (gs + gl // 2)) >= 80]
            if not cand_xs:
                out.append(region)
                continue

            # Validate that each resulting slice has >= 2 real text bands (prevents splitting across em-dash '—' or spaces)
            bounds = [0] + cand_xs + [region.w]
            valid_slices = []
            min_band_h = max(10, int(core.shape[0] * 0.08))
            for j in range(len(bounds) - 1):
                sx = bounds[j]
                sw = bounds[j + 1] - sx
                if sw < 80:
                    continue
                sub_ink = ink[:, sx : sx + sw]
                row_has_ink = np.mean(sub_ink, axis=1) > 0.02
                # Count distinct horizontal ink bands whose height >= min_band_h
                bands = 0
                in_b = False
                b_start = 0
                for r_idx, r_flag in enumerate(row_has_ink):
                    if r_flag and not in_b:
                        b_start = r_idx
                        in_b = True
                    elif not r_flag and in_b:
                        if (r_idx - b_start) >= min_band_h:
                            bands += 1
                        in_b = False
                if in_b and (len(row_has_ink) - b_start) >= min_band_h:
                    bands += 1
                ink_rows = int(np.sum(row_has_ink))
                if ink_rows >= max(18, int(core.shape[0] * 0.25)) and bands >= 2:
                    valid_slices.append((sx, sw))

            if len(valid_slices) <= 1:
                out.append(region)
                continue

            logger.info(
                "[Split] Wide multi-column region (%dx%d) split into %d columns",
                region.w,
                region.h,
                len(valid_slices),
            )
            for sx, sw in valid_slices:
                sub_reg = BubbleRegion(
                    x=region.x + sx,
                    y=region.y,
                    w=sw,
                    h=region.h,
                    source_text="",
                    bubble_id=region.bubble_id,
                    mask_pts=region.mask_pts,
                    is_bubble_text=region.is_bubble_text,
                )
                if getattr(region, "_gap_fill_text", ""):
                    sub_reg._gap_fill_text = ""
                out.append(sub_reg)

        return out

    def _merge_nearby_regions(self, regions: List[BubbleRegion], image: Image.Image = None) -> List[BubbleRegion]:
        """Merge fragments belonging to the same speech bubble without merging separate left/right or split-panel bubbles."""
        if len(regions) <= 1:
            return regions

        det_key = str(self.cfg.get("detection_engine", "default")).lower()
        is_block_detector = det_key in ("ogkalu_stable_dual", "koharu_layout", "ogkalu_rtdetr", "default")

        src_lang = (self.cfg.get("source_lang_override") or self.cfg.get("source_lang") or "").lower()
        is_cjk = any(k in src_lang for k in ("jp", "japan", "ko", "kor", "zh", "ch")) or src_lang == ""
        gray_img = np.array(image.convert("L")) if image is not None else None

        def _has_horiz_border_and_gutter(a: BubbleRegion, b: BubbleRegion) -> bool:
            if gray_img is None:
                return False
            img_h, img_w = gray_img.shape
            col_w_thresh = self._column_width_threshold(img_w, img_h)
            ox1 = max(a.x, b.x)
            ox2 = min(a.x + a.w, b.x + b.w)
            ow = ox2 - ox1
            is_narrow_ow = ow < col_w_thresh
            pad_x = max(2, min(5, int(ow * 0.08))) if is_narrow_ow else max(4, int(ow * 0.15))
            if ow - pad_x * 2 < 10:
                return False
            top_r, bot_r = (a, b) if a.y <= b.y else (b, a)
            gy1 = max(0, min(top_r.y + top_r.h, bot_r.y) - 10)
            gy2 = min(img_h, max(top_r.y + top_r.h, bot_r.y) + 10)
            if gy2 - gy1 < 4:
                return False
            band = gray_img[gy1:gy2, ox1 + pad_x : ox2 - pad_x]
            blank_band = (np.std(band, axis=1) < 9.0) & (np.mean(band, axis=1) > 180)
            if is_narrow_ow:
                edge_w = max(2, min(4, band.shape[1] // 10))
                touches = (np.min(band[:, :edge_w], axis=1) < 120) & (np.min(band[:, -edge_w:], axis=1) < 120)
                border_rows = np.where((np.mean(band < 105, axis=1) > 0.78) & touches)[0]
                has_border = any(
                    int(np.sum(blank_band[:r])) >= 2 and int(np.sum(blank_band[r + 1 :])) >= 2
                    for r in border_rows
                ) if len(band) >= 8 else bool(len(border_rows) > 0)
                min_gutter = max(22, int(ow * 0.45))
            else:
                has_border = float(np.max(np.mean(band < 105, axis=1))) > 0.65
                min_gutter = max(8, int(ow * 0.12))
            uniform_blank_rows = int(np.sum(blank_band))
            return has_border or uniform_blank_rows >= min_gutter

        def _has_vert_border(a: BubbleRegion, b: BubbleRegion) -> bool:
            if gray_img is None:
                return False
            left_r, right_r = (a, b) if a.x <= b.x else (b, a)
            # Overlapping edge slivers (e.g. gap-fill continuation) are not separated by a panel border
            if (left_r.x + left_r.w) > right_r.x + 2 and (
                getattr(a, "_gap_fill_text", "") or getattr(b, "_gap_fill_text", "")
            ):
                return False
            img_h, img_w = gray_img.shape
            oy1 = max(a.y, b.y)
            oy2 = min(a.y + a.h, b.y + b.h)
            if oy2 - oy1 < 12:
                return False
            gx1 = max(0, min(left_r.x + left_r.w, right_r.x) - 8)
            gx2 = min(img_w, max(left_r.x + left_r.w, right_r.x) + 8)
            if gx2 - gx1 < 3:
                return False
            band = gray_img[oy1:oy2, gx1:gx2]
            return float(np.max(np.mean(band < 95, axis=0))) > 0.82

        def _has_vert_gutter_between(a: BubbleRegion, b: BubbleRegion) -> bool:
            """Return True if two tall multi-line regions are separated by a full-height ink-free column gutter."""
            if gray_img is None or min(a.h, b.h) < 120:
                return False
            left_r, right_r = (a, b) if a.x <= b.x else (b, a)
            gap = right_r.x - (left_r.x + left_r.w)
            if gap < 14:
                return False
            oy1 = max(a.y, b.y)
            oy2 = min(a.y + a.h, b.y + b.h)
            if oy2 - oy1 < 60:
                return False
            band = gray_img[oy1:oy2, left_r.x + left_r.w : right_r.x].astype(np.float32)
            if band.size == 0:
                return False
            row_med = np.median(gray_img[oy1:oy2, max(0, left_r.x) : min(gray_img.shape[1], right_r.x + right_r.w)].astype(np.float32), axis=1, keepdims=True)
            ink_frac = float(np.mean(np.abs(band - row_med) > 52.0))
            return ink_frac < 0.025

        def _should_merge_pair(a: BubbleRegion, b: BubbleRegion, bid: int) -> bool:
            if getattr(a, "_is_prose_block", False) or getattr(b, "_is_prose_block", False):
                return False

            ax1, ax2 = a.x, a.x + a.w
            ay1, ay2 = a.y, a.y + a.h
            bx1, bx2 = b.x, b.x + b.w
            by1, by2 = b.y, b.y + b.h

            overlap_x = min(ax2, bx2) - max(ax1, bx1)
            overlap_y = min(ay2, by2) - max(ay1, by1)
            min_w = min(a.w, b.w)
            min_h = min(a.h, b.h)
            max_h = max(a.h, b.h)

            sym_v_gap = max(by1 - ay2, ay1 - by2)
            sym_h_gap = max(bx1 - ax2, ax1 - bx2)
            pair_is_vertical = is_cjk and ((a.h / max(a.w, 1) + b.h / max(b.w, 1)) * 0.5 > 1.3)

            if is_block_detector:
                def _is_sfx_gap_fill(reg: BubbleRegion) -> bool:
                    gt = (getattr(reg, "_gap_fill_text", "") or "").strip()
                    if not gt:
                        return False
                    lines = [ln.strip() for ln in gt.splitlines() if ln.strip()]
                    if len(lines) >= 2 and all(len(ln) <= 14 and not any(ch in ln for ch in ".,;:¿¡?!") for ln in lines):
                        return True
                    return bool(
                        re.fullmatch(
                            r"(?:Wobble|Whispe|Whisper|Boing|Bounce|Squish|Swell|Swel|Plap|Schlap|Grope|Bulge|Grind|Thump|Creak|Woosh|Huff|Blush|Bluuush|Plump|Thick|increaseo(?:\s+e/3)?)\W*",
                            gt,
                            re.IGNORECASE,
                        )
                    )

                if bid == -1:
                    # 1) Horizontal paragraph continuation & adjacent edge slivers (fixes split titles/boxes)
                    # Never merge SFX gap-fills (e.g. "Wobble\nWobble", "increaseo") into narration boxes.
                    if _is_sfx_gap_fill(a) or _is_sfx_gap_fill(b):
                        return False

                    has_wide_horiz = (a.w >= a.h * 1.4) or (b.w >= b.h * 1.4)
                    if has_wide_horiz and overlap_y >= 0.65 * min_h and sym_h_gap <= 10:
                        both_horiz = (a.w >= a.h * 1.2) and (b.w >= b.h * 1.2)
                        is_edge_sliver = (
                            min_w <= 130
                            or bool(getattr(a, "_gap_fill_text", "") or getattr(b, "_gap_fill_text", ""))
                        )
                        is_narrow_gf = min_w <= 70 and bool(getattr(a, "_gap_fill_text", "") or getattr(b, "_gap_fill_text", ""))
                        tall_r, short_r = (a, b) if a.h >= b.h else (b, a)
                        vert_contained = short_r.y >= tall_r.y - 12 and (short_r.y + short_r.h) <= (tall_r.y + tall_r.h + 12)
                        heights_similar = (max_h <= 1.65 * max(1, min_h)) or (is_narrow_gf and vert_contained)
                        y_contained = overlap_y >= 0.80 * min_h or (
                            abs(ay1 - by1) <= 0.35 * max_h and abs(ay2 - by2) <= 0.35 * max_h
                        )
                        if (both_horiz or (is_edge_sliver and heights_similar)) and y_contained and not _has_vert_border(a, b) and not _has_vert_gutter_between(a, b):
                            return True

                    # 2) Free-floating side-by-side vertical blocks (#576) stay separate.
                    # Only merge vertically stacked boxes with strong X alignment (e.g. DOJIN/R18 badge or broken column),
                    # never across a panel/box border + gutter (#65).
                    same_col = overlap_x > 0.6 * min_w and max(a.w, b.w) <= 1.6 * max(1, min_w)
                    if not same_col and not pair_is_vertical:
                        wide_r, short_r = (a, b) if a.w >= b.w else (b, a)
                        is_trailing_para_line = (
                            wide_r.w >= 260
                            and wide_r.h >= 120
                            and short_r.h <= 110
                            and overlap_x >= 0.85 * min_w
                            and abs(short_r.x - wide_r.x) <= max(24, int(0.08 * wide_r.w))
                            and sym_v_gap <= 6
                        )
                        if is_trailing_para_line:
                            same_col = True
                    if not same_col:
                        return False
                    if getattr(a, "_no_v_merge", False) or getattr(b, "_no_v_merge", False):
                        return False
                    if pair_is_vertical and a.h >= 60 and b.h >= 60:
                        if sym_v_gap > 2 or _has_horiz_border_and_gutter(a, b):
                            return False
                        return True
                    if sym_v_gap >= 4 and _has_horiz_border_and_gutter(a, b):
                        return False
                    return sym_v_gap < 8

                # Same segmented bubble (bid >= 0):
                if overlap_x > 0.5 * min_w and sym_v_gap < 15:
                    if pair_is_vertical and a.h >= 60 and b.h >= 60 and sym_v_gap >= -4 and _has_horiz_border_and_gutter(a, b):
                        return False
                    return True
                if (not pair_is_vertical) and overlap_x > 0.5 * min_w and -6 <= sym_v_gap < 12:
                    return True
                # Horizontal edge slivers only merge into wide prose bubbles (>= 240px wide),
                # never gluing adjacent exterior SFX (e.g. "WHISPE") onto normal narrow speech bubbles.
                max_w_pair = max(a.w, b.w)
                if (not pair_is_vertical) and max_w_pair >= 240 and sym_h_gap <= 15 and overlap_y >= 0.70 * min_h:
                    if _is_sfx_gap_fill(a) or _is_sfx_gap_fill(b):
                        return False
                    has_wide_horiz = max_w_pair >= max_h * 1.05
                    is_edge_sliver = (
                        min_w <= 150
                        or bool(getattr(a, "_gap_fill_text", "") or getattr(b, "_gap_fill_text", ""))
                    )
                    y_contained = overlap_y >= 0.80 * min_h or (
                        abs(ay1 - by1) <= 0.25 * max_h and abs(ay2 - by2) <= 0.25 * max_h
                    )
                    if has_wide_horiz and is_edge_sliver and y_contained and not _has_vert_border(a, b) and not _has_vert_gutter_between(a, b):
                        return True
                has_fragment = bool(getattr(a, "_gap_fill_text", "") or getattr(b, "_gap_fill_text", ""))
                is_narrow_strip = min_w < 22 if pair_is_vertical else min_h < 22
                acy = (ay1 + ay2) * 0.5
                bcy = (by1 + by2) * 0.5
                aligned_vertical = (
                    abs(ay1 - by1) <= 0.22 * max_h or abs(acy - bcy) <= 0.18 * max_h
                )
                return bool(
                    pair_is_vertical
                    and overlap_y > 0.65 * min_h
                    and sym_h_gap < 15
                    and (has_fragment or is_narrow_strip or (aligned_vertical and min_w < 45))
                )

            max_h_gap = 16 if bid == -1 else 25
            if overlap_x > 0.5 * min_w and sym_v_gap < 15:
                return True
            if overlap_y > 0.5 * min_h and sym_h_gap < (max_h_gap if pair_is_vertical else 10):
                return True
            return False

        # Adopt horizontal edge slivers / gap-fill continuations (bid == -1) into adjacent wide prose/bubble blocks (bid >= 0)
        # Fixes epilogue/wide-text boxes whose clipped margins missed the bubble mask.
        if is_block_detector:
            wide_parents = [r for r in regions if r.bubble_id != -1 and r.w >= 250 and r.w >= r.h * 1.05]
            if wide_parents:
                for r in regions:
                    if r.bubble_id != -1:
                        continue
                    is_sliver = bool(getattr(r, "_gap_fill_text", "")) or r.w <= 320
                    if not is_sliver:
                        continue
                    for p in wide_parents:
                        h_gap = max(r.x - (p.x + p.w), p.x - (r.x + r.w))
                        ov_y = min(r.y + r.h, p.y + p.h) - max(r.y, p.y)
                        if (
                            h_gap <= 15
                            and r.y >= p.y - 24
                            and (r.y + r.h) <= (p.y + p.h + 24)
                            and ov_y >= 0.70 * min(r.h, p.h)
                            and not _has_vert_border(r, p)
                            and not _has_vert_gutter_between(r, p)
                        ):
                            r.bubble_id = p.bubble_id
                            if r.mask_pts is None:
                                r.mask_pts = p.mask_pts
                            break

        # Group by bubble_id so unrelated bubbles at similar Y coordinates don't interfere
        groups: dict = {}
        for r in regions:
            groups.setdefault(r.bubble_id, []).append(r)

        merged = []
        for bid, grp in groups.items():
            if len(grp) == 1:
                merged.append(grp[0])
                continue

            # Connected components so unrelated boxes interleaved in X/Y never block a valid pair
            n = len(grp)
            visited = [False] * n
            for i in range(n):
                if visited[i]:
                    continue
                visited[i] = True
                queue = [i]
                comp = []
                while queue:
                    cur_idx = queue.pop(0)
                    comp.append(grp[cur_idx])
                    for j in range(n):
                        if not visited[j] and _should_merge_pair(grp[cur_idx], grp[j], bid):
                            visited[j] = True
                            queue.append(j)

                if len(comp) == 1:
                    merged.append(comp[0])
                    continue

                avg_aspect = sum(r.h / max(r.w, 1) for r in comp) / len(comp)
                comp_is_vertical = is_cjk and avg_aspect > 1.3
                comp_xs = sorted(r.x for r in comp)
                # Order top-to-bottom when stacked in the same column, else RTL for vertical or TTB for horizontal
                spans_col = (max(r.x + r.w for r in comp) - comp_xs[0]) <= 1.8 * max(r.w for r in comp)
                if spans_col or not comp_is_vertical:
                    comp.sort(key=lambda r: (r.y, r.x))
                else:
                    comp.sort(key=lambda r: (-r.x, r.y))

                new_x1 = min(r.x for r in comp)
                new_y1 = min(r.y for r in comp)
                new_x2 = max(r.x + r.w for r in comp)
                new_y2 = max(r.y + r.h for r in comp)

                combined_source = " ".join(r.source_text.strip() for r in comp if r.source_text and r.source_text.strip())
                combined_trans = " ".join(r.translated_text.strip() for r in comp if r.translated_text and r.translated_text.strip())
                first_mask = next((r.mask_pts for r in comp if r.mask_pts is not None), None)
                merged_bid = bid
                if first_mask is not None and not self._mask_covers_box(first_mask, new_x1, new_y1, new_x2, new_y2):
                    first_mask = None
                    merged_bid = -1
                first_tmask = next((r.text_mask_pts for r in comp if r.text_mask_pts is not None), None)
                combined_gap_fill = " ".join(
                    getattr(r, "_gap_fill_text", "").strip()
                    for r in comp
                    if getattr(r, "_gap_fill_text", "").strip()
                )

                mreg = BubbleRegion(
                    x=new_x1,
                    y=new_y1,
                    w=new_x2 - new_x1,
                    h=new_y2 - new_y1,
                    source_text=combined_source,
                    translated_text=combined_trans,
                    confidence=min(r.confidence for r in comp),
                    font_cfg=comp[0].font_cfg,
                    bubble_id=merged_bid,
                    mask_pts=first_mask,
                    text_mask_pts=first_tmask,
                    is_bubble_text=(merged_bid != -1 and any(r.is_bubble_text for r in comp)),
                )
                if combined_gap_fill:
                    mreg._gap_fill_text = combined_gap_fill
                if all(getattr(r, "_bubble_fallback", False) for r in comp):
                    mreg._bubble_fallback = True
                merged.append(mreg)

        return self._deduplicate_contained_regions(merged)

    def _deduplicate_contained_regions(self, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Remove smaller regions that are >80% contained within larger parent regions."""
        if not regions:
            return []

        sorted_regions = sorted(regions, key=lambda r: r.w * r.h)
        remove_indices = set()

        for i, r_small in enumerate(sorted_regions):
            if i in remove_indices:
                continue
            for j, r_large in enumerate(sorted_regions):
                if i == j or j in remove_indices:
                    continue
                if r_large.w * r_large.h <= r_small.w * r_small.h:
                    continue

                inter_x1 = max(r_small.x, r_large.x)
                inter_y1 = max(r_small.y, r_large.y)
                inter_x2 = min(r_small.x + r_small.w, r_large.x + r_large.w)
                inter_y2 = min(r_small.y + r_small.h, r_large.y + r_large.h)

                inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)
                small_area = r_small.w * r_small.h
                if inter_area > 0.8 * small_area:
                    if r_large.bubble_id == -1 and r_small.bubble_id != -1:
                        lx2, ly2 = r_large.x + r_large.w, r_large.y + r_large.h
                        if r_small.mask_pts is None or self._mask_covers_box(r_small.mask_pts, r_large.x, r_large.y, lx2, ly2):
                            r_large.bubble_id = r_small.bubble_id
                            if r_large.mask_pts is None:
                                r_large.mask_pts = r_small.mask_pts
                    if r_large.text_mask_pts is None and r_small.text_mask_pts is not None:
                        r_large.text_mask_pts = r_small.text_mask_pts
                    if r_large.bubble_id != -1 and r_small.is_bubble_text:
                        r_large.is_bubble_text = True
                    remove_indices.add(i)
                    break

        keep = [r for idx, r in enumerate(sorted_regions) if idx not in remove_indices]
        return sorted(keep, key=lambda r: (r.y, r.x))

    def _apply_sfx_strictness_filter(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Filter out 1-character bubble-tail/artifact text and strictness-scaled free-floating SFX."""
        import re

        from core.ocr_postprocessor import is_garbage_ocr_text

        try:
            strictness = max(0.0, min(0.95, float(self.cfg.get("sfx_strictness", 0.55))))
        except (TypeError, ValueError):
            strictness = 0.55

        img_w, img_h = image.size
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
        ref_area = max(1, img_w * ref_h)

        # Strictness scales short-SFX cutoff, confidence floor, min dimensions, and area limit
        min_side = 10 if strictness <= 0.25 else (14 if strictness <= 0.70 else 18)
        min_area = 250 if strictness <= 0.25 else (450 if strictness <= 0.70 else 750)
        min_conf_short = 0.30 + (0.35 * strictness)
        short_len_cutoff = 1 if strictness <= 0.20 else (2 if strictness <= 0.35 else (4 if strictness <= 0.70 else 6))
        max_area_ratio = max(0.015, 0.095 - (0.075 * strictness))
        max_sfx_len = 10 if strictness <= 0.50 else (14 if strictness <= 0.75 else 18)

        filtered = []
        dropped = 0
        for r in regions:
            raw_txt = r.source_text.strip() if r.source_text else ""
            compact_txt = re.sub(r"\s+", "", raw_txt)
            r_conf = float(getattr(r, "confidence", 1.0) or 0.0)
            if len(compact_txt) <= 1 or is_garbage_ocr_text(raw_txt, conf=r_conf):
                print(f"[SFX Filter] Dropping noise/1-char text: '{raw_txt}' (bid={r.bubble_id}), bbox=({r.x},{r.y},{r.w}x{r.h})")
                dropped += 1
                continue

            is_pure_dots = bool(re.fullmatch(r"[\.\…\·\•]+", compact_txt))
            if is_pure_dots and (r.mask_pts is None or min(r.w, r.h) < 20):
                print(f"[SFX Filter] Dropping unmasked/sliver dot hallucination: '{raw_txt}' (bid={r.bubble_id}), bbox=({r.x},{r.y},{r.w}x{r.h})")
                dropped += 1
                continue

            text_len = len(compact_txt)
            region_area = r.w * r.h
            if (
                region_area > ref_area * 0.18
                and text_len <= 3
                and not any(ch in compact_txt for ch in "!！?？")
            ):
                print(
                    f"[SFX Filter] Dropping giant low-text SFX/artwork region: '{raw_txt}' "
                    f"area={region_area}px ({region_area*100/ref_area:.1f}% of ref_area)"
                )
                dropped += 1
                continue

            if r.bubble_id != -1:
                filtered.append(r)
                continue

            eff_txt = re.sub(r"(.{1,4})\1{2,}", r"\1", compact_txt)
            eff_len = max(1, len(eff_txt))
            area_per_char = region_area / eff_len
            is_narrow_vertical_col = (r.h >= r.w * 1.6) and (r.w < max(200, int(img_w * 0.22)))
            has_prose_punct = any(ch in compact_txt for ch in "，。,.；;：:")
            is_giant_sparse_art = (
                not is_narrow_vertical_col
                and not has_prose_punct
                and eff_len <= 8
                and region_area > ref_area * 0.030
                and area_per_char >= 5500
                and strictness >= 0.30
            )
            if is_giant_sparse_art:
                print(
                    f"[SFX Filter] Dropping oversized SFX/artwork: '{r.source_text[:30]}' "
                    f"area={region_area}px ({region_area*100/ref_area:.1f}% of ref_area, {area_per_char:.0f}px/char)"
                )
                dropped += 1
                continue

            is_multiline_prose = getattr(r, "_is_prose_block", False) and len(getattr(r, "_prose_lines", []) or []) >= 2
            if is_multiline_prose:
                filtered.append(r)
                continue
            if (
                min(r.w, r.h) < min_side
                or (region_area < min_area and text_len <= 3)
                or (r_conf > 0.0 and r_conf < min_conf_short and text_len <= 8)
            ):
                print(
                    f"[SFX Filter] Dropping tiny/low-conf free-floating text: '{raw_txt}' "
                    f"(conf={r_conf:.2f}<{min_conf_short:.2f}), bbox=({r.x},{r.y},{r.w}x{r.h})"
                )
                dropped += 1
                continue

            cjk_count = sum(1 for ch in compact_txt if "\u4e00" <= ch <= "\u9fff")
            has_label_colon = bool(re.search(r"[^\s:：][:：][^\s:：]", raw_txt))
            is_compact_cjk_phrase = (cjk_count >= 4 or has_label_colon) and area_per_char < 1500 and region_area <= ref_area * 0.03
            if text_len <= short_len_cutoff and not is_compact_cjk_phrase:
                print(
                    f"[SFX Filter] Dropping short outside-bubble text: '{r.source_text}' "
                    f"({text_len}<=cutoff {short_len_cutoff}), bbox=({r.x},{r.y},{r.w}x{r.h})"
                )
                dropped += 1
                continue

            if region_area > ref_area * max_area_ratio and eff_len <= max_sfx_len:
                print(
                    f"[SFX Filter] Dropping oversized SFX/artwork: '{r.source_text[:30]}' "
                    f"area={region_area}px ({region_area*100/ref_area:.1f}% of ref_area, {area_per_char:.0f}px/char)"
                )
                dropped += 1
                continue

            filtered.append(r)

        if dropped > 0:
            print(f"[SFX Filter] Kept {len(filtered)} / {len(regions)} regions (dropped {dropped}, strictness={strictness:.2f})")
        return filtered

    def _apply_nuisance_filter(self, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Drop tiny free-floating junk detections (1-2 punctuation/artifact chars)."""
        if not self.cfg.get("enable_nuisance_filter", False):
            return regions

        junk_chars = set("「」わぁあ、。.,!?~ー|/\\lI1")
        filtered = []
        for r in regions:
            is_free_floating = r.bubble_id == -1
            is_tiny_area = (r.w * r.h) < 2500
            txt = r.source_text.strip() if r.source_text else ""
            text_len = len(txt)
            is_junk = text_len <= 2 and all(c in junk_chars for c in txt if c.strip())

            if is_free_floating and is_tiny_area and (text_len == 0 or is_junk):
                logger.info(f"[Nuisance Filter] Dropping nuisance: text='{r.source_text}', size={r.w}x{r.h}, free-floating=True")
                continue

            filtered.append(r)

        return filtered
