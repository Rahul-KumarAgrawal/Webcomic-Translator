"""Text & speech-bubble detection engines and region post-processing filters."""

import logging
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image

from core.model_paths import detection_path
from core.pipeline.types import BubbleRegion, close_clipped_edge_bays, mask_covers_box

logger = logging.getLogger("core.inpainter")

_DEDUP_PUNCT_RE = re.compile(r"[\s\.,!?，。！？…:：;；'\"`~·•\-—–\(\)\[\]（）【】「」『』]+")


def is_overlapping_text_duplicate(
    box_a: tuple, text_a: str, box_b: tuple, text_b: str
) -> Optional[str]:
    """Return 'a' or 'b' if two spatially overlapping boxes have subset/duplicate OCR text."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return None

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    min_w = max(1, min(ax2 - ax1, bx2 - bx1))
    min_h = max(1, min(ay2 - ay1, by2 - by1))
    if inter < 0.15 * min(area_a, area_b) and not (iw >= 0.45 * min_w and ih >= 0.18 * min_h):
        return None

    na = _DEDUP_PUNCT_RE.sub("", text_a or "").lower()
    nb = _DEDUP_PUNCT_RE.sub("", text_b or "").lower()
    if not na or not nb:
        return None

    if len(na) == len(nb):
        if na == nb or SequenceMatcher(None, na, nb).ratio() >= 0.85:
            return "b" if area_a >= area_b else "a"
        return None

    if len(na) < len(nb):
        short_t, long_t, drop_target = na, nb, "a"
    else:
        short_t, long_t, drop_target = nb, na, "b"

    if len(short_t) < 2:
        return None
    if len(short_t) < 4 and inter < 0.35 * min(area_a, area_b):
        return None

    if short_t in long_t:
        return drop_target

    matched = sum(b.size for b in SequenceMatcher(None, short_t, long_t).get_matching_blocks())
    if matched / len(short_t) >= 0.75:
        return drop_target
    return None


class DetectorMixin:
    """Detection engines and region merge/dedup/SFX filters for Inpainter."""

    def _get_content_mode(self) -> str:
        """Return normalized content mode: 'manga', 'manhwa', or 'auto'."""
        mode = str(self.cfg.get("content_mode", "auto") or "auto").strip().lower()
        return mode if mode in ("manga", "manhwa") else "auto"

    def _resolve_detection_thresholds(self, default_conf: float = 0.25) -> dict:
        """Compute per-detector text/bubble/SFX thresholds across confidence, sfx_strictness, and content_mode."""
        content_mode = self._get_content_mode()
        try:
            raw_conf = float(self.cfg.get("detection_confidence", default_conf))
        except (TypeError, ValueError):
            raw_conf = default_conf
        user_conf = max(0.05, min(0.90, raw_conf))
        try:
            raw_sfx = float(self.cfg.get("sfx_strictness", 0.55))
        except (TypeError, ValueError):
            raw_sfx = 0.55
        sfx_strictness = max(0.0, min(0.95, raw_sfx))
        # In Manga & Manhwa modes, strongly suppress floating SFX noise unless user explicitly set Keep SFX (<=0.35)
        if content_mode in ("manga", "manhwa") and sfx_strictness > 0.35:
            sfx_strictness = max(sfx_strictness, 0.80)

        # Mode-specific anti-hallucination tuning (keeps bubble dialogue sensitive while cutting art/SFX noise)
        free_noise_bump = 0.16 if (content_mode in ("manga", "manhwa") and sfx_strictness >= 0.70) else (
            0.12 if content_mode == "manga" else (0.09 if content_mode == "manhwa" else 0.05)
        )

        # Lower free-floating text thresholds when sfx_strictness is in Keep SFX range (0.00-0.35)
        keep_sfx_boost = 0.12 * (1.0 - sfx_strictness / 0.35) if sfx_strictness <= 0.35 else 0.0
        rtdetr_text_free = (
            max(0.08, user_conf - keep_sfx_boost)
            if sfx_strictness <= 0.35
            else min(0.95, max(0.45 if sfx_strictness >= 0.75 else 0.0, user_conf + free_noise_bump))
        )
        stable_text_free = (
            max(0.08, user_conf - keep_sfx_boost)
            if sfx_strictness <= 0.35
            else min(0.92, max(0.38 if sfx_strictness >= 0.75 else 0.0, user_conf + (0.12 if content_mode == "manga" else (0.10 if content_mode == "manhwa" else 0.0))))
        )
        ctd_eff_conf = stable_text_free if sfx_strictness <= 0.35 else user_conf
        bubble_bias = 0.02 if content_mode == "manhwa" else (0.08 if content_mode == "manga" else 0.05)

        return {
            "content_mode": content_mode,
            "user_conf": user_conf,
            "sfx_strictness": sfx_strictness,
            "rtdetr_text_bubble": user_conf,
            "rtdetr_text_free": rtdetr_text_free,
            "rtdetr_bubble": min(0.95, max(0.15, user_conf + (0.14 if content_mode == "manga" else 0.10))),
            "stable_text": user_conf,
            "stable_text_free": stable_text_free,
            "stable_bubble": min(0.55, max(0.12, user_conf + bubble_bias)),
            "ctd_text_thresh": max(0.16, min(0.58, 0.20 + 0.38 * ctd_eff_conf)),
            "ctd_box_thresh": max(0.28, min(0.88, 0.38 + 0.52 * ctd_eff_conf)),
        }

    @staticmethod
    def _compute_strip_tiles(img_w: int, img_h: int) -> tuple:
        """Compute overlapping vertical strip tile (tile_h, y_offsets) for tall webtoon pages."""
        if img_h > img_w * 1.8:
            tile_h = max(640, int(img_w * 1.5))
            stride = max(400, int(tile_h * 0.75))
            y_offsets = list(range(0, max(1, img_h - tile_h + 1), stride))
            if y_offsets[-1] + tile_h < img_h:
                y_offsets.append(max(0, img_h - tile_h))
        else:
            tile_h = img_h
            y_offsets = [0]
        return tile_h, y_offsets

    def _get_yolo11_bubble_model(self, auto_download: bool = True):
        """Return (YOLO11m-seg model, speech_bubble_cls_id) from anonimkaq4/manga-page-element-segmentation."""
        if getattr(self, "_yolo11_bubble_model", None) is not None:
            return self._yolo11_bubble_model, getattr(self, "_yolo11_bubble_cls_id", 2)

        import json
        from safetensors import safe_open
        from safetensors.torch import load_file
        from ultralytics import YOLO

        model_dir = detection_path("manga-yolo11m-seg")
        sub = "snapshots/yolo11m_1024_synthetic_mangaseg"
        weights_path = model_dir / sub / "best.safetensors"
        yaml_path = model_dir / sub / "yolo11m-seg.yaml"
        if not weights_path.exists() or not yaml_path.exists():
            if not auto_download:
                return None, 2
            try:
                from huggingface_hub import hf_hub_download

                model_dir.mkdir(parents=True, exist_ok=True)
                logger.info("[YOLO11m-seg] Downloading anonimkaq4/manga-page-element-segmentation...")
                weights_path = Path(
                    hf_hub_download(
                        repo_id="anonimkaq4/manga-page-element-segmentation",
                        filename=f"{sub}/best.safetensors",
                        local_dir=str(model_dir),
                    )
                )
                yaml_path = Path(
                    hf_hub_download(
                        repo_id="anonimkaq4/manga-page-element-segmentation",
                        filename=f"{sub}/yolo11m-seg.yaml",
                        local_dir=str(model_dir),
                    )
                )
            except Exception as e:
                logger.warning("[YOLO11m-seg] Model missing and download failed (%s).", e)
                return None, 2

        try:
            model = YOLO(str(yaml_path), task="segment")
            model.model.load_state_dict(load_file(str(weights_path)), strict=True)
            names = {0: "character", 1: "frame", 2: "speech_bubble"}
            with safe_open(str(weights_path), framework="pt", device="cpu") as f:
                meta = f.metadata() or {}
                if "names" in meta:
                    names = {int(k): v for k, v in json.loads(meta["names"]).items()}
            model.model.names = names
            cls_id = next((k for k, v in names.items() if "bubble" in str(v).lower()), 2)
            self._yolo11_bubble_model = model
            self._yolo11_bubble_cls_id = cls_id
            print(f"[YOLO11m-seg] Loaded bubble shape model (speech_bubble cls={cls_id})")
            logger.info("[Modular] [VRAM] Loaded YOLO11m-seg bubble segmenter (speech_bubble cls=%d)", cls_id)
            return model, cls_id
        except Exception as e:
            logger.error("[YOLO11m-seg] Failed to load bubble segmenter: %s", e)
            self._yolo11_bubble_model = None
            return None, 2

    def _append_yolo_bubble_masks(
        self,
        bubble_res,
        y_off: int,
        img_w: int,
        ref_h: int,
        all_bubbles: list,
        bubble_bboxes: list,
        bubble_scores: list = None,
        tile_h: int = 0,
        img_h: int = 0,
        bubble_clipped: list = None,
        target_cls_id: int = None,
    ) -> None:
        """Append deduplicated, non-full-page YOLOv8/YOLO11 bubble polygons from one tile, preferring unclipped boxes."""
        if not bubble_res:
            return
        y_end = min(img_h, y_off + tile_h) if (tile_h > 0 and img_h > 0) else 0
        for r in bubble_res:
            if not getattr(r, "masks", None):
                continue
            boxes = getattr(r, "boxes", None)
            # Collect high-confidence YOLO11m-seg panel frames (cls=1) on this tile so any
            # speech_bubble false positive that wraps an entire open panel frame is rejected.
            frame_boxes = []
            if target_cls_id is not None and boxes is not None:
                frame_cls_id = next(
                    (int(k) for k, v in (getattr(r, "names", None) or {}).items() if str(v).lower() == "frame"),
                    1,
                )
                if frame_cls_id != int(target_cls_id):
                    for f_idx, f_box in enumerate(boxes):
                        if f_box.cls is None or int(f_box.cls[0]) != frame_cls_id:
                            continue
                        f_sc = float(f_box.conf[0]) if f_box.conf is not None else 0.0
                        if f_sc < 0.65:
                            continue
                        fc = f_box.xyxy[0].cpu().numpy().tolist()
                        frame_boxes.append((float(fc[0]), float(fc[1]) + y_off, float(fc[2]), float(fc[3]) + y_off))

            for idx, m in enumerate(r.masks.xy):
                if target_cls_id is not None and boxes is not None and idx < len(boxes) and boxes[idx].cls is not None:
                    if int(boxes[idx].cls[0]) != int(target_cls_id):
                        continue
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
                if bw > 0.96 * img_w and bh > 0.92 * ref_h:
                    continue
                if frame_boxes:
                    bb_a = max(1.0, bw * bh)
                    is_panel_fp = False
                    for fb in frame_boxes:
                        fb_a = max(1.0, (fb[2] - fb[0]) * (fb[3] - fb[1]))
                        ix = max(0.0, min(bb[2], fb[2]) - max(bb[0], fb[0]))
                        iy = max(0.0, min(bb[3], fb[3]) - max(bb[1], fb[1]))
                        inter = ix * iy
                        if self._box_iou(bb, fb) >= 0.80 or (inter >= 0.82 * fb_a and inter >= 0.82 * bb_a):
                            is_panel_fp = True
                            break
                    if is_panel_fp:
                        continue
                is_clipped = bool(
                    tile_h > 0 and img_h > 0 and ((y_off > 0 and bb[1] <= y_off + 18) or (y_end < img_h and bb[3] >= y_end - 18))
                )
                if is_clipped and (bw < 20 or bh < 20):
                    continue

                sc = 0.5
                if boxes is not None and idx < len(boxes) and boxes[idx].conf is not None:
                    sc = float(boxes[idx].conf[0])
                bb_area = max(1.0, bw * bh)

                replace_indices = []
                skip_new = False
                for eb_idx, eb in enumerate(bubble_bboxes):
                    iou = self._box_iou(bb, eb)
                    inter = max(0.0, min(bb[2], eb[2]) - max(bb[0], eb[0])) * max(0.0, min(bb[3], eb[3]) - max(bb[1], eb[1]))
                    eb_area = max(1.0, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                    e_clipped = bool(bubble_clipped[eb_idx]) if (bubble_clipped is not None and eb_idx < len(bubble_clipped)) else False
                    if iou > 0.6 or ((is_clipped or e_clipped) and inter > 0.65 * min(bb_area, eb_area)):
                        if (not is_clipped and e_clipped) or (is_clipped == e_clipped and bb_area > eb_area * 1.15):
                            replace_indices.append(eb_idx)
                        else:
                            skip_new = True
                            break
                if skip_new:
                    continue

                if replace_indices:
                    keep_idx = replace_indices[0]
                    all_bubbles[keep_idx] = shifted
                    bubble_bboxes[keep_idx] = bb
                    if bubble_scores is not None and keep_idx < len(bubble_scores):
                        bubble_scores[keep_idx] = sc
                    if bubble_clipped is not None and keep_idx < len(bubble_clipped):
                        bubble_clipped[keep_idx] = is_clipped
                    for rem_idx in reversed(replace_indices[1:]):
                        all_bubbles.pop(rem_idx)
                        bubble_bboxes.pop(rem_idx)
                        if bubble_scores is not None and rem_idx < len(bubble_scores):
                            bubble_scores.pop(rem_idx)
                        if bubble_clipped is not None and rem_idx < len(bubble_clipped):
                            bubble_clipped.pop(rem_idx)
                else:
                    all_bubbles.append(shifted)
                    bubble_bboxes.append(bb)
                    if bubble_scores is not None:
                        bubble_scores.append(sc)
                    if bubble_clipped is not None:
                        bubble_clipped.append(is_clipped)

    def _run_rtdetr_tiles(self, sess, img_np: np.ndarray, tile_h: int, y_offsets: list) -> list:
        """Run batched RT-DETR ONNX inference over vertical strip tiles with single-tile fallback."""
        import cv2

        img_h = img_np.shape[0]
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
            return list(zip(y_offsets, labels_out, boxes_out, scores_out))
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
            return tile_results

    def _get_rtdetr_session(self, auto_download: bool = False):
        """Return cached Ogkalu RT-DETR ONNX Runtime session, or None if unavailable."""
        if getattr(self, "_ogkalu_rtdetr_sess", None) is not None:
            return self._ogkalu_rtdetr_sess

        model_path = detection_path("ogkalu-rtdetr", "detector.onnx")
        if not model_path.exists():
            alt_path = detection_path("ogkalu-rtdetr", "detector-v4-s_int8.onnx")
            if alt_path.exists():
                model_path = alt_path
            elif auto_download:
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
                    logger.warning("[Ogkalu RT-DETR] Model missing and auto-download failed (%s).", e)
                    return None
            else:
                return None

        use_cuda = str(self.device).startswith("cuda") and torch.cuda.is_available()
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
        return sess

    @staticmethod
    def _is_blank_region_np(img_np: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> bool:
        """Return True when a crop is uniform/blank with essentially zero ink pixels."""
        img_h, img_w = img_np.shape[:2]
        cx1, cy1 = max(0, int(x1)), max(0, int(y1))
        cx2, cy2 = min(img_w, int(x2)), min(img_h, int(y2))
        if cx2 - cx1 < 2 or cy2 - cy1 < 2:
            return True
        patch = img_np[cy1:cy2, cx1:cx2]
        if patch.ndim == 3:
            med = np.median(patch, axis=(0, 1)).astype(np.float32)
            diff = np.max(np.abs(patch.astype(np.float32) - med), axis=2)
        else:
            med = float(np.median(patch))
            diff = np.abs(patch.astype(np.float32) - med)
        if float(diff.max()) < 18.0:
            return True
        return int(np.sum(diff > 22.0)) < 6

    @staticmethod
    def _has_outlined_glyph_strokes(gray: np.ndarray) -> bool:
        """
        Return True when *gray* contains dense, high-contrast black-and-white haloed
        stroke components typical of outlined manga dialogue floating over screentone/dark art.
        """
        import cv2

        if gray.ndim != 2:
            gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
        gh, gw = gray.shape[:2]
        if min(gh, gw) < 40 or (gh * gw) < 4000:
            return False
        if float(np.std(gray)) < 70.0:
            return False
        w_mask = (gray >= 225).astype(np.uint8)
        b_mask = (gray <= 45).astype(np.uint8)
        if float(np.mean(w_mask)) < 0.15 or float(np.mean(b_mask)) < 0.15:
            return False
        k5 = np.ones((5, 5), np.uint8)
        haloed_b = b_mask & cv2.dilate(w_mask, k5)
        haloed_w = w_mask & cv2.dilate(b_mask, k5)
        if float(np.mean(haloed_b)) < 0.06 or float(np.mean(haloed_w)) < 0.06:
            return False
        nhb, _, sthb, _ = cv2.connectedComponentsWithStats(haloed_b, connectivity=8)
        hb_cc = sum(1 for i in range(1, nhb) if int(sthb[i, cv2.CC_STAT_AREA]) >= 20)
        if hb_cc < 20:
            return False
        nhw, _, sthw, _ = cv2.connectedComponentsWithStats(haloed_w, connectivity=8)
        hw_cc = sum(1 for i in range(1, nhw) if int(sthw[i, cv2.CC_STAT_AREA]) >= 20)
        return hw_cc >= 20

    @staticmethod
    def _is_noise_or_speedline_box(
        img_np: np.ndarray,
        x1: int,
        y1: int,
        x2: int,
        y2: int,
        score: float,
        is_bubble_text: bool = False,
    ) -> bool:
        """Return True when an unbubbled box is a skinny speedline, panel border, or edge sliver."""
        if is_bubble_text:
            return False
        import cv2

        img_h, img_w = img_np.shape[:2]
        bw = max(1, x2 - x1)
        bh = max(1, y2 - y1)
        min_side = min(bw, bh)
        max_side = max(bw, bh)
        aspect = max_side / float(min_side)

        # Ultra-thin strips (panel lines / speedlines) are never legible SFX
        if min_side <= 28 and aspect >= 5.5:
            return True

        patch = img_np[max(0, y1) : min(img_h, y2), max(0, x1) : min(img_w, x2)]
        if patch.size == 0:
            return True
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch
        med = float(np.median(gray))
        ink = (np.abs(gray.astype(np.float32) - med) > 35.0).astype(np.uint8) * 255
        n_l, _lbl, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

        comp_cnt = 0
        max_span = 0.0
        span_axis = 1 if bh >= bw else 0  # 1->height, 0->width
        for l_idx in range(1, n_l):
            if int(stats[l_idx, cv2.CC_STAT_AREA]) >= 10:
                comp_cnt += 1
                c_dim = int(stats[l_idx, cv2.CC_STAT_HEIGHT if span_axis == 1 else cv2.CC_STAT_WIDTH])
                max_span = max(max_span, c_dim / float(max(1, max_side)))

        # Tall/wide speedlines or panel-line clusters with continuous lines or single-stroke strips
        if min_side <= 76 and aspect >= 4.2:
            dark = gray < max(80.0, med - 40.0)
            line_cont = float(np.max(np.mean(dark, axis=0 if bh >= bw else 1))) if dark.size else 0.0
            if (comp_cnt <= 2 and max_span >= 0.88) or line_cont >= 0.82:
                return True

        # Thin page-edge border slivers or low-score edge clutter
        touches_edge = x1 <= 2 or x2 >= img_w - 2 or y1 <= 2 or y2 >= img_h - 2
        if touches_edge and min_side <= 24 and (score < 0.55 or aspect >= 2.2):
            if comp_cnt <= 1 and max_span >= 0.70:
                return True
        if touches_edge and score < 0.25 and max(bw, bh) <= 80:
            return True

        # Low-confidence single continuous hairline/border artifact anywhere on page
        if score < 0.50 and min_side <= 40 and comp_cnt <= 1 and max_span >= 0.85:
            return True

        # Manga screentone / halftone dot-grid hallucination guard:
        # Pure regular halftone dots produce dozens of tiny (<18px) blobs with almost no glyph-sized strokes.
        # Skip this rejection when dense black-and-white haloed strokes indicate outlined dialogue text
        # sitting over halftone (median-relative thresholding merges the halo+ink into huge blobs).
        gh_p, gw_p = gray.shape[:2]
        if gh_p >= 20 and gw_p >= 20 and score < 0.72 and not DetectorMixin._has_outlined_glyph_strokes(gray):
            raw_ink = (np.abs(gray.astype(np.float32) - med) > 38.0).astype(np.uint8) * 255
            n_st, _ls, st_s, _ = cv2.connectedComponentsWithStats(raw_ink, connectivity=8)
            tiny_dots = 0
            glyph_blobs = 0
            for si in range(1, n_st):
                sa = int(st_s[si, cv2.CC_STAT_AREA])
                if 2 <= sa <= 16:
                    tiny_dots += 1
                elif sa >= 28:
                    glyph_blobs += 1
            if tiny_dots >= 18 and glyph_blobs <= 1 and score < 0.65:
                return True
            # High-frequency alternating texture / hatching with almost zero solid interior glyphs
            if tiny_dots >= 30 and tiny_dots >= glyph_blobs * 10:
                return True

        # Parallel diagonal/vertical/horizontal speedline hatching (many thin long strokes, zero letters)
        if score < 0.62 and gh_p >= 28 and gw_p >= 28:
            gx = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray.astype(np.float32), cv2.CV_32F, 0, 1, ksize=3)
            mag_x = float(np.mean(np.abs(gx)))
            mag_y = float(np.mean(np.abs(gy)))
            dom_ratio = max(mag_x, mag_y) / max(1e-3, min(mag_x, mag_y))
            if dom_ratio >= 3.8 and max(mag_x, mag_y) >= 22.0:
                if comp_cnt <= 3:
                    return True
                # Multi-line parallel speedline cluster: dominant axis is full-height or full-width continuous strokes
                dom_axis_h = mag_x >= mag_y  # strong horizontal gradient => vertical lines
                long_lines = 0
                for l_idx in range(1, n_l):
                    if int(stats[l_idx, cv2.CC_STAT_AREA]) >= 10:
                        c_len = int(stats[l_idx, cv2.CC_STAT_HEIGHT if dom_axis_h else cv2.CC_STAT_WIDTH])
                        c_thk = int(stats[l_idx, cv2.CC_STAT_WIDTH if dom_axis_h else cv2.CC_STAT_HEIGHT])
                        c_ref = gh_p if dom_axis_h else gw_p
                        if c_len >= 0.75 * c_ref and c_thk <= max(10, int(0.12 * c_ref)):
                            long_lines += 1
                if long_lines >= max(2, int(comp_cnt * 0.70)):
                    return True

        # Low-contrast blurry art/gradient patch with no real ink strokes
        if score < 0.52 and gh_p >= 18 and gw_p >= 18:
            g_std = float(np.std(gray))
            ink_ratio = float(np.mean(ink > 0))
            if g_std < 16.0 or ink_ratio < 0.015:
                return True

        return False

    def _detect_bubble_polygons(self, image: Image.Image, bubble_conf: float) -> list:
        """Detect speech-bubble polygons via YOLO11m-seg, YOLOv8 bubble seg, or RT-DETR fallback."""
        img_w, img_h = image.size
        tile_h, y_offsets = self._compute_strip_tiles(img_w, img_h)
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
        use_half = str(self.device).startswith("cuda")

        seg_mode = str(self.cfg.get("bubble_segmenter", "default") or "default").strip().lower()
        if seg_mode == "yolo11m_seg":
            y11_model, y11_cls = self._get_yolo11_bubble_model(auto_download=True)
            if y11_model is not None:
                all_bubbles = []
                bubble_bboxes = []
                bubble_clipped = []
                for y_off in y_offsets:
                    tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, min(img_h, y_off + tile_h)))
                    try:
                        bubble_res = y11_model(
                            tile, verbose=False, conf=bubble_conf, imgsz=1024, device=self.device, half=use_half, retina_masks=True
                        )
                    except Exception as e:
                        logger.error("[YOLO11m-seg] Inference failed: %s", e)
                        bubble_res = []
                    self._append_yolo_bubble_masks(
                        bubble_res,
                        y_off,
                        img_w,
                        ref_h,
                        all_bubbles,
                        bubble_bboxes,
                        tile_h=tile_h,
                        img_h=img_h,
                        bubble_clipped=bubble_clipped,
                        target_cls_id=y11_cls,
                    )
                if all_bubbles:
                    return all_bubbles

        bubble_path = detection_path("ogkalu-stable", "comic-speech-bubble-detector.pt")
        if (not hasattr(self, "_ogkalu_bubble_model") or self._ogkalu_bubble_model is None) and bubble_path.exists():
            try:
                from ultralytics import YOLO

                logger.info("[Modular] [VRAM] Loading Ogkalu Stable Bubble model...")
                self._ogkalu_bubble_model = YOLO(str(bubble_path))
            except Exception as e:
                logger.error(f"[Bubble Detector] Failed to load YOLOv8 bubble model: {e}")
                self._ogkalu_bubble_model = None

        if getattr(self, "_ogkalu_bubble_model", None) is not None:
            all_bubbles = []
            bubble_bboxes = []
            bubble_clipped = []
            for y_off in y_offsets:
                tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, min(img_h, y_off + tile_h)))
                try:
                    bubble_res = self._ogkalu_bubble_model(
                        tile, verbose=False, conf=bubble_conf, imgsz=640, device=self.device, half=use_half
                    )
                except Exception as e:
                    logger.error(f"[Bubble Detector] YOLOv8 bubble inference failed: {e}")
                    bubble_res = []
                self._append_yolo_bubble_masks(
                    bubble_res,
                    y_off,
                    img_w,
                    ref_h,
                    all_bubbles,
                    bubble_bboxes,
                    tile_h=tile_h,
                    img_h=img_h,
                    bubble_clipped=bubble_clipped,
                )
            return all_bubbles

        # Fallback: extract bubble polygons from Ogkalu RT-DETR bubble class if ONNX exists
        sess = self._get_rtdetr_session(auto_download=False)
        if sess is None:
            return []

        try:
            img_rgb = image if image.mode == "RGB" else image.convert("RGB")
            img_np = np.asarray(img_rgb)
            tile_results = self._run_rtdetr_tiles(sess, img_np, tile_h, y_offsets)
            cand_bubbles = []
            for y_off, labels_t, boxes_t, scores_t in tile_results:
                y_end = min(img_h, y_off + tile_h)
                for qi in np.flatnonzero((labels_t == 0) & (scores_t >= bubble_conf)):
                    box = boxes_t[qi]
                    x1 = max(0, min(img_w - 1, int(round(float(box[0])))))
                    y1 = max(0, min(img_h - 1, int(round(float(box[1]) + y_off))))
                    x2 = max(x1 + 1, min(img_w, int(round(float(box[2])))))
                    y2 = max(y1 + 1, min(img_h, int(round(float(box[3]) + y_off))))
                    if (x2 - x1) < 12 or (y2 - y1) < 12:
                        continue
                    is_clipped = (y_off > 0 and y1 <= y_off + 6) or (y_end < img_h and y2 >= y_end - 6)
                    cand_bubbles.append((float(scores_t[qi]), is_clipped, (x1, y1, x2, y2)))

            cand_bubbles.sort(key=lambda item: (not item[1], item[0]), reverse=True)
            kept_boxes = []
            all_bubbles = []
            for _sc, _cl, bb in cand_bubbles:
                if any(self._box_iou(bb, eb) > 0.55 for eb in kept_boxes):
                    continue
                kept_boxes.append(bb)
                poly = self._extract_rtdetr_bubble_poly(img_np, *bb)
                if poly is not None:
                    all_bubbles.append(poly)
            return all_bubbles
        except Exception as e:
            logger.debug(f"[Bubble Detector] RT-DETR bubble fallback skipped: {e}")
            return []

    def _run_ogkalu_combine_detect(self, image: Image.Image) -> List[BubbleRegion]:
        """Use the Ogkalu Combine (CTD text + bubble polygon matching) detector."""
        logger.info("[Modular] Using Ogkalu Combine ONNX detector...")
        thresh = self._resolve_detection_thresholds(0.25)
        regions = self._run_mit_detect("", image, force_det="ctd", skip_merge=True)
        all_bubbles = self._detect_bubble_polygons(image, thresh["stable_bubble"])
        # Fallback bubble segmentation rescue: if YOLO11m-seg left any text region unmatched (bubble_id == -1),
        # consult Ogkalu's YOLOv8 speech-bubble segmenter on only the tile(s) containing unmatched regions
        # so spiky/starburst bubbles missed by YOLO11m-seg still get their full bubble polygon.
        unmatched_regs = [r for r in regions if r.bubble_id == -1]
        if use_y11_bubble and unmatched_regs and bubble_path.exists():
            try:
                if not hasattr(self, "_ogkalu_bubble_model") or self._ogkalu_bubble_model is None:
                    logger.info("[Modular] [VRAM] Loading Ogkalu Stable Bubble fallback model...")
                    self._ogkalu_bubble_model = YOLO(str(bubble_path))
                fb_bubbles = []
                fb_bboxes = []
                fb_scores = []
                fb_clipped = []
                ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
                for y_off in y_offsets:
                    y_end = min(img_h, y_off + tile_h)
                    if not any((r.y + r.h) > y_off and r.y < y_end for r in unmatched_regs):
                        continue
                    tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, y_end))
                    fb_res = self._ogkalu_bubble_model(
                        tile, verbose=False, conf=max(0.42, bubble_conf + 0.14), imgsz=640, device=self.device, half=use_half
                    )
                    self._append_yolo_bubble_masks(
                        fb_res,
                        y_off,
                        img_w,
                        ref_h,
                        fb_bubbles,
                        fb_bboxes,
                        bubble_scores=fb_scores,
                        tile_h=tile_h,
                        img_h=img_h,
                        bubble_clipped=fb_clipped,
                    )
                if fb_bubbles:
                    from core.pipeline.inpainters import InpaintMixin

                    for r in unmatched_regs:
                        rx1, ry1, rx2, ry2 = r.bbox
                        fb_id, fb_pts = self._match_bubble_for_box(rx1, ry1, rx2, ry2, fb_bubbles)
                        if fb_id == -1 or fb_pts is None:
                            continue
                        if self._mask_ink_coverage(img_np, fb_pts, rx1, ry1, rx2, ry2) < 0.85:
                            continue
                        if InpaintMixin._is_fake_artwork_mask(img_np, fb_pts):
                            continue
                        # Avoid merging two distinct already-separated regions under one L-shaped fallback mask
                        fb_poly_f = np.asarray(fb_pts, dtype=np.float32).reshape(-1, 2)
                        encloses_other = any(
                            o is not r
                            and cv2.pointPolygonTest(fb_poly_f, (o.x + o.w * 0.5, o.y + o.h * 0.5), False) >= 0
                            for o in regions
                        )
                        if encloses_other:
                            continue
                        new_bid = len(all_bubbles)
                        all_bubbles.append(np.asarray(fb_pts))
                        bubble_scores.append(fb_scores[fb_id] if fb_id < len(fb_scores) else 0.75)
                        bubble_clipped.append(fb_clipped[fb_id] if fb_id < len(fb_clipped) else False)
                        r.bubble_id = new_bid
                        r.mask_pts = fb_pts
                        r.is_bubble_text = True
                        matched_bubble_ids.add(new_bid)
            except Exception as e:
                logger.debug(f"[Ogkalu Stable Dual] YOLOv8 bubble fallback skipped: {e}")

        self._last_bubble_masks = [m.astype(int).tolist() for m in all_bubbles]
        if all_bubbles:
            img_np_c = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
            for r in regions:
                bubble_id, this_mask_pts = self._match_bubble_for_box(
                    r.x, r.y, r.x + r.w, r.y + r.h, all_bubbles, img_np=img_np_c
                )
                r.bubble_id = bubble_id
                r.mask_pts = this_mask_pts
                r.is_bubble_text = (bubble_id != -1)
        return regions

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
    def _extract_rtdetr_bubble_poly(
        img_np: np.ndarray,
        bx1: int,
        by1: int,
        bx2: int,
        by2: int,
        text_box: tuple = None,
    ):
        """
        Extract speech-bubble interior polygon inside a bubble bounding box.
        Supports solid fills, translucent/faint bubbles bisected by body lines,
        and two-tone semi-transparent bubbles via outline-barrier flood-fill & GrabCut.
        """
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

        if text_box is not None:
            sx1 = max(0, min(bw - 2, int(text_box[0]) - bx1))
            sy1 = max(0, min(bh - 2, int(text_box[1]) - by1))
            sx2 = max(sx1 + 2, min(bw, int(text_box[2]) - bx1))
            sy2 = max(sy1 + 2, min(bh, int(text_box[3]) - by1))
        else:
            sy1, sy2 = int(bh * 0.25), max(int(bh * 0.25) + 1, int(bh * 0.75))
            sx1, sx2 = int(bw * 0.25), max(int(bw * 0.25) + 1, int(bw * 0.75))

        def _unclipped_corner_count(bin_map: np.ndarray) -> int:
            cnt_c = 0
            if not (touches_top or touches_left) and bin_map[0, 0] > 0:
                cnt_c += 1
            if not (touches_top or touches_right) and bin_map[0, bw - 1] > 0:
                cnt_c += 1
            if not (touches_bottom or touches_left) and bin_map[bh - 1, 0] > 0:
                cnt_c += 1
            if not (touches_bottom or touches_right) and bin_map[bh - 1, bw - 1] > 0:
                cnt_c += 1
            return cnt_c

        def _mask_to_poly(m_bin: np.ndarray, min_ar: float = 0.14):
            m_bin = close_clipped_edge_bays(
                m_bin, touches_top, touches_bottom, touches_left, touches_right
            )
            contours, _ = cv2.findContours(m_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None
            cnt = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(cnt)
            unclip_c = _unclipped_corner_count(m_bin)
            max_area_ratio = 0.95 if unclip_c == 0 else 0.88
            if not (min_ar * bw * bh <= area <= max_area_ratio * bw * bh):
                return None
            eps = max(1.5, min(bw, bh) * 0.015)
            approx = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
            if len(approx) < 3:
                return None
            approx[:, 0] += bx1
            approx[:, 1] += by1
            return approx

        core = patch[sy1:sy2, sx1:sx2]
        bg_primary = np.median(core.reshape(-1, 3), axis=0)
        seed_bgs = [bg_primary]
        if text_box is not None:
            cy1_b, cy2_b = int(bh * 0.25), max(int(bh * 0.25) + 1, int(bh * 0.75))
            cx1_b, cx2_b = int(bw * 0.25), max(int(bw * 0.25) + 1, int(bw * 0.75))
            bg_center = np.median(patch[cy1_b:cy2_b, cx1_b:cx2_b].reshape(-1, 3), axis=0)
            if float(np.max(np.abs(bg_center - bg_primary))) >= 2.0:
                seed_bgs.append(bg_center)

        # Unclipped outer 2px rim reference to distinguish translucent bubbles from raw artwork
        rim_parts = []
        if not touches_top and bh > 4:
            rim_parts.append(patch[:2, :, :].reshape(-1, 3))
        if not touches_bottom and bh > 4:
            rim_parts.append(patch[-2:, :, :].reshape(-1, 3))
        if not touches_left and bw > 4:
            rim_parts.append(patch[:, :2, :].reshape(-1, 3))
        if not touches_right and bw > 4:
            rim_parts.append(patch[:, -2:, :].reshape(-1, 3))
        rim_bg = np.median(np.concatenate(rim_parts, axis=0), axis=0) if rim_parts else None
        has_rim_contrast = (
            rim_bg is not None and float(np.max(np.abs(bg_primary.astype(np.int16) - rim_bg.astype(np.int16)))) >= 10.0
        )

        # Ink pixels strictly inside text_box (inset 2px) so partial masks missing edge text are rejected
        tb_ink = None
        tb_ink_cnt = 0
        if text_box is not None and (sx2 - sx1) > 4 and (sy2 - sy1) > 4:
            tb_patch = patch[sy1:sy2, sx1:sx2]
            tb_gray = cv2.cvtColor(tb_patch, cv2.COLOR_RGB2GRAY) if tb_patch.ndim == 3 else tb_patch
            tb_med = float(np.median(tb_gray))
            tb_ink = np.abs(tb_gray.astype(np.float32) - tb_med) > 45.0
            tb_ink[:2, :] = False
            tb_ink[-2:, :] = False
            tb_ink[:, :2] = False
            tb_ink[:, -2:] = False
            tb_ink_cnt = int(tb_ink.sum())

        def _poly_ink_cov(poly_arr) -> float:
            if tb_ink is None or tb_ink_cnt < 10:
                return 1.0
            pm_t = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(pm_t, [poly_arr - np.array([bx1, by1])], 255)
            return float(np.sum((pm_t[sy1:sy2, sx1:sx2] > 0) & tb_ink)) / float(tb_ink_cnt)

        # Stage A: Multi-component interior union (rejoins translucent bubbles split by dark body lines)
        best_poly = None
        best_ink_cov = -1.0

        def _consider_candidate(cand_poly) -> bool:
            nonlocal best_poly, best_ink_cov
            if cand_poly is None:
                return False
            if text_box is None:
                best_poly = cand_poly
                return True
            icov = _poly_ink_cov(cand_poly)
            covers_b = DetectorMixin._mask_covers_box(cand_poly, *text_box)
            score_c = icov + (0.25 if covers_b else 0.0)
            if score_c > best_ink_cov:
                best_ink_cov = score_c
                best_poly = cand_poly
            return covers_b and icov >= 0.92

        min_comp_frac = 0.005 if text_box is not None else 0.03
        for bg in seed_bgs:
            diff = np.max(np.abs(patch.astype(np.int16) - bg.astype(np.int16)), axis=2)
            for diff_thresh in (24, 14, 38, 50):
                base_mask = close_clipped_edge_bays(
                    (diff <= diff_thresh).astype(np.uint8) * 255,
                    touches_top,
                    touches_bottom,
                    touches_left,
                    touches_right,
                )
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

                    core_lbls = lbls[sy1:sy2, sx1:sx2]
                    pos = core_lbls[core_lbls > 0]
                    if len(pos) == 0:
                        continue
                    vals, counts = np.unique(pos, return_counts=True)
                    kept = []
                    total_kept_area = 0
                    for l_val, _l_cnt in sorted(zip(vals, counts), key=lambda item: -item[1]):
                        l_i = int(l_val)
                        c_area = int(stats[l_i, cv2.CC_STAT_AREA])
                        if c_area < min_comp_frac * bw * bh:
                            continue
                        l_mask = (lbls == l_i).astype(np.uint8)
                        unclipped_corners = _unclipped_corner_count(l_mask)
                        total_corners = sum(
                            1
                            for sy, sx in ((0, 0), (0, bw - 1), (bh - 1, 0), (bh - 1, bw - 1))
                            if lbls[sy, sx] == l_i
                        )
                        if unclipped_corners >= 2 or total_corners >= 3:
                            continue
                        kept.append(l_i)
                        total_kept_area += c_area

                    if not kept or total_kept_area < 0.12 * bw * bh:
                        continue

                    comp = np.isin(lbls, kept).astype(np.uint8) * 255
                    if k > 1:
                        comp = cv2.dilate(comp, np.ones((max(3, k - 2), max(3, k - 2)), np.uint8))
                    if len(kept) > 1:
                        closed = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
                        if _unclipped_corner_count(closed) < 2:
                            comp = closed

                    poly = _mask_to_poly(comp, min_ar=0.14)
                    if poly is None:
                        continue

                    # Check jagged-mask artwork guard unless rim contrast or text_box confirms real bubble
                    area = float(cv2.contourArea(poly.astype(np.float32)))
                    perim = max(1.0, float(cv2.arcLength(poly.astype(np.float32), True)))
                    circ = (4.0 * np.pi * area) / (perim * perim)
                    if circ < 0.30 and not has_rim_contrast and text_box is None:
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

                    if _consider_candidate(poly):
                        return poly

        # Stage B: Outline-barrier flood-fill (handles two-tone & panel-split translucent bubbles)
        pad = 4
        px1, py1 = max(0, bx1 - pad), max(0, by1 - pad)
        px2, py2 = min(img_w, bx2 + pad), min(img_h, by2 + pad)
        patch_pad = img_np[py1:py2, px1:px2]
        if patch_pad.shape[0] >= 12 and patch_pad.shape[1] >= 12:
            ph_p, pw_p = patch_pad.shape[:2]
            gray_p = cv2.cvtColor(patch_pad, cv2.COLOR_RGB2GRAY).astype(np.float32)
            blur_p = cv2.GaussianBlur(gray_p, (21, 21), 0)
            gx = cv2.Sobel(gray_p, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(gray_p, cv2.CV_32F, 0, 1, ksize=3)
            grad = np.sqrt(gx * gx + gy * gy)
            barrier = ((gray_p < blur_p - 16.0) | (grad > 40.0)).astype(np.uint8) * 255
            barrier = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

            work = barrier.copy()
            seeds = []
            if py1 > 0:
                seeds.extend((x, 0) for x in range(0, pw_p, 2) if work[0, x] == 0)
            if py2 < img_h:
                seeds.extend((x, ph_p - 1) for x in range(0, pw_p, 2) if work[ph_p - 1, x] == 0)
            if px1 > 0:
                seeds.extend((0, y) for y in range(0, ph_p, 2) if work[y, 0] == 0)
            if px2 < img_w:
                seeds.extend((pw_p - 1, y) for y in range(0, ph_p, 2) if work[y, pw_p - 1] == 0)
            for sx, sy in seeds:
                if work[sy, sx] == 0:
                    cv2.floodFill(work, None, (sx, sy), 128)

            ox1, oy1 = bx1 - px1, by1 - py1
            crop_int = close_clipped_edge_bays(
                (work[oy1 : oy1 + bh, ox1 : ox1 + bw] != 128).astype(np.uint8) * 255,
                touches_top,
                touches_bottom,
                touches_left,
                touches_right,
            )
            cnts_b, _ = cv2.findContours(crop_int, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts_b:
                kept_b = np.zeros_like(crop_int)
                kept_cnt = 0
                for cb in cnts_b:
                    if cv2.contourArea(cb) < 0.03 * bw * bh:
                        continue
                    cm = np.zeros_like(crop_int)
                    cv2.drawContours(cm, [cb], -1, 255, cv2.FILLED)
                    if not np.any(cm[sy1:sy2, sx1:sx2] > 0):
                        continue
                    if _unclipped_corner_count(cv2.erode(cm, np.ones((3, 3), np.uint8))) < 2:
                        kept_b = cv2.bitwise_or(kept_b, cm)
                        kept_cnt += 1
                if kept_cnt > 1:
                    closed_b = cv2.morphologyEx(kept_b, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                    if _unclipped_corner_count(cv2.erode(closed_b, np.ones((3, 3), np.uint8))) < 2:
                        kept_b = closed_b
                if np.any(kept_b) and _unclipped_corner_count(cv2.erode(kept_b, np.ones((3, 3), np.uint8))) < 2:
                    poly_b = _mask_to_poly(kept_b, min_ar=0.18)
                    if _consider_candidate(poly_b):
                        return poly_b

        # Stage C: Fast downscaled GrabCut for very faint/broken-outline translucent bubbles
        if text_box is not None or has_rim_contrast:
            scale = min(1.0, 140.0 / float(max(bw, bh)))
            gw, gh = max(16, int(round(bw * scale))), max(16, int(round(bh * scale)))
            small = cv2.resize(patch, (gw, gh), interpolation=cv2.INTER_AREA)
            gc_mask = np.full((gh, gw), cv2.GC_PR_BGD, dtype=np.uint8)
            b_rim = max(2, int(min(gw, gh) * 0.04))
            if not touches_top:
                gc_mask[:b_rim, :] = cv2.GC_BGD
            if not touches_bottom:
                gc_mask[-b_rim:, :] = cv2.GC_BGD
            if not touches_left:
                gc_mask[:, :b_rim] = cv2.GC_BGD
            if not touches_right:
                gc_mask[:, -b_rim:] = cv2.GC_BGD
            gsx1 = max(b_rim, int(sx1 * scale))
            gsy1 = max(b_rim, int(sy1 * scale))
            gsx2 = min(gw - b_rim, int(sx2 * scale))
            gsy2 = min(gh - b_rim, int(sy2 * scale))
            if gsx2 > gsx1 and gsy2 > gsy1:
                gc_mask[gsy1:gsy2, gsx1:gsx2] = cv2.GC_PR_FGD
                # Anchor inner center non-ink pixels so GrabCut never collapses on faint-outline bubbles
                cx_0 = gsx1 + max(1, (gsx2 - gsx1) // 4)
                cx_1 = max(cx_0 + 1, gsx2 - (gsx2 - gsx1) // 4)
                cy_0 = gsy1 + max(1, (gsy2 - gsy1) // 4)
                cy_1 = max(cy_0 + 1, gsy2 - (gsy2 - gsy1) // 4)
                small_g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
                fg_seed = small_g[cy_0:cy_1, cx_0:cx_1] > 110
                if np.any(fg_seed):
                    sub_gc = gc_mask[cy_0:cy_1, cx_0:cx_1]
                    sub_gc[fg_seed] = cv2.GC_FGD
                try:
                    cv2.grabCut(
                        small,
                        gc_mask,
                        None,
                        np.zeros((1, 65), np.float64),
                        np.zeros((1, 65), np.float64),
                        2,
                        cv2.GC_INIT_WITH_MASK,
                    )
                    fg = np.where(
                        (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
                    ).astype(np.uint8)
                    fg = cv2.resize(fg, (bw, bh), interpolation=cv2.INTER_NEAREST)
                    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
                    if _unclipped_corner_count(fg) < 2:
                        poly_c = _mask_to_poly(fg, min_ar=0.18)
                        if _consider_candidate(poly_c):
                            return poly_c
                except Exception:
                    pass

        return best_poly

    @staticmethod
    def _detect_local_bubble_poly(img_np: np.ndarray, tx1: int, ty1: int, tx2: int, ty2: int):
        """
        Rescue a faint/unsegmented speech bubble around an isolated text box by checking
        for a strictly enclosed outline or uniform halo inside a modest padded neighborhood.
        """
        import cv2

        img_h, img_w = img_np.shape[:2]
        tw, th = max(1, tx2 - tx1), max(1, ty2 - ty1)
        if tw < 14 or th < 14:
            return None
        pad_x = max(24, min(90, int(tw * 0.40)))
        pad_y = max(24, min(90, int(th * 0.35)))
        wx1, wy1 = max(0, tx1 - pad_x), max(0, ty1 - pad_y)
        wx2, wy2 = min(img_w, tx2 + pad_x), min(img_h, ty2 + pad_y)
        ww, wh = wx2 - wx1, wy2 - wy1
        if ww < tw + 12 or wh < th + 12:
            return None

        patch = img_np[wy1:wy2, wx1:wx2]
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (21, 21), 0)
        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.sqrt(gx * gx + gy * gy)
        barrier = ((gray < blur - 20.0) | (grad > 48.0)).astype(np.uint8) * 255
        barrier = cv2.morphologyEx(barrier, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))

        work = barrier.copy()
        for x in range(0, ww, 2):
            if wy1 > 0 and work[0, x] == 0:
                cv2.floodFill(work, None, (x, 0), 128)
            if wy2 < img_h and work[wh - 1, x] == 0:
                cv2.floodFill(work, None, (x, wh - 1), 128)
        for y in range(0, wh, 2):
            if wx1 > 0 and work[y, 0] == 0:
                cv2.floodFill(work, None, (0, y), 128)
            if wx2 < img_w and work[y, ww - 1] == 0:
                cv2.floodFill(work, None, (ww - 1, y), 128)

        interior = (work != 128).astype(np.uint8) * 255
        interior = cv2.erode(interior, np.ones((3, 3), np.uint8))
        # Must NOT touch unclipped outer corners of the expanded search window (prevents panel-frame leaks)
        if tw < 28 or th < 28 or (max(tw, th) / float(min(tw, th))) >= 4.2:
            return None
        if (tx1 <= 2 or tx2 >= img_w - 2 or ty1 <= 2 or ty2 >= img_h - 2) and min(tw, th) < 72:
            return None
        if (wy1 > 0 and wx1 > 0 and interior[0, 0] > 0) or (wy1 > 0 and wx2 < img_w and interior[0, ww - 1] > 0):
            return None
        if (wy2 < img_h and wx1 > 0 and interior[wh - 1, 0] > 0) or (wy2 < img_h and wx2 < img_w and interior[wh - 1, ww - 1] > 0):
            return None

        interior = cv2.dilate(interior, np.ones((3, 3), np.uint8))
        cnts, _ = cv2.findContours(interior, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cnts:
            return None
        cx_l = (tx1 + tx2) * 0.5 - wx1
        cy_l = (ty1 + ty2) * 0.5 - wy1
        chosen = None
        for c in sorted(cnts, key=cv2.contourArea, reverse=True):
            if cv2.pointPolygonTest(c.astype(np.float32), (cx_l, cy_l), False) >= 0:
                chosen = c
                break
        if chosen is None:
            return None
        area = cv2.contourArea(chosen)
        if area < 0.85 * tw * th or area > 4.0 * tw * th or area > 0.86 * ww * wh:
            return None

        # Require actual bubble fill/tint contrast vs surrounding exterior in the search window
        chosen_mask = np.zeros((wh, ww), dtype=np.uint8)
        cv2.drawContours(chosen_mask, [chosen], -1, 255, cv2.FILLED)
        in_vals = patch[chosen_mask > 0]
        out_ring = cv2.dilate(chosen_mask, np.ones((15, 15), np.uint8)) - cv2.dilate(
            chosen_mask, np.ones((5, 5), np.uint8)
        )
        out_vals = patch[out_ring > 0]
        if len(in_vals) < 20 or len(out_vals) < 20:
            return None
        in_med = np.median(in_vals, axis=0)
        out_med = np.median(out_vals, axis=0)
        luma_diff = abs(float(np.mean(in_med)) - float(np.mean(out_med)))
        rgb_diff = float(np.max(np.abs(in_med.astype(np.int16) - out_med.astype(np.int16))))
        if luma_diff < 10.0 and rgb_diff < 14.0:
            return None

        approx = cv2.approxPolyDP(chosen, max(1.5, min(ww, wh) * 0.015), True).reshape(-1, 2)
        if len(approx) < 3:
            return None
        approx[:, 0] += wx1
        approx[:, 1] += wy1
        if not DetectorMixin._mask_covers_box(approx, tx1, ty1, tx2, ty2):
            return None
        return approx

    def _collect_rtdetr_candidates(
        self,
        sess,
        img_np: np.ndarray,
        tile_h: int,
        y_offsets: list,
        img_w: int,
        img_h: int,
        bubble_thresh: float,
        text_bubble_thresh: float,
        text_free_thresh: float,
        include_clipped: bool = False,
        sam_bubble_thresh: Optional[float] = None,
        sam_bubble_out: Optional[list] = None,
    ) -> tuple:
        """Run RT-DETR across tiles and return deduplicated (kept_bubble_boxes, kept_texts)."""
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
        ref_area = max(1, img_w * ref_h)
        min_thresh = min(text_bubble_thresh, text_free_thresh, bubble_thresh)
        if sam_bubble_thresh is not None and sam_bubble_out is not None:
            min_thresh = min(min_thresh, sam_bubble_thresh)

        cand_bubbles = []
        cand_texts = []
        tile_results = self._run_rtdetr_tiles(sess, img_np, tile_h, y_offsets)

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

                if cid == 0:
                    if score >= bubble_thresh:
                        cand_bubbles.append((score, is_clipped, (x1, y1, x2, y2)))
                    if sam_bubble_thresh is not None and sam_bubble_out is not None and score >= sam_bubble_thresh:
                        sam_bubble_out.append((score, is_clipped, (x1, y1, x2, y2)))
                elif cid == 1 and score >= text_bubble_thresh:
                    cand_texts.append((score, cid, is_clipped, (x1, y1, x2, y2)))
                elif cid == 2 and score >= text_free_thresh:
                    cand_texts.append((score, cid, is_clipped, (x1, y1, x2, y2)))

        cand_bubbles.sort(key=lambda item: (not item[1], item[0]), reverse=True)
        kept_bubble_boxes = []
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
            if not dup_b:
                kept_bubble_boxes.append((bb, b_clipped))

        cand_texts.sort(key=lambda item: (not item[2], item[0], 1 if item[1] == 1 else 0), reverse=True)
        kept_texts = []
        for score, cid, t_clipped, tb in cand_texts:
            tx1, ty1, tx2, ty2 = tb
            tb_area = max(1, (tx2 - tx1) * (ty2 - ty1))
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
            for _ks, _kc, eb, e_clipped in kept_texts:
                iou = self._box_iou(tb, eb)
                ix1, iy1 = max(tx1, eb[0]), max(ty1, eb[1])
                ix2, iy2 = min(tx2, eb[2]), min(ty2, eb[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                eb_area = max(1, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                min_w = max(1, min(tx2 - tx1, eb[2] - eb[0]))
                min_h = max(1, min(ty2 - ty1, eb[3] - eb[1]))
                is_clipped_dup = (t_clipped or e_clipped) and (
                    inter > 0.65 * min(tb_area, eb_area)
                    or ((iy2 - iy1) >= 0.55 * min_h and (ix2 - ix1) >= 0.45 * min_w)
                )
                if iou > 0.55 or inter > 0.75 * min(tb_area, eb_area) or is_clipped_dup:
                    dup = True
                    break
            if not dup:
                kept_texts.append((score, cid, tb, t_clipped))

        if not include_clipped:
            kept_texts = [(s, c, tb) for s, c, tb, _tc in kept_texts]

        return kept_bubble_boxes, kept_texts

    @staticmethod
    def _mask_ink_coverage(img_np: np.ndarray, mask_pts, x1: int, y1: int, x2: int, y2: int) -> float:
        """Return fraction of interior ink pixels in (x1, y1, x2, y2) covered by *mask_pts*."""
        import cv2

        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        if mask_pts is None or bw <= 4 or bh <= 4:
            return 0.0
        pts = np.asarray(mask_pts, dtype=np.int32).reshape(-1, 2)
        if len(pts) < 3:
            return 0.0
        patch = img_np[y1:y2, x1:x2]
        gray = cv2.cvtColor(patch, cv2.COLOR_RGB2GRAY) if patch.ndim == 3 else patch
        med = float(np.median(gray))
        ink = np.abs(gray.astype(np.float32) - med) > 45.0
        ink[:2, :] = False
        ink[-2:, :] = False
        ink[:, :2] = False
        ink[:, -2:] = False
        ink_cnt = int(ink.sum())
        if ink_cnt < 10:
            return 1.0
        pm = np.zeros((bh, bw), dtype=np.uint8)
        cv2.fillPoly(pm, [pts - np.array([x1, y1], dtype=np.int32)], 255)
        pm_er = cv2.erode(pm, np.ones((5, 5), np.uint8))
        return float(np.sum((pm_er > 0) & ink)) / float(ink_cnt)

    def _run_ogkalu_rtdetr_detect(self, image: Image.Image) -> List[BubbleRegion]:
        """Ogkalu Comic Text & Bubble Detector (RT-DETR v2 ONNX: bubble / text_bubble / text_free)."""
        logger.info("[Modular] Running Ogkalu RT-DETR v2 (Comic Text & Bubble Detector)...")
        sess = self._get_rtdetr_session(auto_download=True)
        if sess is None:
            logger.warning("[Ogkalu RT-DETR] Model missing. Falling back to MIT.")
            return self._run_mit_detect("", image)

        img_rgb = image if image.mode == "RGB" else image.convert("RGB")
        img_w, img_h = img_rgb.size
        img_np = np.asarray(img_rgb)

        thresh = self._resolve_detection_thresholds(0.25)
        text_bubble_thresh = thresh["rtdetr_text_bubble"]
        text_free_thresh = thresh["rtdetr_text_free"]
        bubble_thresh = thresh["rtdetr_bubble"]

        tile_h, y_offsets = self._compute_strip_tiles(img_w, img_h)
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
        kept_bubble_boxes, kept_texts = self._collect_rtdetr_candidates(
            sess, img_np, tile_h, y_offsets, img_w, img_h, bubble_thresh, text_bubble_thresh, text_free_thresh
        )

        all_bubbles = []
        bubble_box_fallback = []
        for bb, _b_clipped in kept_bubble_boxes:
            poly = self._extract_rtdetr_bubble_poly(img_np, *bb)
            if poly is not None:
                all_bubbles.append(poly)
            bubble_box_fallback.append((len(all_bubbles) - 1 if poly is not None else -1, bb, poly))

        regions: List[BubbleRegion] = []
        next_fallback_id = len(all_bubbles) + 1000
        for score, cid, (x1, y1, x2, y2) in kept_texts:
            bubble_id, this_mask_pts = self._match_bubble_for_box(x1, y1, x2, y2, all_bubbles, img_np=img_np)
            if bubble_id != -1 and cid == 1 and this_mask_pts is not None:
                if self._mask_ink_coverage(img_np, this_mask_pts, x1, y1, x2, y2) < 0.90:
                    bubble_id = -1
                    this_mask_pts = None
            if bubble_id == -1 and cid == 1:
                cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
                bw_t, bh_t = max(1, x2 - x1), max(1, y2 - y1)
                best_area = float("inf")
                best_fb = None
                for b_idx, (poly_idx, bb, poly) in enumerate(bubble_box_fallback):
                    bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                    if bw > 0.96 * img_w and bh > 0.92 * ref_h:
                        continue
                    if not (bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]):
                        continue
                    # Re-extract polygon seeded specifically around this text box for split/faint bubbles
                    refined_poly = poly
                    if refined_poly is None or not self._mask_covers_box(refined_poly, x1, y1, x2, y2):
                        refined_poly = self._extract_rtdetr_bubble_poly(img_np, *bb, text_box=(x1, y1, x2, y2))
                    if refined_poly is not None and self._mask_covers_box(refined_poly, x1, y1, x2, y2):
                        area = max(1, bw * bh)
                        if area < best_area:
                            best_area = area
                            best_fb = ("poly", b_idx, poly_idx, refined_poly)
                    else:
                        cov_w = max(0, min(x2, bb[2]) - max(x1, bb[0])) / bw_t
                        cov_h = max(0, min(y2, bb[3]) - max(y1, bb[1])) / bh_t
                        if cov_w >= 0.72 and cov_h >= 0.72:
                            area = max(1, bw * bh)
                            if area < best_area:
                                best_area = area
                                best_fb = ("box", b_idx, poly_idx, None)

                if best_fb is not None:
                    kind, b_idx, poly_idx, refined_poly = best_fb
                    if kind == "poly":
                        if poly_idx != -1 and poly_idx < len(all_bubbles):
                            all_bubbles[poly_idx] = refined_poly
                            bubble_id = poly_idx
                        else:
                            all_bubbles.append(refined_poly)
                            bubble_id = len(all_bubbles) - 1
                        this_mask_pts = refined_poly.astype(int).tolist()
                    else:
                        local_poly = self._detect_local_bubble_poly(img_np, x1, y1, x2, y2)
                        if local_poly is not None:
                            all_bubbles.append(local_poly)
                            bubble_id = len(all_bubbles) - 1
                            this_mask_pts = local_poly.astype(int).tolist()
                        else:
                            bubble_id = next_fallback_id + b_idx
                            this_mask_pts = None

            if bubble_id == -1 and cid == 1:
                local_poly = self._detect_local_bubble_poly(img_np, x1, y1, x2, y2)
                if local_poly is not None:
                    all_bubbles.append(local_poly)
                    bubble_id = len(all_bubbles) - 1
                    this_mask_pts = local_poly.astype(int).tolist()

            if bubble_id == -1 and self._is_noise_or_speedline_box(
                img_np, x1, y1, x2, y2, score, is_bubble_text=(cid == 1)
            ):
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
                    is_bubble_text=(cid == 1 and bubble_id != -1),
                )
            )

        # Fallback bubble segmentation rescue: if YOLO11m-seg left any text region unmatched (bubble_id == -1),
        # consult Ogkalu's YOLOv8 speech-bubble segmenter on only the tile(s) containing unmatched regions
        # so spiky/starburst bubbles missed by YOLO11m-seg still get their full bubble polygon.
        unmatched_regs = [r for r in regions if r.bubble_id == -1]
        if use_y11_bubble and unmatched_regs and bubble_path.exists():
            try:
                if not hasattr(self, "_ogkalu_bubble_model") or self._ogkalu_bubble_model is None:
                    logger.info("[Modular] [VRAM] Loading Ogkalu Stable Bubble fallback model...")
                    self._ogkalu_bubble_model = YOLO(str(bubble_path))
                fb_bubbles = []
                fb_bboxes = []
                fb_scores = []
                fb_clipped = []
                ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
                for y_off in y_offsets:
                    y_end = min(img_h, y_off + tile_h)
                    if not any((r.y + r.h) > y_off and r.y < y_end for r in unmatched_regs):
                        continue
                    tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, y_end))
                    fb_res = self._ogkalu_bubble_model(
                        tile, verbose=False, conf=max(0.42, bubble_conf + 0.14), imgsz=640, device=self.device, half=use_half
                    )
                    self._append_yolo_bubble_masks(
                        fb_res,
                        y_off,
                        img_w,
                        ref_h,
                        fb_bubbles,
                        fb_bboxes,
                        bubble_scores=fb_scores,
                        tile_h=tile_h,
                        img_h=img_h,
                        bubble_clipped=fb_clipped,
                    )
                if fb_bubbles:
                    from core.pipeline.inpainters import InpaintMixin

                    for r in unmatched_regs:
                        rx1, ry1, rx2, ry2 = r.bbox
                        fb_id, fb_pts = self._match_bubble_for_box(rx1, ry1, rx2, ry2, fb_bubbles)
                        if fb_id == -1 or fb_pts is None:
                            continue
                        if self._mask_ink_coverage(img_np, fb_pts, rx1, ry1, rx2, ry2) < 0.85:
                            continue
                        if InpaintMixin._is_fake_artwork_mask(img_np, fb_pts):
                            continue
                        # Avoid merging two distinct already-separated regions under one L-shaped fallback mask
                        fb_poly_f = np.asarray(fb_pts, dtype=np.float32).reshape(-1, 2)
                        encloses_other = any(
                            o is not r
                            and cv2.pointPolygonTest(fb_poly_f, (o.x + o.w * 0.5, o.y + o.h * 0.5), False) >= 0
                            for o in regions
                        )
                        if encloses_other:
                            continue
                        new_bid = len(all_bubbles)
                        all_bubbles.append(np.asarray(fb_pts))
                        bubble_scores.append(fb_scores[fb_id] if fb_id < len(fb_scores) else 0.75)
                        bubble_clipped.append(fb_clipped[fb_id] if fb_id < len(fb_clipped) else False)
                        r.bubble_id = new_bid
                        r.mask_pts = fb_pts
                        r.is_bubble_text = True
                        matched_bubble_ids.add(new_bid)
            except Exception as e:
                logger.debug(f"[Ogkalu Stable Dual] YOLOv8 bubble fallback skipped: {e}")

        self._last_bubble_masks = [m.astype(int).tolist() for m in all_bubbles]
        if str(self.cfg.get("bubble_segmenter", "default") or "default").strip().lower() == "yolo11m_seg":
            self._apply_yolo11_bubble_upgrade(image, regions, thresh["stable_bubble"])
        return regions

    def _apply_yolo11_bubble_upgrade(self, image: Image.Image, regions: List[BubbleRegion], bubble_conf: float) -> None:
        """Upgrade/attach bubble polygons on *regions* using YOLO11m-seg (MangaSeg high-precision masks)."""
        if not regions:
            return
        y11_model, y11_cls = self._get_yolo11_bubble_model(auto_download=True)
        if y11_model is None:
            return
        img_w, img_h = image.size
        tile_h, y_offsets = self._compute_strip_tiles(img_w, img_h)
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
        use_half = str(self.device).startswith("cuda")
        y11_bubbles = []
        y11_bboxes = []
        y11_clipped = []
        for y_off in y_offsets:
            tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, min(img_h, y_off + tile_h)))
            try:
                res = y11_model(
                    tile, verbose=False, conf=max(0.20, bubble_conf), imgsz=1024, device=self.device, half=use_half, retina_masks=True
                )
            except Exception as e:
                logger.warning("[YOLO11m-seg] Upgrade inference failed: %s", e)
                return
            self._append_yolo_bubble_masks(
                res,
                y_off,
                img_w,
                ref_h,
                y11_bubbles,
                y11_bboxes,
                tile_h=tile_h,
                img_h=img_h,
                bubble_clipped=y11_clipped,
                target_cls_id=y11_cls,
            )
        if not y11_bubbles:
            return
        img_np_y11 = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
        upgraded = 0
        for r in regions:
            bid_y, mpts_y = self._match_bubble_for_box(
                r.x, r.y, r.x + r.w, r.y + r.h, y11_bubbles, img_np=img_np_y11
            )
            if bid_y != -1 and mpts_y is not None:
                r.bubble_id = bid_y
                r.mask_pts = mpts_y
                r.is_bubble_text = True
                upgraded += 1
        if upgraded > 0:
            self._last_bubble_masks = [m.astype(int).tolist() for m in y11_bubbles]
            print(f"[YOLO11m-seg] Upgraded {upgraded}/{len(regions)} regions with MangaSeg bubble shapes")
            logger.info("[YOLO11m-seg] Upgraded %d/%d regions with high-precision MangaSeg bubble polygons", upgraded, len(regions))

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
    def _mask_covers_box(
        mask_pts, x1: int, y1: int, x2: int, y2: int, min_span: float = 0.78, min_edge_frac: float = 0.25
    ) -> bool:
        """Return True only when *mask_pts* covers both width/height spans of the text box."""
        return mask_covers_box(mask_pts, x1, y1, x2, y2, min_span=min_span, min_edge_frac=min_edge_frac)

    @staticmethod
    def _match_bubble_for_box(
        x1: int, y1: int, x2: int, y2: int, all_bubbles: list, img_np: Optional[np.ndarray] = None
    ) -> tuple:
        """Match a text box to the tightest enclosing bubble polygon (smallest area first)."""
        import cv2

        fake_chk = None
        if img_np is not None:
            from core.pipeline.inpainters import InpaintMixin

            fake_chk = InpaintMixin._is_fake_artwork_mask

        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        sample_pts = [
            (x1 + w * 0.25, y1 + h * 0.25),
            (x1 + w * 0.75, y1 + h * 0.25),
            (x1 + w * 0.25, y1 + h * 0.75),
            (x1 + w * 0.75, y1 + h * 0.75),
        ]

        def _search(min_span: float, min_edge_frac: float, require_center_and_3: bool) -> tuple:
            best_j, best_hits, best_area, best_pts = -1, -1, float("inf"), None
            for j, mask_pts in enumerate(all_bubbles):
                if len(mask_pts) <= 2:
                    continue
                if fake_chk is not None and fake_chk(img_np, mask_pts):
                    continue
                if not DetectorMixin._mask_covers_box(
                    mask_pts, x1, y1, x2, y2, min_span=min_span, min_edge_frac=min_edge_frac
                ):
                    continue
                poly = mask_pts.astype(np.float32)
                center_in = cv2.pointPolygonTest(poly, (cx, cy), False) >= 0
                corner_hits = sum(1 for pt in sample_pts if cv2.pointPolygonTest(poly, pt, False) >= 0)
                if require_center_and_3 and (not center_in or corner_hits < 3):
                    continue
                hits = 5 if center_in else corner_hits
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

        best_j, best_pts = _search(0.78, 0.25, False)
        if best_j == -1:
            # Relaxed pass for tapered oval/starburst bubbles whose tips slightly dip at box corners
            best_j, best_pts = _search(0.72, 0.12, True)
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
        free_conf = thresh["stable_text_free"]
        infer_conf = min(conf, free_conf)
        bubble_conf = thresh["stable_bubble"]
        use_half = str(self.device).startswith("cuda")
        try:
            if not hasattr(self, "_ogkalu_text_model") or self._ogkalu_text_model is None:
                logger.info("[Modular] [VRAM] Loading Ogkalu Stable Text model...")
                self._ogkalu_text_model = YOLO(str(text_path))
        except Exception as e:
            logger.error(f"[Ogkalu Stable Dual] Failed to load text model: {e}")
            return self._run_mit_detect("", image)

        seg_mode = str(self.cfg.get("bubble_segmenter", "default") or "default").strip().lower()
        use_y11_bubble = seg_mode == "yolo11m_seg"
        y11_cls_id = None
        active_bubble_model = None
        if use_y11_bubble:
            y11_m, y11_c = self._get_yolo11_bubble_model(auto_download=True)
            if y11_m is not None:
                active_bubble_model = y11_m
                y11_cls_id = y11_c
        if active_bubble_model is None:
            try:
                if not hasattr(self, "_ogkalu_bubble_model") or self._ogkalu_bubble_model is None:
                    logger.info("[Modular] [VRAM] Loading Ogkalu Stable Bubble model...")
                    self._ogkalu_bubble_model = YOLO(str(bubble_path))
                active_bubble_model = self._ogkalu_bubble_model
            except Exception as e:
                logger.error(f"[Ogkalu Stable Dual] Failed to load bubble model: {e}")
                self._ogkalu_bubble_model = None

        img_w, img_h = image.size
        # Tile very tall webtoon strips so small bubbles are not downscaled below recognition size
        tile_h, y_offsets = self._compute_strip_tiles(img_w, img_h)

        cand_text_boxes = []  # (tb, score, text_poly_or_None, is_clipped)
        all_bubbles = []
        bubble_bboxes = []
        bubble_scores = []
        bubble_clipped = []

        for y_off in y_offsets:
            y_end = min(img_h, y_off + tile_h)
            tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, y_end))

            try:
                text_res = self._ogkalu_text_model(
                    tile, verbose=False, conf=infer_conf, imgsz=1024, device=self.device, half=use_half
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

                        is_clipped = (y_off > 0 and tb[1] <= y_off + 6) or (y_end < img_h and tb[3] >= y_end - 6)
                        if is_clipped and ((tb[3] - tb[1]) < 20 or (tb[2] - tb[0]) < 20):
                            continue

                        t_poly = None
                        if t_masks_xy is not None and idx < len(t_masks_xy) and len(t_masks_xy[idx]) > 2:
                            shifted_tm = t_masks_xy[idx].copy()
                            shifted_tm[:, 1] += y_off
                            t_poly = shifted_tm.astype(int).tolist()

                        cand_text_boxes.append((tb, score, t_poly, is_clipped))

            if active_bubble_model is not None:
                try:
                    b_imgsz = 1024 if y11_cls_id is not None else 640
                    b_kwargs = {"verbose": False, "conf": bubble_conf, "imgsz": b_imgsz, "device": self.device, "half": use_half}
                    if y11_cls_id is not None:
                        b_kwargs["retina_masks"] = True
                    bubble_res = active_bubble_model(tile, **b_kwargs)
                except Exception as e:
                    logger.error(f"[Ogkalu Stable Dual] Bubble inference failed: {e}")
                    bubble_res = []
                ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
                self._append_yolo_bubble_masks(
                    bubble_res,
                    y_off,
                    img_w,
                    ref_h,
                    all_bubbles,
                    bubble_bboxes,
                    bubble_scores=bubble_scores,
                    tile_h=tile_h,
                    img_h=img_h,
                    bubble_clipped=bubble_clipped,
                    target_cls_id=y11_cls_id,
                )

        # Deduplicate across overlapping strip tiles: prioritize unclipped detections and full enclosing boxes
        cand_text_boxes.sort(key=lambda item: (not item[3], item[1]), reverse=True)
        dedup_text_boxes = []
        for tb, score, t_poly, tb_clipped in cand_text_boxes:
            tb_area = max(1, (tb[2] - tb[0]) * (tb[3] - tb[1]))
            replace_indices = []
            skip_new = False
            for e_idx, eb_entry in enumerate(dedup_text_boxes):
                eb = eb_entry[:4]
                eb_score = eb_entry[4]
                eb_clipped = eb_entry[6]
                iou = self._box_iou(tb, eb)
                ix1, iy1 = max(tb[0], eb[0]), max(tb[1], eb[1])
                ix2, iy2 = min(tb[2], eb[2]), min(tb[3], eb[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                eb_area = max(1, (eb[2] - eb[0]) * (eb[3] - eb[1]))
                is_dup = (
                    iou > 0.55
                    or inter > 0.70 * min(tb_area, eb_area)
                    or ((tb_clipped or eb_clipped) and inter > 0.65 * min(tb_area, eb_area))
                )
                if is_dup:
                    if (not tb_clipped and eb_clipped) or (
                        tb_clipped == eb_clipped
                        and tb_area > eb_area
                        and not (score < 0.35 and eb_score >= 0.70)
                    ):
                        replace_indices.append(e_idx)
                    else:
                        skip_new = True
                        break
            if skip_new:
                continue
            entry = (*tb, score, t_poly, tb_clipped)
            if replace_indices:
                dedup_text_boxes[replace_indices[0]] = entry
                for rem_idx in reversed(replace_indices[1:]):
                    dedup_text_boxes.pop(rem_idx)
            else:
                dedup_text_boxes.append(entry)

        raw_text_boxes = [(x1, y1, x2, y2, sc, tp) for x1, y1, x2, y2, sc, tp, _ in dedup_text_boxes]

        img_rgb = image if image.mode == "RGB" else image.convert("RGB")
        img_np = np.asarray(img_rgb)

        # Intelligent RT-DETR cross-assist (when detector.onnx exists locally):
        # rescues faint/clipped bubble masks, missed dialogue text, and stylized SFX without speedline noise.
        rt_bubbles = []
        rt_sam_bubbles = []
        rt_texts = []
        rt_sess = self._get_rtdetr_session(auto_download=False)
        if rt_sess is not None:
            try:
                rt_free_thresh = (
                    thresh["rtdetr_text_free"]
                    if thresh["sfx_strictness"] < 0.70
                    else max(0.35, thresh["rtdetr_text_free"])
                )
                rt_bubbles, rt_texts = self._collect_rtdetr_candidates(
                    rt_sess,
                    img_np,
                    tile_h,
                    y_offsets,
                    img_w,
                    img_h,
                    thresh["rtdetr_bubble"],
                    max(0.25, conf),
                    rt_free_thresh,
                    include_clipped=True,
                    sam_bubble_thresh=0.11,
                    sam_bubble_out=rt_sam_bubbles,
                )
            except Exception as e:
                logger.debug(f"[Ogkalu Stable Dual] RT-DETR assist skipped: {e}")

        def _rescue_bubble_for_box(x1: int, y1: int, x2: int, y2: int, cur_bid: int = -1, cur_pts=None) -> tuple:
            from core.pipeline.inpainters import InpaintMixin

            cur_cov = (
                self._mask_ink_coverage(img_np, cur_pts, x1, y1, x2, y2)
                if cur_bid != -1 and cur_pts is not None
                else -1.0
            )
            cur_covers = (
                self._mask_covers_box(cur_pts, x1, y1, x2, y2)
                if cur_bid != -1 and cur_pts is not None
                else False
            )
            cur_area = (
                float(cv2.contourArea(np.asarray(cur_pts, dtype=np.float32).reshape(-1, 2)))
                if cur_bid != -1 and cur_pts is not None and len(cur_pts) >= 3
                else 0.0
            )
            cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
            for bb, _ in sorted(rt_bubbles, key=lambda it: (it[0][2] - it[0][0]) * (it[0][3] - it[0][1])):
                if bb[0] <= cx <= bb[2] and bb[1] <= cy <= bb[3]:
                    poly = self._extract_rtdetr_bubble_poly(img_np, *bb, text_box=(x1, y1, x2, y2))
                    if (
                        poly is not None
                        and self._mask_covers_box(poly, x1, y1, x2, y2)
                        and not InpaintMixin._is_fake_artwork_mask(img_np, poly)
                    ):
                        # Never overwrite a valid YOLO/segmentation bubble mask that already covers the text box
                        # with a bloated extracted polygon that spills onto the RT-DETR bbox walls (e.g. white window/gutter).
                        if cur_covers and cur_area > 0.0:
                            new_area = float(cv2.contourArea(poly.astype(np.float32)))
                            px_min, py_min = int(poly[:, 0].min()), int(poly[:, 1].min())
                            px_max, py_max = int(poly[:, 0].max()), int(poly[:, 1].max())
                            touch_edges = (
                                int(px_min <= bb[0] + 3)
                                + int(px_max >= bb[2] - 3)
                                + int(py_min <= bb[1] + 3)
                                + int(py_max >= bb[3] - 3)
                            )
                            if new_area > cur_area * 1.18 and touch_edges >= 2:
                                continue
                        new_cov = self._mask_ink_coverage(img_np, poly, x1, y1, x2, y2)
                        if new_cov > cur_cov + 0.03:
                            all_bubbles.append(poly)
                            bubble_scores.append(0.80)
                            return len(all_bubbles) - 1, poly.astype(int).tolist()
            if cur_bid == -1:
                local_poly = self._detect_local_bubble_poly(img_np, x1, y1, x2, y2)
                if local_poly is not None and not InpaintMixin._is_fake_artwork_mask(img_np, local_poly):
                    all_bubbles.append(local_poly)
                    bubble_scores.append(0.75)
                    return len(all_bubbles) - 1, local_poly.astype(int).tolist()
            return cur_bid, cur_pts

        regions = []
        matched_bubble_ids = set()
        for x1, y1, x2, y2, score, t_poly in raw_text_boxes:
            if self._is_blank_region_np(img_np, x1, y1, x2, y2):
                continue
            bubble_id, this_mask_pts = self._match_bubble_for_box(x1, y1, x2, y2, all_bubbles, img_np=img_np)
            if bubble_id == -1 and self._is_noise_or_speedline_box(img_np, x1, y1, x2, y2, score):
                continue
            if bubble_id == -1 or (
                this_mask_pts is not None and self._mask_ink_coverage(img_np, this_mask_pts, x1, y1, x2, y2) < 0.90
            ):
                bubble_id, this_mask_pts = _rescue_bubble_for_box(x1, y1, x2, y2, bubble_id, this_mask_pts)
            min_req = conf if bubble_id != -1 else free_conf
            if score < min_req and bubble_id == -1 and score >= conf:
                patch_chk = img_np[max(0, y1) : min(img_h, y2), max(0, x1) : min(img_w, x2)]
                if patch_chk.size > 0 and self._has_outlined_glyph_strokes(patch_chk):
                    min_req = conf
            if score < min_req:
                continue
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
                    is_bubble_text=(bubble_id != -1),
                )
            )

        # Merge in non-overlapping RT-DETR missed bubble text & real SFX,
        # and expand clipped YOLO text boxes when an RT-DETR box cleanly encloses them.
        for r_score, r_cid, (rx1, ry1, rx2, ry2), r_clipped in rt_texts:
            if self._is_blank_region_np(img_np, rx1, ry1, rx2, ry2):
                continue
            r_area = max(1, (rx2 - rx1) * (ry2 - ry1))
            rw, rh = max(1, rx2 - rx1), max(1, ry2 - ry1)
            overlapping_regs = []
            for reg in regions:
                ex1, ey1, ex2, ey2 = reg.bbox
                ix1, iy1 = max(rx1, ex1), max(ry1, ey1)
                ix2, iy2 = min(rx2, ex2), min(ry2, ey2)
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                min_w = max(1, min(rw, max(1, reg.w)))
                min_h = max(1, min(rh, max(1, reg.h)))
                clipped_overlap = r_clipped and inter > 0 and (
                    inter > 0.20 * min(r_area, max(1, reg.w * reg.h))
                    or ((iy2 - iy1) >= 0.45 * min_h and (ix2 - ix1) >= 0.45 * min_w)
                )
                if (
                    self._box_iou((rx1, ry1, rx2, ry2), (ex1, ey1, ex2, ey2)) > 0.18
                    or inter > 0.35 * min(r_area, max(1, reg.w * reg.h))
                    or clipped_overlap
                ):
                    overlapping_regs.append((reg, inter))
            if overlapping_regs:
                if len(overlapping_regs) == 1:
                    reg, inter = overlapping_regs[0]
                    ex1, ey1, ex2, ey2 = reg.bbox
                    reg_area = max(1, reg.w * reg.h)
                    expands_horiz = rx1 < ex1 - 15 or rx2 > ex2 + 15
                    expands_vert = (
                        r_cid == 1
                        and reg.bubble_id != -1
                        and reg.mask_pts is not None
                        and (ry1 < ey1 - 10 or ry2 > ey2 + 10)
                    )
                    ov_y = max(0, min(ey2, ry2) - max(ey1, ry1))
                    ov_x = max(0, min(ex2, rx2) - max(ex1, rx1))
                    ux1 = min(ex1, rx1)
                    uy1 = min(ey1, ry1)
                    ux2 = max(ex2, rx2)
                    uy2 = max(ey2, ry2)
                    bounded_vert = (uy2 - uy1) <= max(int(reg.h * 1.35), reg.h + 36) and ov_y >= 0.65 * max(
                        1, ry2 - ry1
                    )
                    bounded_horiz = (ux2 - ux1) <= max(int(reg.w * 1.35), reg.w + 36) and ov_x >= 0.65 * max(
                        1, rx2 - rx1
                    )
                    if not r_clipped and inter >= 0.72 * reg_area and (
                        (expands_horiz and bounded_vert) or (expands_vert and bounded_horiz)
                    ):
                        fits_cleanly = True
                        if reg.bubble_id != -1 and reg.mask_pts is not None:
                            if not self._mask_covers_box(reg.mask_pts, ux1, uy1, ux2, uy2, min_span=0.55):
                                nb_id, nb_pts = _rescue_bubble_for_box(ux1, uy1, ux2, uy2, reg.bubble_id, reg.mask_pts)
                                if nb_pts is not None and self._mask_covers_box(nb_pts, ux1, uy1, ux2, uy2, min_span=0.55):
                                    reg.bubble_id = nb_id
                                    reg.mask_pts = nb_pts
                                else:
                                    fits_cleanly = False
                        elif (ux2 - ux1) > reg.w * 2.2 or (uy2 - uy1) > reg.h * 2.2:
                            fits_cleanly = False
                        if fits_cleanly:
                            if (ux2 - ux1) > reg.w * 1.15 or (uy2 - uy1) > reg.h * 1.15:
                                reg.text_mask_pts = None
                            reg.x, reg.y, reg.w, reg.h = ux1, uy1, ux2 - ux1, uy2 - uy1
                    elif (
                        reg.bubble_id == -1
                        and r_cid == 1
                        and not r_clipped
                        and r_score >= 0.65
                        and inter >= 0.70 * r_area
                        and r_area < reg_area * 0.90
                    ):
                        # Trim an unbubbled YOLO box that swallowed adjacent outside SFX back to RT-DETR's
                        # clean in-bubble dialogue box and attach the enclosing speech bubble polygon.
                        nb_id, nb_pts = _rescue_bubble_for_box(rx1, ry1, rx2, ry2, -1, None)
                        if (
                            nb_id != -1
                            and nb_pts is not None
                            and not self._mask_covers_box(nb_pts, ex1, ey1, ex2, ey2)
                            and self._mask_ink_coverage(img_np, nb_pts, rx1, ry1, rx2, ry2) >= 0.82
                        ):
                            reg.x, reg.y, reg.w, reg.h = rx1, ry1, rx2 - rx1, ry2 - ry1
                            reg.bubble_id = nb_id
                            reg.mask_pts = nb_pts
                            reg.text_mask_pts = None
                            reg.is_bubble_text = True
                            matched_bubble_ids.add(nb_id)
                elif (
                    not r_clipped
                    and r_score >= 0.70
                    and all(rg.bubble_id == -1 for rg, _ in overlapping_regs)
                ):
                    # Collapse multiple capped/overlapping partial YOLO fragments of the same
                    # tall vertical column into one unclipped, high-confidence RT-DETR box.
                    ov_regs = [rg for rg, _ in overlapping_regs]
                    min_x1 = min(rg.x for rg in ov_regs)
                    max_x2 = max(rg.x + rg.w for rg in ov_regs)
                    all_inside = all(
                        inter >= 0.72 * max(1, rg.w * rg.h)
                        and rg.x >= rx1 - 24
                        and (rg.x + rg.w) <= rx2 + 24
                        for rg, inter in overlapping_regs
                    )
                    ov_sorted = sorted(ov_regs, key=lambda rg: rg.y)
                    has_v_overlap = any(
                        (ov_sorted[k].y + ov_sorted[k].h) > ov_sorted[k + 1].y + 24
                        for k in range(len(ov_sorted) - 1)
                    )
                    max_rh = max(rg.h for rg in ov_regs)
                    if (
                        all_inside
                        and (max_x2 - min_x1) <= 1.35 * rw
                        and rh >= 1.25 * max_rh
                        and (has_v_overlap or max_rh >= 700)
                    ):
                        keep_reg = ov_regs[0]
                        keep_reg.x, keep_reg.y, keep_reg.w, keep_reg.h = rx1, ry1, rx2 - rx1, ry2 - ry1
                        keep_reg.text_mask_pts = None
                        keep_reg.is_bubble_text = False
                        drop_ids = {id(rg) for rg in ov_regs[1:]}
                        regions[:] = [rg for rg in regions if id(rg) not in drop_ids]
                continue

            bubble_id, this_mask_pts = self._match_bubble_for_box(rx1, ry1, rx2, ry2, all_bubbles, img_np=img_np)
            if bubble_id == -1 and self._is_noise_or_speedline_box(
                img_np, rx1, ry1, rx2, ry2, r_score, is_bubble_text=(r_cid == 1)
            ):
                continue
            # Suppress unbubbled SFX/text_free rescues in strict SFX modes (keep high-confidence narration)
            if bubble_id == -1 and r_cid == 2 and thresh["sfx_strictness"] >= 0.75 and r_score < 0.72:
                continue
            if bubble_id == -1 or (
                this_mask_pts is not None and self._mask_ink_coverage(img_np, this_mask_pts, rx1, ry1, rx2, ry2) < 0.90
            ):
                bubble_id, this_mask_pts = _rescue_bubble_for_box(rx1, ry1, rx2, ry2, bubble_id, this_mask_pts)
            if bubble_id != -1:
                matched_bubble_ids.add(bubble_id)
            regions.append(
                BubbleRegion(
                    x=rx1,
                    y=ry1,
                    w=rx2 - rx1,
                    h=ry2 - ry1,
                    source_text="",
                    bubble_id=bubble_id,
                    mask_pts=this_mask_pts,
                    text_mask_pts=None,
                    is_bubble_text=(r_cid == 1 and bubble_id != -1),
                )
            )

        # Fallback bubble segmentation rescue: if YOLO11m-seg left any text region unmatched (bubble_id == -1),
        # consult Ogkalu's YOLOv8 speech-bubble segmenter on only the tile(s) containing unmatched regions
        # so spiky/starburst bubbles missed by YOLO11m-seg still get their full bubble polygon.
        # Skip regions that RT-DETR already confirmed as text_free (cid=2) with no overlapping RT-DETR bubble
        # so pure floating-text pages don't pay for loading/running a second bubble model unnecessarily.
        def _is_confirmed_text_free(reg: BubbleRegion) -> bool:
            if not rt_texts:
                return False
            rcx, rcy = reg.x + reg.w * 0.5, reg.y + reg.h * 0.5
            if any(bb[0] <= rcx <= bb[2] and bb[1] <= rcy <= bb[3] for bb, _ in rt_bubbles):
                return False
            r_area = max(1, reg.w * reg.h)
            for r_sc, r_cid, r_bb, _r_cl in rt_texts:
                if r_cid != 2 or r_sc < 0.70:
                    continue
                ix = max(0, min(reg.x + reg.w, r_bb[2]) - max(reg.x, r_bb[0]))
                iy = max(0, min(reg.y + reg.h, r_bb[3]) - max(reg.y, r_bb[1]))
                rb_area = max(1, (r_bb[2] - r_bb[0]) * (r_bb[3] - r_bb[1]))
                if (ix * iy) >= 0.75 * min(r_area, rb_area):
                    return True
            return False

        unmatched_regs = [r for r in regions if r.bubble_id == -1 and not _is_confirmed_text_free(r)]
        if use_y11_bubble and unmatched_regs and bubble_path.exists():
            try:
                if not hasattr(self, "_ogkalu_bubble_model") or self._ogkalu_bubble_model is None:
                    logger.info("[Modular] [VRAM] Loading Ogkalu Stable Bubble fallback model...")
                    self._ogkalu_bubble_model = YOLO(str(bubble_path))
                fb_bubbles = []
                fb_bboxes = []
                fb_scores = []
                fb_clipped = []
                ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
                for y_off in y_offsets:
                    y_end = min(img_h, y_off + tile_h)
                    if not any((r.y + r.h) > y_off and r.y < y_end for r in unmatched_regs):
                        continue
                    tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, y_end))
                    fb_res = self._ogkalu_bubble_model(
                        tile, verbose=False, conf=max(0.42, bubble_conf + 0.14), imgsz=640, device=self.device, half=use_half
                    )
                    self._append_yolo_bubble_masks(
                        fb_res,
                        y_off,
                        img_w,
                        ref_h,
                        fb_bubbles,
                        fb_bboxes,
                        bubble_scores=fb_scores,
                        tile_h=tile_h,
                        img_h=img_h,
                        bubble_clipped=fb_clipped,
                    )
                if fb_bubbles:
                    from core.pipeline.inpainters import InpaintMixin

                    for r in unmatched_regs:
                        rx1, ry1, rx2, ry2 = r.bbox
                        fb_id, fb_pts = self._match_bubble_for_box(rx1, ry1, rx2, ry2, fb_bubbles)
                        if fb_id == -1 or fb_pts is None:
                            continue
                        if self._mask_ink_coverage(img_np, fb_pts, rx1, ry1, rx2, ry2) < 0.85:
                            continue
                        if InpaintMixin._is_fake_artwork_mask(img_np, fb_pts):
                            continue
                        # Avoid merging two distinct already-separated regions under one L-shaped fallback mask
                        fb_poly_f = np.asarray(fb_pts, dtype=np.float32).reshape(-1, 2)
                        encloses_other = any(
                            o is not r
                            and cv2.pointPolygonTest(fb_poly_f, (o.x + o.w * 0.5, o.y + o.h * 0.5), False) >= 0
                            for o in regions
                        )
                        if encloses_other:
                            continue
                        new_bid = len(all_bubbles)
                        all_bubbles.append(np.asarray(fb_pts))
                        bubble_scores.append(fb_scores[fb_id] if fb_id < len(fb_scores) else 0.75)
                        bubble_clipped.append(fb_clipped[fb_id] if fb_id < len(fb_clipped) else False)
                        r.bubble_id = new_bid
                        r.mask_pts = fb_pts
                        r.is_bubble_text = True
                        matched_bubble_ids.add(new_bid)
            except Exception as e:
                logger.debug(f"[Ogkalu Stable Dual] YOLOv8 bubble fallback skipped: {e}")

        # Tag remaining unmatched (bubble_id == -1) regions that RT-DETR flagged as cid=0 (bubble >= 0.11)
        # and NOT confirmed text_free (cid=2 >= 0.70). Normal rtdetr_bubble (0.39) stays untouched.
        # SAM 2.1 Small runs ONCE in a continuous pass after ALL pages finish detection/OCR/SFX filtering.
        sam_cands = rt_sam_bubbles if rt_sam_bubbles else [(0.0, bc, bb) for bb, bc in rt_bubbles]
        if sam_cands:
            sam_cands.sort(key=lambda item: (not item[1], item[0]), reverse=True)
            for r in regions:
                if r.bubble_id != -1 or _is_confirmed_text_free(r):
                    continue
                rcx, rcy = r.x + r.w * 0.5, r.y + r.h * 0.5
                r_area = max(1, r.w * r.h)
                best_bb = None
                best_key = None
                for bsc, b_clipped, bb in sam_cands:
                    bw_c = max(1, bb[2] - bb[0])
                    bh_c = max(1, bb[3] - bb[1])
                    bb_area = bw_c * bh_c
                    if bb_area > max(6.0 * r_area, 0.25 * img_w * img_h):
                        continue
                    ix = max(0, min(r.x + r.w, bb[2]) - max(r.x, bb[0]))
                    iy = max(0, min(r.y + r.h, bb[3]) - max(r.y, bb[1]))
                    covers_center = bb[0] <= rcx <= bb[2] and bb[1] <= rcy <= bb[3]
                    if not (covers_center or (ix * iy) >= 0.55 * r_area):
                        continue
                    if any(
                        o is not r
                        and o.bubble_id != -1
                        and bb[0] <= (o.x + o.w * 0.5) <= bb[2]
                        and bb[1] <= (o.y + o.h * 0.5) <= bb[3]
                        for o in regions
                    ):
                        continue
                    cand_key = (bool(b_clipped), -float(bsc), bb_area)
                    if best_key is None or cand_key < best_key:
                        best_key = cand_key
                        # Union with region.bbox so a slightly short cid=0 box never clips off bottom/top text.
                        best_bb = (
                            int(min(bb[0], r.x)),
                            int(min(bb[1], r.y)),
                            int(max(bb[2], r.x + r.w)),
                            int(max(bb[3], r.y + r.h)),
                        )
                if best_bb is not None:
                    r.sam_prompt_box = best_bb

        self._last_bubble_masks = [m.astype(int).tolist() for m in all_bubbles]

        # Fallback for speech bubbles detected by bubble_model whose text was missed by text_model
        unmatched_indices = [j for j in range(len(all_bubbles)) if j not in matched_bubble_ids]
        if unmatched_indices:
            gray_img = np.array(img_rgb.convert("L"))
            min_fb_conf = max(0.32, bubble_conf + 0.12)
            for j in unmatched_indices:
                b_sc = bubble_scores[j] if j < len(bubble_scores) else 0.5
                if b_sc < min_fb_conf:
                    continue
                mask_pts = all_bubbles[j]
                pts = mask_pts.astype(int)
                bx1 = max(0, int(pts[:, 0].min()))
                by1 = max(0, int(pts[:, 1].min()))
                bx2 = min(img_w, int(pts[:, 0].max()))
                by2 = min(img_h, int(pts[:, 1].max()))
                bw, bh = bx2 - bx1, by2 - by1
                if bw < 30 or bh < 30 or (bw * bh) < 1400:
                    continue
                b_clipped = bool(bubble_clipped[j]) if j < len(bubble_clipped) else False
                overlap_frac = 0.18 if b_clipped else 0.35
                if any(
                    cv2.pointPolygonTest(
                        mask_pts.astype(np.float32),
                        (r.x + r.w * 0.5, r.y + r.h * 0.5),
                        False,
                    ) >= 0
                    or (
                        max(0, min(bx2, r.x + r.w) - max(bx1, r.x))
                        * max(0, min(by2, r.y + r.h) - max(by1, r.y))
                        > overlap_frac * max(1, min(bw * bh, r.w * r.h))
                    )
                    for r in regions
                ):
                    continue
                pad_x = max(2, min(8, int(bw * 0.05)))
                pad_y = max(2, min(8, int(bh * 0.05)))
                ix1, iy1 = min(bx2 - 4, bx1 + pad_x), min(by2 - 4, by1 + pad_y)
                ix2, iy2 = max(ix1 + 4, bx2 - pad_x), max(iy1 + 4, by2 - pad_y)
                # Erode polygon away from dark bubble/tail border so empty pointed tails or smooth shading don't trigger fallback OCR
                roi_poly = pts - np.array([bx1, by1], dtype=np.int32)
                pmask = np.zeros((bh, bw), dtype=np.uint8)
                cv2.fillPoly(pmask, [roi_poly], 255)
                er_px = (
                    max(2, min(5, int(min(bw, bh) * 0.12)))
                    if min(bw, bh) < 55
                    else max(3, min(8, int(min(bw, bh) * 0.16)))
                )
                er_mask = cv2.erode(pmask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (er_px * 2 + 1, er_px * 2 + 1)))
                interior_px = gray_img[by1:by2, bx1:bx2][er_mask > 0]
                if len(interior_px) < 16:
                    continue
                int_med = float(np.median(interior_px))
                min_fb_std = 8.5 if (int_med >= 235.0 and min(bw, bh) < 65) else 11.0
                if float(np.std(interior_px)) < min_fb_std:
                    continue
                ink_diff_thr = 30.0 if (int_med >= 235.0 and min(bw, bh) < 65) else 45.0
                ink_map = ((np.abs(gray_img[by1:by2, bx1:bx2].astype(np.float32) - int_med) > ink_diff_thr) & (er_mask > 0)).astype(np.uint8)
                ink_cnt = int(np.sum(ink_map))
                if ink_cnt < 18:
                    continue
                # Reject single large dark art blobs or sparkle/gradient shading inside unmatched bubbles
                n_fb, _lfb, st_fb, _ = cv2.connectedComponentsWithStats(ink_map, connectivity=8)
                fb_glyphs = sum(
                    1
                    for fi in range(1, n_fb)
                    if 8 <= int(st_fb[fi, cv2.CC_STAT_AREA]) <= max(200, int(0.30 * max(1, int(np.sum(er_mask > 0)))))
                )
                if fb_glyphs == 0:
                    continue
                # In Manhwa/Manga mode, require slightly stronger evidence (at least 2 distinct stroke components
                # or high contrast) for fallback bubbles that neither text detector saw.
                if thresh.get("content_mode") in ("manga", "manhwa") and fb_glyphs < 2 and float(np.std(interior_px)) < 20.0:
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
        strictness = thresh["sfx_strictness"]
        rec_text = float(rec.get("text", 0.25))
        rec_sfx = float(rec.get("onomatopoeia", 0.30))
        rec_bubble = float(rec.get("bubble", 0.50))
        text_thresh = min(user_conf, rec_text) if "detection_confidence" in self.cfg else rec_text
        if strictness <= 0.35:
            sfx_thresh = max(0.08, min(text_thresh, rec_sfx * (0.35 + 1.85 * strictness)))
        else:
            sfx_thresh = max(text_thresh, rec_sfx + (strictness - 0.55) * 0.45)
        bubble_thresh = min(rec_bubble, max(0.20, user_conf + 0.15)) if user_conf < 0.35 else rec_bubble
        min_thresh = min(text_thresh, sfx_thresh, bubble_thresh)

        img_rgb = image if image.mode == "RGB" else image.convert("RGB")
        img_w, img_h = img_rgb.size
        ps = int(getattr(rf.model_config, "patch_size", 12))
        nw = int(getattr(rf.model_config, "num_windows", 2))
        block_size = max(24, ps * nw)
        default_koharu_res = 1440 if thresh.get("content_mode") == "manga" else 1152
        max_side_cap = min(
            int(getattr(rf.model, "resolution", 1920)),
            max(720, int(self.cfg.get("koharu_resolution", default_koharu_res))),
        )
        num_select = int(getattr(rf.model.args, "num_select", 160))

        # Tile very tall webtoon strips so width isn't downscaled below readable detail
        tile_h, y_offsets = self._compute_strip_tiles(img_w, img_h)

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

        raw_bubbles = []
        raw_texts = []
        raw_sfx = []
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
        norm_dtype = torch.float16 if is_cuda else torch.float32
        mean_t = getattr(self, "_koharu_mean", None)
        std_t = getattr(self, "_koharu_std", None)

        for y_off in y_offsets:
            y_end = min(img_h, y_off + tile_h)
            tile = img_rgb if (y_off == 0 and tile_h == img_h) else img_rgb.crop((0, y_off, img_w, y_end))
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
                bw, bh = float(box[2] - box[0]), float(box[3] - box[1])
                is_clipped = (y_off > 0 and box[1] <= y_off + 6) or (y_end < img_h and box[3] >= y_end - 6)
                if is_clipped and (bw < 20 or bh < 20):
                    continue
                mask_2d = masks[i] if masks is not None else None

                if cid == 2 and score >= bubble_thresh:
                    if bw > 0.96 * img_w and bh > 0.92 * ref_h:
                        continue
                    bpts = _mask2d_to_poly(mask_2d, box, tw_orig, th_orig, y_off)
                    raw_bubbles.append((score, is_clipped, mask_2d, bpts, box, tw_orig, th_orig, y_off))
                elif cid in (0, 1) and score >= (text_thresh if cid == 0 else sfx_thresh):
                    t_poly = _mask2d_to_poly(mask_2d, box, tw_orig, th_orig, y_off)
                    if t_poly is not None:
                        arr_p = np.asarray(t_poly)
                        bw_box = max(1.0, bw)
                        bh_box = max(1.0, bh)
                        if float(arr_p[:, 0].max() - arr_p[:, 0].min()) < 0.65 * bw_box or float(arr_p[:, 1].max() - arr_p[:, 1].min()) < 0.75 * bh_box:
                            t_poly = None
                    target_list = raw_texts if cid == 0 else raw_sfx
                    target_list.append((score, is_clipped, box, cid, t_poly))

        # Deduplicate across overlapping tiles, prioritizing unclipped detections first
        bubbles = []
        bubble_bboxes = []
        raw_bubbles.sort(key=lambda it: (not it[1], it[0]), reverse=True)
        for _sc, _cl, mask_2d, bpts, box, tw_o, th_o, y_o in raw_bubbles:
            if not any(_iou(box, eb) > 0.6 for eb in bubble_bboxes):
                bubbles.append((mask_2d, bpts, box, tw_o, th_o, y_o))
                bubble_bboxes.append(box)

        def _dedup_koharu_cands(cands):
            cands.sort(key=lambda it: (not it[1], it[0]), reverse=True)
            out_list = []
            for score, is_cl, box, cid, t_poly in cands:
                b_area = max(1.0, float((box[2] - box[0]) * (box[3] - box[1])))
                is_dup = False
                for ebox, _es, _ec, _ep, e_cl in out_list:
                    inter = max(0.0, min(box[2], ebox[2]) - max(box[0], ebox[0])) * max(0.0, min(box[3], ebox[3]) - max(box[1], ebox[1]))
                    e_area = max(1.0, float((ebox[2] - ebox[0]) * (ebox[3] - ebox[1])))
                    if _iou(box, ebox) > 0.6 or ((is_cl or e_cl) and inter > 0.65 * min(b_area, e_area)):
                        is_dup = True
                        break
                if not is_dup:
                    out_list.append((box, score, cid, t_poly, is_cl))
            return [(b, s, c, p) for b, s, c, p, _ in out_list]

        text_candidates = _dedup_koharu_cands(raw_texts)
        sfx_candidates = _dedup_koharu_cands(raw_sfx)

        self._last_bubble_masks = [bpts for _, bpts, _, _, _, _ in bubbles if bpts is not None]

        kept = list(text_candidates)
        for sbox, sscore, scid, spoly in sfx_candidates:
            overlapped = False
            for idx_k, (tbox, tscore, tcid, tpoly) in enumerate(kept):
                if _iou(sbox, tbox) > 0.6:
                    overlapped = True
                    # If Koharu is much more confident this is onomatopoeia than plain text,
                    # preserve the SFX class tag so sfx_strictness can honor it.
                    if tcid == 0 and sscore > tscore + 0.10:
                        kept[idx_k] = (tbox, sscore, 1, tpoly or spoly)
                    break
            if not overlapped:
                kept.append((sbox, sscore, scid, spoly))

        img_np_k = np.asarray(img_rgb)
        regions = []
        for box, score, cid, t_poly in kept:
            x1 = max(0, int(round(box[0])))
            y1 = max(0, int(round(box[1])))
            x2 = min(img_w, int(round(box[2])))
            y2 = min(img_h, int(round(box[3])))
            if x2 <= x1 or y2 <= y1:
                continue
            if self._is_blank_region_np(img_np_k, x1, y1, x2, y2):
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

            if cid == 1 and bubble_id == -1 and strictness >= 0.70:
                continue
            if bubble_id == -1 and self._is_noise_or_speedline_box(
                img_np_k, x1, y1, x2, y2, score, is_bubble_text=False
            ):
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
                    is_bubble_text=(bubble_id != -1),
                    is_sfx=(cid == 1 and bubble_id == -1),
                )
            )

        # In Manga Mode, cross-assist with Ogkalu RT-DETR (if local detector.onnx exists)
        # to rescue missed horizontal captions, faint/edge bubbles, and tight bubble contours.
        if thresh.get("content_mode") == "manga":
            rt_sess = self._get_rtdetr_session(auto_download=False)
            if rt_sess is not None:
                try:
                    rt_bubbles, rt_texts = self._collect_rtdetr_candidates(
                        rt_sess,
                        img_np_k,
                        tile_h,
                        y_offsets,
                        img_w,
                        img_h,
                        thresh["rtdetr_bubble"],
                        max(0.28, thresh["rtdetr_text_bubble"]),
                        max(0.42, thresh["rtdetr_text_free"]),
                        include_clipped=True,
                    )
                    all_b_polys = [np.asarray(p) for p in self._last_bubble_masks if p is not None and len(p) >= 3]
                    for r_score, r_cid, (rx1, ry1, rx2, ry2), r_clipped in rt_texts:
                        if self._is_blank_region_np(img_np_k, rx1, ry1, rx2, ry2):
                            continue
                        r_area = max(1, (rx2 - rx1) * (ry2 - ry1))
                        rw_r, rh_r = max(1, rx2 - rx1), max(1, ry2 - ry1)
                        overlaps = False
                        for reg in regions:
                            ix1, iy1 = max(rx1, reg.x), max(ry1, reg.y)
                            ix2, iy2 = min(rx2, reg.x + reg.w), min(ry2, reg.y + reg.h)
                            inter_r = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                            min_wr = max(1, min(rw_r, max(1, reg.w)))
                            min_hr = max(1, min(rh_r, max(1, reg.h)))
                            clipped_ov = r_clipped and inter_r > 0 and (
                                inter_r > 0.20 * min(r_area, max(1, reg.w * reg.h))
                                or ((iy2 - iy1) >= 0.45 * min_hr and (ix2 - ix1) >= 0.45 * min_wr)
                            )
                            if (
                                self._box_iou((rx1, ry1, rx2, ry2), reg.bbox) > 0.18
                                or inter_r > 0.35 * min(r_area, max(1, reg.w * reg.h))
                                or clipped_ov
                            ):
                                overlaps = True
                                break
                        if overlaps:
                            continue
                        # Only rescue high-confidence free text OR text clearly inside a speech bubble
                        bid_r, mpts_r = self._match_bubble_for_box(
                            rx1, ry1, rx2, ry2, all_b_polys, img_np=img_np_k
                        )
                        if bid_r == -1 and r_cid == 1:
                            rcx, rcy = (rx1 + rx2) * 0.5, (ry1 + ry2) * 0.5
                            for bb, _ in sorted(rt_bubbles, key=lambda it: (it[0][2] - it[0][0]) * (it[0][3] - it[0][1])):
                                if bb[0] <= rcx <= bb[2] and bb[1] <= rcy <= bb[3]:
                                    poly = self._extract_rtdetr_bubble_poly(img_np_k, *bb, text_box=(rx1, ry1, rx2, ry2))
                                    if poly is not None and self._mask_covers_box(poly, rx1, ry1, rx2, ry2):
                                        all_b_polys.append(poly)
                                        self._last_bubble_masks.append(poly.astype(int).tolist())
                                        bid_r = len(self._last_bubble_masks) - 1
                                        mpts_r = poly.astype(int).tolist()
                                        break
                        if bid_r == -1:
                            if strictness >= 0.70 and r_cid == 2:
                                continue
                            if r_score < max(0.55, thresh["rtdetr_text_free"]) or self._is_noise_or_speedline_box(
                                img_np_k, rx1, ry1, rx2, ry2, r_score, is_bubble_text=False
                            ):
                                continue
                        regions.append(
                            BubbleRegion(
                                x=rx1,
                                y=ry1,
                                w=rx2 - rx1,
                                h=ry2 - ry1,
                                source_text="",
                                bubble_id=bid_r,
                                mask_pts=mpts_r,
                                is_bubble_text=(bid_r != -1 and r_cid == 1),
                                is_sfx=(bid_r == -1 and r_cid == 2),
                            )
                        )
                except Exception as e:
                    logger.debug("[Koharu Layout] Manga RT-DETR cross-assist skipped: %s", e)

        if str(self.cfg.get("bubble_segmenter", "default") or "default").strip().lower() == "yolo11m_seg":
            self._apply_yolo11_bubble_upgrade(image, regions, bubble_thresh)

        return regions

    def _run_mit_detect(
        self, image_path: str, image: Image.Image, force_det=None, skip_merge: bool = False
    ) -> List[BubbleRegion]:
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
            thresh = self._resolve_detection_thresholds(0.25)
            det_key = force_det if force_det else self._mit_cfg.get("detector", "default")
            ocr_key = self._mit_cfg.get("ocr", "48px")
            try:
                cfg.detector.detector = MITDetector(det_key)
            except (ValueError, KeyError):
                cfg.detector.detector = MITDetector.default
            cfg.detector.text_threshold = thresh["ctd_text_thresh"]
            cfg.detector.box_threshold = thresh["ctd_box_thresh"]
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

            if not skip_merge:
                regions = self._merge_nearby_regions(regions, image=image)
            logger.debug("Detected %d text regions via MIT (skip_merge=%s).", len(regions), skip_merge)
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
            is_short_horiz = w >= max(18, int(h * 0.65)) and h <= max(75, int(img_h * 0.065))
            is_bullet = (w <= 42 and h <= 42)
            if not is_horiz and not is_short_horiz and not is_bullet:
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
            if (x2 - x1) >= max(20, int((y2 - y1) * 0.65)):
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
                para_cx = (p_x1 + p_x2) * 0.5
                row_cx = (row[0] + row[2]) * 0.5
                is_centered_tail = (
                    cur_w < (p_x2 - p_x1) * 0.85
                    and abs(row_cx - para_cx) <= 1.2 * med_lh
                    and row[0] >= p_x1 - 0.5 * med_lh
                    and row[2] <= p_x2 + 0.5 * med_lh
                )
                if not is_centered_tail:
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
            if in_prose_band and (pw >= max(int(0.08 * img_w), int((py2 - py1) * 1.25)) or len(p) >= 2):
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
                    is_sfx=getattr(region, "is_sfx", False),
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
                    is_sfx=getattr(region, "is_sfx", False),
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
        is_block_detector = det_key in ("ogkalu_stable_dual", "koharu_layout", "ogkalu_rtdetr", "ogkalu_combine", "default")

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
            v_overlap = (top_r.y + top_r.h) - bot_r.y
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
            # When two same-column boxes already overlap heavily vertically, inter-character
            # spacing rows look uniform/blank; require a real horizontal border to block merging.
            if v_overlap > 24:
                return has_border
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
                # Connected/figure-8 bubble guard: if two distinct text blocks sit separated by a
                # dark outline or clear white/uniform pinch gutter, keep them separate so text never merges across bubbles.
                def _has_connected_bubble_divider(ra: BubbleRegion, rb: BubbleRegion) -> bool:
                    if gray_img is None:
                        return False
                    img_h_g, img_w_g = gray_img.shape[:2]
                    # Check vertical divider between left/right blocks
                    if max(ra.x, rb.x) >= min(ra.x + ra.w, rb.x + rb.w) - 4:
                        lr, rr = (ra, rb) if ra.x <= rb.x else (rb, ra)
                        oy1, oy2 = max(ra.y, rb.y), min(ra.y + ra.h, rb.y + rb.h)
                        gx1, gx2 = max(0, lr.x + lr.w - 4), min(img_w_g, rr.x + 4)
                        if oy2 - oy1 >= 18 and gx2 - gx1 >= 4:
                            band = gray_img[oy1:oy2, gx1:gx2]
                            if float(np.max(np.mean(band < 110, axis=0))) >= 0.58:
                                return True
                    # Check horizontal divider between top/bottom blocks
                    if max(ra.y, rb.y) >= min(ra.y + ra.h, rb.y + rb.h) - 4:
                        tr, br = (ra, rb) if ra.y <= rb.y else (rb, ra)
                        ox1, ox2 = max(ra.x, rb.x), min(ra.x + ra.w, rb.x + rb.w)
                        gy1, gy2 = max(0, tr.y + tr.h - 4), min(img_h_g, br.y + 4)
                        if ox2 - ox1 >= 18 and gy2 - gy1 >= 4:
                            band = gray_img[gy1:gy2, ox1:ox2]
                            if float(np.max(np.mean(band < 110, axis=1))) >= 0.58:
                                return True
                    return False

                if overlap_x > 0.5 * min_w and sym_v_gap < 15:
                    if pair_is_vertical and a.h >= 60 and b.h >= 60 and sym_v_gap >= -4 and _has_horiz_border_and_gutter(a, b):
                        return False
                    if sym_v_gap >= -2 and _has_connected_bubble_divider(a, b):
                        return False
                    return True
                if (not pair_is_vertical) and overlap_x > 0.5 * min_w and -6 <= sym_v_gap < 12:
                    if sym_v_gap >= -2 and _has_connected_bubble_divider(a, b):
                        return False
                    return True
                # Horizontal edge slivers only merge into wide prose bubbles (>= 240px wide),
                # never gluing adjacent exterior SFX (e.g. "WHISPE") onto normal narrow speech bubbles.
                max_w_pair = max(a.w, b.w)
                max_horiz_gap = min(42, max(28, int(min_h * 0.35)))
                if (not pair_is_vertical) and max_w_pair >= 240 and sym_h_gap <= max_horiz_gap and overlap_y >= 0.70 * min_h:
                    if _is_sfx_gap_fill(a) or _is_sfx_gap_fill(b):
                        return False
                    has_wide_horiz = max_w_pair >= max_h * 1.05
                    is_edge_sliver = (
                        min_w <= 180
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
                            h_gap <= min(40, max(28, int(min(r.h, p.h) * 0.30)))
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
                first_tmask = None
                if len(comp) == 1:
                    first_tmask = comp[0].text_mask_pts
                else:
                    # Only keep a fragment's text_mask_pts if it spans nearly the entire merged box
                    for r in comp:
                        tm = getattr(r, "text_mask_pts", None)
                        if tm is not None and len(tm) >= 3:
                            tm_arr = np.asarray(tm, dtype=np.int32).reshape(-1, 2)
                            if (
                                (int(tm_arr[:, 0].max()) - int(tm_arr[:, 0].min())) >= 0.85 * max(1, new_x2 - new_x1)
                                and (int(tm_arr[:, 1].max()) - int(tm_arr[:, 1].min())) >= 0.85 * max(1, new_y2 - new_y1)
                            ):
                                first_tmask = tm
                                break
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
                    is_sfx=(merged_bid == -1 and all(getattr(r, "is_sfx", False) for r in comp)),
                )
                if combined_gap_fill:
                    mreg._gap_fill_text = combined_gap_fill
                if all(getattr(r, "_bubble_fallback", False) for r in comp):
                    mreg._bubble_fallback = True
                merged.append(mreg)

        return self._deduplicate_contained_regions(merged)

    def _transfer_region_metadata(self, keep_reg: BubbleRegion, drop_reg: BubbleRegion) -> None:
        """Preserve bubble/text masks and OCR text on *keep_reg* when dropping an overlapping duplicate."""
        if keep_reg.bubble_id == -1 and drop_reg.bubble_id != -1:
            kx2, ky2 = keep_reg.x + keep_reg.w, keep_reg.y + keep_reg.h
            if drop_reg.mask_pts is None or self._mask_covers_box(
                drop_reg.mask_pts, keep_reg.x, keep_reg.y, kx2, ky2
            ):
                keep_reg.bubble_id = drop_reg.bubble_id
                if keep_reg.mask_pts is None:
                    keep_reg.mask_pts = drop_reg.mask_pts
        if keep_reg.text_mask_pts is None and drop_reg.text_mask_pts is not None:
            keep_reg.text_mask_pts = drop_reg.text_mask_pts
        if keep_reg.bubble_id != -1 and drop_reg.is_bubble_text:
            keep_reg.is_bubble_text = True
        if not (keep_reg.source_text or "").strip() and (drop_reg.source_text or "").strip():
            keep_reg.source_text = drop_reg.source_text
            if not (keep_reg.translated_text or "").strip() and (drop_reg.translated_text or "").strip():
                keep_reg.translated_text = drop_reg.translated_text
            keep_reg.confidence = max(float(keep_reg.confidence or 0.0), float(drop_reg.confidence or 0.0))

    def _deduplicate_contained_regions(self, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Remove smaller contained regions or overlapping partial-OCR duplicate slices."""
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
                if r_large.w * r_large.h < r_small.w * r_small.h:
                    continue
                if r_large.w * r_large.h == r_small.w * r_small.h and j < i:
                    continue

                text_dup = is_overlapping_text_duplicate(
                    r_small.bbox, r_small.source_text, r_large.bbox, r_large.source_text
                )
                if text_dup == "a":
                    self._transfer_region_metadata(r_large, r_small)
                    remove_indices.add(i)
                    break
                if text_dup == "b":
                    self._transfer_region_metadata(r_small, r_large)
                    remove_indices.add(j)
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
                    self._transfer_region_metadata(r_large, r_small)
                    remove_indices.add(i)
                    break

        keep = [r for idx, r in enumerate(sorted_regions) if idx not in remove_indices]
        return sorted(keep, key=lambda r: (r.y, r.x))

    def _apply_sfx_strictness_filter(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Filter out 1-character bubble-tail/artifact text and strictness-scaled free-floating SFX."""
        import re

        from core.ocr_postprocessor import (
            _is_lexical_jp_dialogue,
            is_garbage_ocr_text,
            is_sfx_or_non_meaningful_floating,
        )

        try:
            strictness = max(0.0, min(0.95, float(self.cfg.get("sfx_strictness", 0.55))))
        except (TypeError, ValueError):
            strictness = 0.55
        if self._get_content_mode() in ("manga", "manhwa") and strictness > 0.35:
            strictness = max(strictness, 0.80)

        img_w, img_h = image.size
        ref_h = min(img_h, max(img_w, int(img_w * 1.5)))
        ref_area = max(1, img_w * ref_h)

        # Strictness scales short-SFX cutoff, confidence floor, min dimensions, and area limit
        min_side = 10 if strictness <= 0.25 else (14 if strictness <= 0.70 else 18)
        min_area = 250 if strictness <= 0.25 else (450 if strictness <= 0.70 else 750)
        min_conf_short = 0.30 + (0.35 * strictness)
        short_len_cutoff = 1 if strictness <= 0.25 else (2 if strictness <= 0.45 else 3)
        max_area_ratio = max(0.015, 0.095 - (0.075 * strictness))
        max_sfx_len = 10 if strictness <= 0.50 else (14 if strictness <= 0.75 else 18)
        ignore_dots = bool(self.cfg.get("ignore_floating_dots", True))

        filtered = []
        dropped = 0
        img_gray_sfx = None
        img_rgb_sfx = None
        from core.pipeline.inpainters import InpaintMixin

        for r in regions:
            raw_txt = r.source_text.strip() if r.source_text else ""
            compact_txt = re.sub(r"\s+", "", raw_txt)
            r_conf = float(getattr(r, "confidence", 1.0) or 0.0)
            if (r.bubble_id == -1 and len(compact_txt) <= 1) or is_garbage_ocr_text(raw_txt, conf=r_conf, in_bubble=(r.bubble_id != -1)):
                print(f"[SFX Filter] Dropping noise/1-char text: '{raw_txt}' (bid={r.bubble_id}), bbox=({r.x},{r.y},{r.w}x{r.h})")
                dropped += 1
                continue

            is_pure_dots = bool(re.fullmatch(r"[\.\…\·\•]+", compact_txt))
            if ignore_dots and is_pure_dots and (r.mask_pts is None or min(r.w, r.h) < 20):
                print(f"[SFX Filter] Dropping unmasked/sliver dot hallucination: '{raw_txt}' (bid={r.bubble_id}), bbox=({r.x},{r.y},{r.w}x{r.h})")
                dropped += 1
                continue

            # Drop bubble-fallback regions (neither text model saw text) whose OCR is only dots/dashes
            # unless the crop is a clean light speech bubble containing actual small dot ellipses.
            if getattr(r, "_bubble_fallback", False) and re.fullmatch(r"[\.\…\·\•\-\—\–\ー]+", compact_txt):
                import cv2

                if img_gray_sfx is None:
                    img_gray_sfx = np.array(image.convert("L"))
                gx1, gy1 = max(0, r.x), max(0, r.y)
                gx2, gy2 = min(img_w, r.x + r.w), min(img_h, r.y + r.h)
                keep_real_dots = False
                if gx2 - gx1 >= 8 and gy2 - gy1 >= 8:
                    g_crop = img_gray_sfx[gy1:gy2, gx1:gx2]
                    med_g = float(np.median(g_crop))
                    if med_g >= 185.0:
                        dots_bin = (g_crop < med_g - 45.0).astype(np.uint8)
                        n_dc, _lbl_dc, st_dc, _ = cv2.connectedComponentsWithStats(dots_bin, connectivity=8)
                        small_dots = sum(
                            1 for di in range(1, n_dc) if 4 <= int(st_dc[di, cv2.CC_STAT_AREA]) <= 140
                        )
                        big_blobs = sum(
                            1 for di in range(1, n_dc) if int(st_dc[di, cv2.CC_STAT_AREA]) > 250
                        )
                        if small_dots >= 2 and big_blobs == 0:
                            keep_real_dots = True
                if not keep_real_dots:
                    print(
                        f"[SFX Filter] Dropping non-text bubble-fallback hallucination: '{raw_txt}' "
                        f"(bid={r.bubble_id}), bbox=({r.x},{r.y},{r.w}x{r.h})"
                    )
                    dropped += 1
                    continue

            # Drop cartoon/artwork outline doodles where OCR hallucinates 2-3 non-word ASCII letters
            # (e.g. "SL", "RI" from a black-outlined figure on gray background with no interior text glyphs).
            is_short_ascii_halluc = compact_txt.isascii() and compact_txt.isalpha() and (
                (
                    len(compact_txt) == 2
                    and compact_txt.upper()
                    not in {
                        "SI", "NO", "YA", "YO", "TU", "EL", "LA", "LO", "LE", "DE", "EN", "ES", "ME", "TE", "SE",
                        "MI", "SU", "UN", "AL", "VA", "OH", "AH", "EH", "AY", "UH", "OK", "HA", "JA", "HI", "HE",
                        "SO", "GO", "WE", "MY", "IT", "IS", "IN", "ON", "AT", "TO", "OF", "OR", "BY", "UP", "DO",
                        "BE", "AS", "IF", "AN", "AM", "US", "KO", "GG", "OP", "HP", "MP", "XP", "LV", "VS", "EX",
                        "HM", "MM", "HO", "HU", "YE",
                    }
                )
                or (len(compact_txt) == 3 and len(set(compact_txt.upper())) <= 2)
            )
            if r.bubble_id == -1 and is_short_ascii_halluc:
                import cv2

                if img_gray_sfx is None:
                    img_gray_sfx = np.array(image.convert("L"))
                gx1, gy1 = max(0, r.x), max(0, r.y)
                gx2, gy2 = min(img_w, r.x + r.w), min(img_h, r.y + r.h)
                gw_b, gh_b = gx2 - gx1, gy2 - gy1
                if gw_b >= 16 and gh_b >= 16:
                    g_crop = img_gray_sfx[gy1:gy2, gx1:gx2]
                    med_g = float(np.median(g_crop))
                    fg_bin = (
                        (g_crop > max(145.0, med_g + 35.0)).astype(np.uint8)
                        if med_g < 120.0
                        else (g_crop < min(120.0, med_g - 35.0)).astype(np.uint8)
                    )
                    n_fc, _lbl_fc, st_fc, _ = cv2.connectedComponentsWithStats(fg_bin, connectivity=8)
                    spanning_cnt = 0
                    interior_cnt = 0
                    for fi in range(1, n_fc):
                        fx, fy, fw, fh, fa = [int(v) for v in st_fc[fi]]
                        if fa < 10:
                            continue
                        touches = int(fx <= 1) + int(fy <= 1) + int(fx + fw >= gw_b - 1) + int(fy + fh >= gh_b - 1)
                        is_span = (
                            (fw >= gw_b * 0.72 and fh >= gh_b * 0.55)
                            or (fh >= gh_b * 0.72 and fw >= gw_b * 0.55)
                            or (touches >= 2 and fa > 0.04 * gw_b * gh_b and fw >= gw_b * 0.55 and fh >= gh_b * 0.55)
                        )
                        if is_span:
                            spanning_cnt += 1
                        elif fw < gw_b * 0.65 and fh < gh_b * 0.85:
                            interior_cnt += 1
                    if spanning_cnt >= 1 and interior_cnt <= 1:
                        print(
                            f"[SFX Filter] Dropping non-text outline/doodle hallucination: '{raw_txt}' "
                            f"(span={spanning_cnt}, interior={interior_cnt}, bid={r.bubble_id}), bbox=({r.x},{r.y},{r.w}x{r.h})"
                        )
                        dropped += 1
                        continue

            text_len = len(compact_txt)
            region_area = r.w * r.h
            if (
                r.bubble_id == -1
                and region_area > ref_area * 0.18
                and text_len <= 3
                and not any(ch in compact_txt for ch in "!！?？")
            ):
                print(
                    f"[SFX Filter] Dropping giant low-text SFX/artwork region: '{raw_txt}' "
                    f"area={region_area}px ({region_area*100/ref_area:.1f}% of ref_area)"
                )
                dropped += 1
                continue

            if region_area >= ref_area * 0.06:
                if img_gray_sfx is None:
                    img_gray_sfx = np.array(image.convert("L"))
                if self._is_incomplete_giant_display_text(img_gray_sfx, r, raw_txt, compact_txt, ref_area):
                    print(
                        f"[SFX Filter] Dropping incomplete/truncated giant display text: '{raw_txt[:40]}' "
                        f"area={region_area}px ({region_area*100/ref_area:.1f}% of ref_area), bbox=({r.x},{r.y},{r.w}x{r.h})"
                    )
                    dropped += 1
                    continue

            if r.bubble_id != -1:
                if r.mask_pts is not None and InpaintMixin._is_jagged_mask(r.mask_pts):
                    if img_rgb_sfx is None:
                        img_rgb_sfx = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
                    if InpaintMixin._is_fake_artwork_mask(img_rgb_sfx, r.mask_pts):
                        r.bubble_id = -1
                        r.mask_pts = None
                        r.is_bubble_text = False
                if r.bubble_id != -1:
                    # Drop short non-Kanji SFX/moans wrapped in jagged, heavy-ink brush splashes
                    # (e.g. open-burst んご..., ぱぉ, バ, ぎっ, ドッ, ボゴッ) where YOLO11m-seg emitted a mask.
                    if (
                        strictness >= 0.70
                        and r.mask_pts is not None
                        and len(r.mask_pts) >= 3
                        and len(compact_txt) <= 5
                        and not any("\u4e00" <= ch <= "\u9fff" for ch in compact_txt)
                        and not any(ch in compact_txt for ch in "，。；;：:")
                        and is_sfx_or_non_meaningful_floating(raw_txt, conf=r_conf)
                    ):
                        import cv2

                        pts_s = np.asarray(r.mask_pts, dtype=np.int32).reshape(-1, 2)
                        area_s = float(cv2.contourArea(pts_s))
                        perim_s = float(cv2.arcLength(pts_s, True))
                        circ_s = (4.0 * float(np.pi) * area_s) / (perim_s * perim_s) if perim_s > 0.0 else 1.0
                        if circ_s < 0.52:
                            if img_gray_sfx is None:
                                img_gray_sfx = np.array(image.convert("L"))
                            sx1 = max(0, int(pts_s[:, 0].min()))
                            sy1 = max(0, int(pts_s[:, 1].min()))
                            sx2 = min(img_w, int(pts_s[:, 0].max()) + 1)
                            sy2 = min(img_h, int(pts_s[:, 1].max()) + 1)
                            if sx2 > sx1 and sy2 > sy1:
                                pm_s = np.zeros((sy2 - sy1, sx2 - sx1), dtype=np.uint8)
                                cv2.fillPoly(pm_s, [pts_s - np.array([sx1, sy1], dtype=np.int32)], 255)
                                er_s = cv2.erode(pm_s, np.ones((7, 7), np.uint8))
                                if not np.any(er_s > 0):
                                    er_s = pm_s
                                ipx_s = img_gray_sfx[sy1:sy2, sx1:sx2][er_s > 0]
                                dk_s = float(np.mean(ipx_s < 100)) if ipx_s.size > 0 else 0.0
                                if (circ_s < 0.52 and dk_s >= 0.22) or (circ_s < 0.35 and dk_s >= 0.16):
                                    print(
                                        f"[SFX Filter] Dropping jagged brush-SFX burst: '{raw_txt}' "
                                        f"(circ={circ_s:.2f}, dark={dk_s:.2f}, strictness={strictness:.2f}), "
                                        f"bbox=({r.x},{r.y},{r.w}x{r.h})"
                                    )
                                    dropped += 1
                                    continue
                    filtered.append(r)
                    continue

            # Drop free-floating comic scan-site watermarks / domain tags (never dialogue/SFX)
            if re.search(
                r"(?:baozimh\.com|包子[漫漫画]+|kuaikanmanhua|colamanga\.com|manhuagui\.com|bilibilicomics)",
                compact_txt,
                re.IGNORECASE,
            ):
                print(f"[SFX Filter] Dropping free-floating site watermark: '{raw_txt}', bbox=({r.x},{r.y},{r.w}x{r.h})")
                dropped += 1
                continue

            if getattr(r, "is_sfx", False) and strictness >= 0.70:
                print(
                    f"[SFX Filter] Dropping detector-tagged floating SFX: '{raw_txt}' "
                    f"(strictness={strictness:.2f}), bbox=({r.x},{r.y},{r.w}x{r.h})"
                )
                dropped += 1
                continue

            eff_txt = re.sub(r"([^\W_\.\…\-\—\~\〜!！?？]{1,4})\1{2,}", r"\1", compact_txt)
            eff_len = max(1, len(eff_txt))
            area_per_char = region_area / eff_len
            cjk_chars = [ch for ch in compact_txt if "\u4e00" <= ch <= "\u9fff"]
            cjk_count = len(cjk_chars)
            is_cjk_title_banner = (
                cjk_count >= 5
                and len(set(cjk_chars)) >= 4
                and r.w >= r.h * 2.5
                and r.h <= max(240, int(img_w * 0.22))
                and region_area <= ref_area * 0.14
                and (r_conf == 0.0 or r_conf >= 0.65)
            )
            is_narrow_vertical_col = (r.h >= r.w * 1.6) and (r.w < max(200, int(img_w * 0.22)))
            has_prose_punct = any(ch in compact_txt for ch in "，。,.；;：:")
            # Distinct CJK dialogue vs SFX/watermark classification:
            # In Chinese/Japanese/Korean, even 3-6 distinct chars (or a vertical sentence with >= 6 unique chars,
            # including Japanese Kanji+Hiragana sentences like 'こんなこと親子じゃないと') is real dialogue — NOT SFX!
            unique_cjk = len(set(cjk_chars))
            jp_hira_chars = [ch for ch in compact_txt if "\u3040" <= ch <= "\u309f"]
            jp_kata_chars = [ch for ch in compact_txt if "\u30a0" <= ch <= "\u30ff" and ch != "・"]
            jp_kana_seq = "".join(ch for ch in compact_txt if ("\u3040" <= ch <= "\u309f" or ("\u30a0" <= ch <= "\u30ff" and ch != "・")))
            jp_prose_chars = cjk_chars + jp_hira_chars
            unique_jp_prose = len(set(jp_prose_chars))
            has_mixed_kana_repeat = bool(
                re.search(r"(.{2,3})\1", jp_kana_seq) or re.search(r"(.)\1{2,}", jp_kana_seq)
            )
            has_dialogue_mark = any(ch in compact_txt for ch in "，。,.；;：:！？!?…♡♥")
            has_hangul_dialogue = any("\uac00" <= ch <= "\ud7af" for ch in compact_txt) and len(set(compact_txt)) >= 3
            is_repeated_sfx = bool(
                re.fullmatch(r"(.{1,3})\1+[ッっーァィゥェォぁぃぅぇぉ♡♥!！?？…\.]*", compact_txt)
            )
            is_real_cjk_dialogue = (not is_repeated_sfx) and (
                (unique_cjk >= 6 and (is_narrow_vertical_col or has_dialogue_mark or region_area <= ref_area * 0.08))
                or (cjk_count >= 3 and unique_cjk >= 3 and has_dialogue_mark and not re.search(r"([^\W_\.\…\-\—\~\〜!！?？]{1,2})\1{2,}", compact_txt))
                or (cjk_count >= 2 and unique_cjk >= 2 and is_narrow_vertical_col and area_per_char <= 8500 and region_area <= ref_area * 0.06)
                or (unique_cjk >= 8 and region_area <= ref_area * 0.08 and area_per_char <= 9500)
                or (cjk_count >= 1 and len(jp_hira_chars) >= 4 and unique_jp_prose >= 6 and len(jp_prose_chars) >= 7 and (region_area <= ref_area * 0.09 or area_per_char <= 2500))
                or (len(jp_hira_chars) >= 3 and len(jp_kata_chars) >= 2 and len(jp_kana_seq) >= 7 and len(set(jp_kana_seq)) >= 6 and not has_mixed_kana_repeat and (region_area <= ref_area * 0.09 or area_per_char <= 2500))
                or (has_hangul_dialogue and len(compact_txt) >= 5 and area_per_char <= 9500 and region_area <= ref_area * 0.08)
            )
            is_giant_sparse_art = (
                not is_narrow_vertical_col
                and not is_cjk_title_banner
                and not has_prose_punct
                and not is_real_cjk_dialogue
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
            if strictness >= 0.35 and not is_cjk_title_banner and not is_real_cjk_dialogue and is_sfx_or_non_meaningful_floating(raw_txt, conf=r_conf):
                print(
                    f"[SFX Filter] Dropping outside-bubble SFX/non-meaningful text: '{raw_txt}' "
                    f"(strictness={strictness:.2f}), bbox=({r.x},{r.y},{r.w}x{r.h})"
                )
                dropped += 1
                continue
            if (
                min(r.w, r.h) < min_side
                or (region_area < min_area and text_len <= 3)
                or (r_conf > 0.0 and r_conf < min_conf_short and text_len <= 8 and not is_real_cjk_dialogue)
            ):
                print(
                    f"[SFX Filter] Dropping tiny/low-conf free-floating text: '{raw_txt}' "
                    f"(conf={r_conf:.2f}<{min_conf_short:.2f}), bbox=({r.x},{r.y},{r.w}x{r.h})"
                )
                dropped += 1
                continue

            has_label_colon = bool(re.search(r"[^\s:：][:：][^\s:：]", raw_txt))
            is_compact_cjk_phrase = (cjk_count >= 4 or has_label_colon) and area_per_char < 1500 and region_area <= ref_area * 0.03
            is_jp_lex_col = (
                is_narrow_vertical_col
                and region_area <= ref_area * 0.06
                and not is_repeated_sfx
                and cjk_count == 0
                and _is_lexical_jp_dialogue(compact_txt)
            )
            if (
                strictness >= 0.75
                and text_len <= short_len_cutoff
                and not is_compact_cjk_phrase
                and not is_real_cjk_dialogue
                and not is_jp_lex_col
            ):
                print(
                    f"[SFX Filter] Dropping short outside-bubble text: '{r.source_text}' "
                    f"({text_len}<=cutoff {short_len_cutoff}), bbox=({r.x},{r.y},{r.w}x{r.h})"
                )
                dropped += 1
                continue

            if (
                region_area > ref_area * max_area_ratio
                and eff_len <= max_sfx_len
                and area_per_char >= 2500
                and not is_cjk_title_banner
                and not is_real_cjk_dialogue
                and not is_jp_lex_col
            ):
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

    @staticmethod
    def _is_incomplete_giant_display_text(
        img_gray: np.ndarray, r: BubbleRegion, raw_txt: str, compact_txt: str, ref_area: int
    ) -> bool:
        """
        Return True when a giant detection (>= 6% of page) is truncated cover/display lettering
        whose bbox slices across large glyphs or fragments OCR with '...' gaps, rather than a
        complete speech bubble or narration box.
        """
        import re
        import cv2

        ih, iw = img_gray.shape[:2]
        eff_ref_area = float(max(1, ref_area))
        # On 2-page spreads (e.g. 1280x960, aspect 1.18..1.75), a single page is half-width;
        # normalize cover-letter footprint against a single page so spread doubles aren't halved.
        if 1.18 <= (iw / float(max(1, ih))) <= 1.75:
            eff_ref_area *= 0.5
        non_punct = re.sub(r"[\s\.\…\·\•\-\—\–\~\〜!！?？\+\(\)\[\]「」『』]+", "", compact_txt)
        eff_chars = max(1, len(non_punct))
        region_area = max(1, int(r.w) * int(r.h))
        if min(int(r.w), int(r.h)) < 70 or region_area < eff_ref_area * 0.095:
            return False
        char_area_frac = (region_area / eff_ref_area) / float(eff_chars)
        if char_area_frac < 0.0070:
            return False

        has_ellipsis_frag = (
            raw_txt.count("...") >= 2
            or raw_txt.count("…") >= 2
            or bool(re.search(r"(?:\.{2,}|…)\s+\S+", raw_txt))
        )
        x1, y1 = max(1, int(r.x)), max(1, int(r.y))
        x2, y2 = min(iw - 2, int(r.x + r.w)), min(ih - 2, int(r.y + r.h))
        edge_cut_max = 0.0
        edge_win_max = 0.0
        if x2 > x1 and y2 > y1:
            pad_e = 6
            px1, py1 = max(0, x1 - pad_e), max(0, y1 - pad_e)
            px2, py2 = min(iw, x2 + pad_e + 1), min(ih, y2 + pad_e + 1)
            sub = img_gray[py1:py2, px1:px2]
            gx = cv2.Sobel(sub, cv2.CV_32F, 1, 0, ksize=3)
            gy = cv2.Sobel(sub, cv2.CV_32F, 0, 1, ksize=3)
            mag = np.hypot(gx, gy)
            lx1, ly1 = x1 - px1, y1 - py1
            lx2, ly2 = x2 - px1, y2 - py1
            for line in (
                mag[ly1, lx1:lx2],
                mag[ly2, lx1:lx2],
                mag[ly1:ly2, lx1],
                mag[ly1:ly2, lx2],
            ):
                if len(line) == 0:
                    continue
                hit = (line > 60.0).astype(np.int32)
                edge_cut_max = max(edge_cut_max, float(np.mean(hit)))
                win = max(24, len(line) // 3)
                if len(line) > win:
                    cs = np.concatenate(([0], np.cumsum(hit)))
                    edge_win_max = max(edge_win_max, float(np.max(cs[win:] - cs[:-win])) / float(win))
                else:
                    edge_win_max = max(edge_win_max, float(np.mean(hit)))

        return (
            (edge_cut_max >= 0.42)
            or (edge_win_max >= 0.55 and r.bubble_id == -1)
            or (has_ellipsis_frag and char_area_frac >= 0.012)
        )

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
