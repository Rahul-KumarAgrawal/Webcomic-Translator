"""Text & speech-bubble detection engines and region post-processing filters."""

import logging
import re
from typing import List

import numpy as np
import torch
from PIL import Image

from core.model_paths import detection_path
from core.pipeline.types import BubbleRegion

logger = logging.getLogger("core.inpainter")


class DetectorMixin:
    """Detection engines and region merge/dedup/SFX filters for Inpainter."""

    def _run_ogkalu_combine_detect(self, image: Image.Image) -> List[BubbleRegion]:
        """Use the Ogkalu Combine ONNX detector (CTD engine)."""
        logger.info("[Modular] Using Ogkalu Combine ONNX detector...")
        return self._run_mit_detect("", image, force_det="ctd")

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

        text_dir = detection_path("ogkalu-text-stable")
        bubble_dir = detection_path("ogkalu-bubble-stable")

        text_path = next(text_dir.glob("*.pt"), None) if text_dir.exists() else None
        bubble_path = next(bubble_dir.glob("*.pt"), None) if bubble_dir.exists() else None

        if not text_path or not bubble_path:
            print("\n" + "!" * 60)
            print("⚠️  WARNING: Ogkalu Stable Dual models missing! Falling back to MIT Mayo...")
            print(f"Checked: {text_dir} and {bubble_dir}")
            print("Please run: .\\runtime\\python\\python.exe scripts/download_new_models.py")
            print("!" * 60 + "\n")
            return self._run_mit_detect("", image)

        conf = float(self.cfg.get("detection_confidence", 0.20))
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
                        tile, verbose=False, conf=0.25, imgsz=640, device=self.device, half=use_half
                    )
                except Exception as e:
                    logger.error(f"[Ogkalu Stable Dual] Bubble inference failed: {e}")
                    bubble_res = []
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
        RF-DETR Seg 2XL at 1920px predicting 4 classes:
          0=text, 1=onomatopoeia, 2=bubble, 3=panel (Japanese manga trained).
        """
        import json
        import cv2

        model_dir = detection_path("koharu-layout-highres")
        weights_path = model_dir / "model.safetensors"
        cfg_path = model_dir / "config.json"

        if not weights_path.exists():
            logger.warning("[Koharu Layout] model.safetensors missing at %s. Falling back to MIT.", weights_path)
            return self._run_mit_detect("", image)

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
            is_cuda = str(self.device).startswith("cuda")
            if is_cuda:
                torch.backends.cudnn.benchmark = True
                rf.model.model = rf.model.model.half()
            rf._has_warned_about_not_being_optimized_for_inference = True
            self._koharu_layout_model = rf
            self._koharu_layout_rec = layout_cfg.get("recommended_thresholds", {})

        rf = self._koharu_layout_model
        rec = getattr(self, "_koharu_layout_rec", {})
        user_conf = float(self.cfg.get("detection_confidence", 0.25))
        text_thresh = min(user_conf, float(rec.get("text", 0.25))) if "detection_confidence" in self.cfg else float(rec.get("text", 0.25))
        sfx_thresh = max(text_thresh, float(rec.get("onomatopoeia", 0.30)))
        bubble_thresh = float(rec.get("bubble", 0.50))
        min_thresh = min(text_thresh, sfx_thresh, bubble_thresh)

        img_rgb = image if image.mode == "RGB" else image.convert("RGB")
        img_w, img_h = img_rgb.size
        ps = int(getattr(rf.model_config, "patch_size", 12))
        nw = int(getattr(rf.model_config, "num_windows", 2))
        block_size = max(24, ps * nw)
        max_res = int(getattr(rf.model, "resolution", 1920))
        # Match native page resolution (clamped to [1152, max_res]) so ~1000px pages aren't
        # needlessly upscaled 2-3x to 1920x1920 while ultra-hi-res spreads keep full detail.
        target_res = min(max_res, max(1152, ((max(img_w, img_h) + block_size - 1) // block_size) * block_size))
        pred_shape = (target_res, target_res)

        if str(self.device).startswith("cuda"):
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                detections = rf.predict(img_rgb, threshold=min_thresh, shape=pred_shape, include_source_image=False)
        else:
            with torch.inference_mode():
                detections = rf.predict(img_rgb, threshold=min_thresh, shape=pred_shape, include_source_image=False)
        if detections is None or len(detections) == 0:
            return []

        xyxy = detections.xyxy
        confs = detections.confidence
        class_ids = detections.class_id
        masks = detections.mask

        def _mask2d_to_poly(mask_2d, box):
            if mask_2d is None:
                return None
            mh, mw = mask_2d.shape[:2]
            rx1 = max(0, int(box[0]) - 2)
            ry1 = max(0, int(box[1]) - 2)
            rx2 = min(mw, int(box[2]) + 3)
            ry2 = min(mh, int(box[3]) + 3)
            if rx2 <= rx1 or ry2 <= ry1:
                return None
            roi = mask_2d[ry1:ry2, rx1:rx2].astype(np.uint8)
            contours, _ = cv2.findContours(roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if not contours:
                return None
            largest = max(contours, key=cv2.contourArea)
            if len(largest) <= 2:
                return None
            pts = largest.reshape(-1, 2).astype(int)
            pts[:, 0] += rx1
            pts[:, 1] += ry1
            return pts.tolist()

        bubbles = []
        for i in range(len(xyxy)):
            if int(class_ids[i]) == 2 and float(confs[i]) >= bubble_thresh:
                mask_2d = masks[i] if masks is not None else None
                bubbles.append((mask_2d, _mask2d_to_poly(mask_2d, xyxy[i]), xyxy[i]))
        self._last_bubble_masks = [bpts for _, bpts, _ in bubbles if bpts is not None]

        text_candidates = []
        sfx_candidates = []
        for i in range(len(xyxy)):
            cid = int(class_ids[i])
            if cid not in (0, 1):
                continue
            score = float(confs[i])
            box = xyxy[i]
            if cid == 0 and score >= text_thresh:
                t_poly = _mask2d_to_poly(masks[i], box) if masks is not None else None
                if t_poly is not None:
                    arr = np.asarray(t_poly)
                    bw_box = max(1.0, float(box[2] - box[0]))
                    bh_box = max(1.0, float(box[3] - box[1]))
                    tw = float(arr[:, 0].max() - arr[:, 0].min())
                    th = float(arr[:, 1].max() - arr[:, 1].min())
                    if tw < 0.65 * bw_box or th < 0.75 * bh_box:
                        t_poly = None
                text_candidates.append((box, score, 0, t_poly))
            elif cid == 1 and score >= sfx_thresh:
                t_poly = _mask2d_to_poly(masks[i], box) if masks is not None else None
                if t_poly is not None:
                    arr = np.asarray(t_poly)
                    bw_box = max(1.0, float(box[2] - box[0]))
                    bh_box = max(1.0, float(box[3] - box[1]))
                    tw = float(arr[:, 0].max() - arr[:, 0].min())
                    th = float(arr[:, 1].max() - arr[:, 1].min())
                    if tw < 0.65 * bw_box or th < 0.75 * bh_box:
                        t_poly = None
                sfx_candidates.append((box, score, 1, t_poly))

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

        kept = list(text_candidates)
        for sbox, sscore, scid, spoly in sfx_candidates:
            if not any(_iou(sbox, tbox) > 0.6 for tbox, _, _, _ in kept):
                kept.append((sbox, sscore, scid, spoly))

        img_w, img_h = image.size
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
            for j, (bmask, bpts, bbox) in enumerate(bubbles):
                inside = False
                if bmask is not None and 0 <= cy < bmask.shape[0] and 0 <= cx < bmask.shape[1]:
                    inside = bool(bmask[cy, cx])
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

    def _split_tall_regions(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Split wide multi-paragraph blocks or tall split-panel/multi-bubble stacks across clean horizontal gaps."""
        result = []
        for region in regions:
            if region.h < 120 or region.w < 40:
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
                )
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

            gutter_runs = []
            in_g, gs = False, 0
            for x_i, is_g in enumerate(gutter_col):
                if is_g and not in_g:
                    gs, in_g = x_i, True
                elif not is_g and in_g:
                    if gs > 0 and (x_i - gs) >= min_gutter_w:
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

            # Validate that each resulting slice has multi-line text height (prevents splitting 1-line text at spaces)
            bounds = [0] + cand_xs + [region.w]
            valid_slices = []
            for j in range(len(bounds) - 1):
                sx = bounds[j]
                sw = bounds[j + 1] - sx
                if sw < 80:
                    continue
                sub_ink = ink[:, sx : sx + sw]
                row_has_ink = np.mean(sub_ink, axis=1) > 0.02
                # Count distinct horizontal ink bands (lines of text)
                bands = 0
                in_b = False
                for r_flag in row_has_ink:
                    if r_flag and not in_b:
                        bands += 1
                        in_b = True
                    elif not r_flag and in_b:
                        in_b = False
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
        is_block_detector = det_key in ("ogkalu_stable_dual", "koharu_layout", "default")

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
                    if not same_col:
                        return False
                    if pair_is_vertical and a.h >= 60 and b.h >= 60:
                        if sym_v_gap > 2 or _has_horiz_border_and_gutter(a, b):
                            return False
                        return True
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
                    bubble_id=bid,
                    mask_pts=first_mask,
                    text_mask_pts=first_tmask,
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
                        r_large.bubble_id = r_small.bubble_id
                        if r_large.mask_pts is None:
                            r_large.mask_pts = r_small.mask_pts
                    if r_large.text_mask_pts is None and r_small.text_mask_pts is not None:
                        r_large.text_mask_pts = r_small.text_mask_pts
                    remove_indices.add(i)
                    break

        keep = [r for idx, r in enumerate(sorted_regions) if idx not in remove_indices]
        return sorted(keep, key=lambda r: (r.y, r.x))

    def _apply_sfx_strictness_filter(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Filter out 1-character bubble-tail/artifact text and short/oversized free-floating SFX."""
        import re

        from core.ocr_postprocessor import is_garbage_ocr_text

        page_area = image.size[0] * image.size[1]
        max_area_ratio = 0.08 - (0.05 * float(self.cfg.get("sfx_strictness", 0.55)))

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

            if r.bubble_id != -1:
                filtered.append(r)
                continue

            text_len = len(raw_txt)
            region_area = r.w * r.h
            if min(r.w, r.h) < 14 or (region_area < 450 and text_len <= 3) or (r_conf > 0.0 and r_conf < 0.48 and text_len <= 8):
                print(f"[SFX Filter] Dropping tiny/low-conf free-floating text: '{raw_txt}' (conf={r_conf:.2f}), bbox=({r.x},{r.y},{r.w}x{r.h})")
                dropped += 1
                continue
            src_l = (self.cfg.get("source_lang_override") or self.cfg.get("source_lang") or "").lower()
            is_zh = any(k in src_l for k in ("zh", "ch", "zho"))
            is_horiz_heading = r.w >= r.h * 2.0 and text_len >= 4
            is_zh_horiz_label = is_zh and r.w >= r.h * 1.3 and text_len >= 2

            if text_len <= 4 and not is_horiz_heading and not is_zh_horiz_label:
                print(f"[SFX Filter] Dropping short/empty outside-bubble text: '{r.source_text}' ({text_len} chars), bbox=({r.x},{r.y},{r.w}x{r.h})")
                dropped += 1
                continue

            if region_area > page_area * max_area_ratio and text_len <= 13:
                print(f"[SFX Filter] Dropping oversized SFX: '{r.source_text[:30]}' area={region_area}px ({region_area*100/page_area:.1f}% of page)")
                dropped += 1
                continue

            filtered.append(r)

        if dropped > 0:
            print(f"[SFX Filter] Kept {len(filtered)} / {len(regions)} regions (dropped {dropped})")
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
