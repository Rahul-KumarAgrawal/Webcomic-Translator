"""Text & speech-bubble detection engines and region post-processing filters."""

import logging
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
        try:
            logger.info("[Modular] [VRAM] Loading Ogkalu Stable Text model (conf=%.2f)...", conf)
            text_model = YOLO(str(text_path))
            text_res = text_model(image, verbose=False, conf=conf)
        except Exception as e:
            print("\n" + "!" * 60)
            print(f"⚠️  WARNING: [Ogkalu Stable Dual] Text inference failed: {e}")
            print("Falling back to MIT...")
            print("!" * 60 + "\n")
            logger.error(f"[Ogkalu Stable Dual] Text inference failed: {e}")
            return self._run_mit_detect("", image)

        try:
            logger.info("[Modular] [VRAM] Loading Ogkalu Stable Bubble model...")
            bubble_model = YOLO(str(bubble_path))
            bubble_res = bubble_model(image, verbose=False, conf=0.25)
        except Exception as e:
            print("\n" + "!" * 60)
            print(f"⚠️  WARNING: [Ogkalu Stable Dual] Bubble inference failed: {e}")
            print("Running without bubbles...")
            print("!" * 60 + "\n")
            logger.error(f"[Ogkalu Stable Dual] Bubble inference failed: {e}")
            bubble_res = []

        regions = []
        if text_res:
            all_bubbles = []
            if bubble_res:
                for r in bubble_res:
                    if r.masks:
                        all_bubbles.extend(r.masks.xy)

            for r in text_res:
                if not r.boxes:
                    continue
                for box in r.boxes:
                    coords = box.xyxy[0].cpu().numpy().astype(int).tolist()
                    x1, y1, x2, y2 = coords
                    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

                    this_mask_pts = None
                    bubble_id = -1
                    for j, mask_pts in enumerate(all_bubbles):
                        if len(mask_pts) > 2:
                            if cv2.pointPolygonTest(mask_pts.astype(np.float32), (cx, cy), False) >= 0:
                                this_mask_pts = mask_pts.astype(int).tolist()
                                bubble_id = j
                                break

                    regions.append(
                        BubbleRegion(
                            x=x1,
                            y=y1,
                            w=x2 - x1,
                            h=y2 - y1,
                            source_text="",
                            bubble_id=bubble_id,
                            mask_pts=this_mask_pts,
                        )
                    )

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
            self._koharu_layout_model = rf
            self._koharu_layout_rec = layout_cfg.get("recommended_thresholds", {})

        rf = self._koharu_layout_model
        rec = getattr(self, "_koharu_layout_rec", {})
        user_conf = float(self.cfg.get("detection_confidence", 0.25))
        text_thresh = min(user_conf, float(rec.get("text", 0.25))) if "detection_confidence" in self.cfg else float(rec.get("text", 0.25))
        sfx_thresh = max(text_thresh, float(rec.get("onomatopoeia", 0.30)))
        bubble_thresh = float(rec.get("bubble", 0.50))
        min_thresh = min(text_thresh, sfx_thresh, bubble_thresh)

        detections = rf.predict(image.convert("RGB"), threshold=min_thresh)
        if detections is None or len(detections) == 0:
            return []

        xyxy = detections.xyxy
        confs = detections.confidence
        class_ids = detections.class_id
        masks = detections.mask

        bubbles = []
        for i in range(len(xyxy)):
            if int(class_ids[i]) == 2 and float(confs[i]) >= bubble_thresh:
                mask_pts = None
                mask_2d = masks[i] if masks is not None else None
                if mask_2d is not None:
                    contours, _ = cv2.findContours(mask_2d.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                    if contours:
                        largest = max(contours, key=cv2.contourArea)
                        if len(largest) > 2:
                            mask_pts = largest.reshape(-1, 2).astype(int).tolist()
                bubbles.append((mask_2d, mask_pts, xyxy[i]))

        text_candidates = []
        sfx_candidates = []
        for i in range(len(xyxy)):
            cid = int(class_ids[i])
            score = float(confs[i])
            box = xyxy[i]
            if cid == 0 and score >= text_thresh:
                text_candidates.append((box, score, 0))
            elif cid == 1 and score >= sfx_thresh:
                sfx_candidates.append((box, score, 1))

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
        for sbox, sscore, scid in sfx_candidates:
            if not any(_iou(sbox, tbox) > 0.6 for tbox, _, _ in kept):
                kept.append((sbox, sscore, scid))

        img_w, img_h = image.size
        regions = []
        for box, score, cid in kept:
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
            for j, (bmask, bpts, bbox) in enumerate(bubbles):
                inside = False
                if bmask is not None and 0 <= cy < bmask.shape[0] and 0 <= cx < bmask.shape[1]:
                    inside = bool(bmask[cy, cx])
                elif bbox[0] <= cx <= bbox[2] and bbox[1] <= cy <= bbox[3]:
                    inside = True
                if inside:
                    bubble_id = j
                    this_mask_pts = bpts
                    break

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

    def _split_tall_regions(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Split abnormally tall regions (h/w > 3.0) across horizontal whitespace gaps."""
        result = []
        for region in regions:
            aspect = region.h / max(region.w, 1)
            if aspect < 3.0:
                result.append(region)
                continue

            crop = image.crop((region.x, region.y, region.x + region.w, region.y + region.h))
            gray = np.array(crop.convert("L"))
            row_std = np.std(gray, axis=1)
            row_mean = np.mean(gray, axis=1)
            gap_mask = (row_std < 15) & (row_mean > 180)

            min_gap_height = max(8, int(region.h * 0.03))
            splits = []
            in_gap = False
            gap_start = 0

            for i, is_gap in enumerate(gap_mask):
                if is_gap and not in_gap:
                    gap_start = i
                    in_gap = True
                elif not is_gap and in_gap:
                    gap_len = i - gap_start
                    if gap_len >= min_gap_height:
                        splits.append(gap_start + gap_len // 2)
                    in_gap = False

            if not splits:
                result.append(region)
                continue

            logger.info("[Split] Tall region (%dx%d, aspect=%.1f) split into %d parts", region.w, region.h, aspect, len(splits) + 1)
            boundaries = [0] + splits + [region.h]
            for j in range(len(boundaries) - 1):
                sub_y = boundaries[j]
                sub_h = boundaries[j + 1] - sub_y
                if sub_h < 10:
                    continue
                result.append(
                    BubbleRegion(
                        x=region.x,
                        y=region.y + sub_y,
                        w=region.w,
                        h=sub_h,
                        source_text="",
                        bubble_id=region.bubble_id,
                    )
                )

        return result

    def _merge_nearby_regions(self, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Merge nearby text regions belonging to the same speech bubble."""
        if len(regions) <= 1:
            return regions

        src_lang = (self.cfg.get("source_lang_override") or "").lower()
        is_cjk = any(k in src_lang for k in ("jp", "japan", "ko", "kor", "zh", "ch")) or src_lang == ""
        avg_aspect = sum(r.h / max(r.w, 1) for r in regions) / len(regions)
        is_vertical = is_cjk and avg_aspect > 1.5

        if is_vertical:
            regions = sorted(regions, key=lambda r: (-r.x, r.y))
        else:
            regions = sorted(regions, key=lambda r: (r.y, r.x))

        merged = []
        current = regions[0]

        for next_r in regions[1:]:
            cur_x1, cur_x2 = current.x, current.x + current.w
            cur_y1, cur_y2 = current.y, current.y + current.h
            nxt_x1, nxt_x2 = next_r.x, next_r.x + next_r.w
            nxt_y1, nxt_y2 = next_r.y, next_r.y + next_r.h

            overlap_x = min(cur_x2, nxt_x2) - max(cur_x1, nxt_x1)
            overlap_y = min(cur_y2, nxt_y2) - max(cur_y1, nxt_y1)
            min_w = min(current.w, next_r.w)
            min_h = min(current.h, next_r.h)

            v_gap = next_r.y - cur_y2
            h_gap = next_r.x - cur_x2 if not is_vertical else cur_x1 - nxt_x2

            should_merge = False
            if current.bubble_id == next_r.bubble_id:
                if is_vertical:
                    if overlap_y > 0.5 * min_h and abs(h_gap) < 25:
                        should_merge = True
                else:
                    if overlap_x > 0.5 * min_w and v_gap < 15:
                        should_merge = True
                    elif overlap_y > 0.5 * min_h and abs(h_gap) < 10:
                        should_merge = True

            if should_merge:
                new_x1 = min(cur_x1, nxt_x1)
                new_y1 = min(cur_y1, nxt_y1)
                new_x2 = max(cur_x2, nxt_x2)
                new_y2 = max(cur_y2, nxt_y2)

                if is_vertical and nxt_x1 > cur_x1:
                    combined_source = (next_r.source_text.strip() + " " + current.source_text.strip()).strip()
                    combined_trans = (next_r.translated_text.strip() + " " + current.translated_text.strip()).strip()
                else:
                    combined_source = (current.source_text.strip() + " " + next_r.source_text.strip()).strip()
                    combined_trans = (current.translated_text.strip() + " " + next_r.translated_text.strip()).strip()

                current = BubbleRegion(
                    x=new_x1,
                    y=new_y1,
                    w=new_x2 - new_x1,
                    h=new_y2 - new_y1,
                    source_text=combined_source,
                    translated_text=combined_trans,
                    confidence=min(current.confidence, next_r.confidence),
                    font_cfg=current.font_cfg,
                    bubble_id=current.bubble_id,
                )
            else:
                merged.append(current)
                current = next_r

        merged.append(current)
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
                    remove_indices.add(i)

        keep = [r for idx, r in enumerate(sorted_regions) if idx not in remove_indices]
        return sorted(keep, key=lambda r: (r.y, r.x))

    def _apply_sfx_strictness_filter(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Filter out short/oversized free-floating SFX while keeping all in-bubble text."""
        page_area = image.size[0] * image.size[1]
        max_area_ratio = 0.08 - (0.05 * float(self.cfg.get("sfx_strictness", 0.55)))

        filtered = []
        dropped = 0
        for r in regions:
            if r.bubble_id != -1:
                filtered.append(r)
                continue

            text_len = len(r.source_text.strip()) if r.source_text else 0
            region_area = r.w * r.h

            if text_len <= 4:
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
