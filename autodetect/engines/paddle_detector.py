import io
import logging
import re
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from autodetect.base import BaseDetector
from core.model_paths import detection_path, ocr_path

logger = logging.getLogger("autodetect.local_paddle")


class LocalPaddleOCRDetector(BaseDetector):
    """
    Intelligent offline language detector using:
      1. Ogkalu RT-DETR speech-bubble / text-box localization (ignores art/screentone noise)
      2. PP-OCRv5 DBNet line detection with automatic vertical-column orientation handling
      3. Confidence-weighted cross-script scoring across PP-OCRv5 (ch -> ja/zh, korean -> ko, latin -> en/eu)
      4. OpenCC Simplified/Traditional Chinese disambiguation & diacritic/langdetect European ID
    """

    name = "local_paddle"
    model = "ppocr-v5"

    def __init__(self):
        super().__init__()
        self.name = type(self).name
        self.model = type(self).model
        self.requires_api_key = False
        self.is_free = True
        self._rtdetr_sess = None
        self._rtdetr_checked = False
        self._opencc_s2t = None
        self._opencc_t2s = None

    def unload(self):
        self._rtdetr_sess = None
        self._rtdetr_checked = False
        try:
            from core.paddleocr_wrapper import unload_paddle_models
            unload_paddle_models()
        except Exception:
            pass

    def _get_rtdetr_session(self):
        if self._rtdetr_checked:
            return self._rtdetr_sess
        self._rtdetr_checked = True

        model_path = detection_path("ogkalu-rtdetr", "detector.onnx")
        if not model_path.exists():
            alt_path = detection_path("ogkalu-rtdetr", "detector-v4-s_int8.onnx")
            if alt_path.exists():
                model_path = alt_path
            else:
                return None

        try:
            import onnxruntime as ort

            so = ort.SessionOptions()
            so.log_severity_level = 3
            avail = ort.get_available_providers()
            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if "CUDAExecutionProvider" in avail else ["CPUExecutionProvider"]
            try:
                self._rtdetr_sess = ort.InferenceSession(str(model_path), sess_options=so, providers=providers)
            except Exception:
                self._rtdetr_sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        except Exception as e:
            logger.debug("RT-DETR session unavailable for paddle_detector (%s); using DBNet fallback.", e)
            self._rtdetr_sess = None
        return self._rtdetr_sess

    @staticmethod
    def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
        ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
        if inter <= 0:
            return 0.0
        area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
        area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
        return inter / float(area_a + area_b - inter)

    def _locate_text_crops(self, rgb_img: Image.Image) -> Tuple[List[np.ndarray], bool]:
        """
        Return (crops_bgr, used_bubble_detector).
        When RT-DETR is available and finds 0 text/bubble regions, returns ([], True)
        so blank/art-only pages are skipped immediately.
        """
        from core.paddleocr_wrapper import _prepare_paddle_crop

        prep_cfg = {"ocr_super_res": True, "ocr_upscale_factor": 2.0}
        w, h = rgb_img.size

        # Small pre-cropped bubble images can go straight to line detection
        if w <= 480 and h <= 480:
            return [_prepare_paddle_crop(rgb_img, prep_cfg)], True

        sess = self._get_rtdetr_session()
        if sess is None:
            # Fallback if RT-DETR weights are absent: slice tall pages into tiles
            if h > w * 2.0:
                tile_h = min(h, max(800, int(w * 1.5)))
                tiles = []
                for y1 in (0, max(0, (h - tile_h) // 2), max(0, h - tile_h)):
                    crop = rgb_img.crop((0, y1, w, min(h, y1 + tile_h)))
                    if float(np.std(np.asarray(crop))) >= 8.0:
                        tiles.append(np.array(crop)[:, :, ::-1].copy())
                return tiles, False
            return [np.array(rgb_img)[:, :, ::-1].copy()], False

        img_np = np.asarray(rgb_img)
        if h > w * 1.8:
            tile_h = max(640, int(w * 1.5))
            stride = max(400, int(tile_h * 0.75))
            y_offsets = list(range(0, max(1, h - tile_h + 1), stride))
            if y_offsets[-1] + tile_h < h:
                y_offsets.append(max(0, h - tile_h))
        else:
            tile_h = h
            y_offsets = [0]

        tile_inputs = []
        tile_sizes = []
        for y_off in y_offsets:
            y_end = min(h, y_off + tile_h)
            tile_np = img_np if (y_off == 0 and tile_h == h) else img_np[y_off:y_end]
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

        text_cands = []    # (priority, score, box)
        bubble_cands = []  # (priority, score, box)
        for y_off, labels_t, boxes_t, scores_t in tile_results:
            keep_idxs = np.flatnonzero(scores_t >= 0.28)
            for qi in keep_idxs:
                score = float(scores_t[qi])
                cid = int(labels_t[qi])
                box = boxes_t[qi]
                x1 = max(0, min(w - 1, int(round(float(box[0])))))
                y1 = max(0, min(h - 1, int(round(float(box[1]) + y_off))))
                x2 = max(x1 + 1, min(w, int(round(float(box[2])))))
                y2 = max(y1 + 1, min(h, int(round(float(box[3]) + y_off))))
                bw, bh = x2 - x1, y2 - y1
                if bw < 14 or bh < 14:
                    continue
                if cid == 1 and score >= 0.28:
                    text_cands.append((2, score, (x1, y1, x2, y2)))
                elif cid == 2 and score >= 0.34:
                    text_cands.append((1, score, (x1, y1, x2, y2)))
                elif cid == 0 and score >= 0.42:
                    if bw * bh <= 0.45 * w * min(h, max(w, int(w * 1.5))):
                        bubble_cands.append((0, score, (x1, y1, x2, y2)))

        cands = text_cands if text_cands else bubble_cands
        if not cands:
            return [], True

        cands.sort(key=lambda item: (item[0], item[1]), reverse=True)
        kept_boxes: List[Tuple[int, int, int, int]] = []
        for _prio, _score, box in cands:
            if any(self._box_iou(box, kb) > 0.50 for kb in kept_boxes):
                continue
            kept_boxes.append(box)
            if len(kept_boxes) >= 12:
                break

        crops_bgr: List[np.ndarray] = []
        for x1, y1, x2, y2 in kept_boxes:
            pad = 6
            crop_pil = rgb_img.crop((max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)))
            crops_bgr.append(_prepare_paddle_crop(crop_pil, prep_cfg))

        return crops_bgr, True

    def _extract_line_crops(self, crops_bgr: List[np.ndarray], det_engine) -> List[np.ndarray]:
        """Run DBNet once across all localized bubble crops and collect rotated line crops."""
        from core.paddleocr_wrapper import PPOCRv5TorchEngine

        if not crops_bgr:
            return []

        if isinstance(det_engine, PPOCRv5TorchEngine) and len(crops_bgr) > 1:
            boxes_per_crop = det_engine.detect_boxes_batch(crops_bgr, unclip_ratio=1.60)
        else:
            boxes_per_crop = [det_engine.detect_boxes(cb, unclip_ratio=1.65) for cb in crops_bgr]

        line_crops: List[np.ndarray] = []
        for cb, boxes in zip(crops_bgr, boxes_per_crop):
            for box in boxes:
                lc = det_engine._get_rotate_crop_image(cb, box)
                if lc is not None and lc.shape[0] >= 6 and lc.shape[1] >= 6:
                    line_crops.append(lc)

        # If DBNet missed a tiny single-word bubble, feed small bubble crops directly
        if not line_crops:
            for cb in crops_bgr[:6]:
                ch, cw = cb.shape[:2]
                if min(ch, cw) <= 240:
                    line_crops.append(np.rot90(cb) if ch >= cw * 1.5 else cb)

        if len(line_crops) > 28:
            line_crops.sort(key=lambda c: c.shape[0] * c.shape[1], reverse=True)
            line_crops = line_crops[:28]

        return line_crops

    @staticmethod
    def _analyze_predictions(preds: List[Tuple[str, float]], min_conf: float = 0.45) -> Dict[str, object]:
        kana_chars = 0
        hangul_chars = 0
        han_chars = 0
        latin_chars = 0
        kana_score = 0.0
        hangul_score = 0.0
        han_score = 0.0
        latin_score = 0.0

        kana_samples: List[str] = []
        hangul_samples: List[str] = []
        han_samples: List[str] = []
        latin_samples: List[str] = []

        for raw_txt, raw_conf in preds:
            txt = (raw_txt or "").strip()
            conf = float(raw_conf or 0.0)
            if not txt or conf < min_conf:
                continue

            l_kana = 0
            l_hangul = 0
            l_han = 0
            l_latin = 0
            for ch in txt:
                cp = ord(ch)
                if (
                    0x3040 <= cp <= 0x309F
                    or 0x30A0 <= cp <= 0x30FF
                    or 0x31F0 <= cp <= 0x31FF
                    or 0xFF66 <= cp <= 0xFF9D
                ):
                    l_kana += 1
                elif (0x1100 <= cp <= 0x11FF) or (0xAC00 <= cp <= 0xD7AF):
                    l_hangul += 1
                elif (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF):
                    l_han += 1
                elif ch.isalpha() and cp < 0x0250:
                    l_latin += 1

            if l_kana:
                kana_chars += l_kana
                kana_score += l_kana * conf
                kana_samples.append(txt)
            if l_hangul:
                hangul_chars += l_hangul
                hangul_score += l_hangul * conf
                hangul_samples.append(txt)
            if l_han:
                han_chars += l_han
                han_score += l_han * conf
                han_samples.append(txt)
            if l_latin:
                latin_chars += l_latin
                latin_score += l_latin * conf
                latin_samples.append(txt)

        return {
            "kana": kana_chars,
            "hangul": hangul_chars,
            "han": han_chars,
            "latin": latin_chars,
            "kana_score": kana_score,
            "hangul_score": hangul_score,
            "han_score": han_score,
            "latin_score": latin_score,
            "avg_kana_conf": kana_score / max(1, kana_chars),
            "avg_hangul_conf": hangul_score / max(1, hangul_chars),
            "avg_han_conf": han_score / max(1, han_chars),
            "avg_latin_conf": latin_score / max(1, latin_chars),
            "kana_text": " ".join(kana_samples),
            "hangul_text": " ".join(hangul_samples),
            "han_text": " ".join(han_samples),
            "latin_text": " ".join(latin_samples),
        }

    def _disambiguate_zh_variant(self, han_text: str) -> str:
        """Use OpenCC s2t/t2s character diffs to tell Simplified vs Traditional Chinese apart."""
        if not han_text:
            return "zh-cn"
        try:
            import opencc

            if self._opencc_s2t is None:
                self._opencc_s2t = opencc.OpenCC("s2t")
            if self._opencc_t2s is None:
                self._opencc_t2s = opencc.OpenCC("t2s")

            s2t_text = self._opencc_s2t.convert(han_text)
            t2s_text = self._opencc_t2s.convert(han_text)
            simp_hits = sum(1 for a, b in zip(han_text, s2t_text) if a != b)
            trad_hits = sum(1 for a, b in zip(han_text, t2s_text) if a != b)
            if trad_hits > simp_hits:
                return "zh-tw"
            return "zh-cn"
        except Exception:
            return "zh-cn"

    @staticmethod
    def _identify_latin_language(latin_text: str) -> Tuple[str, str]:
        """Distinguish English vs Spanish/French/German/Portuguese/Italian on Latin comics."""
        if re.search(r"[ñÑ¿¡]", latin_text):
            return "es", "Spanish"
        if re.search(r"[ß]", latin_text):
            return "de", "German"
        if re.search(r"[ãõÃÕ]", latin_text):
            return "pt", "Portuguese"
        if re.search(r"[çÇàèêëîïôùûüœŒ]", latin_text):
            return "fr", "French"

        # Require enough text before trusting statistical langdetect on short comic exclamations
        alpha_only = re.sub(r"[^A-Za-zÀ-ÖØ-öø-ÿ\s]", " ", latin_text).strip()
        if len(alpha_only) >= 18:
            try:
                from langdetect import detect

                code = (detect(alpha_only) or "").lower()
                lang_map = {
                    "en": ("en", "English"),
                    "es": ("es", "Spanish"),
                    "fr": ("fr", "French"),
                    "de": ("de", "German"),
                    "pt": ("pt", "Portuguese"),
                    "it": ("it", "Italian"),
                }
                if code in lang_map:
                    return lang_map[code]
            except Exception:
                pass
        return "en", "English"

    def _build_result(self, name: str, iso_code: str, script: str, conf: float, evidence: str) -> dict:
        conf_label = "high" if conf >= 0.80 else ("medium" if conf >= 0.62 else "low")
        ev = (evidence or "").strip()[:80]
        return {
            "languages": [
                {
                    "name": name,
                    "iso_code": iso_code,
                    "script": script,
                    "confidence": conf_label,
                    "evidence": ev,
                }
            ],
            "hasText": True,
            "transcription": ev,
            "summary": f"PP-OCRv5 detected {name} ({script})",
            "engine": self.name,
        }

    def detect(self, image_bytes: bytes) -> dict:
        try:
            from core.paddleocr_wrapper import get_ppocr_v5

            with Image.open(io.BytesIO(image_bytes)) as im:
                rgb_img = im.convert("RGB")

            crops_bgr, _used_det = self._locate_text_crops(rgb_img)
            if not crops_bgr:
                return {"languages": [], "hasText": False, "summary": "No speech bubbles found", "engine": self.name}

            ch_engine = get_ppocr_v5("ch")
            det_engine = ch_engine or get_ppocr_v5("korean") or get_ppocr_v5("latin")
            if det_engine is None:
                return {
                    "languages": [],
                    "hasText": False,
                    "summary": "PP-OCRv5 weights not found",
                    "engine": self.name,
                    "error": "PP-OCRv5 weights not found",
                }

            line_crops = self._extract_line_crops(crops_bgr, det_engine)
            if not line_crops:
                return {"languages": [], "hasText": False, "summary": "No text lines detected", "engine": self.name}

            ch_stats = None
            if ch_engine is not None:
                ch_preds = ch_engine.recognize_crops(line_crops, batch_size=16)
                ch_stats = self._analyze_predictions(ch_preds, min_conf=0.45)

                # Fast-path Japanese when Kana (Hiragana/Katakana) is clearly present
                if ch_stats["kana"] >= 2 or (
                    ch_stats["kana"] >= 1 and ch_stats["han"] >= 1 and ch_stats["avg_kana_conf"] >= 0.70
                ):
                    return self._build_result(
                        "Japanese",
                        "ja",
                        "Kana/Kanji",
                        min(0.99, max(ch_stats["avg_kana_conf"], 0.85)),
                        ch_stats["kana_text"] or ch_stats["han_text"],
                    )

            ko_stats = None
            ko_engine = get_ppocr_v5("korean")
            if ko_engine is not None:
                ko_preds = ko_engine.recognize_crops(line_crops, batch_size=16)
                ko_stats = self._analyze_predictions(ko_preds, min_conf=0.58)

                han_score = ch_stats["han_score"] if ch_stats else 0.0
                avg_han_conf = ch_stats["avg_han_conf"] if ch_stats else 0.0
                if ko_stats["hangul"] >= 2 and ko_stats["avg_hangul_conf"] >= 0.65:
                    if ko_stats["hangul_score"] >= han_score * 0.85 or ko_stats["avg_hangul_conf"] > avg_han_conf + 0.05:
                        return self._build_result(
                            "Korean",
                            "ko",
                            "Hangul",
                            ko_stats["avg_hangul_conf"],
                            ko_stats["hangul_text"],
                        )

            # Chinese (Simplified vs Traditional) or Japanese Kanji-only fallback
            if ch_stats and ch_stats["han"] >= 2 and ch_stats["han_score"] >= 1.2:
                zh_iso = self._disambiguate_zh_variant(ch_stats["han_text"])
                zh_name = "Chinese (Traditional)" if zh_iso == "zh-tw" else "Chinese (Simplified)"
                return self._build_result(
                    zh_name,
                    zh_iso,
                    "Han",
                    ch_stats["avg_han_conf"],
                    ch_stats["han_text"],
                )

            # Latin-script comics (English, Spanish, French, German, etc.)
            la_engine = get_ppocr_v5("latin")
            if la_engine is not None:
                la_preds = la_engine.recognize_crops(line_crops, batch_size=16)
                la_stats = self._analyze_predictions(la_preds, min_conf=0.58)
                if la_stats["latin"] >= 3 and la_stats["latin_score"] >= 1.8:
                    iso_code, lang_name = self._identify_latin_language(la_stats["latin_text"])
                    return self._build_result(
                        lang_name,
                        iso_code,
                        "Latin",
                        la_stats["avg_latin_conf"],
                        la_stats["latin_text"],
                    )

            # Weak single-character CJK/Hangul rescue if nothing else cleared thresholds
            if ko_stats and ko_stats["hangul"] >= 1 and ko_stats["avg_hangul_conf"] >= 0.75:
                return self._build_result("Korean", "ko", "Hangul", ko_stats["avg_hangul_conf"], ko_stats["hangul_text"])
            if ch_stats and ch_stats["kana"] >= 1:
                return self._build_result("Japanese", "ja", "Kana", ch_stats["avg_kana_conf"], ch_stats["kana_text"])
            if ch_stats and ch_stats["han"] >= 1 and ch_stats["avg_han_conf"] >= 0.70:
                zh_iso = self._disambiguate_zh_variant(ch_stats["han_text"])
                return self._build_result(
                    "Chinese (Traditional)" if zh_iso == "zh-tw" else "Chinese (Simplified)",
                    zh_iso,
                    "Han",
                    ch_stats["avg_han_conf"],
                    ch_stats["han_text"],
                )

            return {"languages": [], "hasText": False, "summary": "No readable text found", "engine": self.name}
        except Exception as e:
            logger.warning("Local PaddleOCR detection failed: %s", e)
            return {
                "languages": [],
                "hasText": False,
                "summary": f"Error: {str(e)}",
                "engine": self.name,
                "error": str(e),
            }

    def test_connection(self) -> bool:
        onnx_dir = ocr_path("ppocr-v5-onnx")
        return (
            (onnx_dir / "ch_PP-OCRv5_mobile_det.onnx").exists()
            and (onnx_dir / "ch_PP-OCRv5_rec_mobile_infer.onnx").exists()
            and (onnx_dir / "ppocrv5_dict.txt").exists()
        )
