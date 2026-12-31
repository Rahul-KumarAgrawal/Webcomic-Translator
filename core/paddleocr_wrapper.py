import logging
import math
import os
import site
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from core.model_paths import ocr_path, paddle_cache_dir
from core.ocr_postprocessor import filter_ocr_lines, is_garbage_ocr_text

logger = logging.getLogger("core.paddleocr_wrapper")
if not logger.handlers:
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("[core.paddleocr] %(message)s"))
    logger.addHandler(sh)
    logger.setLevel(logging.INFO)
    logger.propagate = False

_PADDLE_CACHE = str(paddle_cache_dir())
os.makedirs(_PADDLE_CACHE, exist_ok=True)

# Environment variables for various Paddle components
os.environ["PPOCR_HOME"] = _PADDLE_CACHE
os.environ["PADDLE_HOME"] = _PADDLE_CACHE
os.environ["HUB_HOME"] = _PADDLE_CACHE
os.environ["FLAGS_model_dir"] = _PADDLE_CACHE

# ── DLL Fix: Add NVIDIA bin folders to PATH ──────────────────────────────────
for s_path in site.getsitepackages():
    nvidia_dir = os.path.join(s_path, "nvidia")
    if os.path.exists(nvidia_dir):
        for sub in os.listdir(nvidia_dir):
            bin_path = os.path.join(nvidia_dir, sub, "bin")
            if os.path.exists(bin_path):
                if hasattr(os, "add_dll_directory"):
                    try:
                        os.add_dll_directory(bin_path)
                    except Exception:
                        pass
                os.environ["PATH"] = bin_path + os.pathsep + os.environ["PATH"]

# ── Load PaddleOCR 2.x (Fallback engine) ──────────────────────────────────────
_root_log = logging.getLogger()
_prev_root_level = _root_log.level
_prev_root_handlers = list(_root_log.handlers)
try:
    from paddleocr import PaddleOCR
    try:
        import paddleocr.paddleocr as _ppocr_mod
        _ppocr_mod.BASE_DIR = _PADDLE_CACHE
    except (ImportError, AttributeError):
        pass
except ImportError:
    logger.warning("paddleocr pip package not found. Attempting to load from D:\\Translate\\PaddleOCR-main")
    sys.path.insert(0, r"D:\Translate\PaddleOCR-main")
    try:
        from paddleocr import PaddleOCR
        try:
            import paddleocr.paddleocr as _ppocr_mod
            _ppocr_mod.BASE_DIR = _PADDLE_CACHE
        except (ImportError, AttributeError):
            pass
    except ImportError as e:
        logger.error(f"Failed to load PaddleOCR natively or from source: {e}")
        PaddleOCR = None
finally:
    _root_log.setLevel(_prev_root_level)
    if list(_root_log.handlers) != _prev_root_handlers:
        _root_log.handlers = _prev_root_handlers

_paddle_ocr_instances = {}
_ppocr_v5_instances = {}
_ppocr_det_only = None

# ── PP-OCRv5 ONNX Config ──────────────────────────────────────────────────────
_PPOCR_V5_REC_MAP = {
    "es": ("latin_PP-OCRv5_rec_mobile_infer.onnx", "ppocrv5_latin_dict.txt"),
    "fr": ("latin_PP-OCRv5_rec_mobile_infer.onnx", "ppocrv5_latin_dict.txt"),
    "german": ("latin_PP-OCRv5_rec_mobile_infer.onnx", "ppocrv5_latin_dict.txt"),
    "latin": ("latin_PP-OCRv5_rec_mobile_infer.onnx", "ppocrv5_latin_dict.txt"),
    "en": ("en_PP-OCRv5_rec_mobile_infer.onnx", "ppocrv5_en_dict.txt"),
    "eslav": ("eslav_PP-OCRv5_rec_mobile_infer.onnx", "ppocrv5_eslav_dict.txt"),
    "korean": ("korean_PP-OCRv5_rec_mobile_infer.onnx", "ppocrv5_korean_dict.txt"),
    "ch": ("ch_PP-OCRv5_rec_mobile_infer.onnx", "ppocrv5_dict.txt"),
}


_PPOCR_V5_TORCH_REC_MAP = {
    "es": ("latin_PP-OCRv5_mobile_rec.pth", "ppocrv5_latin_dict.txt"),
    "fr": ("latin_PP-OCRv5_mobile_rec.pth", "ppocrv5_latin_dict.txt"),
    "german": ("latin_PP-OCRv5_mobile_rec.pth", "ppocrv5_latin_dict.txt"),
    "latin": ("latin_PP-OCRv5_mobile_rec.pth", "ppocrv5_latin_dict.txt"),
    "en": ("en_PP-OCRv5_mobile_rec.pth", "ppocrv5_en_dict.txt"),
    "eslav": ("eslav_PP-OCRv5_mobile_rec.pth", "ppocrv5_eslav_dict.txt"),
    "korean": ("korean_PP-OCRv5_mobile_rec.pth", "ppocrv5_korean_dict.txt"),
}


def _load_ppocr_v5_vocab(dict_path: Path, expected_classes: int) -> List[str]:
    """Load CTC vocabulary matching model output class count (blank + chars + space)."""
    raw_lines = dict_path.read_text(encoding="utf-8").splitlines()
    chars: List[str] = []
    # Some bundled dict files append punctuation_dict.txt after an empty separator line
    target_char_count = max(0, expected_classes - 2)
    for line in raw_lines:
        if line == "" and len(chars) >= target_char_count:
            break
        if line == "":
            continue
        chars.append(line)
        if target_char_count > 0 and len(chars) >= target_char_count:
            break
    vocab = [""] + chars + [" "]
    return vocab


class _PPOCRv5BaseEngine:
    """Shared DBNet box post-processing and CTC batched crop recognition for PP-OCRv5."""

    vocab: List[str]

    def _run_det_tensor(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _run_rec_tensor(self, tensor: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _order_points(pts: np.ndarray) -> np.ndarray:
        rect = np.zeros((4, 2), dtype=np.float32)
        s = pts.sum(axis=1)
        rect[0] = pts[np.argmin(s)]
        rect[2] = pts[np.argmax(s)]
        diff = np.diff(pts, axis=1)
        rect[1] = pts[np.argmin(diff)]
        rect[3] = pts[np.argmax(diff)]
        return rect

    @staticmethod
    def _get_rotate_crop_image(img: np.ndarray, points: np.ndarray) -> Optional[np.ndarray]:
        pts = _PPOCRv5BaseEngine._order_points(points.astype(np.float32))
        w = int(max(np.linalg.norm(pts[0] - pts[1]), np.linalg.norm(pts[2] - pts[3])))
        h = int(max(np.linalg.norm(pts[0] - pts[3]), np.linalg.norm(pts[1] - pts[2])))
        if w <= 1 or h <= 1:
            return None
        dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(pts, dst)
        crop = cv2.warpPerspective(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE, flags=cv2.INTER_CUBIC)
        if h >= w * 1.5:
            crop = np.rot90(crop)
        # Preserve top diacritics (Á, É, Ñ) and inverted punctuation (¡, ¿) from tight DB boxes
        crop = cv2.copyMakeBorder(crop, 3, 3, 4, 4, cv2.BORDER_REPLICATE)
        return crop

    def detect_boxes(
        self,
        img_bgr: np.ndarray,
        thresh: float = 0.3,
        box_thresh: float = 0.5,
        unclip_ratio: float = 1.75,
        limit_side_len: int = 1280,
    ) -> List[np.ndarray]:
        h, w = img_bgr.shape[:2]
        if h < 4 or w < 4:
            return []

        max_side = max(h, w)
        if max_side > limit_side_len:
            scale = limit_side_len / float(max_side)
            rw = max(32, int(round(w * scale)))
            rh = max(32, int(round(h * scale)))
            resized = cv2.resize(img_bgr, (rw, rh), interpolation=cv2.INTER_AREA)
        else:
            rw, rh = w, h
            resized = img_bgr

        nh = max(32, ((rh + 31) // 32) * 32)
        nw = max(32, ((rw + 31) // 32) * 32)
        pad = np.full((nh, nw, 3), 255, dtype=np.uint8)
        pad[:rh, :rw] = resized

        x = pad.astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], dtype=np.float32)) / np.array(
            [0.229, 0.224, 0.225], dtype=np.float32
        )
        x = x.transpose(2, 0, 1)[None]

        pred = self._run_det_tensor(x)[0, 0, :rh, :rw]
        mask = (pred > thresh).astype(np.uint8) * 255
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        try:
            import pyclipper
        except ImportError:
            pyclipper = None

        boxes: List[np.ndarray] = []
        inv_sx = w / float(rw)
        inv_sy = h / float(rh)

        for cnt in contours:
            if len(cnt) < 3:
                continue
            area = float(cv2.contourArea(cnt))
            if area < 12.0:
                continue

            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw <= 1 or bh <= 1:
                continue
            c_mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(c_mask, [cnt.reshape(-1, 2) - np.array([bx, by])], 1)
            mean_score = float(cv2.mean(pred[by : by + bh, bx : bx + bw], mask=c_mask)[0])
            if mean_score < box_thresh:
                continue

            peri = float(cv2.arcLength(cnt, True))
            if peri <= 0:
                continue
            dist = area * unclip_ratio / peri

            if pyclipper is not None:
                pco = pyclipper.PyclipperOffset()
                pco.AddPath(cnt.reshape(-1, 2).tolist(), pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
                expanded = pco.Execute(dist)
                if not expanded:
                    continue
                exp_pts = np.array(max(expanded, key=len), dtype=np.float32)
                rect = cv2.minAreaRect(exp_pts)
                if min(rect[1]) < 3:
                    continue
                pts = cv2.boxPoints(rect)
            else:
                rect = cv2.minAreaRect(cnt.astype(np.float32))
                if min(rect[1]) < 3:
                    continue
                pts = cv2.boxPoints(((rect[0][0], rect[0][1]), (rect[1][0] + 2 * dist, rect[1][1] + 2 * dist), rect[2]))

            pts[:, 0] = np.clip(pts[:, 0] * inv_sx, 0, w)
            pts[:, 1] = np.clip(pts[:, 1] * inv_sy, 0, h)
            boxes.append(self._order_points(pts))

        return boxes

    def detect_boxes_batch(
        self,
        crops_bgr: List[np.ndarray],
        unclip_ratio: float = 1.65,
        max_w: int = 960,
        max_h: int = 960,
        gap: int = 20,
    ) -> List[List[np.ndarray]]:
        """Pack multiple bubble crops onto <=960x960 canvases for fast batched GPU line detection."""
        if not crops_bgr:
            return []
        if len(crops_bgr) == 1:
            return [self.detect_boxes(crops_bgr[0], unclip_ratio=unclip_ratio)]

        out: List[List[np.ndarray]] = [[] for _ in crops_bgr]
        bins = []
        cur_slots = []
        cx, cy, row_h = gap, gap, 0

        for idx, c in enumerate(crops_bgr):
            ch, cw = c.shape[:2]
            if cw + 2 * gap > max_w or ch + 2 * gap > max_h:
                bins.append((cw + 2 * gap, ch + 2 * gap, [(idx, gap, gap, cw, ch, c)]))
                continue
            if cx + cw + gap > max_w:
                cx = gap
                cy += row_h + gap
                row_h = 0
            if cy + ch + gap > max_h and cur_slots:
                w_u = max(sx + sw + gap for _, sx, _, sw, _, _ in cur_slots)
                bins.append((w_u, cy + row_h + gap, cur_slots))
                cur_slots = []
                cx, cy, row_h = gap, gap, 0
            cur_slots.append((idx, cx, cy, cw, ch, c))
            cx += cw + gap
            row_h = max(row_h, ch)

        if cur_slots:
            w_u = max(sx + sw + gap for _, sx, _, sw, _, _ in cur_slots)
            h_u = max(sy + sh + gap for _, _, sy, _, sh, _ in cur_slots)
            bins.append((w_u, h_u, cur_slots))

        for bw, bh, slots in bins:
            canvas = np.full((bh, bw, 3), 255, dtype=np.uint8)
            for idx, sx, sy, sw, sh, c in slots:
                canvas[sy : sy + sh, sx : sx + sw] = c
            boxes = self.detect_boxes(canvas, unclip_ratio=unclip_ratio, limit_side_len=max(1280, bw, bh))
            for b in boxes:
                mcx, mcy = float(b[:, 0].mean()), float(b[:, 1].mean())
                for idx, sx, sy, sw, sh, _ in slots:
                    if sx - 8 <= mcx <= sx + sw + 8 and sy - 8 <= mcy <= sy + sh + 8:
                        lb = b.copy()
                        lb[:, 0] = np.clip(lb[:, 0] - sx, 0, sw)
                        lb[:, 1] = np.clip(lb[:, 1] - sy, 0, sh)
                        out[idx].append(lb)
                        break

        return out

    def recognize_crops(self, crops_bgr: List[np.ndarray], batch_size: int = 16) -> List[Tuple[str, float]]:
        results: List[Tuple[str, float]] = []
        if not crops_bgr:
            return results

        th = 48
        indexed = []
        for idx, crop in enumerate(crops_bgr):
            if crop is None or crop.size == 0 or crop.shape[0] < 2 or crop.shape[1] < 2:
                indexed.append((0.0, idx, None))
            else:
                ch, cw = crop.shape[:2]
                indexed.append((cw / float(ch), idx, crop))

        decoded = [("", 0.0)] * len(crops_bgr)
        valid = [item for item in indexed if item[2] is not None]
        valid.sort(key=lambda t: t[0])

        normal_items = [item for item in valid if item[0] <= 12.0]
        wide_items = [item for item in valid if item[0] > 12.0]
        batches = [normal_items[s : s + batch_size] for s in range(0, len(normal_items), batch_size)]
        wide_bs = min(4, max(1, batch_size))
        batches.extend(wide_items[s : s + wide_bs] for s in range(0, len(wide_items), wide_bs))

        for batch in batches:
            max_w = max(16, int(math.ceil(max(item[0] for item in batch) * th)))
            max_w = min(max_w, 1600)
            tensor = np.zeros((len(batch), 3, th, max_w), dtype=np.float32)

            for b_i, (ratio, _orig_idx, crop) in enumerate(batch):
                tw = max(16, min(max_w, int(round(th * ratio))))
                interp = cv2.INTER_CUBIC if crop.shape[0] < th else cv2.INTER_AREA
                resized = cv2.resize(crop, (tw, th), interpolation=interp)
                norm = (resized.astype(np.float32) / 255.0 - 0.5) / 0.5
                tensor[b_i, :, :, :tw] = norm.transpose(2, 0, 1)

            probs_batch = self._run_rec_tensor(tensor)
            for b_i, (_ratio, orig_idx, _crop) in enumerate(batch):
                probs = probs_batch[b_i]
                row_sum = float(probs[0].sum()) if probs.shape[0] > 0 else 1.0
                if row_sum < 0.9 or row_sum > 1.1:
                    e = np.exp(probs - probs.max(axis=1, keepdims=True))
                    probs = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-8)

                ids = np.argmax(probs, axis=1)
                maxp = np.max(probs, axis=1)
                chars_out = []
                confs = []
                prev = 0
                for cid, p in zip(ids, maxp):
                    if cid != 0 and cid != prev and cid < len(self.vocab):
                        chars_out.append(self.vocab[cid])
                        confs.append(float(p))
                    prev = cid
                txt = "".join(chars_out).strip()
                conf = (sum(confs) / len(confs)) if confs else 0.0
                decoded[orig_idx] = (txt, conf)

        return decoded

    def ocr(self, img_bgr: np.ndarray, cls: bool = False) -> list:
        """Drop-in compatible output format with PaddleOCR 2.x: [[[box, (text, conf)], ...]]."""
        boxes = self.detect_boxes(img_bgr)
        if not boxes:
            return [[]]
        crops = [self._get_rotate_crop_image(img_bgr, b) for b in boxes]
        preds = self.recognize_crops(crops, batch_size=8)
        out = []
        for box, (txt, conf) in zip(boxes, preds):
            if txt:
                out.append([box.tolist(), (txt, conf)])
        return [out]


class PPOCRv5TorchEngine(_PPOCRv5BaseEngine):
    """Fast PyTorch CUDA GPU PP-OCRv5 DBNet detector + SVTR_LCNet CTC recognizer via RapidOCR architectures."""

    def __init__(self, det_path: Path, rec_path: Path, dict_path: Path):
        import rapidocr
        import torch
        from omegaconf import OmegaConf
        from rapidocr.inference_engine.pytorch.networks.architectures.base_model import BaseModel

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ac_path = Path(rapidocr.__file__).parent / "inference_engine" / "pytorch" / "networks" / "arch_config.yaml"
        ac = OmegaConf.load(ac_path)

        det_cfg = OmegaConf.create(OmegaConf.to_container(ac["ch_PP-OCRv5_det_mobile"]))
        self.det_model = BaseModel(det_cfg)
        self.det_model.load_state_dict(torch.load(det_path, map_location="cpu", weights_only=True))
        self.det_model.to(self.device).eval()

        rec_sd = torch.load(rec_path, map_location="cpu", weights_only=True)
        expected_classes = int(rec_sd["head.ctc_head.fc.weight"].shape[0])
        rec_cfg = OmegaConf.create(OmegaConf.to_container(ac["ch_PP-OCRv5_rec_mobile"]))
        rec_cfg.Head.out_channels_list.CTCLabelDecode = expected_classes
        self.rec_model = BaseModel(rec_cfg)
        self.rec_model.load_state_dict(rec_sd)
        self.rec_model.to(self.device).eval()

        self.vocab = _load_ppocr_v5_vocab(dict_path, expected_classes)

    def _run_det_tensor(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            t = torch.from_numpy(x).to(self.device, non_blocking=True)
            out = self.det_model(t)
            return out.detach().cpu().numpy()

    def _run_rec_tensor(self, tensor: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            t = torch.from_numpy(tensor).to(self.device, non_blocking=True)
            out = self.rec_model(t)
            return out.detach().cpu().numpy()


class PPOCRv5OnnxEngine(_PPOCRv5BaseEngine):
    """CPU ONNX fallback PP-OCRv5 DBNet detector + CTC recognizer (used for Chinese or when .pth is absent)."""

    def __init__(self, det_path: Path, rec_path: Path, dict_path: Path):
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        providers = ["CPUExecutionProvider"]
        self.det_sess = ort.InferenceSession(str(det_path), sess_opts, providers=providers)
        self.rec_sess = ort.InferenceSession(str(rec_path), sess_opts, providers=providers)
        self.det_input_name = self.det_sess.get_inputs()[0].name
        self.rec_input_name = self.rec_sess.get_inputs()[0].name
        expected_classes = int(self.rec_sess.get_outputs()[0].shape[-1])
        self.vocab = _load_ppocr_v5_vocab(dict_path, expected_classes)

    def _run_det_tensor(self, x: np.ndarray) -> np.ndarray:
        return self.det_sess.run(None, {self.det_input_name: x})[0]

    def _run_rec_tensor(self, tensor: np.ndarray) -> np.ndarray:
        return self.rec_sess.run(None, {self.rec_input_name: tensor})[0]


class _PPOCRv5DetOnlyTorch(_PPOCRv5BaseEngine):
    """Lightweight PyTorch GPU DBNet line detector (no recognition weights loaded)."""

    def __init__(self, det_path: Path):
        import rapidocr
        import torch
        from omegaconf import OmegaConf
        from rapidocr.inference_engine.pytorch.networks.architectures.base_model import BaseModel

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ac_path = Path(rapidocr.__file__).parent / "inference_engine" / "pytorch" / "networks" / "arch_config.yaml"
        ac = OmegaConf.load(ac_path)
        det_cfg = OmegaConf.create(OmegaConf.to_container(ac["ch_PP-OCRv5_det_mobile"]))
        self.det_model = BaseModel(det_cfg)
        self.det_model.load_state_dict(torch.load(det_path, map_location="cpu", weights_only=True))
        self.det_model.to(self.device).eval()
        self.vocab = []

    def _run_det_tensor(self, x: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            t = torch.from_numpy(x).to(self.device, non_blocking=True)
            out = self.det_model(t)
            return out.detach().cpu().numpy()


class _PPOCRv5DetOnlyOnnx(_PPOCRv5BaseEngine):
    """Lightweight CPU ONNX DBNet line detector (no recognition weights loaded)."""

    def __init__(self, det_path: Path):
        import onnxruntime as ort

        sess_opts = ort.SessionOptions()
        sess_opts.log_severity_level = 3
        self.det_sess = ort.InferenceSession(str(det_path), sess_opts, providers=["CPUExecutionProvider"])
        self.det_input_name = self.det_sess.get_inputs()[0].name
        self.vocab = []

    def _run_det_tensor(self, x: np.ndarray) -> np.ndarray:
        return self.det_sess.run(None, {self.det_input_name: x})[0]


def get_ppocr_det_only() -> Optional[_PPOCRv5BaseEngine]:
    """Return a cached DBNet line detector, reusing any loaded PP-OCRv5 instance first."""
    global _ppocr_det_only
    for inst in _ppocr_v5_instances.values():
        if inst is not None:
            return inst
    if _ppocr_det_only is not None:
        return _ppocr_det_only

    torch_det = ocr_path("ppocr-v5-torch") / "ch_PP-OCRv5_det_mobile.pth"
    if torch_det.exists():
        try:
            logger.info("[VRAM] Loading PP-OCRv5 DBNet line detector (PyTorch GPU)...")
            _ppocr_det_only = _PPOCRv5DetOnlyTorch(torch_det)
            return _ppocr_det_only
        except Exception as e:
            logger.warning(f"Failed to load PP-OCRv5 det-only PyTorch ({e}); trying ONNX.")

    onnx_det = ocr_path("ppocr-v5-onnx") / "ch_PP-OCRv5_mobile_det.onnx"
    if onnx_det.exists():
        try:
            logger.info("[CPU] Loading PP-OCRv5 DBNet line detector (ONNX)...")
            _ppocr_det_only = _PPOCRv5DetOnlyOnnx(onnx_det)
            return _ppocr_det_only
        except Exception as e:
            logger.warning(f"Failed to load PP-OCRv5 det-only ONNX ({e}).")
    return None


def detect_text_lines_dbnet(image: Image.Image, cfg: Optional[dict] = None) -> List[Tuple[int, int, int, int]]:
    """
    Detect axis-aligned text line boxes (x1, y1, x2, y2) across *image* using DBNet
    without running text recognition (tiling tall webtoon strips to preserve small text).
    """
    det_engine = get_ppocr_det_only()
    img_w, img_h = image.size
    if img_w < 8 or img_h < 8:
        return []

    if img_h > img_w * 1.8:
        tile_h = max(640, int(img_w * 1.5))
        stride = max(400, int(tile_h * 0.75))
        y_offsets = list(range(0, max(1, img_h - tile_h + 1), stride))
        if y_offsets[-1] + tile_h < img_h:
            y_offsets.append(max(0, img_h - tile_h))
    else:
        tile_h = img_h
        y_offsets = [0]

    raw_boxes: List[Tuple[int, int, int, int]] = []
    paddle_fallback = None
    if det_engine is None:
        try:
            source_lang_hint = (cfg.get("source_lang_override") or cfg.get("source_lang")) if cfg else ""
            paddle_fallback = get_paddle_ocr(map_lang_to_paddle(source_lang_hint))
        except Exception:
            return []

    for y_off in y_offsets:
        tile = image if (y_off == 0 and tile_h == img_h) else image.crop((0, y_off, img_w, min(img_h, y_off + tile_h)))
        tile_bgr = np.array(tile.convert("RGB"))[:, :, ::-1].copy()

        tile_rects: List[Tuple[int, int, int, int]] = []
        if det_engine is not None:
            for b in det_engine.detect_boxes(tile_bgr, limit_side_len=1600):
                x1 = max(0, int(round(float(b[:, 0].min()))))
                y1 = max(0, int(round(float(b[:, 1].min())))) + y_off
                x2 = min(img_w, int(round(float(b[:, 0].max()))))
                y2 = min(img_h, int(round(float(b[:, 1].max())))) + y_off
                if x2 > x1 and y2 > y1:
                    tile_rects.append((x1, y1, x2, y2))
        elif paddle_fallback is not None:
            dt_boxes, _ = paddle_fallback.text_detector(tile_bgr)
            if dt_boxes is not None:
                for b in dt_boxes:
                    pts = np.asarray(b)
                    x1 = max(0, int(round(float(pts[:, 0].min()))))
                    y1 = max(0, int(round(float(pts[:, 1].min())))) + y_off
                    x2 = min(img_w, int(round(float(pts[:, 0].max()))))
                    y2 = min(img_h, int(round(float(pts[:, 1].max())))) + y_off
                    if x2 > x1 and y2 > y1:
                        tile_rects.append((x1, y1, x2, y2))

        for rect in tile_rects:
            ra = max(1, (rect[2] - rect[0]) * (rect[3] - rect[1]))
            dup = False
            for idx, ex in enumerate(raw_boxes):
                ix1, iy1 = max(rect[0], ex[0]), max(rect[1], ex[1])
                ix2, iy2 = min(rect[2], ex[2]), min(rect[3], ex[3])
                inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
                if inter <= 0:
                    continue
                ea = max(1, (ex[2] - ex[0]) * (ex[3] - ex[1]))
                if inter > 0.65 * min(ra, ea):
                    if ra > ea:
                        raw_boxes[idx] = rect
                    dup = True
                    break
            if not dup:
                raw_boxes.append(rect)

    return raw_boxes


def get_ppocr_v5(lang: str = "latin") -> Optional[_PPOCRv5BaseEngine]:
    """Lazy-load PP-OCRv5 engine (PyTorch CUDA GPU preferred, ONNX CPU fallback)."""
    global _ppocr_v5_instances

    if lang in _ppocr_v5_instances:
        return _ppocr_v5_instances[lang]

    onnx_dir = ocr_path("ppocr-v5-onnx")
    torch_dir = ocr_path("ppocr-v5-torch")

    # 1. Preferred: RapidOCR PyTorch CUDA GPU backend
    if lang in _PPOCR_V5_TORCH_REC_MAP:
        det_pth = torch_dir / "ch_PP-OCRv5_det_mobile.pth"
        rec_name, dict_name = _PPOCR_V5_TORCH_REC_MAP[lang]
        rec_pth = torch_dir / rec_name
        dict_path = onnx_dir / dict_name
        if not dict_path.exists():
            dict_path = torch_dir / dict_name
        if det_pth.exists() and rec_pth.exists() and dict_path.exists():
            try:
                logger.info(f"[VRAM] Loading PP-OCRv5 PyTorch GPU model for language: {lang} ({rec_name})...")
                engine = PPOCRv5TorchEngine(det_pth, rec_pth, dict_path)
                _ppocr_v5_instances[lang] = engine
                return engine
            except Exception as e:
                logger.warning(f"Failed to load PP-OCRv5 PyTorch GPU ({lang}): {e}. Trying ONNX fallback.")

    # 2. Fallback: ONNX Runtime CPU (e.g. Chinese ch_PP-OCRv5_rec_mobile_infer.onnx)
    if lang not in _PPOCR_V5_REC_MAP:
        return None

    det_path = onnx_dir / "ch_PP-OCRv5_mobile_det.onnx"
    rec_name, dict_name = _PPOCR_V5_REC_MAP[lang]
    rec_path = onnx_dir / rec_name
    dict_path = onnx_dir / dict_name

    if not (det_path.exists() and rec_path.exists() and dict_path.exists()):
        return None

    try:
        logger.info(f"[CPU] Loading PP-OCRv5 ONNX model for language: {lang} ({rec_name})...")
        engine = PPOCRv5OnnxEngine(det_path, rec_path, dict_path)
        _ppocr_v5_instances[lang] = engine
        return engine
    except Exception as e:
        logger.warning(f"Failed to load PP-OCRv5 ONNX ({lang}): {e}. Falling back to PaddleOCR 2.8.")
        return None


def get_paddle_ocr(lang: str = "japan"):
    """Lazy load PaddleOCR 2.8.1 (used as fallback or for Japanese/Traditional Chinese)."""
    global _paddle_ocr_instances
    if PaddleOCR is None:
        raise ImportError("PaddleOCR could not be loaded.")

    if lang not in _paddle_ocr_instances:
        logger.info(f"[VRAM] Loading PaddleOCR (Stable 2.8.1) model for language: {lang}...")
        _paddle_ocr_instances[lang] = PaddleOCR(
            use_angle_cls=False,
            lang=lang,
            show_log=False,
            use_gpu=True,
            gpu_mem=500,
            det_db_thresh=0.3,
            det_db_box_thresh=0.5,
            det_db_unclip_ratio=1.6,
        )
    return _paddle_ocr_instances[lang]


def unload_paddle_models():
    """Explicitly delete PaddleOCR and PP-OCRv5 instances to free VRAM."""
    global _paddle_ocr_instances, _ppocr_v5_instances, _ppocr_det_only
    had_torch_v5 = any(isinstance(v, PPOCRv5TorchEngine) for v in _ppocr_v5_instances.values()) or isinstance(
        _ppocr_det_only, _PPOCRv5DetOnlyTorch
    )
    unloaded = False
    if _ppocr_det_only is not None:
        _ppocr_det_only = None
        unloaded = True
    if _ppocr_v5_instances:
        logger.info(f"[VRAM] Unloading {len(_ppocr_v5_instances)} PP-OCRv5 instances...")
        _ppocr_v5_instances.clear()
        unloaded = True
    if _paddle_ocr_instances:
        logger.info(f"[VRAM] Unloading {len(_paddle_ocr_instances)} PaddleOCR instances from VRAM...")
        _paddle_ocr_instances.clear()
        unloaded = True
    if unloaded:
        import gc
        gc.collect()
        try:
            import paddle
            paddle.device.cuda.empty_cache()
        except Exception:
            pass
        if had_torch_v5:
            try:
                import torch
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass


def map_lang_to_paddle(lang_code: str) -> str:
    """Maps ISO/NLLB language codes to PaddleOCR codes."""
    if not lang_code:
        return "latin"
    lang_code = lang_code.lower()
    if "jp" in lang_code or "japan" in lang_code:
        return "japan"
    if "ko" in lang_code or "kor" in lang_code:
        return "korean"
    if "zh" in lang_code or "ch" in lang_code:
        if "hant" in lang_code or "trad" in lang_code:
            return "chinese_cht"
        return "ch"
    if "en" in lang_code or "eng" in lang_code:
        return "en"
    if "fr" in lang_code or "fra" in lang_code:
        return "fr"
    if "es" in lang_code or "spa" in lang_code:
        return "es"
    if "de" in lang_code or "ger" in lang_code or "deu" in lang_code:
        return "german"
    if any(k in lang_code for k in ("ru", "rus", "uk", "ukr", "be", "bel", "bg", "bul", "sr", "srp")):
        return "eslav"
    if any(k in lang_code for k in ("pt", "por", "it", "ita", "nl", "nld", "pl", "pol", "ro", "ron", "tr", "tur", "vi", "vie", "id", "ind")):
        return "latin"
    return "latin"


def _extract_clean_bubble_crop(image: Image.Image, region, expand_px: int = 3) -> Image.Image:
    """
    Crop a BubbleRegion with slight context expansion and mask out exterior
    background/neighbor-bubble bleed when a segmentation polygon (`mask_pts`) is available.
    """
    img_w, img_h = image.size
    x1, y1, x2, y2 = region.bbox
    cx1 = max(0, int(x1) - expand_px)
    cy1 = max(0, int(y1) - expand_px)
    cx2 = min(img_w, int(x2) + expand_px)
    cy2 = min(img_h, int(y2) + expand_px)
    if cx2 <= cx1 or cy2 <= cy1:
        return image.crop(region.bbox).convert("RGB")

    crop_pil = image.crop((cx1, cy1, cx2, cy2)).convert("RGB")

    mask_pts = getattr(region, "mask_pts", None)
    if mask_pts is not None and getattr(region, "bubble_id", -1) != -1 and not getattr(region, "_gap_fill_text", ""):
        try:
            pts = np.asarray(mask_pts, dtype=np.int32)
            if pts.ndim == 2 and len(pts) >= 3:
                ch, cw = crop_pil.height, crop_pil.width
                local_pts = pts - np.array([cx1, cy1], dtype=np.int32)
                poly_span_w = float(local_pts[:, 0].max() - local_pts[:, 0].min())
                poly_span_h = float(local_pts[:, 1].max() - local_pts[:, 1].min())
                # Only mask exterior if the bubble polygon encloses nearly the full crop box
                # (prevents clipping merged wide prose boxes like epilogues whose bubble mask only covered part of the page)
                if poly_span_w >= cw * 0.85 and poly_span_h >= ch * 0.85:
                    pmask = np.zeros((ch, cw), dtype=np.uint8)
                    cv2.fillPoly(pmask, [local_pts], 255)

                    # Union text_mask_pts if present so tight text contours are never clipped
                    t_pts = getattr(region, "text_mask_pts", None)
                    if t_pts is not None:
                        tp = np.asarray(t_pts, dtype=np.int32)
                        if tp.ndim == 2 and len(tp) >= 3:
                            cv2.fillPoly(pmask, [tp - np.array([cx1, cy1], dtype=np.int32)], 255)

                    area_ratio = float(np.count_nonzero(pmask)) / float(max(1, ch * cw))
                    if area_ratio >= 0.45:
                        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
                        pmask = cv2.dilate(pmask, kernel, iterations=1)
                        crop_np = np.array(crop_pil)
                        interior = crop_np[pmask > 0]
                        if len(interior) > 0:
                            bg_color = np.percentile(interior, 85, axis=0).astype(np.uint8)
                            crop_np[pmask == 0] = bg_color
                            crop_pil = Image.fromarray(crop_np)
        except Exception:
            pass

    if getattr(region, "bubble_id", -1) != -1 and not getattr(region, "_gap_fill_text", ""):
        try:
            ch, cw = crop_pil.height, crop_pil.width
            if cw >= 16 and ch >= 16:
                arr = np.asarray(crop_pil, dtype=np.float32)
                bg = np.median(arr.reshape(-1, 3), axis=0)
                fill_color = tuple(int(c) for c in np.clip(bg, 0, 255))
                diff = np.linalg.norm(arr - bg, axis=2)
                is_bg = (diff <= 42.0).astype(np.uint8)
                n_bg, _lbl_bg, st_bg, _ = cv2.connectedComponentsWithStats(is_bg, connectivity=4)
                main_bg = int(st_bg[1:, cv2.CC_STAT_AREA].max()) if n_bg > 1 else 0
                if main_bg >= 0.35 * cw * ch:
                    ink = (diff > 45.0).astype(np.uint8)
                    n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
                    erase = np.zeros((ch, cw), dtype=bool)
                    for cid in range(1, n_cc):
                        cx, cy, wc, hc, ca = stats[cid]
                        if ca < 6:
                            continue
                        on_l = cx <= 3
                        on_r = (cx + wc) >= cw - 3
                        on_t = cy <= 2
                        on_b = (cy + hc) >= ch - 2
                        if not (on_l or on_r):
                            continue
                        if hc >= 10 and wc <= max(10, int(0.32 * cw)):
                            cm = lbl == cid
                            rw = cm[cy : cy + hc, cx : cx + wc].sum(axis=1)
                            med_rw = float(np.median(rw[rw > 0])) if np.any(rw > 0) else 99.0
                            if med_rw <= 4.5 and (wc <= 8 or on_t or on_b):
                                erase |= cm
                    if erase.any():
                        kept = (ink > 0) & ~erase
                        paint = (cv2.dilate(erase.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0) & ~kept
                        out = np.array(crop_pil)
                        out[paint] = fill_color
                        crop_pil = Image.fromarray(out)
        except Exception:
            pass

    return crop_pil


def _prepare_paddle_crop(crop_pil: Image.Image, cfg: dict) -> np.ndarray:
    """
    Pad crop with border-matched color and only upscale genuinely small/low-res crops
    so crisp high-res comic lettering is never smeared by forced 3x upscaling + clipping.
    Returns contiguous BGR numpy array.
    """
    rgb = crop_pil.convert("RGB")
    arr = np.array(rgb)
    edges = np.concatenate([arr[0, :], arr[-1, :], arr[:, 0], arr[:, -1]], axis=0)
    med = np.median(edges, axis=0)
    if float(np.min(med)) > 205:
        fill_color = (255, 255, 255)
    else:
        fill_color = tuple(int(c) for c in med)

    padded = ImageOps.expand(rgb, border=14, fill=fill_color)

    super_res = bool(cfg.get("ocr_super_res", True)) if cfg else True
    req_scale = float(cfg.get("ocr_upscale_factor", 2.0)) if cfg else 2.0
    w_c, h_c = padded.size

    # Upscale small/medium speech bubbles and thin UI bars (< 220px) so thin U strokes & → arrows don't smear
    if super_res and req_scale > 1.05 and min(w_c, h_c) < 220:
        target_scale = min(req_scale, 2.0, max(1.25, 240.0 / max(1, min(w_c, h_c))))
        if target_scale > 1.1:
            padded = padded.resize(
                (int(round(w_c * target_scale)), int(round(h_c * target_scale))),
                resample=Image.LANCZOS,
            )

    # Only gently stretch contrast if the crop is genuinely washed out
    gray = np.array(padded.convert("L"))
    p5, p95 = np.percentile(gray, [5, 95])
    if (p95 - p5) < 90:
        padded = ImageOps.autocontrast(padded.convert("L"), cutoff=1).convert("RGB")

    bgr = np.array(padded)[:, :, ::-1].copy()
    # Light unsharp sharpening restores thin right-strokes on stylized 'U' and '→' arrows
    if min(bgr.shape[:2]) <= 460:
        blur = cv2.GaussianBlur(bgr, (0, 0), 1.0)
        bgr = cv2.addWeighted(bgr, 1.30, blur, -0.30, 0)
    return bgr


def _order_ocr_lines(items: list, force_vertical: bool = False, crop_size: Optional[Tuple[int, int]] = None) -> Tuple[List[str], List[float]]:
    """
    Filter noise and order OCR boxes cleanly into columns and horizontal/slanted lines.
    items: list of (box_4pts, text, conf)
    Returns: (lines_of_text, confs)
    """
    if not items:
        return [], []

    # Filter out obvious slash/border noise and 1-char clipped fragments touching the outer crop edge
    filtered = []
    crop_w, crop_h = crop_size if crop_size else (0, 0)
    for box, text, conf in items:
        t = (text or "").strip()
        if not t or is_garbage_ocr_text(t, conf=conf):
            continue
        is_cjk_line = any("\u3040" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af" for ch in t)
        if float(conf) < 0.45 and not is_cjk_line:
            continue
        pts = np.asarray(box, dtype=np.float32)
        x1, y1 = float(pts[:, 0].min()), float(pts[:, 1].min())
        x2, y2 = float(pts[:, 0].max()), float(pts[:, 1].max())

        # Drop 1-char clipped neighbor-bubble fragments touching the padded crop margin
        if crop_w > 0 and len(t) == 1 and t not in ("!", "?", "¡", "¿") and not is_cjk_line:
            pad_margin = 24
            if x1 <= pad_margin or x2 >= (crop_w - pad_margin) or y1 <= pad_margin or y2 >= (crop_h - pad_margin):
                if conf < 0.92 or t.isdigit() or t.islower() or t.upper() == "V":
                    continue

        # Left-edge & right-edge vertical midpoints follow slanted lines cleanly
        pts_x = pts[np.argsort(pts[:, 0])]
        left_cy = float(pts_x[:2, 1].mean()) if len(pts_x) >= 2 else (y1 + y2) * 0.5
        right_cy = float(pts_x[-2:, 1].mean()) if len(pts_x) >= 2 else (y1 + y2) * 0.5

        filtered.append({
            "x1": x1, "y1": y1, "x2": x2, "y2": y2,
            "cx": (x1 + x2) * 0.5, "cy": (y1 + y2) * 0.5,
            "left_cy": left_cy, "right_cy": right_cy,
            "w": max(1.0, x2 - x1), "h": max(1.0, y2 - y1),
            "text": t, "conf": float(conf),
        })

    if not filtered:
        return [], []

    if force_vertical:
        filtered.sort(key=lambda b: (-b["cx"], b["cy"]))
        return [b["text"] for b in filtered], [b["conf"] for b in filtered]

    # Split into X-separated columns only when there is a real multi-line column gutter
    # (prevents splitting a single slanted sentence into left/right columns)
    med_h = float(np.median([b["h"] for b in filtered]))
    by_x = sorted(filtered, key=lambda b: b["x1"])
    columns = [[by_x[0]]]
    cur_col_max_x = by_x[0]["x2"]
    for idx_b, b in enumerate(by_x[1:], start=1):
        prev_col_min_y = min(item["y1"] for item in columns[-1])
        prev_col_max_y = max(item["y2"] for item in columns[-1])
        y_overlap = min(prev_col_max_y, b["y2"]) - max(prev_col_min_y, b["y1"])
        remaining_count = len(by_x) - idx_b
        min_gap = max(12, int(0.40 * med_h))
        continues_slant = any(
            abs(b["left_cy"] - it["right_cy"]) <= 0.50 * min(it["h"], b["h"])
            and -int(1.2 * min(it["h"], b["h"])) <= (b["x1"] - it["x2"]) <= 1.5 * min(it["h"], b["h"])
            for it in columns[-1]
        )
        if (
            not continues_slant
            and b["x1"] > cur_col_max_x + min_gap
            and y_overlap > max(12, int(0.45 * med_h))
            and len(columns[-1]) >= 2
            and remaining_count >= 2
        ):
            columns.append([b])
            cur_col_max_x = b["x2"]
        else:
            columns[-1].append(b)
            cur_col_max_x = max(cur_col_max_x, b["x2"])

    ordered_lines: List[str] = []
    ordered_confs: List[float] = []

    for col in columns:
        # Process left-to-right so slanted lines attach from left piece -> best-matching right row
        col.sort(key=lambda b: (b["x1"], b["left_cy"]))
        rows: List[list] = []
        for b in col:
            best_row = None
            best_score = float("inf")
            for row in rows:
                row_sorted = sorted(row, key=lambda it: it["x1"])
                last_in_row = row_sorted[-1]
                h_gap = b["x1"] - last_in_row["x2"]
                min_rh = min(last_in_row["h"], b["h"])
                y_edge_diff = abs(b["left_cy"] - last_in_row["right_cy"])
                y_cent_diff = abs(b["cy"] - last_in_row["cy"])
                same_slant_edge = (
                    -int(0.85 * min_rh) <= h_gap <= 3.5 * min_rh
                    and y_edge_diff <= 0.55 * min_rh
                )
                same_flat_row = (
                    -int(1.2 * min_rh) <= h_gap <= 3.5 * min_rh
                    and y_cent_diff <= 0.45 * min_rh
                    and y_edge_diff <= 0.55 * min_rh
                )
                if same_slant_edge or same_flat_row:
                    # Prefer minimal vertical edge jump and non-overlapping horizontal continuation
                    score = y_edge_diff + (0.45 * abs(h_gap) if h_gap < 0 else 0.05 * h_gap)
                    if score < best_score:
                        best_score = score
                        best_row = row
            if best_row is not None:
                best_row.append(b)
            else:
                rows.append([b])

        rows.sort(key=lambda r: sorted(r, key=lambda it: it["x1"])[0]["left_cy"])
        for row in rows:
            row.sort(key=lambda b: b["x1"])
            ordered_lines.append(" ".join(b["text"] for b in row))
            ordered_confs.extend(b["conf"] for b in row)

    return ordered_lines, ordered_confs


def _should_use_ppocr_v5(cfg: Optional[dict]) -> bool:
    """Return False when legacy PaddleOCR 2.8.1 ('paddle') is selected; True for PP-OCRv5 / Hybrid / VLM."""
    if not cfg:
        return True
    key = str(cfg.get("ocr_engine", "")).lower().strip()
    if key == "paddle":
        return False
    if key == "auto":
        src = str(cfg.get("source_lang_override") or cfg.get("source_lang") or "").lower()
        # Only defer to auto_ocr_others when Smart Selection hasn't rewritten ocr_engine yet
        if "jpn" not in src and "zho" not in src and "kor" not in src:
            if str(cfg.get("auto_ocr_others", "")).lower().strip() == "paddle":
                return False
    return True


def run_paddle_ocr_on_regions(
    image: Image.Image,
    regions: list,
    cfg: dict,
    force_vertical: bool = False,
    use_v5: Optional[bool] = None,
) -> list:
    """
    Runs comic-optimized OCR on cropped regions using either:
      - PP-OCRv5 PyTorch CUDA GPU (when `ppocr_v5` / `hybrid_qwen3_vl` is active)
      - PaddleOCR 2.8.1 GPU (when legacy `paddle` is active or as fallback)
    """
    if not regions:
        return regions

    paddle_lang = map_lang_to_paddle((cfg.get("source_lang_override") or cfg.get("source_lang")) if cfg else "")
    if use_v5 is None:
        use_v5 = _should_use_ppocr_v5(cfg)
    v5_engine = get_ppocr_v5(paddle_lang) if use_v5 else None

    if v5_engine is not None:
        # Batched page-wide recognition: pack crops for 1-shot det on PyTorch GPU, then batch rec
        region_entries = []  # (region, crop_w, crop_h, boxes, slice_start, slice_end)
        all_line_crops = []
        prep_entries = []  # (region, crop_bgr)

        for region in regions:
            crop_pil = _extract_clean_bubble_crop(image, region, expand_px=3)
            if crop_pil.size[0] < 2 or crop_pil.size[1] < 2:
                continue
            if force_vertical:
                crop_pil = crop_pil.rotate(90, expand=True)
            prep_entries.append((region, crop_pil, _prepare_paddle_crop(crop_pil, cfg)))

        if prep_entries:
            crops_bgr = [cb for _, _, cb in prep_entries]
            if isinstance(v5_engine, PPOCRv5TorchEngine) and len(crops_bgr) > 1:
                boxes_per_crop = v5_engine.detect_boxes_batch(crops_bgr, unclip_ratio=1.55)
            else:
                boxes_per_crop = [v5_engine.detect_boxes(cb, unclip_ratio=1.65) for cb in crops_bgr]

            for (region, crop_pil, crop_bgr), boxes in zip(prep_entries, boxes_per_crop):
                if not boxes:
                    continue
                start_idx = len(all_line_crops)
                kept_boxes = []
                for box in boxes:
                    line_crop = v5_engine._get_rotate_crop_image(crop_bgr, box)
                    if line_crop is not None:
                        kept_boxes.append(box)
                        all_line_crops.append(line_crop)
                if kept_boxes:
                    region_entries.append((region, crop_bgr.shape[1], crop_bgr.shape[0], kept_boxes, start_idx, len(all_line_crops)))

        if all_line_crops:
            rec_bs = 16 if isinstance(v5_engine, PPOCRv5TorchEngine) else 8
            all_preds = v5_engine.recognize_crops(all_line_crops, batch_size=rec_bs)
            for region, cw, ch, kept_boxes, s_i, e_i in region_entries:
                raw_items = [
                    (box, txt, conf)
                    for box, (txt, conf) in zip(kept_boxes, all_preds[s_i:e_i])
                    if txt
                ]
                lines, confs = _order_ocr_lines(raw_items, force_vertical=force_vertical, crop_size=(cw, ch))
                if lines:
                    region.source_text = "\n".join(lines)
                    region.confidence = sum(confs) / len(confs)

        # Retry empty regions with unpadded 2x upscale (white padding in _prepare_paddle_crop
        # can suppress DBNet detection on small faint colored text, e.g. pink '¿cómo?').
        for region, crop_pil, _ in prep_entries:
            if region.source_text and region.source_text.strip():
                continue
            cands = []
            if region.w < 75 or region.h < 40:
                exp_pil = _extract_clean_bubble_crop(image, region, expand_px=12)
                if force_vertical:
                    exp_pil = exp_pil.rotate(90, expand=True)
                if exp_pil.size != crop_pil.size and exp_pil.size[0] >= 4 and exp_pil.size[1] >= 4:
                    cands.append(exp_pil)
            cands.append(crop_pil)
            for cand_pil in cands:
                rgb_np = np.array(cand_pil.convert("RGB"))
                h_c, w_c = rgb_np.shape[:2]
                scale = 3 if max(w_c, h_c) < 80 else (2 if max(w_c, h_c) < 220 else 1)
                up_rgb = (
                    cv2.resize(rgb_np, (w_c * scale, h_c * scale), interpolation=cv2.INTER_CUBIC)
                    if scale > 1
                    else rgb_np
                )
                for try_np in (
                    up_rgb,
                    np.array(ImageOps.autocontrast(Image.fromarray(up_rgb), cutoff=1)),
                ):
                    try_bgr = try_np[:, :, ::-1].copy()
                    fb_boxes = v5_engine.detect_boxes(try_bgr, unclip_ratio=1.75)
                    if not fb_boxes:
                        continue
                    fb_crops = []
                    fb_kept = []
                    for box in fb_boxes:
                        lc = v5_engine._get_rotate_crop_image(try_bgr, box)
                        if lc is not None:
                            fb_kept.append(box)
                            fb_crops.append(lc)
                    if not fb_crops:
                        continue
                    fb_preds = v5_engine.recognize_crops(fb_crops, batch_size=8)
                    raw_items = [
                        (box, txt, conf)
                        for box, (txt, conf) in zip(fb_kept, fb_preds)
                        if txt
                    ]
                    lines, confs = _order_ocr_lines(
                        raw_items,
                        force_vertical=force_vertical,
                        crop_size=(try_bgr.shape[1], try_bgr.shape[0]),
                    )
                    if lines:
                        region.source_text = "\n".join(lines)
                        region.confidence = sum(confs) / len(confs)
                        break
                if region.source_text and region.source_text.strip():
                    break
        return regions

    # PaddleOCR 2.8.1 GPU
    ocr = get_paddle_ocr(paddle_lang)
    for region in regions:
        crop_pil = _extract_clean_bubble_crop(image, region, expand_px=3)
        if crop_pil.size[0] < 2 or crop_pil.size[1] < 2:
            continue

        if force_vertical:
            crop_pil = crop_pil.rotate(90, expand=True)
            logger.info("!!!!! [PaddleOCR] ROTATING BUBBLE 90° CCW FOR VERTICAL RECOGNITION !!!!!")

        crop_bgr = _prepare_paddle_crop(crop_pil, cfg)
        result = ocr.ocr(crop_bgr, cls=False)

        if result and result[0]:
            raw_items = []
            for line in result[0]:
                if len(line) >= 2 and len(line[1]) >= 1:
                    box = line[0]
                    text = str(line[1][0]).strip()
                    conf = float(line[1][1]) if len(line[1]) > 1 else 0.9
                    raw_items.append((box, text, conf))

            lines, confs = _order_ocr_lines(raw_items, force_vertical=force_vertical, crop_size=(crop_bgr.shape[1], crop_bgr.shape[0]))
            if lines:
                region.source_text = "\n".join(lines)
                region.confidence = sum(confs) / len(confs)

    return regions


def run_paddle_gap_filling(
    image: Image.Image,
    existing_regions: list,
    cfg: dict,
    use_v5: Optional[bool] = None,
) -> list:
    """
    Scans unmasked areas of the image for missed text using PP-OCRv5 (GPU PyTorch) or PaddleOCR 2.8.1 (GPU).
    Returns a list of new suggested regions (x, y, w, h, text).
    """
    source_lang_hint = (cfg.get("source_lang_override") or cfg.get("source_lang")) if cfg else "latin"
    paddle_lang = map_lang_to_paddle(source_lang_hint)

    if use_v5 is None:
        use_v5 = _should_use_ppocr_v5(cfg)
    v5_engine = get_ppocr_v5(paddle_lang) if use_v5 else None
    ocr = v5_engine if v5_engine is not None else get_paddle_ocr(paddle_lang)

    img_np = np.array(image.convert("RGB"))[:, :, ::-1].copy()
    img_h, img_w = img_np.shape[:2]

    existing_bboxes = [r.bbox for r in existing_regions]
    for ex1, ey1, ex2, ey2 in existing_bboxes:
        cx1, cy1 = max(0, int(ex1)), max(0, int(ey1))
        cx2, cy2 = min(img_w, int(ex2)), min(img_h, int(ey2))
        if cx2 > cx1 and cy2 > cy1:
            img_np[cy1:cy2, cx1:cx2] = 255

    result = ocr.ocr(img_np, cls=False)
    if not result or not result[0]:
        return []

    try:
        user_conf = max(0.05, min(0.90, float((cfg or {}).get("detection_confidence", 0.25))))
    except (TypeError, ValueError):
        user_conf = 0.25
    try:
        sfx_strictness = max(0.0, min(0.95, float((cfg or {}).get("sfx_strictness", 0.55))))
    except (TypeError, ValueError):
        sfx_strictness = 0.55
    clean_min_score = max(0.22, min(0.50, 0.22 + 0.50 * user_conf))
    busy_min_score = max(0.38, min(0.70, 0.38 + 0.55 * user_conf))
    if sfx_strictness <= 0.30:
        sfx_boost = 0.08 * (1.0 - sfx_strictness / 0.30)
        clean_min_score = max(0.18, clean_min_score - sfx_boost * 0.5)
        busy_min_score = max(0.26, busy_min_score - sfx_boost)

    new_regions = []
    for line in result[0]:
        if len(line) < 2:
            continue
        box = line[0]
        text = str(line[1][0]).strip()
        score = float(line[1][1])

        if not text or is_garbage_ocr_text(text, conf=score):
            continue

        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x1, y1 = int(min(xs)), int(min(ys))
        x2, y2 = int(max(xs)), int(max(ys))
        w, h = x2 - x1, y2 - y1
        if w < 6 or h < 6:
            continue

        # Adaptive threshold scaled with detection_confidence: stricter on busy/artwork backgrounds
        try:
            inset_x = min(3, max(0, (x2 - x1) // 6))
            inset_y = min(3, max(0, (y2 - y1) // 6))
            cx1, cy1 = max(0, x1 + inset_x), max(0, y1 + inset_y)
            cx2, cy2 = min(img_w, x2 - inset_x), min(img_h, y2 - inset_y)
            variance = float(np.std(img_np[cy1:cy2, cx1:cx2])) if (cx2 > cx1 and cy2 > cy1) else 50.0
            min_score = clean_min_score if variance < 40 else busy_min_score
        except Exception:
            min_score = (clean_min_score + busy_min_score) * 0.5

        if score < min_score:
            continue

        is_inside = False
        box_center_x = (x1 + x2) / 2.0
        box_center_y = (y1 + y2) / 2.0
        box_area = max(1, w * h)
        for ex1, ey1, ex2, ey2 in existing_bboxes:
            if (ex1 - 10 <= box_center_x <= ex2 + 10) and (ey1 - 10 <= box_center_y <= ey2 + 10):
                is_inside = True
                break
            inter_w = max(0, min(x2, ex2) - max(x1, ex1))
            inter_h = max(0, min(y2, ey2) - max(y1, ey1))
            if inter_w * inter_h > 0.5 * box_area:
                is_inside = True
                break

        if not is_inside:
            pad = 4
            new_regions.append({
                "x": max(0, x1 - pad),
                "y": max(0, y1 - pad),
                "w": w + pad * 2,
                "h": h + pad * 2,
                "text": text,
                "confidence": score,
            })

    if not new_regions:
        return []

    gray_full = np.mean(img_np.astype(np.float32), axis=2)

    def _has_dark_separator(a: dict, b: dict) -> bool:
        ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
        bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        gy1, gy2 = min(ay2, by2), max(ay1, by1)
        ox1, ox2 = max(ax1, bx1), min(ax2, bx2)
        if gy2 > gy1 and ox2 - ox1 >= 12:
            band = gray_full[max(0, gy1) : min(img_h, gy2), max(0, ox1) : min(img_w, ox2)]
            if band.size > 0 and float(np.max(np.mean(band < 95, axis=1))) > 0.70:
                return True
        gx1, gx2 = min(ax2, bx2), max(ax1, bx1)
        oy1, oy2 = max(ay1, by1), min(ay2, by2)
        if gx2 > gx1 and oy2 - oy1 >= 12:
            band = gray_full[max(0, oy1) : min(img_h, oy2), max(0, gx1) : min(img_w, gx2)]
            if band.size > 0 and float(np.max(np.mean(band < 95, axis=0))) > 0.70:
                return True
        return False

    def _should_merge_gap_boxes(a: dict, b: dict) -> bool:
        ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
        bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        wa, ha = a["w"], a["h"]
        wb, hb = b["w"], b["h"]

        overlap_x = min(ax2, bx2) - max(ax1, bx1)
        overlap_y = min(ay2, by2) - max(ay1, by1)
        v_gap = max(by1 - ay2, ay1 - by2)
        h_gap = max(bx1 - ax2, ax1 - bx2)

        a_horiz = wa >= ha * 1.1
        b_horiz = wb >= hb * 1.1
        a_vert = ha >= wa * 1.1
        b_vert = hb >= wb * 1.1

        merged_pair = False
        if a_horiz and b_horiz:
            min_h = min(ha, hb)
            max_h = max(ha, hb)
            max_v_gap = min(14, max(5, int(0.8 * min_h)))
            cy_diff = abs((ay1 + ay2) * 0.5 - (by1 + by2) * 0.5)
            same_or_stacked = (
                (-0.35 * min_h <= v_gap <= max_v_gap)
                or (-0.65 * min_h <= v_gap < -0.35 * min_h and cy_diff >= 0.35 * min_h)
            )
            if max_h <= 2.0 * max(1, min_h) and overlap_x >= 0.35 * min(wa, wb) and same_or_stacked:
                merged_pair = True
        elif a_vert and b_vert:
            min_w = min(wa, wb)
            max_w = max(wa, wb)
            max_h_gap = min(16, max(5, int(0.8 * min_w)))
            if max_w <= 2.0 * max(1, min_w) and overlap_y >= 0.45 * min(ha, hb) and -0.35 * min_w <= h_gap <= max_h_gap:
                merged_pair = True
        elif overlap_x > 0 and overlap_y > 0:
            inter = overlap_x * overlap_y
            smaller_area = max(1, min(wa * ha, wb * hb))
            scale_ratio = max(wa, wb) / max(1, min(wa, wb))
            if inter >= 0.5 * smaller_area and scale_ratio <= 2.0:
                merged_pair = True

        if not merged_pair:
            return False
        return not _has_dark_separator(a, b)

    n = len(new_regions)
    visited = [False] * n
    merged_new = []
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        queue = [i]
        comp = []
        while queue:
            cur_idx = queue.pop(0)
            comp.append(new_regions[cur_idx])
            for j in range(n):
                if not visited[j] and _should_merge_gap_boxes(new_regions[cur_idx], new_regions[j]):
                    visited[j] = True
                    queue.append(j)

        if len(comp) == 1:
            merged_new.append(comp[0])
            continue

        avg_aspect = sum(r["h"] / max(r["w"], 1) for r in comp) / len(comp)
        comp.sort(key=(lambda r: (-r["x"], r["y"])) if avg_aspect > 1.2 else (lambda r: (r["y"], r["x"])))
        x1 = min(r["x"] for r in comp)
        y1 = min(r["y"] for r in comp)
        x2 = max(r["x"] + r["w"] for r in comp)
        y2 = max(r["y"] + r["h"] for r in comp)
        merged_new.append({
            "x": x1,
            "y": y1,
            "w": x2 - x1,
            "h": y2 - y1,
            "text": "\n".join(r["text"].strip() for r in comp if r.get("text")).strip(),
            "confidence": min(float(r.get("confidence", 1.0)) for r in comp),
        })

    return merged_new
