import os
import sys
import numpy as np
from PIL import Image
import logging

logger = logging.getLogger("core.paddleocr_wrapper")
if not logger.handlers:
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("[core.paddleocr] %(message)s"))
    logger.addHandler(sh)
    logger.setLevel(logging.INFO)
    logger.propagate = False
from core.model_paths import paddle_cache_dir

_PADDLE_CACHE = str(paddle_cache_dir())
os.makedirs(_PADDLE_CACHE, exist_ok=True)

# Environment variables for various Paddle components
os.environ["PPOCR_HOME"]    = _PADDLE_CACHE
os.environ["PADDLE_HOME"]   = _PADDLE_CACHE
os.environ["HUB_HOME"]      = _PADDLE_CACHE
os.environ["FLAGS_model_dir"] = _PADDLE_CACHE

# ── DLL Fix: Add NVIDIA bin folders to PATH ──────────────────────────────────
import site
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
                # Legacy PATH addition for older Python/Paddle versions
                os.environ["PATH"] = bin_path + os.pathsep + os.environ["PATH"]

# ── Load PaddleOCR with Monkey-patching ──────────────────────────────────────
try:
    from paddleocr import PaddleOCR
    # Monkey-patch BASE_DIR so models download to D: not C:\Users\...\.paddleocr
    # This works for PaddleOCR 2.x
    try:
        import paddleocr.paddleocr as _ppocr_mod
        _ppocr_mod.BASE_DIR = _PADDLE_CACHE
    except (ImportError, AttributeError):
        # If the submodule is missing (e.g. in 3.x), we skip patching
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

_paddle_ocr_instances = {}

def get_paddle_ocr(lang="japan"):
    """
    Lazy load PaddleOCR 2.8.1. Uses a dictionary to cache models by language.
    """
    global _paddle_ocr_instances
    if PaddleOCR is None:
        raise ImportError("PaddleOCR could not be loaded.")
        
    if lang not in _paddle_ocr_instances:
        logger.info(f"[VRAM] Loading PaddleOCR (Stable 2.8.1) model for language: {lang}...")
        # Stable 2.x arguments
        _paddle_ocr_instances[lang] = PaddleOCR(
            use_angle_cls=False,  # Disabled to prevent 180-degree hallucination flips (MI -> IW)
            lang=lang, 
            show_log=False, 
            use_gpu=True, 
            gpu_mem=500,
            det_db_thresh=0.3,       # Standard sensitivity to prevent ghost boxes
            det_db_box_thresh=0.5,    # Minimum confidence for a box to be valid
            det_db_unclip_ratio=1.6   # Tighter boxes for cleaner character separation
        )
        
    return _paddle_ocr_instances[lang]

def unload_paddle_models():
    """Explicitly delete PaddleOCR instances to free VRAM."""
    global _paddle_ocr_instances
    if _paddle_ocr_instances:
        logger.info(f"[VRAM] Unloading {len(_paddle_ocr_instances)} PaddleOCR instances from VRAM...")
        _paddle_ocr_instances.clear()
        import gc
        gc.collect()
        try:
            import paddle
            paddle.device.cuda.empty_cache()
        except Exception:
            pass

def map_lang_to_paddle(lang_code: str) -> str:
    """Maps ISO language codes to PaddleOCR codes."""
    if not lang_code:
        return "japan"
    lang_code = lang_code.lower()
    if "jp" in lang_code or "japan" in lang_code: return "japan"
    if "ko" in lang_code or "kor" in lang_code: return "korean"
    if "zh" in lang_code or "ch" in lang_code:
        if "hant" in lang_code or "trad" in lang_code: return "chinese_cht"
        return "ch"
    if "en" in lang_code or "eng" in lang_code: return "en"
    if "fr" in lang_code or "fra" in lang_code: return "fr"
    if "es" in lang_code or "spa" in lang_code: return "es"
    if "de" in lang_code or "ger" in lang_code: return "german"
    return "en"

def run_paddle_ocr_on_regions(image: Image.Image, regions: list, cfg: dict, force_vertical: bool = False) -> list:
    """Runs OCR on cropped regions using PaddleOCR 2.8.1."""
    if not regions:
        return regions
        
    from paddleocr import PaddleOCR
    import numpy as np
    from PIL import Image, ImageOps

    paddle_lang = map_lang_to_paddle(cfg.get("source_lang_override") or cfg.get("source_lang"))
    ocr = get_paddle_ocr(paddle_lang)
    
    super_res = cfg.get("ocr_super_res", True)
    upscale_factor = float(cfg.get("ocr_upscale_factor", 2.0))
    
    for region in regions:
        # Crop the region exactly to the YOLO bounding box
        crop_pil = image.crop(region.bbox)
        
        # Safe Artificial Padding: Add a pure white border to the crop.
        # DBNet cannot detect text that touches the very edges of the image.
        # By adding artificial white padding, we fix the small text OCR issues 
        # without risking pulling in adjacent text from the original page.
        crop_pil = ImageOps.expand(crop_pil, border=20, fill='white')
        
        if super_res:
            w_c, h_c = crop_pil.size
            crop_pil = crop_pil.resize((int(w_c*upscale_factor), int(h_c*upscale_factor)), resample=Image.LANCZOS)
            crop_pil = ImageOps.autocontrast(crop_pil.convert("L"), cutoff=2).convert("RGB")

        if force_vertical:
            # Rotate 90 degrees Counter-Clockwise
            # This transforms Right-to-Left vertical columns into Top-to-Bottom horizontal rows.
            # PaddleOCR handles horizontal rows much more reliably.
            crop_pil = crop_pil.rotate(90, expand=True)
            logger.info("!!!!! [PaddleOCR] ROTATING BUBBLE 90° CCW FOR VERTICAL RECOGNITION !!!!!")
            print("!!!!! [PaddleOCR] ROTATING BUBBLE 90° CCW FOR VERTICAL RECOGNITION !!!!!")

        crop = np.array(crop_pil)
            
        # Run PaddleOCR (Stable 2.x format)
        result = ocr.ocr(crop, cls=False) # cls=False prevents random 180-degree flips
        
        if result and result[0]:
            # With the rotation trick, PaddleOCR's default result order (Top-to-Bottom rows)
            # corresponds perfectly to our Right-to-Left vertical columns.
            lines = []
            confs = []
            for line in result[0]:
                if len(line) >= 2 and len(line[1]) >= 1:
                    text = line[1][0].strip()
                    conf = line[1][1]
                    
                    # ── Hallucination Filter ──────────────────────────────────
                    if conf < 0.45:
                        if text.lower() in ("foo", "fooo", "ooo", "v", "2", "z", "x"):
                            continue
                        if len(text) == 1 and text.isalnum() and not any('\u4e00' <= c <= '\u9fff' for c in text):
                            continue
                    
                    lines.append(text)
                    confs.append(conf)
            
            if lines:
                region.source_text = "\n".join(lines)
                region.confidence = sum(confs) / len(confs)
                
    return regions

def run_paddle_gap_filling(image: Image.Image, existing_regions: list, cfg: dict) -> list:
    """
    Scans the entire image for text. 
    If text is found that is NOT already inside an existing region (YOLO bubble), 
    returns a list of new suggested regions (x, y, w, h, text).
    """
    source_lang_hint = (cfg.get("source_lang_override") or cfg.get("source_lang")) if cfg else "japan"
    paddle_lang = map_lang_to_paddle(source_lang_hint)
    
    ocr = get_paddle_ocr(paddle_lang)
    img_np = np.array(image.convert("RGB"))[:, :, ::-1].copy()  # contiguous BGR
    img_h, img_w = img_np.shape[:2]

    # Mask out already-detected text regions so PaddleOCR skips running CRNN recognition on them
    existing_bboxes = [r.bbox for r in existing_regions]
    for ex1, ey1, ex2, ey2 in existing_bboxes:
        cx1, cy1 = max(0, int(ex1)), max(0, int(ey1))
        cx2, cy2 = min(img_w, int(ex2)), min(img_h, int(ey2))
        if cx2 > cx1 and cy2 > cy1:
            img_np[cy1:cy2, cx1:cx2] = 255

    # Run global OCR on unmasked areas only
    result = ocr.ocr(img_np, cls=False)
    if not result or not result[0]:
        return []

    new_regions = []
    
    for line in result[0]:
        if len(line) < 2: continue
        box = line[0]
        text = line[1][0]
        score = line[1][1]
        
        xs = [pt[0] for pt in box]
        ys = [pt[1] for pt in box]
        x1, y1 = int(min(xs)), int(min(ys))
        x2, y2 = int(max(xs)), int(max(ys))
        w, h = x2 - x1, y2 - y1

        # ── Adaptive Threshold Logic ──────────────────────────────────────
        # We use a low baseline threshold to ensure we don't accidentally drop long dialogue.
        # The actual SFX deletion is safely handled downstream in inpainter.py's strictness filter.
        try:
            cx1, cy1 = max(0, x1), max(0, y1)
            cx2, cy2 = min(img_w, x2), min(img_h, y2)
            variance = float(np.std(img_np[cy1:cy2, cx1:cx2])) if (cx2 > cx1 and cy2 > cy1) else 50.0
            
            if variance < 40:
                min_score = 0.15  # Very sensitive for clean bubbles
            else:
                min_score = 0.35  # Moderate for busy backgrounds (let inpainter.py filter the rest)
        except Exception:
            min_score = 0.3
            
        if score < min_score: continue 
        
        # Check if this box is already inside an existing region
        is_inside = False
        box_center_x = (x1 + x2) / 2
        box_center_y = (y1 + y2) / 2
        
        for ex1, ey1, ex2, ey2 in existing_bboxes:
            if (ex1 - 10 <= box_center_x <= ex2 + 10) and (ey1 - 10 <= box_center_y <= ey2 + 10):
                is_inside = True
                break
        
        if not is_inside:
            pad = 4
            new_regions.append({
                "x": max(0, x1 - pad),
                "y": max(0, y1 - pad),
                "w": w + pad * 2,
                "h": h + pad * 2,
                "text": text
            })

    # ── Merge nearby gap-fill lines into coherent blocks (same font scale, no dark border/paragraph jump) ──
    if not new_regions:
        return []

    gray_full = np.mean(img_np.astype(np.float32), axis=2)

    def _has_dark_separator(a: dict, b: dict) -> bool:
        ax1, ay1, ax2, ay2 = a["x"], a["y"], a["x"] + a["w"], a["y"] + a["h"]
        bx1, by1, bx2, by2 = b["x"], b["y"], b["x"] + b["w"], b["y"] + b["h"]
        # Check horizontal gap strip for a dark horizontal box/panel line
        gy1, gy2 = min(ay2, by2), max(ay1, by1)
        ox1, ox2 = max(ax1, bx1), min(ax2, bx2)
        if gy2 > gy1 and ox2 - ox1 >= 12:
            band = gray_full[max(0, gy1):min(img_h, gy2), max(0, ox1):min(img_w, ox2)]
            if band.size > 0 and float(np.max(np.mean(band < 95, axis=1))) > 0.65:
                return True
        # Check vertical gap strip for a dark vertical box/panel line
        gx1, gx2 = min(ax2, bx2), max(ax1, bx1)
        oy1, oy2 = max(ay1, by1), min(ay2, by2)
        if gx2 > gx1 and oy2 - oy1 >= 12:
            band = gray_full[max(0, oy1):min(img_h, oy2), max(0, gx1):min(img_w, gx2)]
            if band.size > 0 and float(np.max(np.mean(band < 95, axis=0))) > 0.65:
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
            if max_h <= 2.0 * max(1, min_h) and overlap_x >= 0.35 * min(wa, wb) and -0.35 * min_h <= v_gap <= max_v_gap:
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
            "text": " ".join(r["text"].strip() for r in comp if r.get("text")).strip(),
        })

    return merged_new
