import os
import urllib.request
import logging
import cv2
import numpy as np
import torch
from typing import List

logger = logging.getLogger(__name__)

# Global state for lazy-loading
_sam_predictor = None
_sam_model = None
_sam2_model = None

_SAM2_DEFAULT_WEIGHT = "sam2.1_s.pt"


def get_sam2_checkpoint_path(variant: str = _SAM2_DEFAULT_WEIGHT) -> str:
    """Return path to the SAM 2.1 checkpoint under models/inpainting/sam/ (downloaded on first load)."""
    from core.model_paths import INPAINTING_DIR

    sam_dir = INPAINTING_DIR / "sam"
    sam_dir.mkdir(parents=True, exist_ok=True)
    return str(sam_dir / variant)


def get_sam2_model(variant: str = _SAM2_DEFAULT_WEIGHT):
    """Lazy-load Ultralytics SAM 2.1 Small (92 MB, ~95 ms FP16, ~411 MB VRAM)."""
    global _sam2_model
    if _sam2_model is None:
        from ultralytics import SAM

        ckpt_path = get_sam2_checkpoint_path(variant)
        logger.info(f"Loading SAM 2.1 model from {ckpt_path} ...")
        _sam2_model = SAM(ckpt_path)
        logger.info("SAM 2.1 loaded.")
    return _sam2_model


def predict_sam2_masks(
    image_np: np.ndarray,
    boxes: List[List[int]],
    pad: int = 96,
    use_crop: bool = True,
) -> List[np.ndarray]:
    """
    Fast SAM 2.1 FP16 box-prompted segmentation returning boolean (H, W) masks.
    When *use_crop* is True and there is 1 box, crops tightly around box±pad (~93 ms).
    """
    if not boxes:
        return []
    model = get_sam2_model()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_half = device == "cuda"
    img_h, img_w = image_np.shape[:2]

    if use_crop and len(boxes) == 1 and pad > 0:
        bx1, by1, bx2, by2 = [int(v) for v in boxes[0]]
        cx1, cy1 = max(0, bx1 - pad), max(0, by1 - pad)
        cx2, cy2 = min(img_w, bx2 + pad), min(img_h, by2 + pad)
        crop = image_np[cy1:cy2, cx1:cx2]
        c_box = [bx1 - cx1, by1 - cy1, bx2 - cx1, by2 - cy1]
        res = model.predict(crop, bboxes=[c_box], device=device, half=use_half, verbose=False)[0]
        out = np.zeros((img_h, img_w), dtype=bool)
        if res.masks is not None and len(res.masks.data) > 0:
            m = (res.masks.data[0].detach().cpu().numpy() > 0.5)
            mh, mw = m.shape[:2]
            out[cy1 : cy1 + mh, cx1 : cx1 + mw] = m
        return [out]

    res = model.predict(image_np, bboxes=boxes, device=device, half=use_half, verbose=False)[0]
    masks = []
    if res.masks is not None and len(res.masks.data) > 0:
        for i in range(len(res.masks.data)):
            masks.append(res.masks.data[i].detach().cpu().numpy() > 0.5)
    while len(masks) < len(boxes):
        masks.append(np.zeros((img_h, img_w), dtype=bool))
    return masks


def get_sam_checkpoint_path() -> str:
    """Ensure the SAM vit_b model is downloaded and return its path."""
    from core.model_paths import sam_checkpoint_path
    ckpt = sam_checkpoint_path()
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt_path = str(ckpt)
    if not os.path.exists(ckpt_path):
        url = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
        logger.info(f"Downloading SAM vit_b checkpoint to {ckpt_path} ...")
        try:
            urllib.request.urlretrieve(url, ckpt_path)
            logger.info("SAM checkpoint downloaded successfully.")
        except Exception as e:
            logger.error(f"Failed to download SAM checkpoint: {e}")
            raise

    return ckpt_path

def get_sam_predictor():
    """Lazy load the SAM model and predictor.  Kept in float32 to avoid
    dtype conflicts with downstream models (LaMa inpainter)."""
    global _sam_predictor, _sam_model

    if _sam_predictor is None:
        try:
            from segment_anything import sam_model_registry, SamPredictor
        except ImportError:
            raise ImportError(
                "segment-anything is not installed. "
                "Run: pip install git+https://github.com/facebookresearch/segment-anything.git"
            )

        ckpt_path = get_sam_checkpoint_path()
        logger.info(f"Loading SAM model from {ckpt_path} ...")

        device = "cuda" if torch.cuda.is_available() else "cpu"
        _sam_model = sam_model_registry["vit_b"](checkpoint=ckpt_path)
        _sam_model = _sam_model.to(device)
        # NOTE: intentionally NOT calling .half() — LaMa autocast breaks
        # when SAM leaves fp16 state on the CUDA context.

        _sam_predictor = SamPredictor(_sam_model)
        logger.info("SAM loaded into VRAM (float32).")

    return _sam_predictor

def offload_sam_to_cpu():
    """Move SAM 2.1 weights to CPU RAM (0 MB model/cache VRAM idle) while keeping them cached for faster next chapters."""
    global _sam2_model, _sam_predictor, _sam_model
    changed = False
    if _sam2_model is not None:
        logger.info("Offloading SAM 2.1 Small to CPU RAM (freeing VRAM)...")
        try:
            if getattr(_sam2_model, "predictor", None) is not None:
                _sam2_model.predictor = None
            mdl = getattr(_sam2_model, "model", None)
            if mdl is not None:
                for mod in mdl.modules():
                    cache = getattr(mod, "cache", None)
                    if isinstance(cache, dict):
                        cache.clear()
                mdl.to("cpu")
        except Exception as e:
            logger.warning("SAM 2.1 CPU offload failed (%s); unloading instead.", e)
            _sam2_model = None
        changed = True
    if _sam_predictor is not None or _sam_model is not None:
        _sam_predictor = None
        _sam_model = None
        changed = True
    if changed and torch.cuda.is_available():
        torch.cuda.empty_cache()


def unload_sam():
    """Free SAM 2.1 and legacy SAM from VRAM entirely."""
    global _sam_predictor, _sam_model, _sam2_model
    changed = False
    if _sam2_model is not None:
        logger.info("Unloading SAM 2.1 from VRAM...")
        _sam2_model = None
        changed = True
    if _sam_predictor is not None or _sam_model is not None:
        logger.info("Unloading legacy SAM from VRAM...")
        _sam_predictor = None
        _sam_model = None
        changed = True
    if changed and torch.cuda.is_available():
        torch.cuda.empty_cache()

def sam_from_boxes(predictor, boxes: List[List[int]]):
    """Per-box SAM prediction → list of boolean (H, W) masks."""
    masks = []
    for box in boxes:
        box_np = np.array(box)
        mask, _, _ = predictor.predict(
            box=box_np,
            multimask_output=False,
        )
        masks.append(mask[0])
    return masks

def refine_masks(mask_list, image_shape) -> np.ndarray:
    """Merge boolean masks → dilated + smoothed uint8 mask (0 / 255)."""
    if not mask_list:
        return np.zeros(image_shape[:2], dtype=np.uint8)

    final_mask = np.zeros(image_shape[:2], dtype=np.uint8)
    for m in mask_list:
        final_mask = np.maximum(final_mask, m.astype(np.uint8) * 255)

    kernel = np.ones((5, 5), np.uint8)
    final_mask = cv2.dilate(final_mask, kernel, iterations=1)
    final_mask = cv2.medianBlur(final_mask, 5)

    return final_mask

def generate_bubble_mask_from_regions(image_np: np.ndarray, regions: list) -> np.ndarray:
    """Generate a pixel-perfect bubble mask using SAM 2.1 Small (FP16), falling back to legacy SAM 1 vit_b.

    Returns a uint8 mask (0 / 255) the same size as image_np.
    """
    if not regions:
        return np.zeros(image_np.shape[:2], dtype=np.uint8)

    boxes = [list(r.bbox) for r in regions]
    try:
        sam_masks = predict_sam2_masks(image_np, boxes)
        return refine_masks(sam_masks, image_np.shape)
    except Exception as e:
        logger.warning(f"SAM 2.1 failed ({e}), falling back to legacy SAM vit_b.")

    predictor = get_sam_predictor()
    predictor.set_image(image_np)
    sam_masks = sam_from_boxes(predictor, boxes)
    final_mask = refine_masks(sam_masks, image_np.shape)

    # Free the large per-image embedding immediately
    predictor.reset_image()

    return final_mask


def build_rotated_box_from_mask(
    mask_bool: np.ndarray,
    image_np: np.ndarray,
    pad: int = 3,
    other_boxes: list = None,
) -> dict:
    """Fit a tight rotated rounded rectangle (cv2.minAreaRect) around a boolean SAM mask."""
    ys, xs = np.where(mask_bool)
    if len(xs) < 60:
        return None
    img_h, img_w = image_np.shape[:2]
    pts = np.column_stack([xs, ys]).astype(np.float32)
    (cx, cy), (rw, rh), angle = cv2.minAreaRect(pts)
    if rw < 12 or rh < 12:
        return None
    if rw > rh:
        rw, rh = rh, rw
        angle -= 90.0

    # Derive exact tall-axis tilt angle in PIL CCW degrees (positive = top leans left / bottom right)
    bp_raw = cv2.boxPoints(((cx, cy), (rw, rh), angle))
    order = bp_raw[np.argsort(bp_raw[:, 1])]
    top_mid = (order[0] + order[1]) * 0.5
    bot_mid = (order[2] + order[3]) * 0.5
    vx, vy = float(bot_mid[0] - top_mid[0]), float(bot_mid[1] - top_mid[1])
    pil_deg = float(np.degrees(np.arctan2(vx, vy)))
    if abs(pil_deg) < 4.0:
        pil_deg = 0.0

    eff_pad = max(pad, 5) if min(rw, rh) < 130 else pad
    bw = float(rw + eff_pad * 2)
    bh = float(rh + eff_pad * 2)

    # Gently shrink padding/dimensions if rotated corners leave the image bounds.
    def _corners_for(w_cur: float, h_cur: float, deg: float) -> np.ndarray:
        rad = np.deg2rad(deg)
        c, s = float(np.cos(rad)), float(np.sin(rad))
        hw, hh = w_cur * 0.5, h_cur * 0.5
        # PIL CCW rotation by deg maps local (lx, ly) -> (cx + lx*c + ly*s, cy - lx*s + ly*c)
        loc = np.array([[-hw, -hh], [hw, -hh], [hw, hh], [-hw, hh]], dtype=np.float32)
        rx = cx + loc[:, 0] * c + loc[:, 1] * s
        ry = cy - loc[:, 0] * s + loc[:, 1] * c
        return np.stack([rx, ry], axis=1)

    corners = _corners_for(bw, bh, pil_deg)
    # Clamp shift minimally so box stays inside [2..img_w-3, 2..img_h-3]
    min_x, max_x = float(corners[:, 0].min()), float(corners[:, 0].max())
    min_y, max_y = float(corners[:, 1].min()), float(corners[:, 1].max())
    if min_x < 2:
        cx += (2 - min_x)
    elif max_x > img_w - 3:
        cx -= (max_x - (img_w - 3))
    if min_y < 2:
        cy += (2 - min_y)
    elif max_y > img_h - 3:
        cy -= (max_y - (img_h - 3))
    # Cap bw/bh if still wider/taller than image
    corners = _corners_for(bw, bh, pil_deg)
    span_w = float(corners[:, 0].max() - corners[:, 0].min())
    span_h = float(corners[:, 1].max() - corners[:, 1].min())
    if span_w > img_w - 6 or span_h > img_h - 6:
        sc = min((img_w - 6) / max(1.0, span_w), (img_h - 6) / max(1.0, span_h))
        bw *= sc
        bh *= sc
    cx = max(bw * 0.25 + 2, min(img_w - 3 - bw * 0.25, cx))
    cy = max(bh * 0.25 + 2, min(img_h - 3 - bh * 0.25, cy))

    # Reject if rotated box heavily collides with an already-existing neighbor region (> 30% of neighbor area)
    if other_boxes:
        poly_c = _corners_for(bw, bh, pil_deg).astype(np.int32)
        for ox1, oy1, ox2, oy2 in other_boxes:
            o_area = max(1.0, float((ox2 - ox1) * (oy2 - oy1)))
            ix1 = max(0, int(max(poly_c[:, 0].min(), ox1)))
            iy1 = max(0, int(max(poly_c[:, 1].min(), oy1)))
            ix2 = min(img_w, int(min(poly_c[:, 0].max(), ox2)))
            iy2 = min(img_h, int(min(poly_c[:, 1].max(), oy2)))
            if ix2 > ix1 and iy2 > iy1:
                pm = np.zeros((iy2 - iy1, ix2 - ix1), dtype=np.uint8)
                cv2.fillPoly(pm, [poly_c - np.array([ix1, iy1], dtype=np.int32)], 255)
                if float(np.sum(pm > 0)) > 0.30 * o_area:
                    # Try falling back to tighter unpadded fit once before refusing
                    bw = max(float(rw), bw - pad * 2)
                    bh = max(float(rh), bh - pad * 2)
                    poly_c = _corners_for(bw, bh, pil_deg).astype(np.int32)
                    break

    # Decide light vs dark interior fill using median luminance of non-ink mask pixels
    m_u8 = mask_bool.astype(np.uint8) * 255
    er = cv2.erode(m_u8, np.ones((7, 7), np.uint8))
    if not np.any(er):
        er = m_u8
    gray = cv2.cvtColor(image_np, cv2.COLOR_RGB2GRAY) if image_np.ndim == 3 else image_np
    med_luma = float(np.median(gray[er > 0]))
    bg_color = [0, 0, 0] if med_luma < 100.0 else [255, 255, 255]

    bw_i = max(16, int(round(bw)))
    bh_i = max(16, int(round(bh)))
    border_w = max(3, min(6, int(round(min(bw_i, bh_i) * 0.032))))
    radius = max(10, min(26, int(round(min(bw_i, bh_i) * 0.18))))
    poly_final = np.round(_corners_for(bw_i, bh_i, pil_deg)).astype(int).tolist()
    return {
        "cx": round(float(cx), 2),
        "cy": round(float(cy), 2),
        "w": bw_i,
        "h": bh_i,
        "angle": round(float(pil_deg), 2),
        "radius": int(radius),
        "border_w": int(border_w),
        "bg_color": bg_color,
        "poly": poly_final,
    }


def apply_continuous_sam_fallback(page_data_list: list, pad: int = 3) -> int:
    """
    Phase 1.5: After ALL pages finish Phase 1 detection/OCR/SFX filtering and YOLO/OCR are unloaded,
    load SAM 2.1 Small ONCE, process every surviving (bubble_id == -1 + sam_prompt_box) region
    continuously across all pages, fit tight rotated rounded rectangles, then unload SAM ONCE.
    Returns the number of rescued regions.
    """
    jobs = []
    for p_data in page_data_list:
        image = p_data.get("image")
        regions = p_data.get("regions") or []
        valid_regions = p_data.get("valid_regions")
        if image is None or not regions:
            continue
        target_regs = valid_regions if valid_regions is not None else regions
        for reg in target_regs:
            pbox = getattr(reg, "sam_prompt_box", None)
            if pbox is None or getattr(reg, "bubble_id", -1) != -1 or getattr(reg, "skip_inpaint", False):
                continue
            jobs.append((p_data, reg, tuple(int(v) for v in pbox)))

    if not jobs:
        return 0

    rescued = 0
    logger.info("━━━ Phase 1.5: Running continuous SAM 2.1 Small fallback on %d region(s)...", len(jobs))
    try:
        # Warm/load SAM 2.1 Small ONCE across the whole batch
        get_sam2_model()
        img_cache = {}
        for p_data, reg, pbox in jobs:
            page_key = id(p_data)
            if page_key not in img_cache:
                img_cache[page_key] = np.asarray(p_data["image"].convert("RGB"))
            img_np = img_cache[page_key]
            img_h, img_w = img_np.shape[:2]
            bx1 = max(0, pbox[0])
            by1 = max(0, pbox[1])
            bx2 = min(img_w, pbox[2])
            by2 = min(img_h, pbox[3])
            if bx2 - bx1 < 20 or by2 - by1 < 20:
                reg.sam_prompt_box = None
                continue
            m_bool = predict_sam2_masks(img_np, [[bx1, by1, bx2, by2]], pad=96, use_crop=True)[0]
            m_area = int(np.sum(m_bool))
            p_area = max(1, (bx2 - bx1) * (by2 - by1))
            r_area = max(1, reg.w * reg.h)
            if m_area < 0.25 * r_area or m_area > 3.5 * p_area:
                reg.sam_prompt_box = None
                continue
            other_boxes = [
                o.bbox for o in (p_data.get("valid_regions") or p_data.get("regions") or [])
                if o is not reg
            ]
            rbox = build_rotated_box_from_mask(m_bool, img_np, pad=pad, other_boxes=other_boxes)
            if rbox is not None:
                used_bids = [
                    getattr(o, "bubble_id", -1)
                    for o in (p_data.get("regions") or [])
                    if getattr(o, "bubble_id", -1) != -1
                ]
                next_bid = (max(used_bids) + 1) if used_bids else 100
                reg.rotated_box = rbox
                reg.mask_pts = rbox["poly"]
                reg.bubble_id = next_bid
                reg.is_bubble_text = True
                rescued += 1
            reg.sam_prompt_box = None
    except Exception as e:
        logger.warning("Continuous SAM 2.1 Small fallback failed (%s); continuing with box_border.", e)
        for _pd, reg, _pb in jobs:
            reg.sam_prompt_box = None
    finally:
        offload_sam_to_cpu()

    logger.info("  Continuous SAM 2.1 Small fallback rescued %d / %d missed bubble(s).", rescued, len(jobs))
    return rescued
