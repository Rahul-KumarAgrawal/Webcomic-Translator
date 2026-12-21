"""Modular OCR engine implementations and symbol fallback."""

import logging
from typing import List

import numpy as np
from PIL import Image, ImageOps

from core.model_paths import ocr_path
from core.pipeline.types import BubbleRegion

logger = logging.getLogger("core.inpainter")


def load_qwen3_vl_model(device: str = "cuda", min_pixels: int = 16 * 32 * 32, max_pixels: int = 384 * 32 * 32):
    """Load local Qwen3-VL-2B-Instruct (4-bit BNB NF4) and its AutoProcessor."""
    import torch
    import torch.nn as nn
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    model_dir = ocr_path("qwen3-vl-2b-4bit")
    if not (model_dir / "model.safetensors").exists():
        logger.info("[Qwen3-VL] Local 4-bit weights missing at %s; downloading...", model_dir)
        from huggingface_hub import snapshot_download

        model_dir.mkdir(parents=True, exist_ok=True)
        snapshot_download(repo_id="unsloth/Qwen3-VL-2B-Instruct-bnb-4bit", local_dir=str(model_dir))

    logger.info("[Modular] [VRAM] Loading Qwen3-VL-2B-Instruct (4-bit NF4)...")
    processor = AutoProcessor.from_pretrained(
        str(model_dir),
        min_pixels=min_pixels,
        max_pixels=max_pixels,
        local_files_only=True,
    )
    if hasattr(processor, "tokenizer"):
        processor.tokenizer.padding_side = "left"

    # In transformers 5.x + Qwen3VL, `visual` sits under `model.visual`, so
    # checkpoint `llm_int8_skip_modules` ("visual") must also include "model.visual"
    # to prevent transformers from wrapping bfloat16 vision layers into Linear4bit (uint8).
    model_cfg = AutoConfig.from_pretrained(str(model_dir), local_files_only=True)
    qc = getattr(model_cfg, "quantization_config", None)
    if isinstance(qc, dict):
        skips = list(qc.get("llm_int8_skip_modules") or [])
        for extra in (
            "model.visual",
            "model.visual.merger",
            "model.visual.deepstack_merger_list",
            "model.multi_modal_projector",
        ):
            if extra not in skips:
                skips.append(extra)
        qc["llm_int8_skip_modules"] = skips

    load_kwargs = {
        "config": model_cfg,
        "attn_implementation": "sdpa",
        "low_cpu_mem_usage": True,
        "local_files_only": True,
    }
    if str(device).startswith("cuda"):
        load_kwargs["device_map"] = "auto"

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(model_dir), **load_kwargs
    ).eval()

    # Unwrap any unquantized 2D float weights that transformers 5.x wraps as Linear4bit
    for _pname, parent in list(model.named_modules()):
        for child_name, mod in list(parent.named_children()):
            if type(mod).__name__ == "Linear4bit" and getattr(mod, "weight", None) is not None:
                w = mod.weight
                if w.ndim == 2 and w.shape[1] != 1 and w.is_floating_point():
                    lin = nn.Linear(
                        w.shape[1], w.shape[0], bias=(mod.bias is not None), device=w.device, dtype=w.dtype
                    )
                    with torch.no_grad():
                        lin.weight.copy_(w)
                        if mod.bias is not None:
                            lin.bias.copy_(mod.bias)
                    setattr(parent, child_name, lin)

    logger.info("[Modular] Qwen3-VL-2B (4-bit) loaded.")
    return model, processor


def unload_qwen3_vl_model(model=None, processor=None) -> None:
    """Release Qwen3-VL-2B references and flush CUDA cache."""
    import gc
    import torch

    if model is not None:
        del model
    if processor is not None:
        del processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class OCRMixin:
    """OCR engine dispatch targets and symbol-recovery fallback for Inpainter."""

    def _fallback_symbol_ocr(self, image: Image.Image, regions: List[BubbleRegion], ocr_engine: str) -> List[BubbleRegion]:
        """Recover punctuation (!, ?, ., ~, etc.) for empty OCR regions via high-contrast crops."""
        import re

        for r in regions:
            if r.source_text and r.source_text.strip():
                continue

            x1, y1, x2, y2 = r.bbox
            pad = 15
            w_orig, h_orig = image.size
            crop_rect = (max(0, x1 - pad), max(0, y1 - pad), min(w_orig, x2 + pad), min(h_orig, y2 + pad))
            crop_pil = ImageOps.autocontrast(image.crop(crop_rect).convert("L"), cutoff=0)

            w, h = crop_pil.size
            if w > 0 and h > 0:
                crop_pil = crop_pil.resize((w * 4, h * 4), resample=Image.LANCZOS)

            def try_paddle():
                try:
                    from core.paddleocr_wrapper import get_paddle_ocr, get_ppocr_v5

                    ocr = get_ppocr_v5("en") or get_paddle_ocr("en")
                    if ocr:
                        crop_np = np.array(crop_pil.convert("RGB"))[:, :, ::-1]
                        result = ocr.ocr(crop_np, cls=False)
                        if result and result[0]:
                            return " ".join([line[1][0] for line in result[0] if line])
                except Exception as e:
                    logger.debug(f"Paddle fallback failed: {e}")
                return ""

            def try_easyocr():
                try:
                    from core.easyocr_wrapper import get_easyocr_reader

                    reader = get_easyocr_reader(["en"])
                    if reader:
                        crop_np = np.array(crop_pil.convert("RGB"))
                        results = reader.readtext(crop_np, detail=0, paragraph=False)
                        if results:
                            return " ".join(results)
                except Exception as e:
                    logger.debug(f"EasyOCR fallback failed: {e}")
                return ""

            if ocr_engine == "easyocr":
                text = try_easyocr() or try_paddle()
            else:
                text = try_paddle() or try_easyocr()

            if text:
                text = text.replace("I", "!").replace("l", "!").replace("1", "!")
                text = re.sub(
                    r"[^\!\?\.\~\·\,\;\'\"\(\)\[\]\{\}\-\—\–\¿\¡\«\»\‹\›\‽\⸘\。\、\・\！\？\：\；\「\」\『\』\【\】\《\》\〈\〉\〔\〕\❤\♡\♥\★\☆\♪\♫\✓\✔\✕\✖\✗\✘\s]",
                    "",
                    text,
                ).strip()
                if text:
                    r.source_text = text
                    r.confidence = 0.5
                    logger.info(f"[Inpainter] Symbol fallback recovered: '{r.source_text}'")

        return regions

    def _run_pororo_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Elite Ogkalu ONNX Pororo Engine (CRAFT + BrainOCR)."""
        import onnxruntime as ort

        try:
            pororo_dir = ocr_path("pororo")
            craft_path = pororo_dir / "craft.onnx"
            brain_path = pororo_dir / "brainocr.onnx"

            if not craft_path.exists() or not brain_path.exists():
                raise FileNotFoundError(f"Ogkalu Pororo models missing at: {pororo_dir}")

            if not hasattr(self, "_pororo_brain_sess"):
                sess_options = ort.SessionOptions()
                sess_options.log_severity_level = 3
                providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
                logger.info("[Modular] [VRAM] Loading Pororo OCR models (ONNX)...")
                self._pororo_brain_sess = ort.InferenceSession(str(brain_path), sess_options, providers=providers)
                self._pororo_craft_sess = ort.InferenceSession(str(craft_path), sess_options, providers=providers)

            for region in regions:
                crop = ImageOps.expand(region.crop(image).convert("L"), border=20, fill="white")
                w, h = crop.size
                new_w = int(w * (64 / h))
                crop = crop.resize((new_w, 64), Image.LANCZOS)

                img_np = np.expand_dims(np.expand_dims(np.array(crop).astype(np.float32) / 255.0, 0), 0)
                inputs = {self._pororo_brain_sess.get_inputs()[0].name: img_np}
                _ = self._pororo_brain_sess.run(None, inputs)[0]

                try:
                    if not hasattr(np, "bool"):
                        np.bool = bool
                    if not hasattr(np, "float"):
                        np.float = float
                    if not hasattr(np, "int"):
                        np.int = int

                    import PIL.Image
                    if not hasattr(PIL.Image, "ANTIALIAS"):
                        PIL.Image.ANTIALIAS = PIL.Image.LANCZOS
                    if not hasattr(PIL.Image, "Resampling"):
                        class MockResampling:
                            LANCZOS = PIL.Image.LANCZOS
                        PIL.Image.Resampling = MockResampling

                    import torchvision.models.vgg
                    if not hasattr(torchvision.models.vgg, "model_urls"):
                        torchvision.models.vgg.model_urls = {
                            "vgg16_bn": "https://download.pytorch.org/models/vgg16_bn-6c64b313.pth"
                        }

                    import prrocr
                    if not hasattr(self, "_prrocr_engine"):
                        self._prrocr_engine = prrocr.ocr(
                            lang="ja" if self.cfg.get("source_lang") == "jpn_Jpan" else "ko"
                        )
                    region.source_text = " ".join(self._prrocr_engine(np.array(region.crop(image))))
                except Exception as e:
                    logger.warning(f"[Pororo] Decoder failed: {e}")
                    region.source_text = ""
            return regions
        except Exception as e:
            logger.error(f"[Pororo] Elite Engine failed: {e}")
            raise

    @staticmethod
    def _prepare_ocr_crop(
        image: Image.Image, region: BubbleRegion, expand_px: int = 4, border: int = 10
    ) -> Image.Image:
        """
        Crop *region* with slight context expansion and pad with its border median color
        so edge glyphs are not clipped when resized by vision OCR models.
        """
        img_w, img_h = image.size
        cx1 = max(0, region.x - expand_px)
        cy1 = max(0, region.y - expand_px)
        cx2 = min(img_w, region.x + region.w + expand_px)
        cy2 = min(img_h, region.y + region.h + expand_px)
        if cx2 <= cx1 or cy2 <= cy1:
            return ImageOps.expand(region.crop(image).convert("RGB"), border=border, fill="white")

        crop_pil = image.crop((cx1, cy1, cx2, cy2)).convert("RGB")
        crop_np = np.array(crop_pil)
        edge_pixels = np.concatenate(
            [crop_np[0, :], crop_np[-1, :], crop_np[:, 0], crop_np[:, -1]], axis=0
        )
        fill_color = tuple(int(c) for c in np.median(edge_pixels, axis=0))
        return ImageOps.expand(crop_pil, border=border, fill=fill_color)

    @staticmethod
    def _upscale_and_pad_crop(
        crop_pil: Image.Image,
        border: int = 10,
        fill_color: tuple = None,
        upscale_small: bool = False,
        upscale_factor: float = 2.0,
    ) -> Image.Image:
        """Optionally upscale small text crops and pad with background color."""
        cw, ch = crop_pil.size
        if upscale_small and upscale_factor > 1.0 and cw > 0 and ch > 0:
            # Upscale small/narrow crops (matching paddle/easyocr super-res behavior)
            if min(cw, ch) < 80 or (cw * ch) < 40000:
                scale = min(float(upscale_factor), 2.5)
                if (cw * scale) * (ch * scale) <= 320000:
                    nw = max(1, int(round(cw * scale)))
                    nh = max(1, int(round(ch * scale)))
                    crop_pil = crop_pil.resize((nw, nh), resample=Image.LANCZOS)
        if fill_color is None:
            crop_np = np.asarray(crop_pil)
            edge_pixels = np.concatenate(
                [crop_np[0, :], crop_np[-1, :], crop_np[:, 0], crop_np[:, -1]], axis=0
            )
            fill_color = tuple(int(c) for c in np.median(edge_pixels, axis=0))
        return ImageOps.expand(crop_pil, border=border, fill=fill_color)

    @staticmethod
    def _clean_bubble_crop_interior(
        crop_pil: Image.Image,
        region: BubbleRegion = None,
        crop_origin: tuple = (0, 0),
        min_bg_frac: float = 0.25,
    ) -> tuple:
        """
        Clean non-text border/artwork clutter from a speech-bubble crop in a
        comic-agnostic, scale-invariant way:
          1) Primary: if *region* carries a full-span ML text segmentation polygon
             (`region.text_mask_pts`), mask out everything outside it using the
             bubble's interior median color. Works identically across any resolution,
             language, bubble shape, or art style.
          2) Fallback (no/partial text polygon): topologically remove exterior
             background pockets touching the crop border and border-connected
             hollow curves/arcs/bars (no hardcoded pixel-size thresholds).
        Returns (cleaned_rgb_pil, fill_color_rgb_or_None).
        """
        rgb = crop_pil if crop_pil.mode == "RGB" else crop_pil.convert("RGB")
        w, h = rgb.size
        if w < 16 or h < 16:
            return rgb, None

        arr = np.asarray(rgb, dtype=np.float32)

        try:
            import cv2
        except Exception:
            bg = np.median(arr.reshape(-1, 3), axis=0)
            return rgb, tuple(int(c) for c in np.clip(bg, 0, 255))

        # ── Pass 1: Scale-invariant topological border/notch/pocket cleanup ──
        # Runs BEFORE text_mask_pts so border-connected bubble notches (e.g. cloud/double-lobed
        # V/Λ notches), corner arcs, panel bars, and exterior pockets are erased while they
        # still touch the crop edge (never prematurely disconnected by polygon masking).
        bg = np.median(arr.reshape(-1, 3), axis=0)
        fill_color = tuple(int(c) for c in np.clip(bg, 0, 255))
        diff = np.linalg.norm(arr - bg, axis=2)

        is_bg = (diff <= 42.0).astype(np.uint8)
        n_bg, bg_labels, bg_stats, _ = cv2.connectedComponentsWithStats(is_bg, connectivity=4)
        if n_bg > 1:
            bg_areas = bg_stats[1:, cv2.CC_STAT_AREA]
            main_bg_id = int(np.argmax(bg_areas)) + 1
            main_bg_area = int(bg_stats[main_bg_id, cv2.CC_STAT_AREA])
            if main_bg_area >= min_bg_frac * w * h:
                ink = (diff > 45.0).astype(np.uint8)
                n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)

                # Detect edges that clip across a real line of text (>= 2 distinct non-corner
                # ink components touching the same single edge, e.g. a clipped horizontal row
                # "迷宫传送口。" or vertical column). Never treat background pockets trapped
                # between those clipped characters as exterior bubble cutouts.
                edge_noncorner = {"L": 0, "R": 0, "T": 0, "B": 0}
                for cid in range(1, n_cc):
                    cx, cy, cw, ch, c_area = cc_stats[cid]
                    if c_area < 20:
                        continue
                    tl = cx == 0
                    tr = (cx + cw) >= w
                    tt = cy == 0
                    tb = (cy + ch) >= h
                    if (tl or tr) and (tt or tb):
                        continue  # corner component, not a clipped text line
                    if tl:
                        edge_noncorner["L"] += 1
                    if tr:
                        edge_noncorner["R"] += 1
                    if tt:
                        edge_noncorner["T"] += 1
                    if tb:
                        edge_noncorner["B"] += 1
                clipped_edges = {k for k, cnt in edge_noncorner.items() if cnt >= 2}

                # Any background pocket != main_bg_id touching an unclipped crop border is exterior
                # (enclosed holes inside glyphs like 口/日/這 never touch the crop border).
                ext_bg_mask = np.zeros((h, w), dtype=bool)
                for bid in range(1, n_bg):
                    if bid == main_bg_id:
                        continue
                    bx, by, bw, bh, _b_area = bg_stats[bid]
                    bl_t = bx == 0
                    br_t = (bx + bw) >= w
                    bt_t = by == 0
                    bb_t = (by + bh) >= h
                    if not (bl_t or br_t or bt_t or bb_t):
                        continue
                    # Skip pockets sitting strictly on a single text-clipped edge
                    is_corner_p = (bl_t or br_t) and (bt_t or bb_t)
                    if not is_corner_p:
                        if (
                            (bl_t and "L" in clipped_edges)
                            or (br_t and "R" in clipped_edges)
                            or (bt_t and "T" in clipped_edges)
                            or (bb_t and "B" in clipped_edges)
                        ):
                            continue
                    ext_bg_mask |= bg_labels == bid

                ext_touch = (
                    cv2.dilate(ext_bg_mask.astype(np.uint8), np.ones((5, 5), dtype=np.uint8)) > 0
                    if ext_bg_mask.any()
                    else None
                )

                erase_mask = ext_bg_mask.copy()
                crop_area = float(max(1, w * h))
                for cid in range(1, n_cc):
                    cx, cy, cw, ch, c_area = cc_stats[cid]
                    if c_area == 0:
                        continue
                    tl = cx == 0
                    tr = (cx + cw) >= w
                    tt = cy == 0
                    tb = (cy + ch) >= h
                    tx = tl or tr
                    ty = tt or tb
                    if not (tx or ty):
                        continue

                    fill_ratio = c_area / max(1, cw * ch)
                    area_frac = c_area / crop_area
                    w_frac = cw / max(1, w)
                    h_frac = ch / max(1, h)
                    cc_m = cc_labels == cid
                    on_clipped_only = (not (tx and ty)) and (
                        (tl and "L" in clipped_edges)
                        or (tr and "R" in clipped_edges)
                        or (tt and "T" in clipped_edges)
                        or (tb and "B" in clipped_edges)
                    )

                    # Purely scale-invariant structural rules:
                    # 1) Outline/artwork/notch sealing an exterior background pocket
                    is_wall_to_ext = (
                        (not on_clipped_only)
                        and (ext_touch is not None)
                        and bool(np.any(cc_m & ext_touch))
                        and (fill_ratio < 0.42 or area_frac <= 0.045)
                    )
                    # 2) Corner-touching hollow curve/frame or small corner arc
                    is_corner_arc = tx and ty and (
                        (fill_ratio < 0.38 and area_frac <= 0.08)
                        or (fill_ratio < 0.65 and area_frac <= 0.045)
                    )
                    # 3) Wide thin top/bottom panel border bar
                    is_panel_bar = ty and (w_frac >= 0.50) and (h_frac <= 0.10) and (area_frac <= 0.08)
                    # 4) Thin side-edge sliver hugging left/right crop border
                    is_side_sliver = (not on_clipped_only) and tx and (w_frac <= 0.05) and (area_frac <= 0.015)

                    if is_wall_to_ext or is_corner_arc or is_panel_bar or is_side_sliver:
                        erase_mask |= cc_m

                if erase_mask.any():
                    kept_ink = (ink > 0) & ~erase_mask
                    paint_mask = cv2.dilate(erase_mask.astype(np.uint8), np.ones((3, 3), dtype=np.uint8)) > 0
                    paint_mask &= ~kept_ink
                    out_arr = np.asarray(rgb).copy()
                    out_arr[paint_mask] = fill_color
                    rgb = Image.fromarray(out_arr)
                    arr = np.asarray(rgb, dtype=np.float32)

        # ── Pass 2: Exact ML text segmentation polygon (resolution- & style-independent) ──
        t_pts_raw = getattr(region, "text_mask_pts", None) if region is not None else None
        if t_pts_raw and len(t_pts_raw) >= 3:
            ox, oy = crop_origin
            pts = np.asarray(t_pts_raw, dtype=np.float32).copy()
            pts[:, 0] -= ox
            pts[:, 1] -= oy
            poly_w = float(pts[:, 0].max() - pts[:, 0].min())
            poly_h = float(pts[:, 1].max() - pts[:, 1].min())
            # Guard against partial polygons left behind when two text boxes merged
            if poly_w >= 0.78 * max(1, region.w) and poly_h >= 0.78 * max(1, region.h):
                text_mask = np.zeros((h, w), dtype=np.uint8)
                cv2.fillPoly(text_mask, [np.round(pts).astype(np.int32)], 255)
                if np.sum(text_mask > 0) >= 0.20 * w * h:
                    inside_px = arr[text_mask > 0]
                    bg = np.median(inside_px, axis=0)
                    fill_color = tuple(int(c) for c in np.clip(bg, 0, 255))
                    out_arr = np.asarray(rgb).copy()
                    out_arr[text_mask == 0] = fill_color
                    rgb = Image.fromarray(out_arr)

        return rgb, fill_color

    @staticmethod
    def _split_vertical_cjk_columns(
        crop_pil: Image.Image,
        clean_interior: bool = True,
        region: BubbleRegion = None,
        crop_origin: tuple = (0, 0),
    ) -> tuple:
        """
        Split a vertical multi-column CJK bubble crop into tight per-column crops
        ordered right-to-left (RTL), keeping a single BubbleRegion downstream.
        Handles both clean ink-free vertical gutters and mixed-size side columns
        slightly touching a taller main column.
        Returns (column_crops_rtl, bg_fill_rgb).
        """
        if clean_interior:
            rgb, clean_fill = OCRMixin._clean_bubble_crop_interior(
                crop_pil, region=region, crop_origin=crop_origin
            )
        else:
            rgb = crop_pil if crop_pil.mode == "RGB" else crop_pil.convert("RGB")
            clean_fill = None
        w, h = rgb.size
        if w < 36 or h < 48 or (h / max(1, w)) < 0.65:
            return [rgb], clean_fill

        arr = np.asarray(rgb, dtype=np.float32)
        bg = np.median(arr.reshape(-1, 3), axis=0)
        fill_color = clean_fill if clean_fill is not None else tuple(int(c) for c in np.clip(bg, 0, 255))
        diff = np.linalg.norm(arr - bg, axis=2)
        ink = diff > 55.0

        total_ink = int(ink.sum())
        if total_ink < 30:
            return [rgb], fill_color

        # Guard against edge-attached dark frames (e.g. thick bubble outlines touching crop edge)
        # by ignoring border strips that are almost completely solid (>88% ink).
        col_sum = ink.sum(axis=0)
        row_sum = ink.sum(axis=1)
        valid_col = col_sum < int(0.88 * h)
        valid_row = row_sum < int(0.88 * w)
        if valid_col.sum() < 24 or valid_row.sum() < 24:
            return [rgb], fill_color

        col_sum_clean = np.where(valid_col, col_sum, 0)
        # Reject clearly horizontal multi-line bubbles where wide horizontal lines
        # span most of the width separated by full-width blank horizontal rows.
        active_xs = np.where(col_sum_clean >= 2)[0]
        if len(active_xs) < 20:
            return [rgb], fill_color
        tx1, tx2 = int(active_xs[0]), int(active_xs[-1]) + 1
        tw = tx2 - tx1
        if tw < 30:
            return [rgb], fill_color

        # Build clean active-column runs (ignore isolated 1-2px edge specks)
        def _runs_from_mask(mask, min_w=1):
            out = []
            in_r = False
            s = 0
            for idx, val in enumerate(mask):
                if val and not in_r:
                    s = idx
                    in_r = True
                elif not val and in_r:
                    if idx - s >= min_w:
                        out.append((s, idx))
                    in_r = False
            if in_r and len(mask) - s >= min_w:
                out.append((s, len(mask)))
            return out

        def _drop_edge_specks(runs):
            kept = []
            for rx1, rx2 in runs:
                rw = rx2 - rx1
                sub_ink = int(ink[:, rx1:rx2].sum())
                # Drop 1-3px slivers sitting right on the crop edge (bubble outline artifacts)
                if rw <= 4 and (rx1 <= 2 or rx2 >= w - 2) and sub_ink < 60:
                    continue
                if rw < 4 or sub_ink < 20:
                    continue
                kept.append((rx1, rx2))
            return kept

        def _col_y_span(rx1, rx2):
            sub = ink[:, rx1:rx2]
            ys = np.where(sub.sum(axis=1) >= 1)[0]
            if len(ys) == 0:
                return 0, 0, 0
            return int(ys[0]), int(ys[-1]) + 1, int(ys[-1] - ys[0] + 1)

        # Quick horizontal-text guard: if most columns span ~same height with >0
        # clean horizontal line gutters across >65% of the width, leave unsplit.
        sub_row_sum = ink[:, tx1:tx2].sum(axis=1)
        active_ys = np.where(sub_row_sum >= 2)[0]
        if len(active_ys) < 20:
            return [rgb], fill_color
        ty1, ty2 = int(active_ys[0]), int(active_ys[-1]) + 1
        th = ty2 - ty1
        if th < 32 or (th / max(1, tw)) < 0.70:
            return [rgb], fill_color

        # Restrict ink mask to content box for accurate span/valley checks
        sub_col_sum = col_sum_clean.copy()
        sub_col_sum[:tx1] = 0
        sub_col_sum[tx2:] = 0

        # Step 1: Split on clean vertical gutters (<= 1 ink px) wide enough not to slice a glyph's radicals
        raw_runs = _drop_edge_specks(_runs_from_mask(sub_col_sum >= 2, min_w=1))
        if not raw_runs:
            return [rgb], fill_color

        # Merge pairs separated only by narrow intra-character radical gaps
        merged_runs = [raw_runs[0]]
        for rx1, rx2 in raw_runs[1:]:
            px1, px2 = merged_runs[-1]
            gap = rx1 - px2
            min_rw = min(px2 - px1, rx2 - rx1)
            _, _, ph = _col_y_span(px1, px2)
            _, _, ch_r = _col_y_span(rx1, rx2)
            min_gap = max(3, int(0.14 * min_rw))
            # If both sides are tiny radical slivers (< 10px wide), keep them merged
            if gap < min_gap or (min_rw < 10 and gap <= 6 and max(ph, ch_r) < 36):
                merged_runs[-1] = (px1, rx2)
            else:
                merged_runs.append((rx1, rx2))

        # Step 2: Check each merged run for a tall main column glued (by 1-2px touching stroke)
        # to a much shorter side wing (e.g. "這" tail touching small "呀" in a mixed-size bubble).
        final_runs = []
        for rx1, rx2 in merged_runs:
            rw = rx2 - rx1
            if rw < 28:
                final_runs.append((rx1, rx2))
                continue

            # Identify core (tall dense column) vs potential low-span side wings
            def _try_split_wing(start_x, end_x):
                loc_cnt = col_sum_clean[start_x:end_x]
                loc_w = end_x - start_x
                if loc_w < 28:
                    return [(start_x, end_x)]
                # Compute spans inside [start_x, end_x)
                loc_spans = np.zeros(loc_w, dtype=np.int32)
                loc_ymin = np.full(loc_w, h, dtype=np.int32)
                loc_ymax = np.zeros(loc_w, dtype=np.int32)
                for i in range(loc_w):
                    ys = np.where(ink[ty1:ty2, start_x + i])[0]
                    if len(ys):
                        loc_ymin[i] = int(ys[0]) + ty1
                        loc_ymax[i] = int(ys[-1]) + 1 + ty1
                        loc_spans[i] = int(ys[-1] - ys[0] + 1)
                m_cnt = int(loc_cnt.max())
                m_span = int(loc_spans.max())
                if m_cnt < 30 or m_span < 50:
                    return [(start_x, end_x)]
                core_mask = (loc_spans >= int(0.60 * m_span)) & (loc_cnt >= int(0.35 * m_cnt))
                core_idx = np.where(core_mask)[0]
                if len(core_idx) < 8:
                    return [(start_x, end_x)]
                c_left = int(core_idx[0])
                c_right = int(core_idx[-1]) + 1
                c_w = c_right - c_left
                if m_span < 1.8 * c_w:
                    return [(start_x, end_x)]

                pieces = []
                # Left side wing?
                if c_left >= 10:
                    # Trim 1-2px transition bridge immediately adjacent to core
                    w_end = c_left
                    while w_end > 0 and loc_spans[w_end - 1] > 0.50 * m_span:
                        w_end -= 1
                    if w_end >= 10:
                        w_span = int(loc_spans[:w_end].max())
                        w_cnt_max = int(loc_cnt[:w_end].max())
                        w_ink = int(ink[ty1:ty2, start_x : start_x + w_end].sum())
                        if w_span <= 0.45 * m_span and w_cnt_max <= 0.35 * m_cnt and w_ink >= 35:
                            # Confirm zero/negligible ink outside the wing's vertical band
                            pieces.extend(_try_split_wing(start_x, start_x + w_end))
                            c_start_abs = start_x + w_end
                        else:
                            c_start_abs = start_x
                    else:
                        c_start_abs = start_x
                else:
                    c_start_abs = start_x

                # Right side wing?
                if (loc_w - c_right) >= 10:
                    w_start = c_right
                    while w_start < loc_w and loc_spans[w_start] > 0.50 * m_span:
                        w_start += 1
                    if (loc_w - w_start) >= 10:
                        w_span = int(loc_spans[w_start:].max())
                        w_cnt_max = int(loc_cnt[w_start:].max())
                        w_ink = int(ink[ty1:ty2, start_x + w_start : end_x].sum())
                        if w_span <= 0.45 * m_span and w_cnt_max <= 0.35 * m_cnt and w_ink >= 35:
                            pieces.append((c_start_abs, start_x + w_start))
                            pieces.extend(_try_split_wing(start_x + w_start, end_x))
                            return pieces
                if pieces:
                    pieces.append((c_start_abs, end_x))
                    return pieces
                return [(start_x, end_x)]

            final_runs.extend(_try_split_wing(rx1, rx2))

        if len(final_runs) <= 1:
            return [rgb], fill_color

        # Sanity check: reject false split if pieces look like a horizontal sentence sliced up
        # (i.e. many tiny uniform-height fragments with very small gaps)
        if len(final_runs) > 6:
            return [rgb], fill_color

        # Build tight per-column crops ordered right-to-left (RTL)
        col_crops = []
        for rx1, rx2 in sorted(final_runs, key=lambda pair: -pair[0]):
            cy1, cy2, ch_c = _col_y_span(rx1, rx2)
            if ch_c < 6 or (rx2 - rx1) < 5:
                continue
            pad = 2
            crop = rgb.crop(
                (max(0, rx1 - pad), max(0, cy1 - pad), min(w, rx2 + pad), min(h, cy2 + pad))
            )
            col_crops.append(crop)

        if len(col_crops) <= 1:
            return [rgb], fill_color
        return col_crops, fill_color

    def _build_line_aware_crops(
        self,
        image: Image.Image,
        regions: List[BubbleRegion],
        expand_px: int = 4,
        border: int = 10,
        split_vertical_cjk: bool = False,
        upscale_small: bool = False,
        upscale_factor: float = 2.0,
    ) -> tuple:
        """
        Build OCR crops for *regions*, expanding multi-line horizontal prose blocks into
        per-line crops (and optionally vertical multi-column CJK bubbles into RTL column crops)
        so single-bubble manga OCR models never truncate or collapse.
        Returns (crops, region_slices) where region_slices maps each region index to (start, end).
        """
        crops = []
        region_slices = []
        for region in regions:
            prose_lines = getattr(region, "_prose_lines", None)
            start = len(crops)
            if prose_lines:
                for lx1, ly1, lx2, ly2 in prose_lines:
                    line_reg = BubbleRegion(
                        x=lx1, y=ly1, w=max(1, lx2 - lx1), h=max(1, ly2 - ly1), source_text=""
                    )
                    crops.append(self._prepare_ocr_crop(image, line_reg, expand_px=expand_px, border=border))
            elif split_vertical_cjk:
                img_w, img_h = image.size
                cx1 = max(0, region.x - expand_px)
                cy1 = max(0, region.y - expand_px)
                cx2 = min(img_w, region.x + region.w + expand_px)
                cy2 = min(img_h, region.y + region.h + expand_px)
                base_crop = (
                    image.crop((cx1, cy1, cx2, cy2)).convert("RGB")
                    if (cx2 > cx1 and cy2 > cy1)
                    else region.crop(image).convert("RGB")
                )
                col_crops, fill_color = self._split_vertical_cjk_columns(
                    base_crop,
                    clean_interior=(region.bubble_id != -1),
                    region=region,
                    crop_origin=(cx1, cy1) if (cx2 > cx1 and cy2 > cy1) else (region.x, region.y),
                )
                for col_crop in col_crops:
                    crops.append(
                        self._upscale_and_pad_crop(
                            col_crop,
                            border=border,
                            fill_color=fill_color,
                            upscale_small=upscale_small,
                            upscale_factor=upscale_factor,
                        )
                    )
            else:
                crops.append(self._prepare_ocr_crop(image, region, expand_px=expand_px, border=border))
            region_slices.append((start, len(crops)))
        return crops, region_slices

    @staticmethod
    def _join_prose_lines(lines: List[str], tight_cjk: bool = False) -> str:
        """Join OCR'd lines into natural prose without fusing Latin words or bullets."""
        cleaned = [ln.strip() for ln in lines if ln and ln.strip()]
        if not cleaned:
            return ""
        if len(cleaned) == 1:
            return cleaned[0]
        out = cleaned[0]
        for nxt in cleaned[1:]:
            prev_ch = out[-1]
            nxt_ch = nxt[0]
            is_cjk_prev = ("\u3040" <= prev_ch <= "\u30ff") or ("\u4e00" <= prev_ch <= "\u9fff") or (
                "\u3000" <= prev_ch <= "\u303f"
            ) or prev_ch in "！？：；・〜ー—"
            is_cjk_nxt = ("\u3040" <= nxt_ch <= "\u30ff") or ("\u4e00" <= nxt_ch <= "\u9fff") or (
                "\u3000" <= nxt_ch <= "\u303f"
            ) or nxt_ch in "！？：；・〜ー—"
            is_bullet_break = nxt_ch in "■●◆▪※<" or prev_ch == ">"
            is_short_heading = (not tight_cjk) and len(cleaned[0]) <= 10 and out == cleaned[0] and prev_ch not in "、。,.!?！？…」』"
            if is_bullet_break or is_short_heading or not (is_cjk_prev and is_cjk_nxt):
                out += " " + nxt
            else:
                out += nxt
        return out

    def _run_manga_ocr_on_regions(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """High-quality Japanese OCR via manga-ocr."""
        if not self._mocr_model:
            from manga_ocr import MangaOcr

            model_path = ocr_path("manga-ocr-base")
            logger.info("[Modular] [VRAM] Loading MangaOCR model...")
            self._mocr_model = MangaOcr(str(model_path) if model_path.exists() else None)
            logger.info("[Modular] MangaOCR loaded.")

        crops, slices = self._build_line_aware_crops(image, regions, expand_px=4, border=16)
        for region, (s_i, e_i) in zip(regions, slices):
            try:
                line_texts = [self._mocr_model(c) for c in crops[s_i:e_i]]
                region.source_text = self._join_prose_lines(line_texts)
                region.confidence = 0.85 if region.source_text and region.source_text.strip() else 0.0
            except Exception as e:
                logger.warning(f"[MangaOCR] Failed: {e}")
        return regions

    def _run_manga_ocr_ar(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Autoregressive Japanese Manga OCR (muscgab/manga-ocr-ar-experimental)."""
        if not regions:
            return regions

        model_dir = ocr_path("manga-ocr-ar-experimental")
        infer_path = model_dir / "infer.py"
        if not infer_path.exists() or not (model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"manga-ocr-ar-experimental missing at {model_dir}")

        if not hasattr(self, "_manga_ocr_ar") or self._manga_ocr_ar is None:
            import importlib.util

            spec = importlib.util.spec_from_file_location("manga_ocr_ar_infer", str(infer_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            logger.info("[Modular] [VRAM] Loading Manga-OCR AR (experimental, JPN)...")
            self._manga_ocr_ar = mod.MangaOCR(path=model_dir, device=self.device, fast=False)

        crops, slices = self._build_line_aware_crops(image, regions, expand_px=4, border=10)
        texts = self._manga_ocr_ar(crops, batch_size=min(32, max(1, len(crops))))
        for region, (s_i, e_i) in zip(regions, slices):
            region.source_text = self._join_prose_lines(texts[s_i:e_i])
            region.confidence = 0.90 if region.source_text else 0.0
        return regions

    def _ensure_hayai_loaded(self) -> None:
        """Lazy-load Hayai OCR v2.7 Supernova model and processor."""
        if hasattr(self, "_hayai_model") and self._hayai_model is not None:
            return
        model_dir = ocr_path("hayai-ocr-v2.7-supernova")
        if not (model_dir / "model.safetensors").exists():
            raise FileNotFoundError(f"hayai-ocr-v2.7-supernova missing at {model_dir}")

        from transformers import AutoModel, AutoProcessor

        logger.info("[Modular] [VRAM] Loading Hayai OCR v2.7 Supernova (JPN/CHN/KOR/ENG)...")
        self._hayai_model = (
            AutoModel.from_pretrained(str(model_dir), trust_remote_code=True, local_files_only=True)
            .to(self.device)
            .eval()
        )
        self._hayai_processor = AutoProcessor.from_pretrained(
            str(model_dir), trust_remote_code=True, local_files_only=True
        )

    def _run_hayai_batch_crops(self, crops: List[Image.Image], max_tokens: int) -> List[str]:
        """Run Hayai OCR on a list of pre-built crops and return normalized strings."""
        if not crops:
            return []
        import re
        import unicodedata

        use_cuda_graph = str(self.device).startswith("cuda")
        texts = self._hayai_model.ocr(
            crops,
            self._hayai_processor,
            max_patches="auto",
            batch_size=min(32, max(1, len(crops))),
            escalate=False,
            max_new_tokens=max_tokens,
            use_cuda_graph=use_cuda_graph,
        )
        if isinstance(texts, str):
            texts = [texts]
        return [
            re.sub(r"[\r\n\t]+", " ", unicodedata.normalize("NFKC", str(raw or ""))).strip()
            for raw in texts
        ]

    def _hayai_crop_options(self) -> tuple:
        """Return (split_vertical_cjk, upscale_small, upscale_factor) for Hayai OCR."""
        # Hayai OCR v2.7 natively reads multi-column vertical manga bubbles whole; vertical column
        # splitting chops slanted/overlapping/SFX strokes into sliver crops and garbles output.
        split_vert = False
        upscale_small = bool(self.cfg.get("ocr_super_res", False))
        upscale_factor = float(self.cfg.get("ocr_upscale_factor", 2.0))
        return split_vert, upscale_small, upscale_factor

    def _run_hayai_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Hayai OCR v2.7 Supernova (JPN / CHN / KOR / ENG)."""
        if not regions:
            return regions
        img_np = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
        non_blank = [r for r in regions if not self._is_blank_region_np(img_np, *r.bbox)]
        for r in regions:
            if r not in non_blank:
                r.source_text = ""
                r.confidence = 0.0
        if not non_blank:
            return regions
        self._ensure_hayai_loaded()
        split_vert, upscale_small, upscale_factor = self._hayai_crop_options()
        crops, slices = self._build_line_aware_crops(
            image,
            non_blank,
            expand_px=4,
            border=10,
            split_vertical_cjk=split_vert,
            upscale_small=upscale_small,
            upscale_factor=upscale_factor,
        )
        max_tokens = 256 if any(max(r.w, r.h) > 350 and not getattr(r, "_prose_lines", None) for r in non_blank) else 128
        norm_texts = self._run_hayai_batch_crops(crops, max_tokens=max_tokens)

        for region, (s_i, e_i) in zip(non_blank, slices):
            is_vert_split = (e_i - s_i) > 1 and not getattr(region, "_prose_lines", None)
            joined = self._join_prose_lines(norm_texts[s_i:e_i], tight_cjk=is_vert_split)
            region.source_text = joined
            region.confidence = 0.92 if joined else 0.0
        return regions

    def run_hayai_ocr_batch(self, items: list, progress_callback=None) -> None:
        """
        Run Hayai OCR v2.7 globally across [(image, regions), ...] in GPU batches.
        Groups short regions (max_new_tokens=128) separately from huge regions (256),
        and reports smooth crop-level progress if *progress_callback* is provided.
        """
        if not items:
            return
        self._ensure_hayai_loaded()
        split_vert, upscale_small, upscale_factor = self._hayai_crop_options()

        # Collect crops grouped by max_tokens bucket: 128 vs 256
        buckets = {128: [], 256: []}  # token_limit -> [(region, crops_list)]
        for image, regions in items:
            if image is None or not regions:
                continue
            img_np = np.asarray(image if image.mode == "RGB" else image.convert("RGB"))
            active_regions = []
            for r in regions:
                if self._is_blank_region_np(img_np, *r.bbox):
                    r.source_text = ""
                    r.confidence = 0.0
                else:
                    active_regions.append(r)
            if not active_regions:
                continue
            crops, slices = self._build_line_aware_crops(
                image,
                active_regions,
                expand_px=4,
                border=10,
                split_vertical_cjk=split_vert,
                upscale_small=upscale_small,
                upscale_factor=upscale_factor,
            )
            for region, (s_i, e_i) in zip(active_regions, slices):
                reg_crops = crops[s_i:e_i]
                tok = 256 if (max(region.w, region.h) > 350 and not getattr(region, "_prose_lines", None)) else 128
                buckets[tok].append((region, reg_crops))

        prepared_buckets = []
        total_crops = 0
        for tok_limit, entries in buckets.items():
            if not entries:
                continue
            flat_crops = []
            entry_slices = []
            for region, reg_crops in entries:
                s_i = len(flat_crops)
                flat_crops.extend(reg_crops)
                entry_slices.append((region, s_i, len(flat_crops)))
            if flat_crops:
                prepared_buckets.append((tok_limit, flat_crops, entry_slices))
                total_crops += len(flat_crops)

        if not total_crops:
            return

        done_crops = 0
        chunk_size = 32
        if progress_callback:
            progress_callback(0, total_crops)

        for tok_limit, flat_crops, entry_slices in prepared_buckets:
            norm_texts = []
            for start in range(0, len(flat_crops), chunk_size):
                chunk = flat_crops[start : start + chunk_size]
                norm_texts.extend(self._run_hayai_batch_crops(chunk, max_tokens=tok_limit))
                done_crops += len(chunk)
                if progress_callback:
                    progress_callback(done_crops, total_crops)

            for region, s_i, e_i in entry_slices:
                is_vert_split = (e_i - s_i) > 1 and not getattr(region, "_prose_lines", None)
                joined = self._join_prose_lines(norm_texts[s_i:e_i], tight_cjk=is_vert_split)
                region.source_text = joined
                region.confidence = 0.92 if joined else 0.0

    def _run_baberu_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Baberu OCR v1.2 (genshiai-daichi/baberu-ocr — JPN / CHN / ENG, ONNX)."""
        if not regions:
            return regions

        model_dir = ocr_path("baberu-ocr")
        infer_path = model_dir / "onnx_infer.py"
        onnx_dir = model_dir / "onnx"
        tokenizer_dir = model_dir / "tokenizer"
        required_files = [
            infer_path,
            onnx_dir / "vision_fp16.onnx",
            onnx_dir / "decoder_prefill_int8.onnx",
            onnx_dir / "decoder_step_int8.onnx",
            tokenizer_dir / "vocab.json",
        ]
        missing = [str(p) for p in required_files if not p.exists()]
        if missing:
            raise FileNotFoundError(f"baberu-ocr ONNX files missing: {missing}")

        if not hasattr(self, "_baberu_ocr") or self._baberu_ocr is None:
            import importlib.util

            spec = importlib.util.spec_from_file_location("baberu_ocr_onnx_infer", str(infer_path))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            logger.info("[Modular] Loading Baberu OCR v1.2 ONNX (JPN/CHN/ENG)...")
            self._baberu_ocr = mod.BaberuOnnxOCR(onnx_dir, tokenizer_dir, vision="vision_fp16.onnx")

        crops, slices = self._build_line_aware_crops(image, regions, expand_px=4, border=10)
        for region, (s_i, e_i) in zip(regions, slices):
            line_texts = [(self._baberu_ocr(c) or "").strip() for c in crops[s_i:e_i]]
            region.source_text = self._join_prose_lines(line_texts)
            region.confidence = 0.90 if region.source_text else 0.0
        return regions

    @staticmethod
    def needs_vlm_ocr(image: Image.Image, region: BubbleRegion, source_lang: str = "") -> bool:
        """
        Return True if a region's PP-OCRv5 result is missing, low-confidence,
        stylized/dense, or has comic-font OCR quirks and should be refined by Qwen3-VL.
        """
        import re

        txt = (region.source_text or "").strip()
        area = int(region.w * region.h)

        # Skip tiny free-floating SFX / artwork noise (never worth a VLM call)
        if region.bubble_id == -1 and area < 35000:
            if not txt:
                return area >= 8000
            words = txt.split()
            if len(txt) <= 14 and len(words) <= 2 and "?" not in txt:
                return False

        if not txt:
            return True

        conf = float(getattr(region, "confidence", 0.0))
        conf_thresh = 0.95 if region.bubble_id >= 0 else 0.90
        if conf < conf_thresh:
            return True

        # UI stat boxes or fused multi-digit stat strings
        if "BWH" in txt or "Status" in txt or re.search(r"\d{4,}", txt):
            return True

        # Large dense prose / multi-column boxes (e.g. epilogues)
        if area > 100000 or len(txt) >= 120:
            return True

        # Free-floating multi-word stylized/tilted titles & boxes
        if region.bubble_id == -1 and len(txt) >= 15:
            return True

        # Known comic-font swap patterns, stray artifacts, fused words, or broken punctuation
        if re.search(
            r"\bM[1/]\b|[ÃÀ]|^\s*[:;][A-ZÁÉÍÓÚÜÑ]|[A-Za-zÁÉÍÓÚÜÑ]{16,}|"
            r"(?:^|\s)[14/|\\](?:\s|$)|[a-z][A-Z]|[A-ZÁÉÍÓÚÜÑ]{4,}-[A-ZÁÉÍÓÚÜÑ]{4,}|"
            r"\b[A-Z]{2,}\.\s+[A-Z]{2,}",
            txt,
        ):
            return True
        if re.search(
            r"\b(?:LNA|LINA|MLY|MLIY|LN|AUNQLE|DESPLES|SLJET\w*|VOLUPTOSA|NUINCA|WUCHO|YLINA|LYNA|ESTOX|LHHH|UHHH|QHE|QL[AEIOUÉÁ]|"
            r"CHID|SHEN|SHF|OCIO|EPILOG|EPILUG|CENERAL|CRANO|GRANO|OBIET|RESHLT|PHDE|DIBLJ|ALIN|JEJET)\w*",
            txt,
        ):
            return True

        # Spanish sentence missing opening ¿/¡ when ending in ? or ! (only multi-word)
        sl = (source_lang or "").lower()
        if ("spa" in sl or sl == "es") and " " in txt:
            if ("?" in txt and "¿" not in txt) or ("!" in txt and "¡" not in txt):
                return True

        return False

    def run_qwen_vl_batch(self, page_items: List[tuple], progress_callback=None) -> None:
        """
        Run Qwen3-VL-2B-Instruct (4-bit BNB NF4) globally across [(image, regions), ...]
        sorted by crop area for maximum GPU speed and ~1.7GB VRAM usage.
        """
        flat_entries = []  # (image, region)
        for image, regions in page_items:
            if image is None or not regions:
                continue
            for region in regions:
                flat_entries.append((image, region))

        if not flat_entries:
            return

        import re
        import torch

        if not hasattr(self, "_qwen3_vl_model") or self._qwen3_vl_model is None:
            self._qwen3_vl_model, self._qwen3_vl_processor = load_qwen3_vl_model(
                device=str(self.device),
                min_pixels=16 * 32 * 32,
                max_pixels=384 * 32 * 32,
            )

        src_lang = (self.cfg.get("source_lang_override") or self.cfg.get("source_lang") or "").lower()
        lang_tag = ""
        if "spa" in src_lang or src_lang == "es":
            lang_tag = " Spanish/English"
        elif "jpn" in src_lang or "ja" in src_lang:
            lang_tag = " Japanese"
        elif "zho" in src_lang or "zh" in src_lang:
            lang_tag = " Chinese"
        elif "kor" in src_lang or "ko" in src_lang:
            lang_tag = " Korean"

        prompt = (
            f"Transcribe the exact{lang_tag} text shown in this image crop. "
            "Preserve accents, case, and symbols (→, :). Join hyphenated line-breaks. "
            "If there is no readable text, output NONE."
        )

        from PIL import Image as _PILImage
        from core.paddleocr_wrapper import _extract_clean_bubble_crop

        crops = []
        for im, reg in flat_entries:
            c = _extract_clean_bubble_crop(im, reg, expand_px=2)
            # Upscale tiny crops / short UI stat strips 2x so thin '→', '@', and 'U' strokes are sharp
            if (c.width < 110 or c.height < 110) and (c.width * c.height * 4 <= 380000):
                c = c.resize((c.width * 2, c.height * 2), resample=_PILImage.LANCZOS)
            crops.append(c)
        processor = self._qwen3_vl_processor
        model = self._qwen3_vl_model

        # Keep small/normal bubbles batched; run huge prose boxes individually
        indexed = sorted(enumerate(crops), key=lambda t: t[1].width * t[1].height)
        small_items = [(idx, c) for idx, c in indexed if (c.width * c.height) <= 160000]
        large_items = [(idx, c) for idx, c in indexed if (c.width * c.height) > 160000]
        batch_size = int(self.cfg.get("qwen_vl_batch_size", 10))
        batches = [small_items[s : s + batch_size] for s in range(0, len(small_items), batch_size)]
        batches.extend([[item] for item in large_items])
        model_device = next(model.parameters()).device
        total_crops = len(flat_entries)
        done_crops = 0
        if progress_callback and total_crops > 0:
            progress_callback(0, total_crops)

        for batch in batches:
            batch_indices = [idx for idx, _ in batch]
            batch_imgs = [crop for _, crop in batch]
            batch_msgs = [
                [{"role": "user", "content": [{"type": "image", "image": crop}, {"type": "text", "text": prompt}]}]
                for crop in batch_imgs
            ]

            texts_in = [
                processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
                for msg in batch_msgs
            ]
            inputs = processor(
                text=texts_in,
                images=batch_imgs,
                padding=True,
                return_tensors="pt",
            ).to(model_device)

            max_area = max(c.width * c.height for c in batch_imgs)
            if max_area > 350000:
                max_tok = 480
            elif max_area > 90000:
                max_tok = 220
            elif max_area < 28000:
                max_tok = 48
            else:
                max_tok = 112

            with torch.inference_mode():
                generated_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_tok,
                    do_sample=False,
                    use_cache=True,
                    repetition_penalty=1.08,
                    no_repeat_ngram_size=5,
                )

            prompt_len = inputs["input_ids"].shape[1]
            out_ids = generated_ids[:, prompt_len:]
            decoded = processor.batch_decode(
                out_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )

            for flat_idx, raw_txt in zip(batch_indices, decoded):
                txt = (raw_txt or "").strip()
                txt = re.sub(r"^```[^\n]*\n?|```$", "", txt).strip()
                if len(txt) >= 2 and ((txt[0] == '"' and txt[-1] == '"') or (txt[0] == "'" and txt[-1] == "'")):
                    if txt.count('"') == 2 and not txt.endswith('."'):
                        txt = txt[1:-1].strip()
                low = txt.lower().strip("[](). ")
                if low in ("empty", "blank", "none", "n/a") or any(
                    p in low for p in ("no hay texto", "there is no text", "no readable text", "no text in", "imagen proporcionada")
                ):
                    txt = ""
                elif not re.search(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,}|[\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]", txt) and txt.count("-") >= 3:
                    # Drop looping clock/dash/punctuation hallucinations on narrow blank crops
                    txt = ""
                _im, region = flat_entries[flat_idx]
                region.source_text = txt
                region.confidence = 0.94 if txt else 0.0
            done_crops += len(batch)
            if progress_callback and total_crops > 0:
                progress_callback(done_crops, total_crops)

    def _run_qwen3_vl_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Qwen3-VL-2B-Instruct (4-bit BNB NF4) — Fast context-aware multilingual comic OCR."""
        if not regions:
            return regions
        self.run_qwen_vl_batch([(image, regions)])
        return regions

    def _run_hybrid_qwen3_vl_ocr(self, image: Image.Image, regions: List[BubbleRegion]) -> List[BubbleRegion]:
        """Hybrid OCR: fast PP-OCRv5 ONNX first, escalating only hard/uncertain bubbles to Qwen3-VL-2B."""
        if not regions:
            return regions
        from core.paddleocr_wrapper import run_paddle_ocr_on_regions

        regions = run_paddle_ocr_on_regions(image, regions, self.cfg, use_v5=True)
        src_lang = self.cfg.get("source_lang_override") or self.cfg.get("source_lang") or ""
        hard_regions = [r for r in regions if self.needs_vlm_ocr(image, r, source_lang=src_lang)]
        if hard_regions:
            self.run_qwen_vl_batch([(image, hard_regions)])
        return regions
