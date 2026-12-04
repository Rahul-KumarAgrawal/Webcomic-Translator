"""Modular inpainting engines (LaMa, AOT, Ogkalu Dynamic LaMa, PanelCleaner, Solid)."""

import logging
from typing import List

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

from core.model_paths import inpaint_path
from core.pipeline.types import BubbleRegion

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
            result = image.copy()
            for r in regions:
                self._clean_region(result, r)
            return result

        return self._run_mit_inpaint(image, regions)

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

    def _run_panelcleaner_inpaint(
        self, image: Image.Image, regions: List[BubbleRegion], use_segmentation: bool = False
    ) -> Image.Image:
        """Use PanelCleaner's LaMa model for inpainting."""
        try:
            from core.panelcleaner_wrapper import PanelCleanerPipeline

            if use_segmentation:
                mask = self._generate_precise_text_mask(image, regions)
            else:
                mask = np.zeros((image.height, image.width), dtype=np.uint8)
                for r in regions:
                    mask[r.y : r.y + r.h, r.x : r.x + r.w] = 255

            if np.max(mask) == 0:
                return image

            pipeline = PanelCleanerPipeline(device=self.device)
            inpainted = pipeline.inpaint_lama(np.array(image), mask)
            logger.info("[PanelCleaner] Inpainting complete.")
            return Image.fromarray(inpainted)
        except Exception as exc:
            logger.warning("[PanelCleaner] Inpainting failed (%s). Falling back to Solid Fill.", exc)
            result = image.copy()
            for r in regions:
                self._clean_region(result, r, use_segmentation=use_segmentation)
            return result

    def _run_aot_inpaint(
        self, image: Image.Image, regions: List[BubbleRegion], use_segmentation: bool = False
    ) -> Image.Image:
        """Use AOT-GAN ONNX model for high-detail inpainting."""
        aot_model_path = inpaint_path("aot-inpainting", "aot.onnx")
        if not aot_model_path.exists():
            logger.warning("[AOT] Model not found at %s. Falling back to Solid Fill.", aot_model_path)
            result = image.copy()
            for r in regions:
                self._clean_region(result, r, use_segmentation=use_segmentation)
            return result

        try:
            import cv2
            import onnxruntime as ort

            if use_segmentation:
                mask = self._generate_precise_text_mask(image, regions)
            else:
                mask = np.zeros((image.height, image.width), dtype=np.uint8)
                for r in regions:
                    mask[r.y : r.y + r.h, r.x : r.x + r.w] = 255

            if np.max(mask) == 0:
                return image

            MAX_DIM = 2048
            orig_h, orig_w = image.height, image.width
            if max(orig_h, orig_w) > MAX_DIM:
                scale = MAX_DIM / max(orig_h, orig_w)
                new_h, new_w = int(orig_h * scale), int(orig_w * scale)
                img_to_proc = np.array(image.resize((new_w, new_h), Image.LANCZOS))
                mask_to_proc = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                logger.info("[AOT] Page too large (%dx%d), scaling to %dx%d for VRAM safety.", orig_w, orig_h, new_w, new_h)
            else:
                img_to_proc = np.array(image)
                mask_to_proc = mask

            mask_3ch_full = np.stack([mask] * 3, axis=-1) / 255.0
            np_img = img_to_proc.astype(np.float32) / 255.0
            h, w = np_img.shape[:2]

            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            if pad_h > 0 or pad_w > 0:
                np_img = np.pad(np_img, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                mask_padded = np.pad(mask_to_proc, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)
            else:
                mask_padded = mask_to_proc

            img_tensor = (np_img * 2.0 - 1.0).transpose(2, 0, 1)[np.newaxis].astype(np.float32)
            mask_tensor = (mask_padded / 255.0)[np.newaxis, np.newaxis].astype(np.float32)

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            sess_options = ort.SessionOptions()
            sess_options.log_severity_level = 3
            sess = ort.InferenceSession(str(aot_model_path), sess_options=sess_options, providers=providers)

            inp_name = sess.get_inputs()[0].name
            mask_name = sess.get_inputs()[1].name
            out_name = sess.get_outputs()[0].name

            img_tensor = img_tensor * (1.0 - mask_tensor)
            out_tensor = sess.run([out_name], {inp_name: img_tensor, mask_name: mask_tensor})[0]

            if pad_h > 0 or pad_w > 0:
                out_tensor = out_tensor[:, :, :h, :w]

            out = np.clip((out_tensor[0].transpose(1, 2, 0) + 1.0) / 2.0 * 255.0, 0, 255)
            if out.shape[0] != image.height or out.shape[1] != image.width:
                out = cv2.resize(out, (image.width, image.height), interpolation=cv2.INTER_LANCZOS4)

            original_full = np.array(image)
            composite = (original_full * (1 - mask_3ch_full) + out * mask_3ch_full).astype(np.uint8)
            logger.info("[AOT] Inpainting complete via AOT-GAN ONNX.")
            return Image.fromarray(composite)
        except Exception as exc:
            logger.warning("[AOT] Inpainting failed (%s). Falling back to Solid Fill.", exc)
            result = image.copy()
            for r in regions:
                self._clean_region(result, r, use_segmentation=use_segmentation)
            return result

    def _run_ogkalu_inpaint(
        self, image: Image.Image, regions: List[BubbleRegion], use_segmentation: bool = False
    ) -> Image.Image:
        """Elite Ogkalu Dynamic LaMa ONNX Inpainting Engine."""
        model_path = inpaint_path("ogkalu", "lama-manga-dynamic.onnx")
        if not model_path.exists():
            logger.warning("[Ogkalu Inpaint] Model not found at %s. Falling back to Solid Fill.", model_path)
            print("\n" + "!" * 60)
            print("⚠️  WARNING: Ogkalu LaMa model missing!")
            print(f"Please download lama-manga-dynamic.onnx and place it in: {model_path.parent}")
            print("!" * 60 + "\n")
            result = image.copy()
            for r in regions:
                self._clean_region(result, r, use_segmentation=use_segmentation)
            return result

        try:
            import cv2
            import onnxruntime as ort

            if use_segmentation:
                mask = self._generate_precise_text_mask(image, regions)
            else:
                mask = np.zeros((image.height, image.width), dtype=np.uint8)
                kernel = np.ones((5, 5), np.uint8)
                for r in regions:
                    region_mask = np.zeros((image.height, image.width), dtype=np.uint8)
                    region_mask[r.y : r.y + r.h, r.x : r.x + r.w] = 255
                    mask = cv2.bitwise_or(mask, cv2.dilate(region_mask, kernel, iterations=1))

            if np.max(mask) == 0:
                return image

            MAX_DIM = 2048
            orig_h, orig_w = image.height, image.width
            if max(orig_h, orig_w) > MAX_DIM:
                scale = MAX_DIM / max(orig_h, orig_w)
                new_h, new_w = int(orig_h * scale), int(orig_w * scale)
                img_np_orig = np.array(image.resize((new_w, new_h), Image.LANCZOS))
                mask_np_orig = cv2.resize(mask, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
                h, w = new_h, new_w
                logger.info("[Ogkalu Inpaint] Page too large (%dx%d), scaling to %dx%d for VRAM safety.", orig_w, orig_h, new_w, new_h)
            else:
                img_np_orig = np.array(image)
                mask_np_orig = mask
                h, w = orig_h, orig_w

            pad_h = (8 - h % 8) % 8
            pad_w = (8 - w % 8) % 8
            img_np = img_np_orig.astype(np.float32) / 255.0
            mask_np = mask_np_orig.astype(np.float32) / 255.0

            if pad_h > 0 or pad_w > 0:
                img_np = np.pad(img_np, ((0, pad_h), (0, pad_w), (0, 0)), mode="reflect")
                mask_np = np.pad(mask_np, ((0, pad_h), (0, pad_w)), mode="constant", constant_values=0)

            img_tensor = img_np.transpose(2, 0, 1)[np.newaxis].astype(np.float32)
            mask_tensor = mask_np[np.newaxis, np.newaxis].astype(np.float32)

            providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if not hasattr(self, "_ogkalu_inpaint_sess") or self._ogkalu_inpaint_sess is None:
                logger.info("[Ogkalu Inpaint] [VRAM] Loading Dynamic LaMa Engine...")
                sess_options = ort.SessionOptions()
                sess_options.log_severity_level = 3
                self._ogkalu_inpaint_sess = ort.InferenceSession(str(model_path), sess_options=sess_options, providers=providers)

            inputs = {
                self._ogkalu_inpaint_sess.get_inputs()[0].name: img_tensor,
                self._ogkalu_inpaint_sess.get_inputs()[1].name: mask_tensor,
            }
            out_tensor = self._ogkalu_inpaint_sess.run(None, inputs)[0]

            if pad_h > 0 or pad_w > 0:
                out_tensor = out_tensor[:, :, :h, :w]

            out_img = np.clip(out_tensor[0].transpose(1, 2, 0) * 255.0, 0, 255).astype(np.uint8)
            if out_img.shape[0] != image.height or out_img.shape[1] != image.width:
                out_img = cv2.resize(out_img, (image.width, image.height), interpolation=cv2.INTER_LANCZOS4)

            original_full = np.array(image)
            mask_3ch = np.stack([mask / 255.0] * 3, axis=-1)
            final_np = (original_full * (1 - mask_3ch) + out_img * mask_3ch).astype(np.uint8)
            logger.info("[Ogkalu Inpaint] Inpainting complete.")
            return Image.fromarray(final_np)
        except Exception as exc:
            logger.error("[Ogkalu Inpaint] Failed: %s", exc)
            result = image.copy()
            for r in regions:
                self._clean_region(result, r, use_segmentation=use_segmentation)
            return result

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

            if self.cfg.get("use_sam_masks", False):
                from core.sam_wrapper import generate_bubble_mask_from_regions, unload_sam

                mask = generate_bubble_mask_from_regions(np_img, regions)
                unload_sam()
            else:
                mask = np.zeros(np_img.shape[:2], dtype=np.uint8)
                for r in regions:
                    x1, y1, x2, y2 = r.bbox
                    mask[y1:y2, x1:x2] = 255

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
        """Inpaint a single region with sampled background color and feathered edges."""
        img_w, img_h = image.size
        x1, y1, x2, y2 = region.bbox
        pad = 4
        fx1 = max(0, x1 - pad)
        fy1 = max(0, y1 - pad)
        fx2 = min(img_w, x2 + pad)
        fy2 = min(img_h, y2 + pad)

        bg_color = self._sample_bg_color(image, region)
        patch_w = fx2 - fx1
        patch_h = fy2 - fy1
        if patch_w <= 0 or patch_h <= 0:
            return

        fill_patch = Image.new("RGB", (patch_w, patch_h), bg_color)

        if use_segmentation and global_mask is not None:
            patch_mask_np = global_mask[fy1:fy2, fx1:fx2]
            mask = Image.fromarray(patch_mask_np).convert("L").filter(ImageFilter.GaussianBlur(radius=0.5))
        else:
            mask = Image.new("L", (patch_w, patch_h), 255)
            mask_draw = ImageDraw.Draw(mask)
            feather = 6
            for i in range(feather):
                alpha = int(255 * (i / feather))
                mask_draw.rectangle([i, i, patch_w - 1 - i, i], fill=alpha)
                mask_draw.rectangle([i, patch_h - 1 - i, patch_w - 1 - i, patch_h - 1 - i], fill=alpha)
                mask_draw.rectangle([i, i, i, patch_h - 1 - i], fill=alpha)
                mask_draw.rectangle([patch_w - 1 - i, i, patch_w - 1 - i, patch_h - 1 - i], fill=alpha)

        mask = mask.filter(ImageFilter.GaussianBlur(radius=2))
        image.paste(fill_patch, (fx1, fy1), mask)

    def _sample_bg_color(self, image: Image.Image, region: BubbleRegion) -> tuple:
        """Sample dominant background RGB from region edges."""
        x1, y1, x2, y2 = region.bbox
        img_w, img_h = image.size
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(img_w, x2), min(img_h, y2)

        if x2 - x1 < 4 or y2 - y1 < 4:
            cx = min(max((x1 + x2) // 2, 0), img_w - 1)
            cy = min(max((y1 + y2) // 2, 0), img_h - 1)
            return tuple(image.getpixel((cx, cy)))[:3]

        np_img = np.array(image)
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
            return tuple(image.getpixel((cx, cy)))[:3]

        all_pixels = np.concatenate([p.reshape(-1, 3) for p in edge_pixels], axis=0)
        return tuple(np.median(all_pixels, axis=0).astype(int))
