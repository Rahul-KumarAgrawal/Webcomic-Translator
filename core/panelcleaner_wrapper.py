import os
import cv2
import numpy as np
import torch
import onnxruntime as ort
import logging

logger = logging.getLogger("core.panelcleaner")
if not logger.handlers:
    import sys
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("[PanelCleaner] %(message)s"))
    logger.addHandler(sh)
    logger.setLevel(logging.INFO)
    logger.propagate = False

from core.model_paths import detection_path, inpaint_path

# Relative paths to models in the workspace (resolved via core.model_paths)
ONNX_MODEL_PATH = str(detection_path("comictextdetector.pt.onnx"))
LAMA_MODEL_PATH = str(inpaint_path("anime-manga-big-lama.pt"))
if not os.path.exists(LAMA_MODEL_PATH):
    LAMA_MODEL_PATH = str(inpaint_path("aot-inpainting", "aot_traced.pt"))

# Persistent instances to avoid re-loading for every page
_DETECTOR_SESS = None
_LAMA_MODEL = None
_CALL_ORDER = None

class PanelCleanerPipeline:
    def __init__(self, device="cuda"):
        self.device = device
        global _DETECTOR_SESS, _LAMA_MODEL
        self.detector_sess = _DETECTOR_SESS

        # Inpainting Model (LaMa or AOT)
        if _LAMA_MODEL is None:
            possible_inp = [
                str(inpaint_path("mayo_panel_cleaner.pt")),
                LAMA_MODEL_PATH,
                str(inpaint_path("lama-manga", "lama_manga.pt")),
                str(inpaint_path("lama_manga", "lama_manga.pt")),
                str(inpaint_path("aot-inpainting", "aot_traced.pt")),
                str(inpaint_path("anime-manga-big-lama.pt")),
                str(inpaint_path("big-lama.pt")),
            ]
            actual_inp = next((p for p in possible_inp if os.path.exists(p)), None)
            
            if not actual_inp:
                logger.error("[PanelCleaner] Inpainting model (LaMa/AOT) not found!")
                raise FileNotFoundError("Inpainting model missing")
                
            model_name = os.path.basename(actual_inp)
            if "mayo" in model_name.lower():
                logger.info(f"[VRAM] Loading High-Quality Mayo Inpainter: {model_name}")
            else:
                logger.info(f"[VRAM] Loading PanelCleaner Inpainter: {model_name}")
            
            _LAMA_MODEL = torch.jit.load(actual_inp, map_location=device)
            _LAMA_MODEL.eval()
            _LAMA_MODEL.to(device)
            
        self.lama_model = _LAMA_MODEL

    def _ensure_detector(self):
        global _DETECTOR_SESS
        if _DETECTOR_SESS is None:
            providers = [('CUDAExecutionProvider', {'cudnn_conv_algo_search': 'HEURISTIC'}), 'CPUExecutionProvider']
            sess_options = ort.SessionOptions()
            sess_options.log_severity_level = 3
            possible_det = [
                ONNX_MODEL_PATH,
                str(detection_path("detector.onnx")),
                str(detection_path("detector-v4-s_int8.onnx")),
            ]
            actual_det = next((p for p in possible_det if os.path.exists(p)), None)
            if not actual_det:
                logger.error("[PanelCleaner] detector.onnx not found in any expected location!")
                raise FileNotFoundError("detector.onnx missing")
            logger.info(f"[VRAM] Loading PanelCleaner Detector: {os.path.basename(actual_det)}")
            _DETECTOR_SESS = ort.InferenceSession(actual_det, sess_options, providers=providers)
        self.detector_sess = _DETECTOR_SESS

    def detect_text_mask(self, image: np.ndarray) -> np.ndarray:
        """
        Runs the comic text detector.
        Returns a binary mask (H, W) where 255 is text, 0 is background.
        """
        self._ensure_detector()
        h, w = image.shape[:2]
        input_meta = self.detector_sess.get_inputs()
        input_names = [inp.name for inp in input_meta]

        if "orig_target_sizes" in input_names:
            # Ogkalu RT-DETR detector (labels, boxes, scores)
            shape = input_meta[0].shape
            in_h = shape[2] if len(shape) > 2 and isinstance(shape[2], int) else 640
            in_w = shape[3] if len(shape) > 3 and isinstance(shape[3], int) else 640

            resized = cv2.resize(image, (in_w, in_h))
            input_tensor = (resized.astype(np.float32) / 255.0).transpose((2, 0, 1))[np.newaxis, ...]
            orig_target_sizes = np.array([[h, w]], dtype=np.int64)
            outputs = self.detector_sess.run(
                None,
                {"images": input_tensor, "orig_target_sizes": orig_target_sizes},
            )
            labels, boxes, scores = outputs[0][0], outputs[1][0], outputs[2][0]
            mask = np.zeros((h, w), dtype=np.uint8)
            for lbl, box, sc in zip(labels, boxes, scores):
                # Label 0 is speech bubble; labels >= 1 are text / text-free regions
                if float(sc) > 0.3 and int(lbl) != 0:
                    x1, y1, x2, y2 = [int(round(v)) for v in box]
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(w, x2), min(h, y2)
                    if x2 > x1 and y2 > y1:
                        mask[y1:y2, x1:x2] = 255

            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            return cv2.dilate(mask, kernel, iterations=2)

        # Classic ComicTextDetector segmentation ONNX (1024x1024)
        scale = 1024 / max(h, w)
        new_w, new_h = int(w * scale), int(h * scale)
        resized = cv2.resize(image, (new_w, new_h))

        pad_h = 1024 - new_h
        pad_w = 1024 - new_w
        padded = cv2.copyMakeBorder(resized, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=(0, 0, 0))

        input_tensor = padded.astype(np.float32) / 255.0
        input_tensor = input_tensor.transpose((2, 0, 1))[np.newaxis, ...]

        outputs = self.detector_sess.run(None, {"images": input_tensor})
        seg_output = outputs[1]

        if len(seg_output.shape) == 4:
            seg = seg_output[0, 0]
        elif len(seg_output.shape) == 3:
            seg = seg_output[0]
        else:
            seg = seg_output

        mask = (seg > 0.3).astype(np.uint8) * 255
        mask = mask[:new_h, :new_w]
        mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        return cv2.dilate(mask, kernel, iterations=3)

    def _detect_model_call_order(self):
        """
        Probe the TorchScript model once with a dummy tensor to discover
        which argument order it expects: (img, mask) or (mask, img) or unified 4ch.
        Caches the result globally so we only probe once per process.
        """
        global _CALL_ORDER
        if _CALL_ORDER is not None:
            return _CALL_ORDER

        probe_size = 256
        dummy_img = torch.randn(1, 3, probe_size, probe_size, device=self.device)
        dummy_mask = torch.zeros(1, 1, probe_size, probe_size, device=self.device)

        try:
            with torch.inference_mode():
                self.lama_model(dummy_img, dummy_mask)
            _CALL_ORDER = 'img_mask'
            logger.info("[PanelCleaner] Model call order detected: (image, mask)")
            return _CALL_ORDER
        except Exception:
            pass

        try:
            with torch.inference_mode():
                self.lama_model(dummy_mask, dummy_img)
            _CALL_ORDER = 'mask_img'
            logger.info("[PanelCleaner] Model call order detected: (mask, image)")
            return _CALL_ORDER
        except Exception:
            pass

        try:
            unified = torch.cat([dummy_img, dummy_mask], dim=1)
            with torch.inference_mode():
                self.lama_model(unified)
            _CALL_ORDER = 'unified'
            logger.info("[PanelCleaner] Model call order detected: unified 4ch input")
            return _CALL_ORDER
        except Exception:
            pass

        _CALL_ORDER = 'img_mask'
        logger.warning("[PanelCleaner] Could not detect model call order, defaulting to (image, mask)")
        return _CALL_ORDER

    def _run_model(self, img_t, mask_t):
        """Call the model with the previously detected argument order."""
        order = self._detect_model_call_order()
        if order == 'img_mask':
            return self.lama_model(img_t, mask_t)
        elif order == 'mask_img':
            return self.lama_model(mask_t, img_t)
        else:  # unified
            return self.lama_model(torch.cat([img_t, mask_t], dim=1))

    def inpaint_lama(self, image: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """
        Inpaint image given the mask using LaMa/AOT model.
        """
        # 1. Pre-process image: fill masked areas with neutral color to "help" the AI
        h, w = image.shape[:2]
        
        # Binary mask
        mask_bin = (mask > 127).astype(np.uint8) * 255
        mask_bool = mask_bin > 0
        
        # Fill with median color of the background to provide a stable baseline for the AI
        img_for_inp = image.copy()
        if np.any(mask_bool):
            median_color = np.median(image[~mask_bool], axis=0) if np.any(~mask_bool) else [255, 255, 255]
            img_for_inp[mask_bool] = median_color

        # Convert to tensors [0, 1]
        img_tensor = torch.from_numpy(img_for_inp).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        mask_tensor = torch.from_numpy(mask_bin).unsqueeze(0).unsqueeze(0).float() / 255.0
        
        img_tensor = img_tensor.to(self.device)
        mask_tensor = mask_tensor.to(self.device)

        # LaMa has 3 stride-2 downsample/upsample layers → needs dims divisible by 8
        _, _, th, tw = img_tensor.shape
        pad_h = (8 - th % 8) % 8
        pad_w = (8 - tw % 8) % 8
        if pad_h > 0 or pad_w > 0:
            img_tensor = torch.nn.functional.pad(img_tensor, (0, pad_w, 0, pad_h), mode='reflect')
            mask_tensor = torch.nn.functional.pad(mask_tensor, (0, pad_w, 0, pad_h), mode='reflect')

        with torch.inference_mode():
            # Run model with the correct detected argument order
            inpainted = self._run_model(img_tensor, mask_tensor)
            
            # Crop padding back off
            if pad_h > 0 or pad_w > 0:
                inpainted = inpainted[:, :, :th, :tw]

            # Handle output variations (Some models return (img, mask), some return just img)
            if isinstance(inpainted, (list, tuple)):
                inpainted = inpainted[0]

            # Robust Range Normalization
            res = inpainted.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()
            
            # If output is mostly zero or extremely small, it might expect 0-255 input
            if np.max(res) < 0.05:
                inpainted = self._run_model(img_tensor * 255.0, mask_tensor)
                if isinstance(inpainted, (list, tuple)): inpainted = inpainted[0]
                if pad_h > 0 or pad_w > 0:
                    inpainted = inpainted[:, :, :th, :tw]
                res = inpainted.detach().cpu().squeeze(0).permute(1, 2, 0).numpy()

            # Final mapping to 0-255 uint8
            if np.max(res) <= 1.05:
                if np.min(res) < -0.1:
                    res = (res + 1) / 2 # Handle [-1, 1] range
                res = res * 255.0
            
            res = np.clip(res, 0, 255).astype(np.uint8)
            
            # Resize back to original if needed
            if res.shape[0] != h or res.shape[1] != w:
                res = cv2.resize(res, (w, h), interpolation=cv2.INTER_LANCZOS4)
            
            return res
        
    def clean_panel(self, image_path: str, output_path: str):
        """
        End-to-end cleaning process for a single image.
        """
        # Read with PIL and convert to numpy to ensure RGB
        from PIL import Image
        img_pil = Image.open(image_path).convert("RGB")
        image = np.array(img_pil)
        
        mask = self.detect_text_mask(image)
        inpainted = self.inpaint_lama(image, mask)
        
        out_pil = Image.fromarray(inpainted)
        out_pil.save(output_path, format="PNG")
        return output_path

    def unload(self):
        """Free GPU memory by unloading models."""
        if hasattr(self, 'lama_model'):
            del self.lama_model
        if hasattr(self, 'detector_sess'):
            del self.detector_sess
        if self.device == 'cuda':
            try:
                torch.cuda.empty_cache()
            except:
                pass
