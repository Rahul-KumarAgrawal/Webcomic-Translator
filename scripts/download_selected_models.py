"""Selective model downloader for Webcomic Translator standalone setup & manager."""

import argparse
import asyncio
import os
import sys
import urllib.request
from pathlib import Path
from typing import Callable, Dict, List

_ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.model_paths import (
    CACHE_DIR,
    DETECTION_DIR,
    FONT_DIR,
    HF_CACHE_DIR,
    INPAINTING_DIR,
    OCR_DIR,
    UPSCALING_DIR,
    configure_cache_env,
    easyocr_dir,
    ensure_unified_dirs,
    paddle_cache_dir,
    sam_checkpoint_path,
    translation_base_dir,
)

configure_cache_env()
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR))
os.environ.setdefault("HF_XET_CACHE", str(HF_CACHE_DIR / "xet"))
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))


def _log(msg: str) -> None:
    print(msg, flush=True)


def _ensure_hf():
    try:
        from huggingface_hub import hf_hub_download, snapshot_download
        return hf_hub_download, snapshot_download
    except ImportError:
        import subprocess
        _log("[MODELS] Installing huggingface_hub...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "huggingface_hub>=0.25.0", "-q"])
        from huggingface_hub import hf_hub_download, snapshot_download
        return hf_hub_download, snapshot_download


def _dl_file(repo_id: str, filename: str, dest_dir: Path, label: str = "") -> Path | None:
    hf_hub_download, _ = _ensure_hf()
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        _log(f"[DOWNLOAD] {label or filename} ({repo_id})...")
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(dest_dir)))
    except Exception as exc:
        _log(f"[WARNING] Failed to download {filename} from {repo_id}: {exc}")
        return None


def _dl_repo(repo_id: str, dest_dir: Path, label: str = "", ignore_patterns: List[str] | None = None) -> bool:
    _, snapshot_download = _ensure_hf()
    dest_dir.mkdir(parents=True, exist_ok=True)
    try:
        _log(f"[DOWNLOAD] {label or repo_id} -> {dest_dir}...")
        kwargs = {"repo_id": repo_id, "local_dir": str(dest_dir)}
        if ignore_patterns:
            kwargs["ignore_patterns"] = ignore_patterns
        snapshot_download(**kwargs)
        return True
    except Exception as exc:
        _log(f"[WARNING] Failed to download {repo_id}: {exc}")
        return False


def _dl_url(url: str, dest_path: Path, label: str = "") -> bool:
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and dest_path.stat().st_size > 0:
        _log(f"[SKIP] {label or dest_path.name} already present.")
        return True
    try:
        _log(f"[DOWNLOAD] {label or dest_path.name}...")
        urllib.request.urlretrieve(url, str(dest_path))
        return True
    except Exception as exc:
        _log(f"[WARNING] Failed to download {url}: {exc}")
        return False


def _download_ogkalu_stable() -> None:
    stable_dir = DETECTION_DIR / "ogkalu-stable"
    _dl_file("ogkalu/comic-text-segmenter-yolov8m", "comic-text-segmenter.pt", stable_dir, "Ogkalu Stable Text (YOLOv8m)")
    bubble_pt = _dl_file("kitsumed/yolov8m_seg-speech-bubble", "model.pt", stable_dir, "Ogkalu Stable Bubble Seg (YOLOv8m)")
    dst_pt = stable_dir / "comic-speech-bubble-detector.pt"
    if bubble_pt and bubble_pt.exists():
        if dst_pt.exists():
            bubble_pt.unlink()
        else:
            bubble_pt.rename(dst_pt)


def _download_panelcleaner() -> None:
    pc_dir = INPAINTING_DIR / "panelcleaner"
    lama_pt = _dl_file("fashn-ai/LaMa", "big-lama.pt", pc_dir, "PanelCleaner LaMa (Fashn-AI)")
    dst_lama = pc_dir / "mayo_panel_cleaner.pt"
    if lama_pt and lama_pt.exists():
        if dst_lama.exists():
            lama_pt.unlink()
        else:
            lama_pt.rename(dst_lama)


def _download_paddle_legacy() -> None:
    from scripts.setup_download_paddle import download_and_extract
    download_and_extract()


def _download_ppocr_v5() -> None:
    onnx_dir = OCR_DIR / "ppocr-v5-onnx"
    torch_dir = OCR_DIR / "ppocr-v5-torch"
    base = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0"

    files = [
        (f"{base}/torch/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.pth", torch_dir / "ch_PP-OCRv5_det_mobile.pth", "PP-OCRv5 DBNet Torch"),
        (f"{base}/onnx/PP-OCRv5/det/ch_PP-OCRv5_det_mobile.onnx", onnx_dir / "ch_PP-OCRv5_mobile_det.onnx", "PP-OCRv5 Det ONNX"),
        (f"{base}/onnx/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile.onnx", onnx_dir / "ch_PP-OCRv5_rec_mobile_infer.onnx", "PP-OCRv5 CH Rec ONNX"),
        (f"{base}/onnx/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile.onnx", onnx_dir / "en_PP-OCRv5_rec_mobile_infer.onnx", "PP-OCRv5 EN Rec ONNX"),
        (f"{base}/onnx/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile.onnx", onnx_dir / "korean_PP-OCRv5_rec_mobile_infer.onnx", "PP-OCRv5 KO Rec ONNX"),
        (f"{base}/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx", onnx_dir / "latin_PP-OCRv5_rec_mobile_infer.onnx", "PP-OCRv5 Latin Rec ONNX"),
        (f"{base}/onnx/PP-OCRv5/rec/eslav_PP-OCRv5_rec_mobile.onnx", onnx_dir / "eslav_PP-OCRv5_rec_mobile_infer.onnx", "PP-OCRv5 ESlav Rec ONNX"),
        (f"{base}/paddle/PP-OCRv5/rec/ch_PP-OCRv5_rec_mobile/ppocrv5_dict.txt", onnx_dir / "ppocrv5_dict.txt", "PP-OCRv5 CH Dict"),
        (f"{base}/paddle/PP-OCRv5/rec/en_PP-OCRv5_rec_mobile/ppocrv5_en_dict.txt", onnx_dir / "ppocrv5_en_dict.txt", "PP-OCRv5 EN Dict"),
        (f"{base}/paddle/PP-OCRv5/rec/korean_PP-OCRv5_rec_mobile/ppocrv5_korean_dict.txt", onnx_dir / "ppocrv5_korean_dict.txt", "PP-OCRv5 KO Dict"),
        (f"{base}/paddle/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile/ppocrv5_latin_dict.txt", onnx_dir / "ppocrv5_latin_dict.txt", "PP-OCRv5 Latin Dict"),
        (f"{base}/paddle/PP-OCRv5/rec/eslav_PP-OCRv5_rec_mobile/ppocrv5_eslav_dict.txt", onnx_dir / "ppocrv5_eslav_dict.txt", "PP-OCRv5 ESlav Dict"),
    ]
    for url, dst, lbl in files:
        _dl_url(url, dst, lbl)


def _download_easyocr() -> None:
    dest = str(easyocr_dir())
    try:
        import easyocr
        for lang_pair in (["en"], ["ja", "en"], ["ko", "en"], ["ch_sim", "en"]):
            _log(f"[DOWNLOAD] EasyOCR weights for {lang_pair} -> {dest}...")
            easyocr.Reader(lang_pair, gpu=False, model_storage_directory=dest, download_enabled=True)
    except Exception as exc:
        _log(f"[WARNING] Failed to download EasyOCR models (ensure easyocr package is installed): {exc}")


def _download_lama_mit() -> None:
    try:
        from manga_translator.inpainting.inpainting_aot import AotInpainter
        _log("[DOWNLOAD] MIT LaMa / AOT default weights (inpainting.ckpt)...")
        asyncio.run(AotInpainter().download())
    except Exception as exc:
        _log(f"[WARNING] AotInpainter download failed ({exc}); trying direct URL...")
        _dl_url(
            "https://github.com/zyddnys/manga-image-translator/releases/download/beta-0.3/inpainting.ckpt",
            INPAINTING_DIR / "aot-inpainting" / "inpainting.ckpt",
            "MIT LaMa/AOT inpainting.ckpt",
        )


def _download_sam() -> None:
    ckpt = sam_checkpoint_path()
    _dl_url(
        "https://dl.fbaipublicfiles.com/segment-anything/sam_vit_b_01ec64.pth",
        ckpt,
        "SAM ViT-B Checkpoint",
    )


def _download_waifu2x() -> None:
    try:
        from manga_translator.upscaling.waifu2x import Waifu2xUpscaler
        _log("[DOWNLOAD] Waifu2x-ncnn-vulkan upscaler...")
        upscaler = Waifu2xUpscaler()
        if not upscaler.is_downloaded():
            asyncio.run(upscaler.download())
    except Exception as exc:
        _log(f"[WARNING] Failed to download Waifu2x: {exc}")


MODEL_SPECS: Dict[str, Dict[str, object]] = {
    # Detection (all 4 Web UI options)
    "ogkalu_stable": {
        "check": lambda: (DETECTION_DIR / "ogkalu-stable" / "comic-text-segmenter.pt").exists()
        and (DETECTION_DIR / "ogkalu-stable" / "comic-speech-bubble-detector.pt").exists(),
        "download": _download_ogkalu_stable,
    },
    "ogkalu_rtdetr": {
        "check": lambda: (DETECTION_DIR / "ogkalu-rtdetr" / "detector.onnx").exists(),
        "download": lambda: (
            _dl_file("ogkalu/comic-text-and-bubble-detector", "detector.onnx", DETECTION_DIR / "ogkalu-rtdetr", "Ogkalu RT-DETR v2 ONNX"),
            _dl_file("ogkalu/comic-text-and-bubble-detector", "detector-v4-s_int8.onnx", DETECTION_DIR / "ogkalu-rtdetr", "Ogkalu RT-DETR INT8"),
        ),
    },
    "ogkalu_combine": {
        "check": lambda: (DETECTION_DIR / "ogkalu-combine" / "comictextdetector.pt.onnx").exists(),
        "download": lambda: _dl_file(
            "zyddnys/manga-image-translator",
            "comictextdetector.pt.onnx",
            DETECTION_DIR / "ogkalu-combine",
            "MIT ComicTextDetector ONNX",
        ),
    },
    "koharu_layout": {
        "check": lambda: (DETECTION_DIR / "koharu-layout-highres" / "model.safetensors").exists(),
        "download": lambda: _dl_repo("mayocream/koharu-layout-highres", DETECTION_DIR / "koharu-layout-highres", "Koharu Layout HighRes (RF-DETR 2XL)"),
    },
    # OCR (all Web UI options)
    "hayai_ocr": {
        "check": lambda: (OCR_DIR / "hayai-ocr-v2.7-supernova" / "model.safetensors").exists(),
        "download": lambda: _dl_repo("JustANormalTinkerer/hayai-ocr-v2.7-supernova", OCR_DIR / "hayai-ocr-v2.7-supernova", "Hayai OCR v2.7"),
    },
    "baberu_ocr": {
        "check": lambda: (OCR_DIR / "baberu-ocr" / "onnx" / "vision_fp16.onnx").exists()
        or (OCR_DIR / "baberu-ocr" / "model.safetensors").exists(),
        "download": lambda: _dl_repo("genshiai-daichi/baberu-ocr", OCR_DIR / "baberu-ocr", "Baberu OCR v1.2"),
    },
    "manga_ocr": {
        "check": lambda: (OCR_DIR / "manga-ocr-base" / "config.json").exists(),
        "download": lambda: _dl_repo("kha-white/manga-ocr-base", OCR_DIR / "manga-ocr-base", "Manga-OCR Base"),
    },
    "manga_ocr_ar": {
        "check": lambda: (OCR_DIR / "manga-ocr-ar-experimental" / "model.safetensors").exists(),
        "download": lambda: _dl_repo("muscgab/manga-ocr-ar-experimental", OCR_DIR / "manga-ocr-ar-experimental", "Manga-OCR AR Experimental"),
    },
    "pororo": {
        "check": lambda: (OCR_DIR / "pororo").exists() and any((OCR_DIR / "pororo").iterdir()),
        "download": lambda: _dl_repo("ogkalu/pororo", OCR_DIR / "pororo", "Pororo OCR"),
    },
    "ppocr_v5": {
        "check": lambda: (OCR_DIR / "ppocr-v5-onnx" / "ch_PP-OCRv5_mobile_det.onnx").exists()
        and (OCR_DIR / "ppocr-v5-onnx" / "en_PP-OCRv5_rec_mobile_infer.onnx").exists(),
        "download": _download_ppocr_v5,
    },
    "paddle_models": {
        "check": lambda: (paddle_cache_dir() / "whl" / "rec" / "en" / "en_PP-OCRv4_rec_infer").exists(),
        "download": _download_paddle_legacy,
    },
    "easyocr": {
        "check": lambda: (easyocr_dir() / "craft_mlt_25k.pth").exists()
        and (easyocr_dir() / "english_g2.pth").exists(),
        "download": _download_easyocr,
    },
    "qwen3_vl": {
        "check": lambda: (OCR_DIR / "qwen3-vl-2b-4bit" / "model.safetensors").exists(),
        "download": lambda: _dl_repo("unsloth/Qwen3-VL-2B-Instruct-bnb-4bit", OCR_DIR / "qwen3-vl-2b-4bit", "Qwen3-VL-2B-Instruct 4-bit"),
    },
    # Inpainting & Masks (all Web UI options)
    "lama_mit": {
        "check": lambda: (INPAINTING_DIR / "aot-inpainting" / "inpainting.ckpt").exists(),
        "download": _download_lama_mit,
    },
    "ogkalu_lama": {
        "check": lambda: (INPAINTING_DIR / "ogkalu-lama" / "lama-manga-dynamic.onnx").exists(),
        "download": lambda: _dl_file(
            "ogkalu/lama-manga-onnx-dynamic",
            "lama-manga-dynamic.onnx",
            INPAINTING_DIR / "ogkalu-lama",
            "Ogkalu Dynamic LaMa ONNX",
        ),
    },
    "aot": {
        "check": lambda: (INPAINTING_DIR / "aot-inpainting" / "aot.onnx").exists(),
        "download": lambda: _dl_repo("ogkalu/aot-inpainting", INPAINTING_DIR / "aot-inpainting", "Ogkalu AOT Inpainting"),
    },
    "panelcleaner": {
        "check": lambda: (INPAINTING_DIR / "panelcleaner" / "mayo_panel_cleaner.pt").exists(),
        "download": _download_panelcleaner,
    },
    "sam": {
        "check": lambda: sam_checkpoint_path().exists(),
        "download": _download_sam,
    },
    # Upscaling, Font & Local Translation
    "waifu2x": {
        "check": lambda: (UPSCALING_DIR / "waifu2x-win" / "waifu2x-ncnn-vulkan.exe").exists(),
        "download": _download_waifu2x,
    },
    "font_detection": {
        "check": lambda: (FONT_DIR / "font-detection" / "font-detector_int8.onnx").exists(),
        "download": lambda: _dl_repo("ogkalu/yuzumarker-font-detection-onnx", FONT_DIR / "font-detection", "Yuzumarker Font Detection ONNX"),
    },
    "nllb": {
        "check": lambda: (translation_base_dir() / "config.json").exists(),
        "download": lambda: _dl_repo(
            "facebook/nllb-200-distilled-600M",
            translation_base_dir(),
            "NLLB-200 600M Local Translator",
            ignore_patterns=["*.msgpack", "*.h5", "flax_model*", "tf_model*"],
        ),
    },
}


def main() -> int:
    parser = argparse.ArgumentParser(description="Download selected Webcomic Translator models.")
    parser.add_argument("--models", default="", help="Comma-separated model keys to download.")
    parser.add_argument("--all", action="store_true", help="Download all models.")
    parser.add_argument("--check", action="store_true", help="Print KEY=PRESENT|MISSING status and exit.")
    args = parser.parse_args()

    ensure_unified_dirs()

    if args.check:
        for key, spec in MODEL_SPECS.items():
            chk: Callable[[], bool] = spec["check"]  # type: ignore[assignment]
            state = "PRESENT" if chk() else "MISSING"
            _log(f"{key}={state}")
        return 0

    if args.all:
        selected = list(MODEL_SPECS.keys())
    else:
        selected = [m.strip() for m in args.models.split(",") if m.strip()]

    if not selected:
        _log("[MODELS] No models selected for download.")
        return 0

    for idx, key in enumerate(selected, start=1):
        spec = MODEL_SPECS.get(key)
        if not spec:
            _log(f"[WARNING] Unknown model key: {key}")
            continue
        _log(f"[MODELS] ({idx}/{len(selected)}) Processing {key}...")
        fn: Callable[[], object] = spec["download"]  # type: ignore[assignment]
        fn()

    _log("[MODELS] Selected downloads complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
