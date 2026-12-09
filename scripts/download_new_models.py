"""Download all active detection, OCR, inpainting, and font-detection models into ./models/."""

import os
import shutil
import sys
from pathlib import Path
from huggingface_hub import hf_hub_download, snapshot_download

_ROOT = Path(os.path.dirname(os.path.abspath(__file__))).parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from core.model_paths import (
    DETECTION_DIR,
    OCR_DIR,
    INPAINTING_DIR,
    FONT_DIR,
    ensure_unified_dirs,
)

ensure_unified_dirs()


def _download_file(repo_id: str, filename: str, dest_dir: Path, label: str = "") -> Path | None:
    try:
        print(f"Downloading {label or filename} ({repo_id})...")
        return Path(hf_hub_download(repo_id=repo_id, filename=filename, local_dir=str(dest_dir)))
    except Exception as e:
        print(f"  Warning: Failed to download {filename} from {repo_id}: {e}")
        return None


def _download_repo(repo_id: str, dest_dir: Path, label: str = "") -> None:
    try:
        dest_dir.mkdir(parents=True, exist_ok=True)
        print(f"Downloading {label or repo_id} -> {dest_dir}...")
        snapshot_download(repo_id=repo_id, local_dir=str(dest_dir))
    except Exception as e:
        print(f"  Warning: Failed to download {repo_id}: {e}")


def main() -> None:
    # 1. Detection models (Ogkalu Stable, Ogkalu RT-DETR v2, Koharu Layout HighRes, Ogkalu Combine / MIT CTD)
    print("\n--- [1/4] Detection Models ---")
    rtdetr_dir = DETECTION_DIR / "ogkalu-rtdetr"
    _download_file("ogkalu/comic-text-and-bubble-detector", "detector.onnx", rtdetr_dir, "Ogkalu RT-DETR v2 ONNX")
    _download_file(
        "ogkalu/comic-text-and-bubble-detector", "detector-v4-s_int8.onnx", rtdetr_dir, "Ogkalu RT-DETR INT8"
    )
    _download_file(
        "zyddnys/manga-image-translator",
        "comictextdetector.pt.onnx",
        DETECTION_DIR / "ogkalu-combine",
        "MIT ComicTextDetector ONNX",
    )

    stable_dir = DETECTION_DIR / "ogkalu-stable"
    _download_file("ogkalu/comic-text-segmenter-yolov8m", "comic-text-segmenter.pt", stable_dir, "Ogkalu Stable Text (YOLOv8m)")
    bubble_pt = _download_file(
        "kitsumed/yolov8m_seg-speech-bubble", "model.pt", stable_dir, "Ogkalu Stable Bubble Seg (YOLOv8m)"
    )
    dst_pt = stable_dir / "comic-speech-bubble-detector.pt"
    if bubble_pt and bubble_pt.exists():
        if dst_pt.exists():
            bubble_pt.unlink()
        else:
            bubble_pt.rename(dst_pt)

    _download_repo("mayocream/koharu-layout-highres", DETECTION_DIR / "koharu-layout-highres", "Koharu Layout HighRes (RF-DETR 2XL)")

    # 2. OCR models (Hayai, Baberu, Manga-OCR, Manga-OCR AR, Pororo)
    print("\n--- [2/4] OCR Models ---")
    _download_repo("JustANormalTinkerer/hayai-ocr-v2.7-supernova", OCR_DIR / "hayai-ocr-v2.7-supernova", "Hayai OCR v2.7 (JPN/CHN/KOR/ENG)")
    _download_repo("genshiai-daichi/baberu-ocr", OCR_DIR / "baberu-ocr", "Baberu OCR v1.2 (JPN/CHN/ENG)")
    _download_repo("kha-white/manga-ocr-base", OCR_DIR / "manga-ocr-base", "Manga-OCR Base (JPN)")
    _download_repo("muscgab/manga-ocr-ar-experimental", OCR_DIR / "manga-ocr-ar-experimental", "Manga-OCR AR (JPN Experimental)")
    _download_repo("ogkalu/pororo", OCR_DIR / "pororo", "Pororo OCR (KOR)")
    _download_repo("unsloth/Qwen3-VL-2B-Instruct-bnb-4bit", OCR_DIR / "qwen3-vl-2b-4bit", "Qwen3-VL-2B-Instruct (4-bit Quantized)")

    # 3. Inpainting models (PanelCleaner, Ogkalu AOT, Ogkalu Dynamic LaMa)
    print("\n--- [3/4] Inpainting Models ---")
    pc_dir = INPAINTING_DIR / "panelcleaner"
    lama_pt = _download_file("fashn-ai/LaMa", "big-lama.pt", pc_dir, "PanelCleaner LaMa (Fashn-AI)")
    dst_lama = pc_dir / "mayo_panel_cleaner.pt"
    if lama_pt and lama_pt.exists():
        if dst_lama.exists():
            lama_pt.unlink()
        else:
            lama_pt.rename(dst_lama)

    _download_repo("ogkalu/aot-inpainting", INPAINTING_DIR / "aot-inpainting", "Ogkalu AOT Inpainting")
    _download_file(
        "ogkalu/lama-manga-onnx-dynamic",
        "lama-manga-dynamic.onnx",
        INPAINTING_DIR / "ogkalu-lama",
        "Ogkalu Dynamic LaMa ONNX",
    )

    # 4. Font detection model (Yuzumarker ONNX)
    print("\n--- [4/4] Font Detection Model ---")
    _download_repo("ogkalu/yuzumarker-font-detection-onnx", FONT_DIR / "font-detection", "Yuzumarker Font Detection ONNX")

    print("\n[COMPLETE] All active models and OCR engines are ready!")


if __name__ == "__main__":
    main()
