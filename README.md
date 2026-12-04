# Manga & Webcomic Translation Pipeline

A modular, GPU-accelerated manga and webcomic (`.cbz`) translation pipeline for Windows + NVIDIA RTX GPUs, with a local Flask Web UI, FastAPI language auto-detection service, and optional Vercel cloud frontend via ngrok.

---

## 📁 Directory Guide

| Path | Purpose |
| :--- | :--- |
| `run_web.bat` | **Main 1-click launcher** (Flask Web UI `:5000`, Detection API `:8000`, ngrok tunnel) |
| `run_batch.bat` | CLI batch processor launcher |
| `setup.bat` | First-time setup (Python dependencies, DB init, and all models) |
| `requirements.txt` | Python dependencies |
| `input/` | Drop raw `.cbz` comics here |
| `output/` | Translated `.cbz` comics are saved here |
| `core/` | Pipeline modules (`inpainter.py`, `batch_processor.py`, `translator.py`, `model_paths.py`, `model_loader.py`, `pipeline/`) |
| `autodetect/` | Multimodal language auto-detect plugins (`base.py`, `manager.py`, `engines/`) |
| `memory/` | Global & per-series SQLite/JSON translation memory & override cache |
| `web/` | Flask Web UI (`app.py`), FastAPI auto-detect API (`api.py`), templates, static JS/CSS, temporary `sessions/` |
| `manga_translator/` | Bundled engine dependency used by `ogkalu_combine`, LaMa inpainting, and Waifu2x |
| `models/` | Unified AI weights & caches (`detection/`, `ocr/`, `inpainting/`, `font/`, `translation/`, `upscaling/`, `cache/`) |
| `fonts/` | `.ttf` / `.ttc` fonts for typesetting |
| `config/` | User configuration (`settings.yaml`) |
| `runtime/` | Portable `python/` environment and `.dll_paths.cache` |
| `deploy/` | Cloud UI files (`vercel_deploy/`, `deploy_cloud.bat`, `DEPLOYMENT_GUIDE.md`, `vercel.json`) |
| `scripts/` | Setup DB init, model downloader (`download_new_models.py`), cloud deploy helpers |
| `logs/` | Runtime session logs |

---

## 🛠️ Active Engine Lineup

### Detection Engines (`detection_engine`)
| Engine Key | Name | Best For |
| :--- | :--- | :--- |
| `ogkalu_stable_dual` | **Ogkalu Stable** *(Default)* | Fast YOLOv8m text + Kitsumed bubble segmentation — best all-rounder for Korean manhwa, Chinese manhua, and manga. |
| `koharu_layout` | **Koharu Layout HighRes** | `RF-DETR Seg 2XL` at `1920px` — highest detail for Japanese manga (`text`, `onomatopoeia`, `bubble`, `panel`). |
| `ogkalu_combine` | **Ogkalu Combined** | CTD ONNX text & bubble detector. |

### OCR Engines (`ocr_engine`)
Set **OCR Engine** to **`auto`** to route automatically using per-language preferences in **Settings**:
- **Japanese (`auto_ocr_japanese`)**: `hayai_ocr` *(Recommended Speed)*, `baberu_ocr` *(Recommended Accuracy)*, `manga-ocr`, `manga_ocr_ar`
- **Chinese (`auto_ocr_chinese`)**: `baberu_ocr` *(Recommended Accuracy)*, `hayai_ocr` *(Recommended Speed)*, `paddle`, `easyocr`
- **Korean (`auto_ocr_korean`)**: `pororo` *(Recommended Fast Manhwa)*, `hayai_ocr` *(Best KOR + Mixed ENG)*, `paddle`, `easyocr`
- **Other Languages (`auto_ocr_others`)**: `baberu_ocr` *(Recommended ENG Accuracy)*, `hayai_ocr`, `paddle` *(Recommended General — ENG/FR/ES/DE/Latin; automatically falls back to `EasyOCR` on failure or empty output)*, `easyocr`

### Inpainting & Translation
- **Inpainting (`inpaint_engine`)**: `lama` (LaMa), `aot` (Ogkalu AOT), `panelcleaner`, `ogkalu` (Dynamic LaMa ONNX), `solid` (Solid Fill), `none`
- **Translation (`translation_engine`)**: Local `nllb`, `ollama`, `groq_llama`, `google` (Gemini), `deepl`, `baidu`, `sarvam`, `papago`, `koharu`, or `manual`
- **Translation Memory (`memory/`)**: Approved and edited lines are cached per-series and globally so repeated phrases reuse saved translations automatically.

### Auto Language Detection
- Sampling checks pages `4–8` (Groq Qwen `qwen/qwen3.8-27b`, Groq Llama 4 Scout, Gemini, Google Vision, or local fallback).

---

## 📦 Setup & Usage

1. Run **`setup.bat`** to install all dependencies (`requirements.txt`, PyTorch CUDA, `rfdetr==1.7.0`, OCR/inpainting libs), initialize the memory DB, and download all active models into `./models/`.
   - You can also refresh/download all current models manually anytime with:
     ```bat
     .\runtime\python\python.exe scripts\download_new_models.py
     ```
2. Run **`run_web.bat`** to start:
   - Local Web UI at `http://localhost:5000`
   - Language Detection API at `http://localhost:8000`
   - ngrok tunnel (optional remote access)
3. Or run **`run_batch.bat`** for headless CLI batch processing on `./input/`.
4. Optional Cloud UI deploy: see [deploy/DEPLOYMENT_GUIDE.md](deploy/DEPLOYMENT_GUIDE.md) or run `deploy\deploy_cloud.bat`.
