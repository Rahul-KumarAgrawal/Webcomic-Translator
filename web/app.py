"""
web/app.py
Flask web application for CBZ Translator.

Routes:
  GET  /                   — index: upload + batch queue
  POST /upload             — accept CBZ file + series name
  GET  /progress_stream    — SSE stream for queue progress
  GET  /review/<cbz_name>  — per-bubble review + approve/reject
  POST /approve            — approve a bubble translation
  POST /reject             — reject a bubble translation
  POST /edit               — edit + approve a bubble translation
  GET  /memory             — global + per-series memory browser
  POST /memory/edit        — inline edit a memory entry
  GET  /memory/export      — export memory as JSON download
  GET  /train              — training dashboard
  POST /train/start        — manual fine-tune trigger
  GET  /backup             — backup list
  POST /backup/now         — manual backup trigger
  POST /backup/restore     — restore from a backup
  GET  /settings           — settings form
  POST /settings/save      — save settings
  POST /settings/upload_font — upload a .ttf font file
"""

import atexit
import json
import logging
import os
import queue
import shutil
import signal
import site
import sys
import time
from datetime import datetime
from pathlib import Path

# ── Project root setup ────────────────────────────────────────────────────────
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from core.model_paths import configure_cache_env
configure_cache_env()

# ── DLL Fix: Deep NVIDIA & Dependency Discovery ─────────────────────────────
# Fixes 'cudnn64_8.dll not found' (Error 126) by linking all required binaries.
def _link_dlls():
    t0 = time.time()
    cache_path = os.path.join(_ROOT, "runtime", ".dll_paths.cache")
    
    # Try loading from cache first for instant startup
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r") as f:
                cached_paths = [l.strip() for l in f if l.strip()]
            linked = 0
            for p in cached_paths:
                if os.path.exists(p):
                    os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
                    if hasattr(os, "add_dll_directory"):
                        try:
                            os.add_dll_directory(p)
                            linked += 1
                        except Exception: pass
            if linked > 0:
                return
        except Exception: pass

    # Cache miss or empty: perform deep scan
    print("[DEBUG] Super-Linker: Cache miss, performing deep scan...")
    search_paths = site.getsitepackages() + sys.path
    found_dirs = []
    
    for s_path in search_paths:
        if not s_path or not os.path.exists(s_path) or not os.path.isdir(s_path): continue
        
        # 1. Link NVIDIA packages
        nv_root = os.path.join(s_path, "nvidia")
        if os.path.exists(nv_root):
            for sub in os.listdir(nv_root):
                bp = os.path.join(nv_root, sub, "bin")
                if os.path.exists(bp): found_dirs.append(bp)
        
        # 2. Link Torch/lib
        torch_lib = os.path.join(s_path, "torch", "lib")
        if os.path.exists(torch_lib): found_dirs.append(torch_lib)

        # 3. Link Paddle libs
        paddle_libs = os.path.join(s_path, "paddle", "libs")
        if os.path.exists(paddle_libs): found_dirs.append(paddle_libs)

    # Apply and Save to cache
    linked_count = 0
    unique_dirs = list(set(found_dirs))
    for p in unique_dirs:
        os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
        if hasattr(os, "add_dll_directory"):
            try:
                os.add_dll_directory(p)
                linked_count += 1
            except Exception: pass
            
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    with open(cache_path, "w") as f:
        f.write("\n".join(unique_dirs))

_link_dlls()

import threading
import yaml
from flask import (
    Flask, Response, jsonify, redirect, render_template,
    request, send_file, url_for, stream_with_context,
)
from flask_cors import CORS

# ── Project root setup ────────────────────────────────────────────────────────
import core.inpainter
print(f"\n[DEBUG] Loading Inpainter from: {core.inpainter.__file__}\n")

_session_lock = threading.Lock()

SESSIONS_DIR  = os.path.join(_ROOT, "web", "sessions")
FONTS_DIR     = os.path.join(_ROOT, "fonts")
CONFIG_PATH   = os.path.join(_ROOT, "config", "settings.yaml")
LOGS_DIR      = os.path.join(_ROOT, "logs")

for d in [SESSIONS_DIR, FONTS_DIR, LOGS_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Flask setup ───────────────────────────────────────────────────────────────
app = Flask(
    __name__,
    template_folder=os.path.join(_ROOT, "web", "templates"),
    static_folder  =os.path.join(_ROOT, "web", "static"),
)
app.secret_key = "cbz-translator-secret-key-change-me"
CORS(app, origins=[
    "http://localhost:5000",
    "http://127.0.0.1:5000",
    "https://verceldeploy-gray.vercel.app",
    "https://*.vercel.app",
    "https://*.trycloudflare.com",
    "https://*.ngrok-free.dev",
    "https://*.ngrok-free.app",
    "https://*.ngrok.app",
    "https://*.ngrok.io",
], supports_credentials=True, allow_headers=[
    "Content-Type",
    "X-Auth-Token",
    "ngrok-skip-browser-warning",
    "Cache-Control",
    "Accept",
])

import secrets
from functools import wraps
from werkzeug.utils import secure_filename

# Use env var or generate a secure random key if not overridden
if app.secret_key == "cbz-translator-secret-key-change-me":
    app.secret_key = os.environ.get("FLASK_SECRET_KEY", secrets.token_hex(32))

def _ensure_auth_token():
    cfg = _load_cfg()
    token = cfg.get("tunnel_auth_token", "")
    if not token:
        token = secrets.token_urlsafe(32)
        cfg["tunnel_auth_token"] = token
        _save_cfg(cfg)
    return token

def _get_auth_token():
    return _load_cfg().get("tunnel_auth_token", "")

def require_auth(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        remote = request.remote_addr or ""
        if remote in ("127.0.0.1", "::1", "localhost"):
            return f(*args, **kwargs)
        expected = _get_auth_token()
        if expected:
            provided = request.headers.get("X-Auth-Token", "") or request.args.get("_auth", "")
            if provided != expected:
                return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

@app.context_processor
def inject_tunnel_config():
    cfg = _load_cfg()
    # Local/direct backend serves same-origin API routes directly without bouncing through tunnel_url.
    return {
        "tunnel_url": "",
        "tunnel_auth_token": cfg.get("tunnel_auth_token", ""),
    }

# Use a standard logger for the web server itself to avoid triggering heavy imports early
logger = logging.getLogger("web.app")
if not logger.handlers:
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(logging.Formatter("[web.app] %(message)s"))
    logger.addHandler(sh)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    
    # Also disable werkzeug propagation to prevent duplicate request logs
    logging.getLogger("werkzeug").propagate = False

_heavy_init_done = threading.Event()


def _delayed_init_logging():
    """Initializes the heavy translation logging system without blocking the web server startup."""
    try:
        from manga_translator.utils.log import init_logging
        init_logging()
        logging.getLogger("web.app").info("Heavy translation engine logging ready.")
    except Exception:
        pass
    finally:
        _heavy_init_done.set()


def _wait_for_heavy_init(job_id=None):
    """Block until background manga_translator/transformers initialization completes."""
    if not _heavy_init_done.is_set():
        logger.info("Waiting for background engine initialization before starting job...")
        if job_id:
            _tq.update(job_id, progress_text="Initializing engines...")
        _heavy_init_done.wait()


threading.Thread(target=_delayed_init_logging, daemon=True).start()

SUPPORTED_LANGUAGES = {
    "": "Auto-detect",
    "jpn_Jpan": "Japanese",
    "zho_Hans": "Chinese (Simplified)",
    "zho_Hant": "Chinese (Traditional)",
    "kor_Hang": "Korean",
    "eng_Latn": "English",
    "spa_Latn": "Spanish",
    "fra_Latn": "French",
    "deu_Latn": "German",
    "ita_Latn": "Italian",
    "por_Latn": "Portuguese",
    "nld_Latn": "Dutch",
    "swe_Latn": "Swedish",
    "dan_Latn": "Danish",
    "fin_Latn": "Finnish",
    "nob_Latn": "Norwegian",
    "pol_Latn": "Polish",
    "ces_Latn": "Czech",
    "slk_Latn": "Slovak",
    "ron_Latn": "Romanian",
    "hun_Latn": "Hungarian",
    "hrv_Latn": "Croatian",
    "rus_Cyrl": "Russian",
    "bul_Cyrl": "Bulgarian",
    "ukr_Cyrl": "Ukrainian",
    "bel_Cyrl": "Belarusian",
    "srp_Cyrl": "Serbian (Cyrillic)",
    "arb_Arab": "Arabic",
    "pes_Arab": "Persian",
    "urd_Arab": "Urdu",
    "uig_Arab": "Uyghur",
    "hin_Deva": "Hindi",
    "ben_Beng": "Bengali",
    "guj_Gujr": "Gujarati",
    "tam_Taml": "Tamil",
    "tel_Telu": "Telugu",
    "kan_Knda": "Kannada",
    "mal_Mlym": "Malayalam",
    "mar_Deva": "Marathi",
    "nep_Deva": "Nepali",
    "tur_Latn": "Turkish",
    "vie_Latn": "Vietnamese",
    "ind_Latn": "Indonesian",
    "zsm_Latn": "Malay",
    "afr_Latn": "Afrikaans",
    "aze_Latn": "Azerbaijani",
    "bos_Latn": "Bosnian",
    "cym_Latn": "Welsh",
    "est_Latn": "Estonian",
    "gle_Latn": "Irish",
    "isl_Latn": "Icelandic",
    "kur_Latn": "Kurdish",
    "lat_Latn": "Latin",
    "lit_Latn": "Lithuanian",
    "lav_Latn": "Latvian",
    "mri_Latn": "Maori",
    "mlt_Latn": "Maltese",
    "slv_Latn": "Slovenian",
    "sqi_Latn": "Albanian",
    "swa_Latn": "Swahili",
    "tgl_Latn": "Tagalog",
    "uzb_Latn": "Uzbek",
}

# ── Config helpers ────────────────────────────────────────────────────────────

def _load_cfg() -> dict:
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    except Exception:
        return {}


def _get_output_dir(cfg: dict = None) -> str:
    if cfg is None:
        cfg = _load_cfg()
    output_dir = cfg.get("output_folder", "./output")
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(_ROOT, output_dir)
    return output_dir


def _resolve_output_file(cbz_name: str, cfg: dict = None) -> str:
    output_dir = os.path.abspath(_get_output_dir(cfg))
    candidate = os.path.abspath(os.path.join(output_dir, cbz_name))
    if os.path.commonpath([output_dir, candidate]) != output_dir:
        raise ValueError("Invalid CBZ path")
    return candidate


def _list_output_cbzs(cfg: dict = None) -> list:
    output_dir = _get_output_dir(cfg)
    if not os.path.isdir(output_dir):
        return []
    files = []
    for entry in os.scandir(output_dir):
        if entry.is_file() and entry.name.lower().endswith(".cbz"):
            stem = entry.name[:-4] if entry.name.lower().endswith(".cbz") else entry.name
            session_path = os.path.join(SESSIONS_DIR, stem + ".json")
            try:
                st = entry.stat()
                files.append({
                    "cbz_name": entry.name,
                    "size_bytes": st.st_size,
                    "mtime": st.st_mtime,
                    "has_session": os.path.exists(session_path),
                })
            except OSError:
                pass
    files.sort(key=lambda x: x["mtime"], reverse=True)
    return files


def _normalize_floating_text_style(val: str) -> str:
    style = str(val or "default").strip().lower()
    if style in ("default", "box_border", "opencv_outline", "lama_outline", "aot_outline"):
        return style
    return "default"


def _save_cfg(cfg: dict) -> None:
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        yaml.dump(cfg, f, default_flow_style=False, allow_unicode=True)

# ── Translation queue (SSE) ───────────────────────────────────────────────────

class TranslationQueue:
    """Thread-safe job queue with SSE event broadcasting."""

    def __init__(self):
        self._jobs: list       = []          # list of job dicts
        self._lock             = threading.Lock()
        self._listeners: list  = []          # SSE subscriber queues

    def add(self, cbz_name: str, series: str,
            source_lang: str = "", target_lang: str = "eng_Latn",
            translation_engine: str = "nllb",
            ocr_engine: str = "auto",
            detection_engine: str = "ogkalu_rtdetr",
            inpaint_engine: str = "lama",
            force_retranslate: bool = False,
            chunk_height: int = 0,
            chunk_overlap: int = 0,
            dynamic_page_cut: bool = True,
            ocr_super_res: bool = True,
            ocr_upscale_factor: str = "2",
            global_upscale: bool = False,
            global_upscale_impl: str = "none",
            compress_output: bool = False,
            output_format: str = "webp",
            output_quality: int = 85,
            floating_text_style: str = "default") -> str:
        job_id = f"{cbz_name}_{int(time.time())}"
        job = {
            "id":          job_id,
            "cbz_name":    cbz_name,
            "series":      series,
            "source_lang": source_lang,
            "target_lang": target_lang,
            "translation_engine": translation_engine,
            "ocr_engine":  ocr_engine,
            "detection_engine": detection_engine,
            "inpaint_engine": inpaint_engine,
            "force_retranslate": force_retranslate,
            "chunk_height": chunk_height,
            "chunk_overlap": chunk_overlap,
            "dynamic_page_cut": dynamic_page_cut,
            "ocr_super_res": ocr_super_res,
            "ocr_upscale_factor": ocr_upscale_factor,
            "global_upscale": global_upscale,
            "global_upscale_impl": global_upscale_impl,
            "compress_output": compress_output,
            "output_format": output_format,
            "output_quality": output_quality,
            "floating_text_style": _normalize_floating_text_style(floating_text_style),
            "output_size_bytes": 0,
            "status":      "queued",
            "progress":    0,
            "total":       0,
            "progress_text": "",
            "error":       None,
        }
        with self._lock:
            self._jobs.append(job)
        self._broadcast({"type": "queued", **job})
        return job_id

    def jobs(self):
        with self._lock:
            return list(self._jobs)

    def update(self, job_id: str, **kwargs):
        with self._lock:
            for job in self._jobs:
                if job["id"] == job_id:
                    job.update(kwargs)
                    self._broadcast({"type": "update", **job})
                    break

    def remove(self, cbz_name: str):
        with self._lock:
            self._jobs = [j for j in self._jobs if j.get("cbz_name") != cbz_name]
        self._broadcast({"type": "deleted", "cbz_name": cbz_name})

    def subscribe(self) -> queue.Queue:
        q = queue.Queue(maxsize=500)
        self._listeners.append(q)
        return q

    def unsubscribe(self, q: queue.Queue):
        try:
            self._listeners.remove(q)
        except ValueError:
            pass

    def _broadcast(self, event: dict):
        dead = []
        for q in self._listeners:
            try:
                q.put_nowait(event)
            except queue.Full:
                dead.append(q)
        for q in dead:
            self.unsubscribe(q)


_tq           = TranslationQueue()
_processing   = False
_process_lock = threading.Lock()
_cancelled_ids = set()

_train_progress = {
    "status": "idle",
    "step": 0,
    "total_steps": 0,
    "loss": 0.0,
    "elapsed_s": 0.0,
    "eta_s": 0.0,
    "version": 0,
    "error": None,
}
_train_listeners = []

def _broadcast_train():
    dead = []
    evt = {"type": "update", **_train_progress}
    for q in _train_listeners:
        try:
            q.put_nowait(evt)
        except queue.Full:
            dead.append(q)
    for q in dead:
        try:
            _train_listeners.remove(q)
        except ValueError:
            pass



def _process_queue_worker():
    """Background thread: processes queued jobs one by one."""
    global _processing
    while True:
        time.sleep(1)
        pending = [j for j in _tq.jobs() if j["status"] == "queued"]
        if not pending:
            continue
        with _process_lock:
            if _processing:
                continue
            _processing = True

        job = pending[0]
        try:
            _wait_for_heavy_init(job["id"])
            with _tq._lock:
                if job["id"] in _cancelled_ids:
                    _cancelled_ids.discard(job["id"])
                    continue
            _run_job(job)
        except Exception as exc:
            logger.error("Job error: %s", exc, exc_info=True)
            _tq.update(job["id"], status="error", error=str(exc))
        finally:
            with _process_lock:
                _processing = False


threading.Thread(target=_process_queue_worker, daemon=True).start()


def _run_job(job: dict):
    # Rerender jobs are handled by their own thread (_do_rerender).
    # We must explicitly ignore them here so the queue worker doesn't process them
    # and accidentally overwrite session.json by rerunning process_cbz.
    if job.get("translation_engine") == "Rerender":
        return

    from core.batch_processor import process_cbz
    cfg = _load_cfg()

    # Inject language settings from the job into cfg so the Translator picks them up
    if job.get("source_lang"):
        cfg["source_lang_override"] = job["source_lang"]
    cfg["target_lang"] = job.get("target_lang", "eng_Latn")
    cfg["translation_engine"] = job.get("translation_engine", cfg.get("translation_engine", "nllb"))
    if "ocr_engine" in job:
        cfg["ocr_engine"] = job["ocr_engine"]
    if "detection_engine" in job:
        cfg["detection_engine"] = job["detection_engine"]
    if "inpaint_engine" in job:
        cfg["inpaint_engine"] = job["inpaint_engine"]

    # Force re-translate flag
    cfg["force_retranslate"] = job.get("force_retranslate", False)

    # Manhwa chunking
    cfg["chunk_height"] = job.get("chunk_height", 0)
    cfg["chunk_overlap"] = job.get("chunk_overlap", 0)
    cfg["manhwa_chunking"] = int(cfg["chunk_height"] or 0) > 0
    cfg["dynamic_page_cut"] = bool(job.get("dynamic_page_cut", True))

    # OCR Quality
    val_sr = job.get("ocr_super_res", True)
    if isinstance(val_sr, str):
        cfg["ocr_super_res"] = val_sr.lower() == "true"
    else:
        cfg["ocr_super_res"] = bool(val_sr)

    cfg["ocr_upscale_factor"] = float(job.get("ocr_upscale_factor", 2.0))

    val_gu = job.get("global_upscale", False)
    if isinstance(val_gu, str):
        cfg["global_upscale"] = val_gu.lower() == "true"
    else:
        cfg["global_upscale"] = bool(val_gu)

    cfg["global_upscale_impl"] = job.get("global_upscale_impl", "none")

    # Output compression
    if "compress_output" in job:
        cfg["compress_output"] = bool(job["compress_output"])
    if job.get("output_format"):
        cfg["output_format"] = job["output_format"]
    if job.get("output_quality") is not None:
        cfg["output_quality"] = int(job["output_quality"])
    if "floating_text_style" in job:
        cfg["floating_text_style"] = _normalize_floating_text_style(job["floating_text_style"])

    cbz_path   = os.path.join(_ROOT, "input", job["cbz_name"])
    output_dir = cfg.get("output_folder", "./output")
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(_ROOT, output_dir)

    _tq.update(job["id"], status="processing", progress=0)

    class JobCancelledError(Exception): pass

    def progress(current, total, text=None):
        # Check if job was cancelled
        if job["id"] in _cancelled_ids:
            raise JobCancelledError("Cancelled by user")
        
        upd = {"progress": current, "total": total}
        if text:
            upd["progress_text"] = text
        _tq.update(job["id"], **upd)

    try:
        result = process_cbz(
            cbz_path   = cbz_path,
            output_dir = output_dir,
            series     = job["series"],
            cfg        = cfg,
            logger     = logger,
            progress_callback=progress,
        )
    finally:
        with _tq._lock:
            _cancelled_ids.discard(job["id"])

    current_job = next((j for j in _tq.jobs() if j["id"] == job["id"]), None)
    
    if result.get("success"):
        if current_job and current_job["status"] != "cancelled":
            out_path = result.get("output_path")
            out_size = os.path.getsize(out_path) if out_path and os.path.exists(out_path) else 0
            _tq.update(job["id"], status="done", progress=result.get("num_bubbles", 0), output_size_bytes=out_size)
            _tq._broadcast({"type": "outputs_updated"})
    else:
        if current_job:
             _tq.update(job["id"], status="error", error=result.get("error", "Unknown"))

# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/cancel_job/<job_id>", methods=["POST"])
@require_auth
def cancel_job(job_id):
    """Removes a job from the UI and signals the worker to abort."""
    logger.info("Cancelling job: %s", job_id)
    with _tq._lock:
        _cancelled_ids.add(job_id)
        _tq._jobs = [j for j in _tq._jobs if j["id"] != job_id]
    
    _tq._broadcast({"type": "init", "jobs": _tq.jobs()})
    return jsonify({"ok": True})


@app.route("/")
def index():
    cfg = _load_cfg()
    jobs = _tq.jobs()
    series_list = _get_series_list()
    return render_template("index.html", jobs=jobs, series_list=series_list, cfg=cfg, SUPPORTED_LANGUAGES=SUPPORTED_LANGUAGES)


@app.route("/upload", methods=["POST"])
def upload():
    if "cbz_file" not in request.files:
        return jsonify({"error": "No file provided"}), 400
    f           = request.files["cbz_file"]
    series      = request.form.get("series", "Unknown").strip() or "Unknown"
    source_lang = request.form.get("source_lang", "").strip()   # "" = auto-detect
    target_lang = request.form.get("target_lang", "eng_Latn").strip() or "eng_Latn"
    engine      = request.form.get("translation_engine", "").strip() or _load_cfg().get("translation_engine", "nllb")
    ocr_engine  = request.form.get("ocr_engine", "").strip() or _load_cfg().get("ocr_engine", "auto")
    detection_engine = request.form.get("detection_engine", "").strip() or _load_cfg().get("detection_engine", "ogkalu_rtdetr")
    inpaint_engine = request.form.get("inpaint_engine", "").strip() or _load_cfg().get("inpaint_engine", "lama")

    # Force re-translate flag
    force_str = request.form.get("force_retranslate", "false").strip().lower()
    force_retranslate = force_str in ("true", "1", "on", "yes")

    # Manhwa chunking params
    cfg_defaults = _load_cfg()
    default_chunk_on = bool(cfg_defaults.get("manhwa_chunking", int(cfg_defaults.get("chunk_height", 0)) > 0))
    if "chunk_height" in request.form:
        chunk_height = int(request.form.get("chunk_height", "0").strip() or 0)
        chunk_overlap = int(request.form.get("chunk_overlap", "0").strip() or 0)
    else:
        chunk_height = int(cfg_defaults.get("chunk_height", 0)) if default_chunk_on else 0
        chunk_overlap = int(cfg_defaults.get("chunk_overlap", 0)) if default_chunk_on else 0
    if "dynamic_page_cut" in request.form:
        dynamic_page_cut = request.form.get("dynamic_page_cut", "true").strip().lower() in ("true", "1", "on", "yes")
    else:
        dynamic_page_cut = bool(cfg_defaults.get("dynamic_page_cut", True))

    # OCR Quality params
    ocr_super_res_str = request.form.get("ocr_super_res", "true").strip().lower()
    ocr_super_res = ocr_super_res_str in ("true", "1", "on", "yes")
    ocr_upscale_factor = request.form.get("ocr_upscale_factor", "2").strip()
    
    global_upscale_impl = request.form.get("global_upscale_mode", "none").strip().lower()
    global_upscale = global_upscale_impl != "none"

    if "compress_output" in request.form:
        compress_output = request.form.get("compress_output", "false").strip().lower() in ("true", "1", "on", "yes")
    else:
        compress_output = bool(cfg_defaults.get("compress_output", False))
    output_format = request.form.get("output_format", "").strip().lower() or cfg_defaults.get("output_format", "webp")
    try:
        output_quality = int(request.form.get("output_quality", cfg_defaults.get("output_quality", 85)))
    except (TypeError, ValueError):
        output_quality = int(cfg_defaults.get("output_quality", 85))
    floating_text_style = _normalize_floating_text_style(
        request.form.get("floating_text_style") or cfg_defaults.get("floating_text_style", "default")
    )

    if not f.filename.lower().endswith(".cbz"):
        return jsonify({"error": "Only .cbz files are accepted"}), 400

    save_path = os.path.join(_ROOT, "input", f.filename)
    
    # Retry save if file is locked (common on Windows if worker is still aborting previous job)
    saved = False
    for attempt in range(5):
        try:
            f.save(save_path)
            saved = True
            break
        except OSError as e:
            logger.warning("Upload retry %d: file locked (%s)", attempt+1, e)
            time.sleep(1.0)

    if not saved:
        return jsonify({"error": "The file is currently locked by a background process (likely a cancelling job). Please wait a few seconds and try again."}), 503

    job_id = _tq.add(
        f.filename, series, source_lang=source_lang,
        target_lang=target_lang, translation_engine=engine,
        ocr_engine=ocr_engine,
        detection_engine=detection_engine,
        inpaint_engine=inpaint_engine,
        force_retranslate=force_retranslate,
        chunk_height=chunk_height,
        chunk_overlap=chunk_overlap,
        dynamic_page_cut=dynamic_page_cut,
        ocr_super_res=ocr_super_res,
        ocr_upscale_factor=ocr_upscale_factor,
        global_upscale=global_upscale,
        global_upscale_impl=global_upscale_impl,
        compress_output=compress_output,
        output_format=output_format,
        output_quality=output_quality,
        floating_text_style=floating_text_style,
    )
    logger.info(
        "Queued: %s (series=%s, src=%s, tgt=%s, engine=%s, det=%s, ocr=%s, inpaint=%s, force=%s, chunk=%d/%d, job=%s)",
        f.filename, series, source_lang or "auto", target_lang, engine, detection_engine, ocr_engine, inpaint_engine, force_retranslate, chunk_height, chunk_overlap, job_id,
    )
    return jsonify({"ok": True, "job_id": job_id, "cbz_name": f.filename})


@app.route("/download/<path:cbz_name>")
def download_output(cbz_name: str):
    """Serve a translated output CBZ for download through the tunnel."""
    try:
        file_path = _resolve_output_file(cbz_name)
    except ValueError:
        return jsonify({"error": "Invalid filename"}), 400
    if not os.path.exists(file_path):
        return jsonify({"error": f"File not found: {cbz_name}"}), 404
    return send_file(file_path, as_attachment=True, download_name=os.path.basename(file_path))


_compress_all_lock = threading.Lock()
_compress_all_state = {
    "running": False,
    "status": "idle",
    "current": 0,
    "total": 0,
    "current_file": "",
    "before_bytes": 0,
    "after_bytes": 0,
    "results": [],
    "error": None,
}


def _update_job_output_size(cbz_name: str, size_bytes: int):
    with _tq._lock:
        for job in _tq._jobs:
            if job.get("cbz_name") == cbz_name:
                job["output_size_bytes"] = size_bytes
                _tq._broadcast({"type": "update", **job})


@app.route("/outputs/list")
def list_outputs():
    """Return all output CBZ files with sizes and current global compression config."""
    cfg = _load_cfg()
    rerender_names = [
        j.get("cbz_name") for j in _tq.jobs()
        if j.get("translation_engine") == "Rerender" and j.get("cbz_name")
    ]
    return jsonify({
        "ok": True,
        "files": _list_output_cbzs(cfg),
        "rerender_names": rerender_names,
        "compression": {
            "compress_output": bool(cfg.get("compress_output", False)),
            "compress_on_rerender": bool(cfg.get("compress_on_rerender", cfg.get("compress_output", False))),
            "output_format": cfg.get("output_format", "webp"),
            "output_quality": int(cfg.get("output_quality", 85)),
        },
        "compress_all": dict(_compress_all_state),
    })


@app.route("/settings/floating_style", methods=["POST"])
@require_auth
def save_floating_style_setting():
    """Persist floating text/SFX rendering style quickly from the home UI."""
    data = request.get_json(silent=True) or {}
    cfg = _load_cfg()
    style = _normalize_floating_text_style(data.get("floating_text_style", "default"))
    cfg["floating_text_style"] = style
    _save_cfg(cfg)
    return jsonify({"ok": True, "floating_text_style": style})


@app.route("/settings/compression", methods=["POST"])
@require_auth
def save_compression_settings():
    """Persist global compression settings quickly from the home/completed UI."""
    data = request.get_json(silent=True) or {}
    cfg = _load_cfg()
    if "compress_output" in data:
        cfg["compress_output"] = bool(data["compress_output"])
    if "compress_on_rerender" in data:
        cfg["compress_on_rerender"] = bool(data["compress_on_rerender"])
    if "output_format" in data:
        fmt = str(data["output_format"]).strip().lower()
        if fmt == "jpg":
            fmt = "jpeg"
        if fmt in ("webp", "jpeg", "png"):
            cfg["output_format"] = fmt
    if "output_quality" in data:
        try:
            cfg["output_quality"] = max(10, min(100, int(data["output_quality"])))
        except (TypeError, ValueError):
            pass
    _save_cfg(cfg)
    return jsonify({
        "ok": True,
        "compress_output": bool(cfg.get("compress_output", False)),
        "compress_on_rerender": bool(cfg.get("compress_on_rerender", cfg.get("compress_output", False))),
        "output_format": cfg.get("output_format", "webp"),
        "output_quality": int(cfg.get("output_quality", 85)),
    })


@app.route("/compress/<path:cbz_name>", methods=["POST"])
@require_auth
def compress_single_output(cbz_name: str):
    """Compress a single already-rendered CBZ in the output folder."""
    from core.cbz_handler import compress_cbz_file, normalize_compression_options

    try:
        file_path = _resolve_output_file(cbz_name)
    except ValueError:
        return jsonify({"error": "Invalid filename"}), 400
    if not os.path.exists(file_path):
        return jsonify({"error": f"Output file not found: {cbz_name}"}), 404

    data = request.get_json(silent=True) or {}
    cfg = _load_cfg()
    fmt, quality = normalize_compression_options(
        compress_output=True,
        output_format=data.get("output_format") or cfg.get("output_format", "webp"),
        output_quality=data.get("output_quality") if data.get("output_quality") is not None else cfg.get("output_quality", 85),
        preset=data.get("compression_preset"),
    )
    if fmt == "none":
        return jsonify({"error": "Select a compression format (WebP, JPEG, or PNG) to compress."}), 400

    try:
        res = compress_cbz_file(file_path, output_format=fmt, quality=quality)
        _update_job_output_size(os.path.basename(file_path), res["after_bytes"])
        _tq._broadcast({"type": "outputs_updated"})
        logger.info(
            "Compressed %s (%s q=%d): %.2f MB → %.2f MB (-%.1f%%)",
            res["cbz_name"], fmt, quality,
            res["before_bytes"] / 1e6, res["after_bytes"] / 1e6, res["saved_pct"],
        )
        return jsonify({"ok": True, **res})
    except Exception as exc:
        logger.error("Compress failed for %s: %s", cbz_name, exc, exc_info=True)
        return jsonify({"error": str(exc)}), 500


@app.route("/compress_all", methods=["POST"])
@require_auth
def compress_all_outputs():
    """Compress all CBZ files in the output folder in the background."""
    from core.cbz_handler import compress_cbz_file, normalize_compression_options

    with _compress_all_lock:
        if _compress_all_state["running"]:
            return jsonify({"error": "Batch compression is already running."}), 409

        data = request.get_json(silent=True) or {}
        cfg = _load_cfg()
        fmt, quality = normalize_compression_options(
            compress_output=True,
            output_format=data.get("output_format") or cfg.get("output_format", "webp"),
            output_quality=data.get("output_quality") if data.get("output_quality") is not None else cfg.get("output_quality", 85),
            preset=data.get("compression_preset"),
        )
        if fmt == "none":
            return jsonify({"error": "Select a compression format (WebP, JPEG, or PNG) to compress."}), 400

        if data.get("save_as_default"):
            cfg["compress_on_rerender"] = True
            cfg["output_format"] = fmt
            cfg["output_quality"] = quality
            _save_cfg(cfg)

        output_files = _list_output_cbzs(cfg)
        if not output_files:
            return jsonify({"error": "No CBZ files found in output folder."}), 404

        _compress_all_state.update({
            "running": True,
            "status": "processing",
            "current": 0,
            "total": len(output_files),
            "current_file": output_files[0]["cbz_name"],
            "before_bytes": 0,
            "after_bytes": 0,
            "results": [],
            "error": None,
        })

    output_dir = _get_output_dir(cfg)

    def _worker():
        total_before = 0
        total_after = 0
        results = []
        try:
            for idx, item in enumerate(output_files, 1):
                fname = item["cbz_name"]
                fpath = os.path.join(output_dir, fname)
                with _compress_all_lock:
                    _compress_all_state["current"] = idx - 1
                    _compress_all_state["current_file"] = fname
                _tq._broadcast({"type": "compress_all", **dict(_compress_all_state)})

                if not os.path.exists(fpath):
                    continue
                res = compress_cbz_file(fpath, output_format=fmt, quality=quality)
                total_before += res["before_bytes"]
                total_after += res["after_bytes"]
                results.append(res)
                _update_job_output_size(fname, res["after_bytes"])

                with _compress_all_lock:
                    _compress_all_state["current"] = idx
                    _compress_all_state["before_bytes"] = total_before
                    _compress_all_state["after_bytes"] = total_after
                    _compress_all_state["results"] = list(results)
                _tq._broadcast({"type": "compress_all", **dict(_compress_all_state)})

            with _compress_all_lock:
                _compress_all_state["running"] = False
                _compress_all_state["status"] = "done"
                _compress_all_state["current_file"] = ""
            _tq._broadcast({"type": "compress_all", **dict(_compress_all_state)})
            _tq._broadcast({"type": "outputs_updated"})
            logger.info(
                "Compress All complete (%d files, %s q=%d): %.2f MB → %.2f MB",
                len(results), fmt, quality, total_before / 1e6, total_after / 1e6,
            )
        except Exception as exc:
            logger.error("Compress All error: %s", exc, exc_info=True)
            with _compress_all_lock:
                _compress_all_state["running"] = False
                _compress_all_state["status"] = "error"
                _compress_all_state["error"] = str(exc)
            _tq._broadcast({"type": "compress_all", **dict(_compress_all_state)})

    threading.Thread(target=_worker, daemon=True).start()
    return jsonify({"ok": True, "total": len(output_files), "format": fmt, "quality": quality})


@app.route("/compress_all/status")
def compress_all_status():
    with _compress_all_lock:
        return jsonify({"ok": True, **dict(_compress_all_state)})


@app.route("/delete_output/<cbz_name>", methods=["POST"])
def delete_output(cbz_name: str):
    """Delete the translated output CBZ + session data so the file can be re-translated."""
    cfg = _load_cfg()
    output_dir = cfg.get("output_folder", "./output")
    if not os.path.isabs(output_dir):
        output_dir = os.path.join(_ROOT, output_dir)

    deleted = []

    # 1. Delete output CBZ
    output_cbz = os.path.join(output_dir, cbz_name)
    if os.path.exists(output_cbz):
        os.remove(output_cbz)
        deleted.append("output_cbz")

    # 2. Delete session JSON
    stem = cbz_name.replace(".cbz", "")
    session_path = os.path.join(SESSIONS_DIR, stem + ".json")
    if os.path.exists(session_path):
        os.remove(session_path)
        deleted.append("session_json")

    # 3. Delete crop images
    crops_dir = os.path.join(SESSIONS_DIR, "crops", stem)
    if os.path.exists(crops_dir):
        shutil.rmtree(crops_dir, ignore_errors=True)
        deleted.append("crops")

    # 4. Delete bg_cache
    bg_cache_dir = os.path.join(SESSIONS_DIR, "bg_cache", stem)
    if os.path.exists(bg_cache_dir):
        shutil.rmtree(bg_cache_dir, ignore_errors=True)
        deleted.append("bg_cache")

    # 5. Remove from queue
    _tq.remove(cbz_name)
    _tq._broadcast({"type": "outputs_updated"})

    logger.info("Deleted output for %s: %s", cbz_name, deleted or "nothing found")
    return jsonify({"ok": True, "deleted": deleted, "cbz_name": cbz_name})

@app.route("/progress_stream")
def progress_stream():
    q = _tq.subscribe()

    def generate():
        # Send current state immediately
        yield f"data: {json.dumps({'type': 'init', 'jobs': _tq.jobs()})}\n\n"
        try:
            while True:
                try:
                    event = q.get(timeout=30)
                    yield f"data: {json.dumps(event)}\n\n"
                except queue.Empty:
                    yield "data: {\"type\":\"ping\"}\n\n"  # keep-alive
        except GeneratorExit:
            pass
        finally:
            _tq.unsubscribe(q)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.route("/review/<cbz_name>")
def review(cbz_name: str):
    session_path = os.path.join(SESSIONS_DIR, cbz_name.replace(".cbz", "") + ".json")
    if not os.path.exists(session_path):
        return render_template("review.html", cbz_name=cbz_name, bubbles=[], cfg=_load_cfg(), error="No session data found. Process the file first.")
    with open(session_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    cfg = _load_cfg()
    threshold = cfg.get("memory", {}).get("confidence_threshold", 60)
    
    bubbles = data.get("bubbles", [])
    
    return render_template(
        "review.html",
        cbz_name=cbz_name,
        bubbles=bubbles,
        series=data.get("series", "Unknown"),
        threshold=threshold,
        cfg=cfg,
        error=None,
    )


@app.route("/approve", methods=["POST"])
@require_auth
def approve_bubble():
    data       = request.json or {}
    memory_id  = data.get("memory_id")
    series     = data.get("series", "Unknown")
    source_text      = data.get("source_text", "")
    translated_text  = data.get("translated_text", "")
    source_lang      = data.get("source_lang", "")
    cbz_name         = data.get("cbz_name", "")

    from memory.memory_manager import MemoryManager
    mm = MemoryManager()
    try:
        if memory_id:
            mm.approve(int(memory_id), series)
        # Append to approved_pairs.jsonl
        _append_approved_pair(source_lang, source_text, translated_text)
        # Persist to session JSON so edits survive page refreshes
        if cbz_name:
            _update_session_bubble(cbz_name, source_text, translated_text, 
                                   approved=True, edited=False, 
                                   bubble_index=data.get("bubble_index"))
        return jsonify({"ok": True})
    except Exception as exc:
        logger.error("Approve error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/reject", methods=["POST"])
@require_auth
def reject_bubble():
    data      = request.json or {}
    memory_id = data.get("memory_id")
    series    = data.get("series", "Unknown")

    source_text     = data.get("source_text", "")
    translated_text = data.get("translated_text", "")
    source_lang     = data.get("source_lang", "")
    cbz_name        = data.get("cbz_name", "")

    from memory.memory_manager import MemoryManager
    mm = MemoryManager()
    try:
        if memory_id:
            mm.reject(int(memory_id), series)
        _append_rejected_pair(source_lang, source_text, translated_text)
        # Persist to session JSON
        if cbz_name:
            _update_session_bubble(cbz_name, source_text, translated_text, 
                                   approved=False, edited=False, rejected=True,
                                   bubble_index=data.get("bubble_index"))
        return jsonify({"ok": True})
    except Exception as exc:
        logger.error("Reject error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/edit", methods=["POST"])
@require_auth
def edit_bubble():
    data        = request.json or {}
    memory_id   = data.get("memory_id")
    series      = data.get("series", "Unknown")
    new_text    = data.get("translated_text", "").strip()
    source_text = data.get("source_text", "")
    source_lang = data.get("source_lang", "")
    cbz_name    = data.get("cbz_name", "")

    from memory.memory_manager import MemoryManager
    mm = MemoryManager()
    try:
        if memory_id:
            mm.edit(int(memory_id), new_text, series)
        _append_approved_pair(source_lang, source_text, new_text)
        # Persist to session JSON
        if cbz_name:
            _update_session_bubble(cbz_name, source_text, new_text, 
                                   approved=True, edited=True, skip_inpaint=False,
                                   bubble_index=data.get("bubble_index"))
        return jsonify({"ok": True})
    except Exception as exc:
        logger.error("Edit error: %s", exc)
        return jsonify({"error": str(exc)}), 500

@app.route("/edit_ocr", methods=["POST"])
@require_auth
def edit_ocr():
    """Update the OCR source text for a bubble (e.g. to fix misread characters)."""
    data           = request.json or {}
    cbz_name       = data.get("cbz_name", "")
    bubble_index   = data.get("bubble_index")
    old_source     = data.get("old_source_text", "")
    new_source     = data.get("new_source_text", "").strip()

    if not cbz_name or not new_source:
        return jsonify({"error": "Missing cbz_name or new_source_text"}), 400

    session_path = os.path.join(SESSIONS_DIR, cbz_name.replace(".cbz", "") + ".json")
    if not os.path.exists(session_path):
        return jsonify({"error": "Session not found"}), 404

    try:
        with _session_lock:
            with open(session_path, "r", encoding="utf-8") as f:
                session_data = json.load(f)
            bubbles = session_data.get("bubbles", [])

            # Update by index (most reliable)
            if bubble_index is not None and 0 <= int(bubble_index) < len(bubbles):
                b = bubbles[int(bubble_index)]
                # If the translation text was mirroring the old OCR text (e.g. manual engine), keep it mirrored
                if b.get("translated_text", "").strip() == b.get("source_text", "").strip():
                    b["translated_text"] = new_source
                b["source_text"] = new_source
            else:
                # Fallback: match by old source text
                for b in bubbles:
                    if b.get("source_text", "").strip() == old_source.strip():
                        if b.get("translated_text", "").strip() == b.get("source_text", "").strip():
                            b["translated_text"] = new_source
                        b["source_text"] = new_source
                        break

            with open(session_path, "w", encoding="utf-8") as f:
                json.dump(session_data, f, ensure_ascii=False, indent=2)
        return jsonify({"ok": True})
    except Exception as exc:
        logger.error("Edit OCR error: %s", exc)
        return jsonify({"error": str(exc)}), 500

@app.route("/ignore", methods=["POST"])
@require_auth
def ignore_bubble():
    data        = request.json or {}
    cbz_name    = data.get("cbz_name", "")
    source_text = data.get("source_text", "")
    try:
        if cbz_name:
            _update_session_bubble(cbz_name, source_text, "", 
                                   approved=False, edited=False, skip_inpaint=True,
                                   bubble_index=data.get("bubble_index"))
        return jsonify({"ok": True})
    except Exception as exc:
        logger.error("Ignore error: %s", exc)
        return jsonify({"error": str(exc)}), 500

@app.route("/undo_ignore", methods=["POST"])
@require_auth
def undo_ignore_bubble():
    data        = request.json or {}
    cbz_name    = data.get("cbz_name", "")
    source_text = data.get("source_text", "")
    translated_text = data.get("translated_text", "")
    try:
        if cbz_name:
            _update_session_bubble(cbz_name, source_text, translated_text, 
                                   approved=False, edited=False, skip_inpaint=False,
                                   bubble_index=data.get("bubble_index"))
        return jsonify({"ok": True})
    except Exception as exc:
        logger.error("Undo Ignore error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/ignore_page", methods=["POST"])
@require_auth
def ignore_page_bulk():
    """Toggle skip_inpaint for an entire page of bubbles in a single lock/write."""
    data = request.json or {}
    cbz_name = data.get("cbz_name", "")
    skip_inpaint = bool(data.get("skip_inpaint", True))
    items = data.get("items") or []
    try:
        if cbz_name and items:
            session_path = os.path.join(SESSIONS_DIR, cbz_name.replace(".cbz", "") + ".json")
            if os.path.exists(session_path):
                with _session_lock:
                    with open(session_path, "r", encoding="utf-8") as f:
                        sdata = json.load(f)
                    bubbles = sdata.get("bubbles", [])
                    for item in items:
                        idx = item.get("bubble_index")
                        target = None
                        if idx is not None and 0 <= idx < len(bubbles):
                            target = bubbles[idx]
                        else:
                            src = (item.get("source_text") or "").strip()
                            for b in bubbles:
                                if b.get("source_text", "").strip() == src:
                                    target = b
                                    break
                        if target is not None:
                            target["translated_text"] = "" if skip_inpaint else (item.get("translated_text") or "")
                            target["approved"] = False
                            target["edited"] = False
                            target["skip_inpaint"] = skip_inpaint
                            target["rejected"] = False
                    with open(session_path, "w", encoding="utf-8") as f:
                        json.dump(sdata, f, ensure_ascii=False, indent=2)
        return jsonify({"ok": True, "count": len(items)})
    except Exception as exc:
        logger.error("Bulk page ignore error: %s", exc)
        return jsonify({"error": str(exc)}), 500


@app.route("/edit_bulk", methods=["POST"])
@require_auth
def edit_bubble_bulk():
    data_list = request.json or []
    from memory.memory_manager import MemoryManager
    mm = MemoryManager()
    
    cbz_session_updates = {}
    
    try:
        for data in data_list:
            memory_id   = data.get("memory_id")
            series      = data.get("series", "Unknown")
            new_text    = data.get("translated_text", "").strip()
            source_text = data.get("source_text", "")
            source_lang = data.get("source_lang", "")
            cbz_name    = data.get("cbz_name", "")

            if memory_id:
                mm.edit(int(memory_id), new_text, series)
            _append_approved_pair(source_lang, source_text, new_text)
            
            if cbz_name:
                if cbz_name not in cbz_session_updates:
                    cbz_session_updates[cbz_name] = []
                cbz_session_updates[cbz_name].append((source_text, new_text))
                
        # Bulk update sessions
        with _session_lock:
            for cbz_name, updates in cbz_session_updates.items():
                session_path = os.path.join(SESSIONS_DIR, cbz_name.replace(".cbz", "") + ".json")
                if os.path.exists(session_path):
                    with open(session_path, "r", encoding="utf-8") as f:
                        session = json.load(f)
                    
                    # Apply all updates
                    for src_text, new_text in updates:
                        for b in session.get("bubbles", []):
                            if b.get("source_text", "").strip() == src_text.strip():
                                b["translated_text"] = new_text
                                b["approved"] = True
                                b["edited"] = True
                                
                    with open(session_path, "w", encoding="utf-8") as f:
                        json.dump(session, f, ensure_ascii=False, indent=2)

        return jsonify({"ok": True, "count": len(data_list)})
    except Exception as exc:
        logger.error("Bulk edit error: %s", exc)
        return jsonify({"error": str(exc)}), 500








@app.route("/session_crop/<cbz_stem>/<filename>")
def session_crop(cbz_stem: str, filename: str):
    """Serve a bubble crop image saved during processing."""
    crop_path = os.path.join(_ROOT, "web", "sessions", "crops", cbz_stem, filename)
    if not os.path.exists(crop_path):
        from flask import abort
        abort(404)
    return send_file(crop_path, mimetype="image/jpeg")


@app.route("/rerender/<cbz_name>", methods=["POST"])
@require_auth
def rerender_cbz(cbz_name: str):
    """Re-render the CBZ using reviewed/edited translations from the session JSON."""
    session_path = os.path.join(SESSIONS_DIR, cbz_name.replace(".cbz", "") + ".json")
    if not os.path.exists(session_path):
        return jsonify({"error": "No session data found. Process the file first."}), 404

    payload = request.get_json(silent=True) or {}
    compression_preset = payload.get("compression_preset") or request.form.get("compression_preset")
    req_compress_output = payload.get("compress_output")
    req_output_format = payload.get("output_format")
    req_output_quality = payload.get("output_quality")
    req_floating_style = payload.get("floating_text_style") or request.form.get("floating_text_style")

    # Create a new job in the SSE queue for tracking
    with open(session_path, "r", encoding="utf-8") as f:
        session_data = json.load(f)
    series = session_data.get("series", "Unknown")
    
    # Remove old jobs for this CBZ from the queue so we don't have duplicates
    with _tq._lock:
        _tq._jobs = [j for j in _tq._jobs if j["cbz_name"] != cbz_name]
    
    # We add a job with a 'Rerender' engine label so the UI can hide the Review button
    job_id = _tq.add(
        cbz_name, series, 
        translation_engine="Rerender",
    )

    def _do_rerender(jid):
        tmp_dir = None
        output_tmp = None
        try:
            _wait_for_heavy_init(jid)
            from core.inpainter import Inpainter, BubbleRegion
            from core.cbz_handler import extract_cbz, normalize_compression_options, repack_cbz

            with open(session_path, "r", encoding="utf-8") as f:
                session = json.load(f)

            # Instantly update UI so the user sees a progress bar during extraction
            cm = session.get("chunk_meta")
            estimated_total = cm.get("num_chunks", 0) if cm else 0
            _tq.update(jid, status="processing", progress=0, total=estimated_total, progress_text="Extracting images...")

            cfg = _load_cfg()
            floating_style = _normalize_floating_text_style(
                req_floating_style or cfg.get("floating_text_style", "default")
            )
            cfg["floating_text_style"] = floating_style
            inpainter = Inpainter(cfg=cfg)
            font_cfg = {
                **(cfg.get("default_font") or {"family": None, "color": "auto", "size": "auto"}),
                **(cfg.get("series_fonts") or {}).get(session.get("series", "Unknown"), {}),
            }

            # Check if bg_cache exists
            bg_cache_dir = os.path.join(SESSIONS_DIR, "bg_cache", cbz_name.replace(".cbz", ""))
            cached_bg_pages = sorted(Path(bg_cache_dir).glob("page_*.png")) if os.path.isdir(bg_cache_dir) else []
            has_cache = len(cached_bg_pages) > 0
            cached_floating_style = "default"
            fs_marker_path = os.path.join(bg_cache_dir, ".floating_style")
            if os.path.exists(fs_marker_path):
                try:
                    with open(fs_marker_path, "r", encoding="utf-8") as _fsf:
                        cached_floating_style = _normalize_floating_text_style(_fsf.read())
                except OSError:
                    pass

            # Group bubbles by page_num early so we know if original pixels are needed
            session_bubbles = session.get("bubbles", [])
            bubbles_by_page = {}
            for b in session_bubbles:
                pg = b.get("page_num", 0)
                bubbles_by_page.setdefault(pg, []).append(b)
            has_floating_bubbles = any(
                b.get("mask_pts") is None and not b.get("skip_inpaint") for b in session_bubbles
            )
            has_partial_masks = any(
                not b.get("skip_inpaint")
                and (
                    (
                        b.get("mask_pts")
                        and (
                            not inpainter._mask_covers_region(
                                b.get("mask_pts"),
                                BubbleRegion(x=b.get("x", 0), y=b.get("y", 0), w=b.get("w", 0), h=b.get("h", 0), source_text=""),
                            )
                            or inpainter._is_jagged_mask(b.get("mask_pts"))
                            or inpainter._has_flat_mask_edge(b.get("mask_pts"))
                        )
                    )
                    or (b.get("is_bubble") and not b.get("mask_pts"))
                )
                for b in session_bubbles
            )
            reclean_floating = (floating_style != cached_floating_style) and has_floating_bubbles
            needs_orig = any(b.get("skip_inpaint") for b in session_bubbles) or reclean_floating or has_partial_masks

            # Skip re-extracting/re-stitching the original CBZ whenever bg_cache
            # already holds all pages/chunks and no bubble needs restore-from-original.
            cbz_path = os.path.join(_ROOT, "input", cbz_name)
            import tempfile
            chunk_meta = session.get("chunk_meta")
            cache_matches_chunks = (
                has_cache
                and (not chunk_meta or len(cached_bg_pages) == int(chunk_meta.get("num_chunks", 0)))
            )

            if cache_matches_chunks and not needs_orig:
                logger.info("Re-render: using bg_cache directly (%d pages, skipping CBZ stitch/extract).", len(cached_bg_pages))
                tmp_dir = None
                images = [str(p) for p in cached_bg_pages]
            elif os.path.exists(cbz_path):
                if chunk_meta:
                    webtoon_strip_height = 0
                    chunk_height = int(chunk_meta.get("chunk_height", 0))
                    chunk_overlap = int(chunk_meta.get("chunk_overlap", 0))
                    logger.info("Re-render: Reloaded chunk config from session (h=%d, overlap=%d)", chunk_height, chunk_overlap)
                else:
                    webtoon_strip_height = 0
                    chunk_height = 0
                    chunk_overlap = 0

                chunk_specs_override = (
                    chunk_meta.get("chunks")
                    if chunk_meta and chunk_meta.get("dynamic_cut_applied")
                    else None
                )
                tmp_dir, images = extract_cbz(
                    cbz_path,
                    webtoon_strip_height=webtoon_strip_height,
                    chunk_height=chunk_height,
                    chunk_overlap=chunk_overlap,
                    chunk_specs_override=chunk_specs_override,
                )
            elif has_cache:
                logger.warning("Re-render: original CBZ not found at %s; using bg_cache (%d pages).", cbz_path, len(cached_bg_pages))
                tmp_dir = None
                images = [str(p) for p in cached_bg_pages]
            else:
                logger.error("Re-render: original CBZ not found and no bg_cache exists: %s", cbz_path)
                _tq.update(jid, status="error", error="Original CBZ not found")
                return

            output_tmp = tempfile.mkdtemp(prefix="cbz_rerender_")
            
            _tq.update(jid, status="processing", progress=0, total=len(images), progress_text="Rendering pages...")

            if has_cache:
                logger.info("Re-render: found instant bg_cache for %s", cbz_name)

            # Reload chunk_meta from tmp_dir if extraction produced a fresh one,
            # preserving saved seams & dynamic cut flags so re-render matches cached pages.
            chunk_meta_path = os.path.join(tmp_dir, "chunk_metadata.json") if tmp_dir else None
            if chunk_meta_path and os.path.exists(chunk_meta_path):
                prev_meta = chunk_meta if isinstance(chunk_meta, dict) else {}
                saved_seams = prev_meta.get("seams")
                was_dynamic = bool(prev_meta.get("dynamic_cut_applied"))
                was_trimmed = bool(prev_meta.get("already_trimmed"))
                with open(chunk_meta_path, "r", encoding="utf-8") as _f:
                    chunk_meta = json.load(_f)
                expected_seam_cnt = max(0, len(chunk_meta.get("chunks", [])) - 1)
                if isinstance(saved_seams, list) and len(saved_seams) == expected_seam_cnt:
                    chunk_meta["seams"] = saved_seams
                if was_dynamic:
                    chunk_meta["dynamic_cut_applied"] = True
                if was_trimmed:
                    chunk_meta["already_trimmed"] = True

            # Precompute per-chunk crop bounds so _render_cached_page can trim
            # overlaps in memory before saving (avoids a second PNG decode/encode pass).
            trim_bounds = {}
            if has_cache and chunk_meta and chunk_meta.get("chunk_overlap", 0) > 0 and not chunk_meta.get("already_trimmed"):
                chunks_info = chunk_meta.get("chunks", [])
                if len(chunks_info) == len(images) and len(chunks_info) > 1:
                    from types import SimpleNamespace
                    from core.batch_processor import _compute_chunk_seams, _chunk_kept_y_range
                    bubbles_by_chunk = {
                        i: [SimpleNamespace(x=b.get("x", 0), y=b.get("y", 0), w=b.get("w", 0), h=b.get("h", 0), mask_pts=b.get("mask_pts"))
                            for b in bubbles_by_page.get(i + 1, [])]
                        for i in range(len(chunks_info))
                    }
                    seams = _compute_chunk_seams(chunk_meta, bubbles_by_chunk)
                    for i, cinfo in enumerate(chunks_info):
                        kt, kb = _chunk_kept_y_range(i, chunk_meta, seams)
                        trim_bounds[i] = (kt, kb, cinfo["y_end"] - cinfo["y_start"])

            all_regions = []
            inline_trimmed = bool(trim_bounds)
            trim_fallback_needed = False

            use_yuzumarker = cfg.get("font_detection_engine") == "yuzumarker"
            if use_yuzumarker:
                print("\n[AI] Using Yuzumarker Font Detection for rendering.")

            def _render_cached_page(args):
                nonlocal trim_fallback_needed
                page_idx, img_path = args
                page_num = page_idx + 1
                page_bubbles = bubbles_by_page.get(page_num, [])
                page_regions = []
                bounds = trim_bounds.get(page_idx)

                if not page_bubbles:
                    out_page = os.path.join(output_tmp, Path(img_path).name)
                    if bounds:
                        from PIL import Image
                        kt, kb, expected_h = bounds
                        with Image.open(img_path) as im:
                            if im.height == expected_h and (kt > 0 or kb < expected_h) and kb > kt:
                                cropped = im.crop((0, kt, im.width, kb))
                                cropped.save(out_page, format="PNG", compress_level=1)
                                return page_num, page_regions
                            elif im.height != expected_h:
                                trim_fallback_needed = True
                    shutil.copy2(img_path, out_page)
                    return page_num, page_regions

                from PIL import Image
                import numpy as np
                out_page = os.path.join(output_tmp, Path(img_path).stem + ".png")
                cached_bg_path = os.path.join(bg_cache_dir, f"page_{page_num:04d}.png")
                if not os.path.exists(cached_bg_path):
                    logger.warning(f"Cache miss for page {page_num:04d}, copying original")
                    shutil.copy2(img_path, out_page)
                    if bounds:
                        trim_fallback_needed = True
                    return page_num, page_regions

                inpainted_image = Image.open(cached_bg_path).convert("RGB")
                orig_img = None
                ref_np = None
                regions = []
                repaired_regions = []
                page_other_boxes = [
                    BubbleRegion(
                        x=ob.get("x", 0),
                        y=ob.get("y", 0),
                        w=ob.get("w", 0),
                        h=ob.get("h", 0),
                        source_text="",
                    )
                    for ob in page_bubbles
                    if ob is not None
                ]
                for idx_sb, sb in enumerate(page_bubbles):
                    x = sb.get("x", 0)
                    y = sb.get("y", 0)
                    w = sb.get("w", 0)
                    h = sb.get("h", 0)
                    sb_mask = sb.get("mask_pts")
                    sb_text_mask = sb.get("text_mask_pts")
                    needs_mask_check = (
                        not sb.get("skip_inpaint")
                        and (
                            (
                                bool(sb_mask)
                                and (
                                    not inpainter._mask_covers_region(
                                        sb_mask, BubbleRegion(x=x, y=y, w=w, h=h, source_text="")
                                    )
                                    or inpainter._is_jagged_mask(sb_mask)
                                    or inpainter._has_flat_mask_edge(sb_mask, inpainted_image.height)
                                )
                            )
                            or (bool(sb.get("is_bubble")) and not sb_mask)
                        )
                    )
                    br = BubbleRegion(
                        x=x, y=y, w=w, h=h,
                        source_text=sb.get("source_text", ""),
                        translated_text=sb.get("translated_text", "") if not sb.get("skip_inpaint") else "",
                        font_cfg=font_cfg,
                        bubble_id=0 if (sb_mask or sb.get("is_bubble")) else -1,
                        mask_pts=sb_mask,
                        text_mask_pts=sb_text_mask,
                        is_bubble_text=bool(sb.get("is_bubble")),
                    )
                    is_partial = False
                    if needs_mask_check:
                        if ref_np is None:
                            if tmp_dir is not None and os.path.exists(img_path):
                                if orig_img is None:
                                    orig_img = Image.open(img_path).convert("RGB")
                                ref_np = np.array(orig_img)
                            else:
                                ref_np = np.array(inpainted_image)
                        prev_bid = br.bubble_id
                        prev_mask = br.mask_pts
                        inpainter._strip_partial_mask(ref_np, br)
                        healed_flat = False
                        if br.mask_pts is not None:
                            other_page_regs = [
                                o for j_sb, o in enumerate(page_other_boxes) if j_sb != idx_sb
                            ]
                            healed_flat = inpainter._heal_flat_mask(ref_np, br, other_regions=other_page_regs)
                        is_partial = (
                            (prev_mask is not None and br.mask_pts is None)
                            or (prev_bid != -1 and br.bubble_id == -1)
                            or healed_flat
                        )
                    if bounds:
                        kt, kb, expected_h = bounds
                        if inpainted_image.height == expected_h:
                            br._seam_y_range = (kt, kb)
                    if sb.get("skip_inpaint"):
                        if w > 0 and h > 0 and tmp_dir is not None and os.path.exists(img_path):
                            if orig_img is None:
                                orig_img = Image.open(img_path).convert("RGB")
                            _restore_ignored_bubble(inpainted_image, orig_img, sb)
                    else:
                        regions.append(br)
                        if is_partial:
                            repaired_regions.append(br)
                    page_regions.append((None, br, page_num, ""))

                if (reclean_floating or repaired_regions) and tmp_dir is not None and os.path.exists(img_path):
                    if orig_img is None:
                        orig_img = Image.open(img_path).convert("RGB")
                    if reclean_floating:
                        inpainted_image = inpainter._clean_floating_regions_only(
                            inpainted_image, orig_img, regions, include_regions=repaired_regions
                        )
                    elif repaired_regions:
                        inpainted_image = inpainter._clean_floating_regions_only(
                            inpainted_image, orig_img, repaired_regions, include_regions=repaired_regions
                        )

                final = inpainter.render_text(inpainted_image, regions)
                if bounds:
                    kt, kb, expected_h = bounds
                    if final.height == expected_h and kb > kt:
                        if kt > 0 or kb < final.height:
                            final = final.crop((0, kt, final.width, kb))
                    else:
                        trim_fallback_needed = True
                final.save(out_page, format="PNG", compress_level=1)
                return page_num, page_regions

            if has_cache and not use_yuzumarker:
                import concurrent.futures
                max_workers = min(12, os.cpu_count() or 4, max(1, len(images)))
                done_count = 0
                per_page_results = {}
                with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
                    futures = [pool.submit(_render_cached_page, (idx, p)) for idx, p in enumerate(images)]
                    for fut in concurrent.futures.as_completed(futures):
                        pg_num, pg_regs = fut.result()
                        per_page_results[pg_num] = pg_regs
                        done_count += 1
                        _tq.update(jid, progress=done_count)
                for pg_num in sorted(per_page_results):
                    all_regions.extend(per_page_results[pg_num])
            elif has_cache:
                for idx, img_path in enumerate(images):
                    pg_num, pg_regs = _render_cached_page((idx, img_path))
                    all_regions.extend(pg_regs)
                    _tq.update(jid, progress=pg_num)
            else:
                for page_idx, img_path in enumerate(images):
                    page_num = page_idx + 1
                    page_bubbles = bubbles_by_page.get(page_num, [])

                    if not page_bubbles:
                        out_page = os.path.join(output_tmp, Path(img_path).name)
                        shutil.copy2(img_path, out_page)
                    else:
                        out_page = os.path.join(output_tmp, Path(img_path).stem + ".png")
                        # 🐢 FALLBACK: Old slow behavior (re-run OCR and Masking)
                        image, detected_regions = inpainter.detect_and_ocr(img_path)

                        filtered_regions = []
                        for region in detected_regions:
                            skip = False
                            matched_sb = None

                            for sb in page_bubbles:
                                if region.source_text.strip() == sb.get("source_text", "").strip():
                                    matched_sb = sb
                                    break
                            
                            if not matched_sb:
                                best_iou = 0.0
                                rx, ry, rw, rh = region.x, region.y, region.w, region.h
                                for sb in page_bubbles:
                                    sx, sy, sw, sh = sb.get("x", 0), sb.get("y", 0), sb.get("w", 0), sb.get("h", 0)
                                    inter_x = max(rx, sx)
                                    inter_y = max(ry, sy)
                                    inter_w = max(0, min(rx + rw, sx + sw) - inter_x)
                                    inter_h = max(0, min(ry + rh, sy + sh) - inter_y)
                                    
                                    if inter_w > 0 and inter_h > 0:
                                        inter_area = inter_w * inter_h
                                        union_area = rw * rh + sw * sh - inter_area
                                        iou = inter_area / union_area if union_area > 0 else 0
                                        if iou > best_iou:
                                            best_iou = iou
                                            matched_sb = sb
                                            
                                if best_iou < 0.3:
                                    matched_sb = None

                            if matched_sb:
                                region.translated_text = matched_sb.get("translated_text", "")
                                region.font_cfg = font_cfg
                                if matched_sb.get("skip_inpaint"):
                                    skip = True
                            else:
                                region.font_cfg = font_cfg
                                
                            all_regions.append((None, region, page_num, ""))
                            if not skip:
                                filtered_regions.append(region)

                        inpainted_img = inpainter.inpaint(image, filtered_regions)
                        final_img = inpainter.render_text(inpainted_img, filtered_regions)
                        final_img.save(out_page, format="PNG", compress_level=1)
                    _tq.update(jid, progress=page_num)

            # Repack into output CBZ
            output_dir = cfg.get("output_folder", "./output")
            if not os.path.isabs(output_dir):
                output_dir = os.path.join(_ROOT, output_dir)
            os.makedirs(output_dir, exist_ok=True)
            output_cbz = os.path.join(output_dir, cbz_name)

            # Reassemble overlapping chunks if chunking was used (and not already trimmed inline)
            if chunk_meta and chunk_meta.get("chunk_overlap", 0) > 0 and not chunk_meta.get("already_trimmed") and (not inline_trimmed or trim_fallback_needed):
                from core.batch_processor import _reassemble_chunks
                logger.info("Re-render: Trimming overlaps for %d chunks...", chunk_meta.get("num_chunks", 0))
                _tq.update(jid, progress_text="Trimming overlaps...")
                _reassemble_chunks(output_tmp, chunk_meta, logger, all_regions)

            # Remove old output if exists
            if os.path.exists(output_cbz):
                os.remove(output_cbz)
            rerender_compress_default = bool(cfg.get("compress_on_rerender", cfg.get("compress_output", False)))
            compress_fmt, compress_q = normalize_compression_options(
                compress_output=rerender_compress_default if req_compress_output is None else bool(req_compress_output),
                output_format=req_output_format or cfg.get("output_format", "webp"),
                output_quality=req_output_quality if req_output_quality is not None else cfg.get("output_quality", 85),
                preset=compression_preset,
            )
            if compress_fmt != "none":
                _tq.update(jid, progress_text=f"Compressing ({compress_fmt.upper()}) & Repacking CBZ...")
            else:
                _tq.update(jid, progress_text="Repacking CBZ...")
            repack_cbz(output_tmp, output_cbz, compress_format=compress_fmt, compress_quality=compress_q)

            out_size = os.path.getsize(output_cbz) if os.path.exists(output_cbz) else 0
            _tq.update(jid, status="done", output_size_bytes=out_size)
            _tq._broadcast({"type": "outputs_updated"})
            logger.info("Re-render complete: %s (%.2f MB)", output_cbz, out_size / 1e6)
        except Exception as exc:
            _tq.update(jid, status="error", error=str(exc))
            logger.error("Re-render error: %s", exc, exc_info=True)
        finally:
            if tmp_dir:
                shutil.rmtree(tmp_dir, ignore_errors=True)
            if output_tmp:
                shutil.rmtree(output_tmp, ignore_errors=True)

    threading.Thread(target=_do_rerender, args=(job_id,), daemon=True).start()
    return jsonify({"ok": True, "message": "Re-render started in background."})


@app.route("/settings")
def settings_page():
    cfg   = _load_cfg()
    fonts = [f.name for f in Path(FONTS_DIR).iterdir() if f.suffix.lower() == ".ttf"]
    series_list = _get_series_list()
    return render_template("settings.html", cfg=cfg, fonts=fonts, series_list=series_list, SUPPORTED_LANGUAGES=SUPPORTED_LANGUAGES)


@app.route("/settings/data")
@require_auth
def settings_data():
    """Return the current config as JSON so the Vercel UI shell can populate the settings form."""
    cfg = _load_cfg()
    fonts = [f.name for f in Path(FONTS_DIR).iterdir() if f.suffix.lower() == ".ttf"]
    return jsonify({"cfg": cfg, "fonts": fonts})


@app.route("/settings/save", methods=["POST"])
@require_auth
def settings_save():
    cfg = _load_cfg()
    # Update output folder
    cfg["output_folder"] = request.form.get("output_folder", "./output").strip()
    cfg["gpu_device"]    = request.form.get("gpu_device", "cuda").strip()
    cfg["ocr_engine"]    = request.form.get("ocr_engine", "auto").strip()
    cfg["use_sam_masks"] = request.form.get("use_sam_masks") == "on"
    cfg["source_lang"]   = request.form.get("source_lang", "").strip()
    cfg["target_lang"]   = request.form.get("target_lang", "eng_Latn").strip()
    cfg["detection_engine"] = request.form.get("detection_engine", "ogkalu_rtdetr").strip()
    cfg["inpaint_engine"] = request.form.get("inpaint_engine", "lama").strip()
    cfg["auto_detect_engine"] = request.form.get("auto_detect_engine", "gemini").strip()
    cfg["auto_ocr_japanese"] = request.form.get("auto_ocr_japanese", "hayai_ocr").strip()
    cfg["auto_ocr_chinese"] = request.form.get("auto_ocr_chinese", "baberu_ocr").strip()
    cfg["auto_ocr_korean"] = request.form.get("auto_ocr_korean", "pororo").strip()
    cfg["auto_ocr_others"] = request.form.get("auto_ocr_others", "baberu_ocr").strip()
    cfg.pop("auto_ocr_asian", None)
    
    try:
        cfg["webtoon_strip_height"] = int(request.form.get("webtoon_strip_height", 0))
    except ValueError:
        pass
    cfg["font_detection_engine"] = request.form.get("font_detection_engine", "default").strip()
    cfg["floating_text_style"] = _normalize_floating_text_style(request.form.get("floating_text_style", "default"))
    
    # Default font
    cfg.setdefault("default_font", {})
    cfg["default_font"]["family"] = request.form.get("font_family", "").strip() or None
    cfg["default_font"]["color"]  = request.form.get("font_color", "auto").strip()
    cfg["default_font"]["size"]   = request.form.get("font_size", "auto").strip() or "auto"

    # Advanced Detection
    try:
        cfg["detection_confidence"] = max(0.05, min(0.90, float(request.form.get("detection_confidence", 0.25))))
    except (TypeError, ValueError):
        cfg["detection_confidence"] = 0.25
    try:
        cfg["sfx_strictness"] = max(0.0, min(0.95, float(request.form.get("sfx_strictness", 0.55))))
    except (TypeError, ValueError):
        cfg["sfx_strictness"] = 0.55
    try:
        cfg["solid_bg_threshold"] = max(16, min(100, int(float(request.form.get("solid_bg_threshold", 22)))))
    except (TypeError, ValueError):
        cfg["solid_bg_threshold"] = 22
    try:
        cfg["mask_shrink_px"] = max(0, min(10, int(float(request.form.get("mask_shrink_px", 0)))))
    except (TypeError, ValueError):
        cfg["mask_shrink_px"] = 0
    cfg["enable_gap_filling"] = request.form.get("enable_gap_filling") == "on"
    cfg["enable_nuisance_filter"] = request.form.get("enable_nuisance_filter") == "on"
    
    # OCR & Upscaling
    cfg["ocr_super_res"] = request.form.get("ocr_super_res") == "on"
    try:
        cfg["ocr_upscale_factor"] = float(request.form.get("ocr_upscale_factor", 2.0))
    except ValueError:
        cfg["ocr_upscale_factor"] = 2.0
    
    global_upscale_impl = request.form.get("global_upscale_impl", "none").strip()
    cfg["global_upscale_impl"] = global_upscale_impl
    cfg["global_upscale"] = (global_upscale_impl != "none")
    
    # Manhwa Chunking Defaults
    cfg["manhwa_chunking"] = request.form.get("manhwa_chunking") == "on"
    try:
        cfg["chunk_height"] = int(request.form.get("chunk_height", 2500))
        cfg["chunk_overlap"] = int(request.form.get("chunk_overlap", 250))
    except ValueError:
        pass
    cfg["dynamic_page_cut"] = request.form.get("dynamic_page_cut") == "on"

    # Output Compression Defaults
    cfg["compress_output"] = request.form.get("compress_output") == "on"
    cfg["compress_on_rerender"] = request.form.get("compress_on_rerender") == "on"
    fmt_val = request.form.get("output_format", "webp").strip().lower()
    cfg["output_format"] = fmt_val if fmt_val in ("webp", "jpeg", "png") else "webp"
    try:
        q_val = int(request.form.get("output_quality", 85))
        cfg["output_quality"] = max(10, min(100, q_val))
    except ValueError:
        cfg["output_quality"] = 85

    # Translation engine
    cfg["translation_engine"] = request.form.get("translation_engine", "nllb").strip() or "nllb"
    # Tunnel URL (configurable from settings page)
    tunnel_url = request.form.get("tunnel_url", "").strip()
    if tunnel_url:
        cfg["tunnel_url"] = tunnel_url

    # API keys — skip redacted placeholders (••••) sent by the frontend
    def _save_key(form_name, cfg_key):
        val = request.form.get(form_name, "").strip()
        if val and not val.startswith("••••"):
            cfg[cfg_key] = val

    _save_key("deepl_api_key", "deepl_api_key")
    _save_key("google_api_key", "google_api_key")
    _save_key("groq_api_key", "groq_api_key")
    
    # Save custom Gemini prompt
    cfg["google_system_prompt"] = request.form.get("google_system_prompt", "").strip()
    
    _save_key("baidu_app_id", "baidu_app_id")
    _save_key("baidu_secret_key", "baidu_secret_key")
    _save_key("sarvam_api_key", "sarvam_api_key")
    # Ollama settings (always save — they have defaults)
    ollama_model = request.form.get("ollama_model", "").strip()
    if ollama_model:
        cfg["ollama_model"] = ollama_model
    ollama_url = request.form.get("ollama_url", "").strip()
    if ollama_url:
        cfg["ollama_url"] = ollama_url

    _save_cfg(cfg)
    return redirect(url_for("settings_page"))


@app.route("/settings/upload_font", methods=["POST"])
@require_auth
def upload_font():
    if "font_file" not in request.files:
        return jsonify({"error": "No file"}), 400
    f = request.files["font_file"]
    if not f.filename.lower().endswith(".ttf"):
        return jsonify({"error": "Only .ttf files accepted"}), 400
    save_path = os.path.join(FONTS_DIR, f.filename)
    f.save(save_path)
    return jsonify({"ok": True, "path": f"./fonts/{f.filename}"})

# ── Internal helpers ──────────────────────────────────────────────────────────

def _restore_ignored_bubble(target_img, original_img, bubble: dict):
    """Restore ignored bubble pixels from the original page without a hard crop seam."""
    from PIL import Image, ImageDraw, ImageFilter

    if original_img.size != target_img.size:
        original_img = original_img.resize(target_img.size, Image.LANCZOS)

    width, height = target_img.size
    x = int(bubble.get("x", 0))
    y = int(bubble.get("y", 0))
    w = int(bubble.get("w", 0))
    h = int(bubble.get("h", 0))
    if w <= 0 or h <= 0:
        return

    mask = Image.new("L", target_img.size, 0)
    draw = ImageDraw.Draw(mask)
    mask_pts = bubble.get("mask_pts")

    if mask_pts and len(mask_pts) > 2:
        pts = [(int(px), int(py)) for px, py in mask_pts]
        draw.polygon(pts, fill=255)
        mask = mask.filter(ImageFilter.MaxFilter(7)).filter(ImageFilter.GaussianBlur(1))
    else:
        pad = 12
        x1 = max(0, x - pad)
        y1 = max(0, y - pad)
        x2 = min(width, x + w + pad)
        y2 = min(height, y + h + pad)
        draw.rectangle((x1, y1, x2, y2), fill=255)
        mask = mask.filter(ImageFilter.GaussianBlur(2))

    target_img.paste(original_img, (0, 0), mask)


def _update_session_bubble(cbz_name: str, source_text: str, translated_text: str,
                           approved: bool, edited: bool, skip_inpaint: bool = False,
                           rejected: bool = False, bubble_index: int = None):
    """Update a bubble in the session JSON so edits persist across page refreshes."""
    session_path = os.path.join(SESSIONS_DIR, cbz_name.replace(".cbz", "") + ".json")
    if not os.path.exists(session_path):
        return
    try:
        with _session_lock:
            with open(session_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            bubbles = data.get("bubbles", [])
            
            # 1. Try updating by index (most reliable)
            if bubble_index is not None and 0 <= bubble_index < len(bubbles):
                b = bubbles[bubble_index]
                b["translated_text"] = translated_text
                b["approved"] = approved
                b["edited"] = edited
                b["skip_inpaint"] = skip_inpaint
                b["rejected"] = rejected
            else:
                # 2. Fallback to text matching (old way)
                for b in bubbles:
                    if b.get("source_text", "").strip() == source_text.strip():
                        b["translated_text"] = translated_text
                        b["approved"] = approved
                        b["edited"] = edited
                        b["skip_inpaint"] = skip_inpaint
                        b["rejected"] = rejected

            with open(session_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.error("Session update error: %s", exc)


def _get_series_list():
    from memory.memory_manager import MemoryManager
    mm = MemoryManager()
    return mm.list_series()


def _append_approved_pair(source_lang: str, source_text: str, translated_text: str):
    """Training data export removed (all approved pairs remain in SQLite memory)."""
    return


def _append_rejected_pair(source_lang: str, source_text: str, translated_text: str):
    """Training data export removed (all rejected pairs remain in SQLite memory)."""
    return





_win_ctrl_handler_ref = None


def _clear_sessions_dir():
    """Delete all session data (JSONs, crops, bg_cache) while keeping SESSIONS_DIR."""
    if not os.path.isdir(SESSIONS_DIR):
        return
    with _session_lock:
        try:
            with os.scandir(SESSIONS_DIR) as entries:
                for entry in entries:
                    try:
                        if entry.is_dir(follow_symlinks=False):
                            shutil.rmtree(entry.path, ignore_errors=True)
                        else:
                            os.remove(entry.path)
                    except OSError:
                        pass
        except OSError:
            pass


def _register_session_cleanup():
    """Ensure session data is cleared on normal exit, signals, or Windows CMD close."""
    global _win_ctrl_handler_ref
    atexit.register(_clear_sessions_dir)

    def _signal_handler(signum, frame):
        _clear_sessions_dir()
        raise SystemExit(0)

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig = getattr(signal, sig_name, None)
        if sig is not None:
            try:
                signal.signal(sig, _signal_handler)
            except (ValueError, OSError):
                pass

    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes

            HandlerRoutine = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.DWORD)

            def _console_ctrl_handler(ctrl_type):
                # Clear on CTRL_C (0), CTRL_BREAK (1), CTRL_CLOSE (2), LOGOFF (5), SHUTDOWN (6)
                if ctrl_type in (0, 1, 2, 5, 6):
                    _clear_sessions_dir()
                return False

            _win_ctrl_handler_ref = HandlerRoutine(_console_ctrl_handler)
            ctypes.windll.kernel32.SetConsoleCtrlHandler(_win_ctrl_handler_ref, True)
        except Exception:
            pass


# ── Entry point ───────────────────────────────────────────────────────────────

# Ensure auth token is generated on startup
_ensure_auth_token()

if __name__ == "__main__":
    _clear_sessions_dir()
    _register_session_cleanup()
    try:
        app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
    finally:
        _clear_sessions_dir()
