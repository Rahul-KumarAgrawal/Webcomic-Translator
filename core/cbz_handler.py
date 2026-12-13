"""
core/cbz_handler.py
Extract images from a CBZ file into a temp directory, and repack a
directory of images back into a clean CBZ (no extra metadata).
"""

import concurrent.futures
import io
import logging
import os
import shutil
import tempfile
import threading
import zipfile
from collections import deque
from pathlib import Path
from typing import Callable, List, Tuple
import pillow_avif

from core.model_paths import configure_cache_env

configure_cache_env()

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif", ".avif"}


def _is_image(name: str) -> bool:
    return Path(name).suffix.lower() in IMAGE_EXTENSIONS


def extract_cbz(cbz_path: str, webtoon_strip_height: int = 0,
                 chunk_height: int = 0, chunk_overlap: int = 0) -> Tuple[str, List[str]]:
    """
    Extract all images from *cbz_path* into a temporary directory.

    Chunking modes (evaluated in priority order):
      1. chunk_height > 0: Stitch all pages into one tall strip, then slice
         into overlapping chunks of *chunk_height* px with *chunk_overlap* px
         shared between consecutive chunks.
      2. webtoon_strip_height > 0: Legacy mode — merge consecutive images
         with similar widths up to the specified height limit (no overlap).

    Returns
    -------
    (tmp_dir, sorted_image_paths)
        tmp_dir        – caller must delete this directory when finished.
        sorted_image_paths – absolute paths to images, sorted naturally.
    """
    cbz_path = Path(cbz_path).resolve()
    if not cbz_path.exists():
        raise FileNotFoundError(f"CBZ not found: {cbz_path}")

    tmp_dir = tempfile.mkdtemp(prefix="cbz_extract_")
    logger.info("Extracting %s → %s", cbz_path.name, tmp_dir)

    try:
        with zipfile.ZipFile(cbz_path, "r") as zf:
            image_members = sorted(
                (m for m in zf.namelist() if not m.endswith("/") and _is_image(m)),
                key=_natural_sort_key,
            )
            if not image_members:
                shutil.rmtree(tmp_dir, ignore_errors=True)
                raise ValueError(f"No images found inside CBZ: {cbz_path}")

            # Priority 1: Overlapping chunk mode — stream directly from CBZ without
            # extracting every raw page to disk first.
            if chunk_height > 0:
                logger.info(
                    "Stitch-and-chunk mode: chunk_height=%d, overlap=%d",
                    chunk_height, chunk_overlap,
                )
                images = _stitch_and_chunk_from_zip(
                    tmp_dir, cbz_path, image_members, chunk_height, chunk_overlap
                )
                logger.info("Extracted %d images (after any merging)", len(images))
                return tmp_dir, images

            for member in image_members:
                zf.extract(member, tmp_dir)
    except zipfile.BadZipFile as exc:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise ValueError(f"Not a valid CBZ/ZIP file: {cbz_path}") from exc

    images = sorted(
        (
            str(Path(tmp_dir) / f)
            for f in _walk_images(tmp_dir)
        ),
        key=_natural_sort_key,
    )

    if not images:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise ValueError(f"No images found inside CBZ: {cbz_path}")

    # Priority 2: Legacy webtoon merge (no overlap)
    if webtoon_strip_height > 0:
        logger.info(f"Merging webtoon slices vertically up to {webtoon_strip_height}px...")
        images = _merge_vertical_strips(tmp_dir, images, webtoon_strip_height)

    logger.info("Extracted %d images (after any merging)", len(images))
    return tmp_dir, images


def _stitch_and_chunk_from_zip(
    tmp_dir: str,
    cbz_path: Path,
    image_members: List[str],
    chunk_height: int,
    chunk_overlap: int,
) -> List[str]:
    """Stream-decode pages directly from *cbz_path* and slice into overlapping chunks."""
    tl = threading.local()
    opened_zips: List[zipfile.ZipFile] = []
    zip_lock = threading.Lock()

    def _get_zf() -> zipfile.ZipFile:
        zf = getattr(tl, "zf", None)
        if zf is None:
            zf = zipfile.ZipFile(cbz_path, "r")
            tl.zf = zf
            with zip_lock:
                opened_zips.append(zf)
        return zf

    def _open_member(member: str):
        from PIL import Image
        data = _get_zf().read(member)
        return Image.open(io.BytesIO(data))

    def _fallback_extract(members: List[str]) -> List[str]:
        zf = _get_zf()
        for m in members:
            zf.extract(m, tmp_dir)
        return sorted(
            (str(Path(tmp_dir) / f) for f in _walk_images(tmp_dir)),
            key=_natural_sort_key,
        )

    try:
        return _run_stitch_and_chunk(
            tmp_dir=tmp_dir,
            sources=image_members,
            open_image_fn=_open_member,
            chunk_height=chunk_height,
            chunk_overlap=chunk_overlap,
            on_no_chunking_fn=_fallback_extract,
        )
    finally:
        for zf in opened_zips:
            try:
                zf.close()
            except Exception:
                pass


def _stitch_and_chunk(
    tmp_dir: str,
    image_paths: List[str],
    chunk_height: int,
    chunk_overlap: int,
) -> List[str]:
    """
    Stitch all pages vertically, then slice into overlapping chunks.

    Writes ``chunk_metadata.json`` in *tmp_dir* with global y-offsets for
    each chunk so downstream deduplication can compare bubble positions
    across chunk boundaries.
    """
    from PIL import Image

    if not image_paths:
        return image_paths

    chunk_paths = _run_stitch_and_chunk(
        tmp_dir=tmp_dir,
        sources=image_paths,
        open_image_fn=lambda p: Image.open(p),
        chunk_height=chunk_height,
        chunk_overlap=chunk_overlap,
        on_no_chunking_fn=lambda srcs: srcs,
    )

    if chunk_paths != image_paths:
        for p in image_paths:
            try:
                os.remove(p)
            except OSError:
                pass

    return chunk_paths


def _run_stitch_and_chunk(
    tmp_dir: str,
    sources: List[str],
    open_image_fn: Callable[[str], "Image.Image"],
    chunk_height: int,
    chunk_overlap: int,
    on_no_chunking_fn: Callable[[List[str]], List[str]],
) -> List[str]:
    """
    Core parallel stitch-and-chunk implementation.

    Pass 1: Measure all page dimensions in parallel.
    Pass 2: Decode & resize each contributing page at most once with a bounded
            prefetch window, composite chunks in C (Pillow), and PNG-encode
            chunks (compress_level=1) across a worker thread pool.
    """
    import json
    from PIL import Image

    if not sources:
        return sources

    chunk_overlap = max(0, min(chunk_overlap, chunk_height - 100))
    stride = chunk_height - chunk_overlap
    cpu_count = os.cpu_count() or 4
    io_workers = min(12, cpu_count, max(1, len(sources)))

    # ── Pass 1: measure dimensions in parallel ─────────────────────────────
    def _probe_dims(src: str):
        try:
            with open_image_fn(src) as img:
                w, h = img.size
                return (w, h, src)
        except Exception as e:
            logger.warning("Cannot read %s for dimensions: %s", src, e)
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=io_workers) as pool:
        probed = list(pool.map(_probe_dims, sources))

    page_dims = [item for item in probed if item is not None]
    if not page_dims:
        return on_no_chunking_fn(sources)

    max_width = max(w for w, _, _ in page_dims)
    total_height = 0
    page_y_offsets = []  # (page_idx, y_start, y_end, orig_w, src)

    for page_idx, (w, h, src) in enumerate(page_dims):
        if w != max_width and w > 0:
            scaled_h = int(h * (max_width / w))
        else:
            scaled_h = h
        page_y_offsets.append((page_idx, total_height, total_height + scaled_h, w, src))
        total_height += scaled_h

    if total_height <= chunk_height:
        logger.info("Total height %dpx ≤ chunk_height %dpx — no chunking needed.",
                    total_height, chunk_height)
        return on_no_chunking_fn([src for _, _, src in page_dims])

    # ── Precompute chunk boundaries and two-pointer overlap mapping ─────────
    chunk_specs = []  # (chunk_idx, chunk_y, chunk_y_end, actual_height, overlapping_pages)
    ref_counts = [0] * len(page_y_offsets)
    chunk_idx = 0
    chunk_y = 0
    page_cursor = 0
    num_pages = len(page_y_offsets)

    while chunk_y < total_height:
        chunk_y_end = min(chunk_y + chunk_height, total_height)
        actual_height = chunk_y_end - chunk_y

        while page_cursor < num_pages and page_y_offsets[page_cursor][2] <= chunk_y:
            page_cursor += 1

        overlapping = []
        scan = page_cursor
        while scan < num_pages and page_y_offsets[scan][1] < chunk_y_end:
            p_info = page_y_offsets[scan]
            if max(chunk_y, p_info[1]) < min(chunk_y_end, p_info[2]):
                overlapping.append(p_info)
                ref_counts[p_info[0]] += 1
            scan += 1

        chunk_specs.append((chunk_idx, chunk_y, chunk_y_end, actual_height, overlapping))

        chunk_idx += 1
        chunk_y += stride
        if chunk_y + chunk_overlap >= total_height:
            break

    # ── Pass 2: bounded-prefetch decode/resize + parallel PNG encode ───────
    decode_workers = min(8, cpu_count, max(1, num_pages))
    save_workers = min(12, cpu_count, max(1, len(chunk_specs)))
    prefetch_window = decode_workers * 3
    max_in_flight_saves = save_workers * 2

    def _decode_and_resize(src: str):
        with open_image_fn(src) as page_img:
            if page_img.mode != "RGB":
                page_img = page_img.convert("RGB")
            else:
                page_img.load()
            if page_img.width != max_width and page_img.width > 0:
                new_h = int(page_img.height * (max_width / page_img.width))
                page_img = page_img.resize((max_width, new_h), Image.Resampling.LANCZOS)
            return page_img

    def _save_chunk_png(canvas_img, path: str):
        canvas_img.save(path, format="PNG", compress_level=1)

    chunk_paths = []
    chunk_meta = []
    decode_futures = {}
    next_decode_idx = 0
    in_flight_saves = deque()

    with concurrent.futures.ThreadPoolExecutor(max_workers=decode_workers) as decode_pool, \
         concurrent.futures.ThreadPoolExecutor(max_workers=save_workers) as save_pool:

        def _schedule_decodes(target_idx: int):
            nonlocal next_decode_idx
            limit = min(num_pages, target_idx + prefetch_window)
            while next_decode_idx < limit:
                if ref_counts[next_decode_idx] > 0:
                    src = page_y_offsets[next_decode_idx][4]
                    decode_futures[next_decode_idx] = decode_pool.submit(_decode_and_resize, src)
                next_decode_idx += 1

        for c_idx, c_y, c_y_end, actual_height, overlapping in chunk_specs:
            if overlapping:
                _schedule_decodes(overlapping[-1][0] + 1)

            canvas = Image.new("RGB", (max_width, actual_height), (0, 0, 0))

            for page_idx, page_y_start, page_y_end, _, src in overlapping:
                try:
                    page_img = decode_futures[page_idx].result()
                    overlap_start = max(c_y, page_y_start)
                    overlap_end = min(c_y_end, page_y_end)
                    crop_top = overlap_start - page_y_start
                    crop_bottom = min(overlap_end - page_y_start, page_img.height)
                    if crop_top < crop_bottom:
                        paste_y = overlap_start - c_y
                        if crop_top == 0 and crop_bottom == page_img.height and page_img.width == max_width:
                            canvas.paste(page_img, (0, paste_y))
                        else:
                            strip = page_img.crop((0, crop_top, max_width, crop_bottom))
                            canvas.paste(strip, (0, paste_y))
                except Exception as e:
                    logger.warning("Error pasting page %s into chunk %d: %s", src, c_idx, e)
                finally:
                    ref_counts[page_idx] -= 1
                    if ref_counts[page_idx] <= 0:
                        decode_futures.pop(page_idx, None)

            chunk_name = f"chunk_{c_idx:04d}.png"
            chunk_path = os.path.join(tmp_dir, chunk_name)
            chunk_paths.append(chunk_path)
            chunk_meta.append({
                "chunk_index": c_idx,
                "y_start": c_y,
                "y_end": c_y_end,
                "height": actual_height,
                "width": max_width,
                "file": chunk_name,
            })

            while len(in_flight_saves) >= max_in_flight_saves:
                in_flight_saves.popleft().result()
            in_flight_saves.append(save_pool.submit(_save_chunk_png, canvas, chunk_path))
            canvas = None

        while in_flight_saves:
            in_flight_saves.popleft().result()

    meta_path = os.path.join(tmp_dir, "chunk_metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({
            "chunk_height": chunk_height,
            "chunk_overlap": chunk_overlap,
            "total_stitched_height": total_height,
            "stitched_width": max_width,
            "num_chunks": len(chunk_meta),
            "chunks": chunk_meta,
        }, f, indent=2)

    logger.info(
        "Stitched %d pages (%dpx tall) → %d overlapping chunks",
        len(page_dims), total_height, len(chunk_paths),
    )
    return sorted(chunk_paths, key=_natural_sort_key)


def _merge_vertical_strips(tmp_dir: str, image_paths: List[str], max_height: int) -> List[str]:
    from PIL import Image
    if not image_paths or max_height <= 0:
        return image_paths

    merged_paths = []
    current_batch = []
    current_height = 0
    current_width = 0
    out_idx = 1

    def save_batch():
        nonlocal out_idx, current_batch, current_height, current_width
        if not current_batch:
            return
            
        if len(current_batch) == 1:
            # Just move and rename
            img_path = current_batch[0]
            new_path = os.path.join(tmp_dir, f"merged_page_{out_idx:04d}.png")
            shutil.move(img_path, new_path)
            merged_paths.append(new_path)
        else:
            try:
                merged = Image.new("RGB", (current_width, current_height))
                y_offset = 0
                for ipath in current_batch:
                    img = Image.open(ipath)
                    # Resize width to match if slightly different
                    if img.width != current_width:
                        new_h = int(img.height * (current_width / img.width))
                        img = img.resize((current_width, new_h), Image.Resampling.LANCZOS)
                        
                    merged.paste(img, (0, y_offset))
                    y_offset += img.height
                    img.close()
                    os.remove(ipath)
                
                new_path = os.path.join(tmp_dir, f"merged_page_{out_idx:04d}.png")
                merged.save(new_path, format="PNG", compress_level=1)
                merged_paths.append(new_path)
            except Exception as e:
                logger.error("Failed to merge batch: %s", e)
                # Fallback: just append original paths if merge fails
                merged_paths.extend(current_batch)
                
        out_idx += 1
        current_batch.clear()
        current_height = 0
        current_width = 0

    for path in image_paths:
        try:
            with Image.open(path) as img:
                w, h = img.size
                
            if not current_batch:
                current_batch.append(path)
                current_width = w
                current_height = h
            elif (current_height + h) <= max_height and abs(current_width - w) < 200:
                # Fits within limit and width is roughly the same
                current_batch.append(path)
                current_height += h
            else:
                save_batch()
                current_batch.append(path)
                current_width = w
                current_height = h
        except Exception as e:
            logger.warning("Could not read image %s for metadata: %s", path, e)
            save_batch()
            merged_paths.append(path)

    save_batch()
    return sorted(merged_paths, key=_natural_sort_key)



def repack_cbz(image_dir: str, output_path: str) -> str:
    """
    Pack all images from *image_dir* into a clean CBZ at *output_path*.
    No extra metadata, comments, or hidden files are included.

    Returns the absolute path to the created CBZ.
    """
    image_dir = Path(image_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    images = sorted(
        (p for p in _walk_images(str(image_dir))),
        key=_natural_sort_key,
    )

    if not images:
        raise ValueError(f"No images found in directory: {image_dir}")

    logger.info("Repacking %d images → %s", len(images), output_path.name)

    with zipfile.ZipFile(output_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for rel_path in images:
            full_path = image_dir / rel_path
            zf.write(full_path, arcname=rel_path)

    logger.info("Repacked CBZ saved: %s", output_path)
    return str(output_path.resolve())


# ── Internal helpers ──────────────────────────────────────────────────────────

def _walk_images(base_dir: str) -> List[str]:
    """Return relative paths to all image files under base_dir."""
    result = []
    for root, _, files in os.walk(base_dir):
        for fname in files:
            if _is_image(fname):
                rel = os.path.relpath(os.path.join(root, fname), base_dir)
                result.append(rel)
    return result


def _natural_sort_key(s: str):
    """Sort strings containing numbers in human/natural order."""
    import re
    parts = re.split(r"(\d+)", str(s))
    return [int(p) if p.isdigit() else p.lower() for p in parts]
