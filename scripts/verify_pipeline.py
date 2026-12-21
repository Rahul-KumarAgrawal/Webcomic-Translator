"""Fast CPU-only regression checks for detection dedup, SFX filtering, inpainting, and layout.

Usage:
    .\\runtime\\python\\python.exe scripts\\verify_pipeline.py
"""

import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.batch_processor import _dedup_global_regions
from core.inpainter import Inpainter
from core.pipeline.detectors import DetectorMixin, is_overlapping_text_duplicate
from core.pipeline.types import BubbleRegion
from web.app import _restore_ignored_bubble


class _DummyDet(DetectorMixin):
    def __init__(self, cfg=None):
        self.cfg = cfg or {}


def test_text_aware_dedup():
    det = _DummyDet()
    # Tight full dialogue vs larger tail-padded partial slice with 1-char OCR typo
    r_full = BubbleRegion(x=100, y=100, w=220, h=120, source_text="也就是说,狮子先生知道那个老人是谁咯?", bubble_id=0)
    r_part = BubbleRegion(x=95, y=180, w=240, h=160, source_text="那个老人是進咯?", bubble_id=1)
    assert is_overlapping_text_duplicate(r_full.bbox, r_full.source_text, r_part.bbox, r_part.source_text) == "b"
    kept = det._deduplicate_contained_regions([r_full, r_part])
    assert len(kept) == 1 and kept[0].source_text == r_full.source_text

    # Separate non-overlapping bubbles with overlapping text must both survive
    r_other = BubbleRegion(x=500, y=100, w=220, h=120, source_text="那个老人是谁咯?", bubble_id=2)
    assert len(det._deduplicate_contained_regions([r_full, r_other])) == 2

    # Containment dedup must not discard non-empty OCR text if the larger box is empty
    r_small_txt = BubbleRegion(x=110, y=110, w=100, h=60, source_text="你好世界", bubble_id=-1)
    r_large_empty = BubbleRegion(x=100, y=100, w=140, h=90, source_text="", bubble_id=0)
    kept_txt = det._deduplicate_contained_regions([r_small_txt, r_large_empty])
    assert len(kept_txt) == 1 and kept_txt[0].source_text == "你好世界"


def test_chunk_seam_dedup():
    p0 = {
        "valid_regions": [
            BubbleRegion(x=100, y=1950, w=220, h=120, source_text="也就是说,狮子先生知道那个老人是谁咯?", bubble_id=0)
        ]
    }
    # Padded fallback box starting at y=8 (> old threshold 6) inside chunk 1 overlap
    p1 = {"valid_regions": [BubbleRegion(x=95, y=8, w=240, h=160, source_text="那个老人是進咯?", bubble_id=1)]}
    chunks = [{"y_start": 0, "y_end": 2500}, {"y_start": 2000, "y_end": 4500}]
    kept = _dedup_global_regions([p0, p1], chunks)
    assert len(kept) == 1 and kept[0]["region"].source_text == p0["valid_regions"][0].source_text


def test_sfx_filter_ellipsis_dialogue():
    det = _DummyDet({"content_mode": "manhwa", "sfx_strictness": 0.80})
    img = Image.new("RGB", (720, 754), (255, 255, 255))
    r_dlg = BubbleRegion(x=226, y=360, w=233, h=294, source_text="恩...?呵〜昨天吗?", confidence=0.92, bubble_id=-1)
    r_sfx = BubbleRegion(x=100, y=100, w=220, h=180, source_text="哈哈哈哈", confidence=0.80, bubble_id=-1)
    kept = det._apply_sfx_strictness_filter(img, [r_dlg, r_sfx])
    texts = [r.source_text for r in kept]
    assert "恩...?呵〜昨天吗?" in texts, f"Ellipsis dialogue wrongly dropped: {texts}"
    assert "哈哈哈哈" not in texts, f"Repeated SFX wrongly kept: {texts}"


def test_solid_inpaint_skip_guard_and_gray_text():
    inp = Inpainter({"inpaint_engine": "solid", "solid_bg_threshold": 36, "text_mask_engine": "default"})
    canvas = np.full((220, 220, 3), 255, dtype=np.uint8)
    canvas[70:90, 70:130] = (0, 0, 0)      # active black text
    canvas[92:104, 70:130] = (145, 145, 145)  # active medium-gray text
    canvas[150:170, 70:130] = (0, 0, 0)    # non-overlapping ignored region
    poly = [[40, 40], [180, 40], [180, 190], [40, 190]]
    a_reg = BubbleRegion(x=50, y=50, w=100, h=60, source_text="active", bubble_id=0, mask_pts=poly)
    i_reg = BubbleRegion(x=50, y=80, w=100, h=100, source_text="ignored", bubble_id=0, mask_pts=poly, skip_inpaint=True)
    cleaned = np.array(inp._run_solid_inpaint(Image.fromarray(canvas), [a_reg, i_reg]))
    assert int(cleaned[70:104, 70:130].min()) >= 240, "Active black/gray text was not erased"
    assert int(cleaned[150:170, 70:130].min()) <= 10, "Non-overlapping ignored area was erased"

    # Dirty-bubble detector must catch medium-gray residual ink (diff ~ 110 > 48, and lighter gray diff ~ 60 > 48)
    gray_canvas = np.full((120, 120, 3), 255, dtype=np.uint8)
    gray_canvas[45:60, 40:80] = (195, 195, 195)  # diff = 60 (> 48, < old 70)
    r_g = BubbleRegion(x=20, y=20, w=80, h=80, source_text="gray", bubble_id=0)
    assert len(inp._find_dirty_solid_bubbles(gray_canvas, Image.fromarray(gray_canvas), [r_g])) == 1


def test_open_spiky_bubble_row_spans():
    inp = Inpainter({})
    syn = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.ellipse(syn, (150, 130), (65, 65), 0, 155, 385, (20, 20, 20), 8)
    syn_gray = np.mean(syn.astype(np.float32), axis=2)
    poly = [[85, 70], [215, 70], [215, 195], [85, 195]]
    r_syn = BubbleRegion(x=110, y=90, w=80, h=75, source_text="test", bubble_id=0, mask_pts=poly)
    rs = inp._build_bubble_row_spans(r_syn, use_full_bubble=True, img_w=300, img_gray=syn_gray, content_mode="manhwa")
    assert rs is not None and rs["width"] <= 150, f"Row spans leaked into white background: {rs['width']}"


def test_restore_ignored_bubble_guards():
    # 1. Duplicate ignored bubble (high overlap / subset text) must NOT restore anything
    target = Image.new("RGB", (300, 300), (255, 255, 255))
    orig = Image.new("RGB", (300, 300), (10, 20, 30))
    active = [{"x": 80, "y": 80, "w": 120, "h": 100, "source_text": "也就是说,狮子先生知道那个老人是谁咯?"}]
    dup = {"x": 80, "y": 140, "w": 120, "h": 110, "source_text": "那个老人是進咯?"}
    _restore_ignored_bubble(target, orig, dup, active_boxes=[(80, 80, 120, 100)], active_bubbles=active)
    assert target.getpixel((140, 200)) == (255, 255, 255), "Duplicate ignored bubble restored pixels"

    # 2. Non-duplicate ignored SFX near rim restores outside area while protecting active box
    target2 = Image.new("RGB", (300, 300), (255, 255, 255))
    sfx = {"x": 150, "y": 170, "w": 80, "h": 80, "source_text": "唰儿"}
    _restore_ignored_bubble(target2, orig, sfx, active_boxes=[(80, 80, 120, 100)], active_bubbles=active)
    assert target2.getpixel((190, 220)) == (10, 20, 30), "Non-duplicate ignored SFX was not restored"
    assert target2.getpixel((140, 130)) == (255, 255, 255), "Active bubble box was overwritten by SFX restore"


def main():
    tests = [
        test_text_aware_dedup,
        test_chunk_seam_dedup,
        test_sfx_filter_ellipsis_dialogue,
        test_solid_inpaint_skip_guard_and_gray_text,
        test_open_spiky_bubble_row_spans,
        test_restore_ignored_bubble_guards,
    ]
    for fn in tests:
        fn()
        print(f"[PASS] {fn.__name__}")
    print(f"ALL {len(tests)} REGRESSION TESTS PASSED")


if __name__ == "__main__":
    main()
