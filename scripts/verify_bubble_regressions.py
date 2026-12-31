"""
Shared regression suite covering speech-bubble inpainting, text layout clamping,
floating box_border behavior, dark narration-box halo restoration, and hallucination filtering.

Run:
    .\\runtime\\python\\python.exe scripts\\verify_bubble_regressions.py
"""

import os
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.inpainter import BubbleRegion, Inpainter  # noqa: E402


def _make_base(w=400, h=400, bg=(205, 205, 205)):
    return np.full((h, w, 3), bg, dtype=np.uint8)


def _new_inpainter(**overrides):
    cfg = {
        "inpaint_engine": "solid",
        "floating_text_style": "box_border",
        "text_mask_engine": "default",
        "solid_bg_threshold": 20,
        "content_mode": "manga",
        "default_font": {"family": str(ROOT / "fonts" / "anime_ace.ttf"), "size": "auto", "color": "auto"},
        "hallucination_filter": {
            "enabled": True,
            "bubble_confidence_threshold": 0.10,
            "floating_confidence_threshold": 0.85,
            "max_dots_length": 8,
            "short_text_threshold": 3,
        },
    }
    cfg.update(overrides)
    return Inpainter(cfg)


def test_maskless_white_oval():
    inp = _new_inpainter()
    img = _make_base()
    cv2.ellipse(img, (200, 200), (75, 110), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (200, 200), (75, 110), 0, 0, 360, (15, 15, 15), 3)
    border = img[:, :, 0] < 60
    gray = img[:, :, 0] == 205
    cv2.putText(img, "TEST", (155, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    ink = (img[:, :, 0] < 60) & (~border)
    r = BubbleRegion(135, 95, 130, 210, "src", translated_text="HELLO", bubble_id=-1, mask_pts=None)
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    assert np.mean(out[border, 0] < 80) > 0.99
    assert np.sum(out[gray, 0] != 205) == 0
    assert np.mean(out[ink, 0] > 220) > 0.99
    assert not hasattr(r, "_box_border_cleaned")
    print("[PASS] 1. maskless white oval")


def test_maskless_starburst():
    inp = _new_inpainter()
    img = _make_base()
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    radii = np.array([105 if i % 2 == 0 else 72 for i in range(24)])
    poly = np.stack([200 + radii * np.cos(angles), 200 + radii * np.sin(angles) * 1.15], axis=1).astype(np.int32)
    cv2.fillPoly(img, [poly], (255, 255, 255))
    cv2.polylines(img, [poly], True, (15, 15, 15), 3)
    border = img[:, :, 0] < 60
    gray = img[:, :, 0] == 205
    cv2.putText(img, "BOOM", (150, 208), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    ink = (img[:, :, 0] < 60) & (~border)
    r = BubbleRegion(125, 105, 150, 190, "src", translated_text="BOOM!", bubble_id=-1, mask_pts=None)
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    assert np.mean(out[border, 0] < 80) > 0.99
    assert np.sum(out[gray, 0] != 205) == 0
    assert np.mean(out[ink, 0] > 220) > 0.99
    print("[PASS] 2. maskless starburst")


def test_maskless_narration_box():
    inp = _new_inpainter()
    img = _make_base()
    cv2.rectangle(img, (110, 110), (290, 290), (255, 255, 255), -1)
    cv2.rectangle(img, (110, 110), (290, 290), (15, 15, 15), 3)
    border = img[:, :, 0] < 60
    gray = img[:, :, 0] == 205
    cv2.putText(img, "NOTE", (155, 208), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    ink = (img[:, :, 0] < 60) & (~border)
    r = BubbleRegion(114, 114, 172, 172, "src", translated_text="NARRATION", bubble_id=-1, mask_pts=None)
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    assert np.mean(out[border, 0] < 80) > 0.99
    assert np.sum(out[gray, 0] != 205) == 0
    assert np.mean(out[ink, 0] > 220) > 0.99
    assert not hasattr(r, "_box_border_cleaned")
    print("[PASS] 3. maskless narration box")


def test_overshoot_rect_mask_on_white_oval():
    inp = _new_inpainter()
    img = _make_base(bg=(208, 208, 208))
    cv2.ellipse(img, (200, 200), (65, 95), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (200, 200), (65, 95), 0, 0, 360, (15, 15, 15), 3)
    border = img[:, :, 0] < 60
    gray = img[:, :, 0] == 208
    cv2.putText(img, "TEXT", (160, 208), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    ink = (img[:, :, 0] < 60) & (~border)
    r = BubbleRegion(
        140, 110, 125, 185, "src", bubble_id=0,
        mask_pts=[[130, 100], [275, 100], [275, 305], [130, 305]],
        is_bubble_text=True,
    )
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    assert np.mean(out[border, 0] < 80) > 0.99
    assert np.sum(out[gray, 0] != 208) == 0
    assert np.mean(out[ink, 0] > 220) > 0.99
    print("[PASS] 4. oversized rect mask on white oval")


def test_light_gray_235_corner_no_leak():
    inp = _new_inpainter()
    img = _make_base(bg=(235, 235, 235))
    cv2.ellipse(img, (150, 150), (60, 85), 0, 0, 360, (254, 254, 254), -1)
    cv2.ellipse(img, (150, 150), (60, 85), 0, 0, 360, (15, 15, 15), 3)
    border = img[:, :, 0] < 60
    gray = img[:, :, 0] == 235
    cv2.putText(img, "HI", (130, 158), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    ink = (img[:, :, 0] < 60) & (~border)
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    e_pts = np.stack([150 + 58 * np.cos(angles), 150 + 83 * np.sin(angles)], axis=1).astype(np.int32).tolist()
    r = BubbleRegion(100, 75, 120, 165, "src", bubble_id=0, mask_pts=e_pts, is_bubble_text=True)
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    assert np.mean(out[border, 0] < 80) > 0.99
    assert int(np.sum(np.max(np.abs(out.astype(int) - img.astype(int)), axis=2)[gray] > 0)) == 0
    assert np.mean(out[ink, 0] > 220) > 0.99
    print("[PASS] 5. light-gray [235] corner no leak")


def test_dark_box_lumpy_white_halo_restored_black():
    inp = _new_inpainter()
    img = np.zeros((320, 260, 3), dtype=np.uint8)
    # Draw lumpy vertical white halo around black text inside pure black narration box
    for y in range(85, 245, 24):
        cv2.circle(img, (125 + (8 if (y // 24) % 2 else -6), y), 22, (255, 255, 255), -1)
    cv2.putText(img, "JP", (108, 125), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    cv2.putText(img, "TXT", (102, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    cv2.putText(img, "END", (102, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    big = max(cv2.findContours((gray >= 200).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    r = BubbleRegion(95, 65, 65, 200, "src", translated_text="BLACK BOX", bubble_id=0, mask_pts=big.reshape(-1, 2).tolist(), is_bubble_text=True)
    inpainted = inp.inpaint(Image.fromarray(img), [r])
    bg = inp._detect_bubble_bg_color(inpainted, r)
    assert max(bg) < 20, f"Expected black background, got {bg}"
    print("[PASS] 6. dark box lumpy white halo -> black bg")


def test_white_oval_on_black_stays_white():
    inp = _new_inpainter()
    img = np.zeros((300, 300, 3), dtype=np.uint8)
    cv2.ellipse(img, (150, 150), (60, 95), 0, 0, 360, (255, 255, 255), -1)
    cv2.putText(img, "HI", (130, 160), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 3)
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    ov_pts = np.stack([150 + 60 * np.cos(angles), 150 + 95 * np.sin(angles)], axis=1).astype(np.int32).tolist()
    r = BubbleRegion(110, 110, 80, 80, "src", translated_text="HELLO", bubble_id=0, mask_pts=ov_pts, is_bubble_text=True)
    inpainted = inp.inpaint(Image.fromarray(img), [r])
    bg = inp._detect_bubble_bg_color(inpainted, r)
    assert min(bg) > 235, f"Expected white background, got {bg}"
    print("[PASS] 7. white oval on black stays white")


def test_clipped_bubble_panel_border_clamp():
    inp = _new_inpainter()
    img = np.full((300, 300, 3), (255, 255, 255), dtype=np.uint8)
    # Gray panel below y=60 with black horizontal panel border at y=58..61
    img[62:, :] = (160, 160, 160)
    img[58:62, 20:280] = (15, 15, 15)
    cv2.ellipse(img, (150, 62), (70, 120), 0, 0, 180, (255, 255, 255), -1)
    cv2.ellipse(img, (150, 62), (70, 120), 0, 0, 180, (15, 15, 15), 3)
    # Coarse mask overshooting UP past panel border into white gutter y=0
    bad_mask = [[85, 0], [215, 0], [215, 180], [85, 180]]
    r = BubbleRegion(105, 68, 90, 95, "src", translated_text="BESIDES, YOU'RE ON THE PILL ANYWAY", bubble_id=0, mask_pts=bad_mask, is_bubble_text=True)
    pil = Image.fromarray(img)
    final = inp.render_text(pil, [r])
    gutter_diff = int((np.max(np.abs(np.array(final)[:57].astype(int) - img[:57].astype(int)), axis=2) > 10).sum())
    assert gutter_diff == 0, f"Text leaked above panel border: {gutter_diff} px"
    print("[PASS] 8. clipped bubble panel border clamp")


def test_floating_text_inside_panel_gets_box_border():
    inp = _new_inpainter()
    img = np.full((300, 400, 3), (235, 205, 180), dtype=np.uint8)
    # Wide panel frame enclosing colored artwork
    cv2.rectangle(img, (20, 20), (380, 280), (15, 15, 15), 4)
    cv2.putText(img, "SFX", (60, 110), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
    r = BubbleRegion(50, 70, 80, 55, "src", translated_text="GOOD IDEA", bubble_id=-1, mask_pts=None)
    inpainted = inp.inpaint(Image.fromarray(img), [r])
    assert hasattr(r, "_box_border_cleaned"), "Floating text over artwork in panel MUST keep box_border!"
    gray = np.mean(np.asarray(inpainted).astype(np.float32), axis=2)
    assert not inp._has_enclosing_box_border(gray, r.x, r.y, r.x + r.w, r.y + r.h)
    assert not inp._is_inside_existing_speech_bubble(gray, r)
    print("[PASS] 9. floating text over artwork in panel keeps box_border")


def test_floating_white_halo_over_dark_art_gets_box_border():
    inp = _new_inpainter()
    img = np.full((300, 300, 3), (28, 28, 38), dtype=np.uint8)
    for y in range(90, 210, 22):
        cv2.circle(img, (150, y), 20, (255, 255, 255), -1)
    cv2.putText(img, "JP", (134, 155), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    r = BubbleRegion(128, 70, 44, 160, "src", translated_text="GOOD POINTS", bubble_id=-1, mask_pts=None)
    inp.inpaint(Image.fromarray(img), [r])
    assert hasattr(r, "_box_border_cleaned"), "White-halo floating text over dark panel MUST keep box_border!"
    print("[PASS] 10. floating white-halo text over dark art keeps box_border")


def test_hallucination_filter():
    inp = _new_inpainter(sfx_strictness=0.0)
    arr = np.full((1000, 1000, 3), 255, dtype=np.uint8)
    specs = [
        (20, "の膜を破るのV", 0.0, -1),
        (160, "real floating", 0.92, -1),
        (300, ".........", 0.99, 0),
        (440, "good bubble", 0.50, 0),
        (580, "bad bubble", 0.0, 0),
    ]
    regs = []
    for x, txt, conf, bid in specs:
        cv2.putText(arr, "TXT", (x + 10, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 3)
        regs.append(BubbleRegion(x, 10, 100, 100, source_text=txt, confidence=conf, bubble_id=bid))
    out = inp.filter_and_normalize_regions(Image.fromarray(arr), regs)
    kept = [r.source_text for r in out]
    assert kept == ["real floating", "good bubble"], f"Unexpected kept: {kept}"
    print("[PASS] 11. hallucination filter drops 0.0% garbage & long dot runs")


def test_dark_box_maskless_halo_restored_black():
    inp = _new_inpainter()
    img = np.zeros((320, 260, 3), dtype=np.uint8)
    for y in range(85, 245, 24):
        cv2.circle(img, (125 + (6 if (y // 24) % 2 else -6), y), 18, (255, 255, 255), -1)
    cv2.putText(img, "JP", (108, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    cv2.putText(img, "TXT", (104, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    cv2.putText(img, "END", (104, 225), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    r = BubbleRegion(95, 62, 65, 200, "src", translated_text="WHITE TEXT", bubble_id=1001, mask_pts=None, is_bubble_text=True)
    inpainted = inp.inpaint(Image.fromarray(img), [r])
    bg = inp._detect_bubble_bg_color(inpainted, r)
    assert max(bg) < 20, f"Expected black background for maskless bid=1001 halo, got {bg}"
    print("[PASS] 12. dark box maskless bid=1001 white halo -> black bg")


def test_dark_box_dense_multicol_halo_restored_black():
    inp = _new_inpainter()
    img = np.zeros((320, 300, 3), dtype=np.uint8)
    # Dense 4-column block whose white halos fuse into high solidity (>=0.92, circ>=0.60)
    for x in range(100, 201, 25):
        for y in range(85, 225, 22):
            cv2.circle(img, (x, y), 16, (255, 255, 255), -1)
            cv2.putText(img, "I", (x - 4, y + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 2)
    gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
    big = max(cv2.findContours((gray >= 200).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0], key=cv2.contourArea)
    r = BubbleRegion(80, 65, 140, 180, "src", translated_text="DENSE BLACK BOX", bubble_id=0, mask_pts=big.reshape(-1, 2).tolist(), is_bubble_text=True)
    inpainted = inp.inpaint(Image.fromarray(img), [r])
    bg = inp._detect_bubble_bg_color(inpainted, r)
    assert max(bg) < 20, f"Expected black background for dense multi-col halo, got {bg}"
    print("[PASS] 13. dark box dense multi-col white halo -> black bg")


def test_dense_low_kanji_dialogue_kept_in_sfx_filter():
    inp = _new_inpainter(sfx_strictness=0.75)
    img = np.full((240, 225, 3), 235, dtype=np.uint8)
    # Vertical dialogue with 1 kanji + dense hiragana occupying ~10% of a compact panel (~428 px/char)
    r = BubbleRegion(95, 46, 51, 109, source_text="そこまで言うよ言わなくても", confidence=0.92, bubble_id=-1)
    kept = inp._apply_sfx_strictness_filter(Image.fromarray(img), [r])
    assert len(kept) == 1, f"Expected dense JP dialogue to survive SFX filter, got {kept}"
    print("[PASS] 14. dense low-kanji dialogue on compact panel kept")


def test_incomplete_giant_cover_text_dropped():
    inp = _new_inpainter(sfx_strictness=0.75)
    img = np.full((600, 600, 3), 255, dtype=np.uint8)
    # Draw giant high-contrast bars sliced right across the bbox edges
    for y in range(60, 340, 28):
        cv2.line(img, (20, y), (560, y), (15, 15, 15), 8)
    r_cut = BubbleRegion(50, 50, 420, 260, source_text="のはってた...集編+ ... を", confidence=0.92, bubble_id=-1)
    # Also test 2-page spread (1280x960) where a giant cover title is ~11% of the spread
    spread = np.full((960, 1280, 3), 245, dtype=np.uint8)
    for y in range(40, 340, 24):
        cv2.line(spread, (660, y), (1250, y), (20, 20, 20), 8)
    r_spread_cut = BubbleRegion(668, 46, 565, 230, source_text="きみの膜を破るのはボクはと思ってた...", confidence=0.92, bubble_id=1)
    # Contrast: a clean narration box with dense text (0.4% page/char, clean margins) must be kept
    img2 = np.full((600, 600, 3), 255, dtype=np.uint8)
    cv2.rectangle(img2, (50, 50), (350, 260), (0, 0, 0), -1)
    r_ok = BubbleRegion(65, 65, 270, 180, source_text="学生時代に私を犯していた三人のうちの一人が夫の上司になってしまいました", confidence=0.92, bubble_id=0)
    # Also catch giant unbubbled multi-row cover banners where the top headline row slices through a box edge
    cover_banner = np.full((1920, 1280, 3), 250, dtype=np.uint8)
    for y in range(30, 210, 22):
        cv2.line(cover_banner, (120, y), (1140, y), (15, 15, 15), 8)
    r_banner = BubbleRegion(
        176, 25, 900, 524, source_text="家さんが呼んでる山田、退路を断たれていることに気付", confidence=0.0, bubble_id=-1
    )
    assert len(inp._apply_sfx_strictness_filter(Image.fromarray(img), [r_cut])) == 0
    assert len(inp._apply_sfx_strictness_filter(Image.fromarray(spread), [r_spread_cut])) == 0
    assert len(inp._apply_sfx_strictness_filter(Image.fromarray(cover_banner), [r_banner])) == 0
    assert len(inp._apply_sfx_strictness_filter(Image.fromarray(img2), [r_ok])) == 1
    print("[PASS] 15. incomplete giant cover text dropped (single + 2-page spread), large narration box kept")


def test_cjk_repeated_babble_in_bubble_kept():
    from core.ocr_postprocessor import is_garbage_ocr_text

    assert not is_garbage_ocr_text("滴滴，滴滴......", conf=0.92, in_bubble=True)
    assert not is_garbage_ocr_text("哈哈哈！", conf=0.90, in_bubble=True)
    assert is_garbage_ocr_text("。。。", conf=0.95, in_bubble=True)
    assert is_garbage_ocr_text("...", conf=0.95, in_bubble=False)
    print("[PASS] 16. CJK repeated vocalization/babble kept, pure punct noise still dropped")


def test_colored_glow_floating_text_cleaned_not_treated_as_bubble():
    inp = _new_inpainter()
    # Warm vivid yellow glow behind dark text surrounded by dark artwork/panel frame
    img = np.full((300, 340, 3), (40, 40, 50), dtype=np.uint8)
    # Bright yellow tinted highlight behind text (high saturation, luma > 220)
    img[75:215, 65:265] = (252, 245, 175)
    cv2.putText(img, "DUTY!", (85, 155), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (10, 10, 10), 4)
    r = BubbleRegion(75, 85, 180, 120, "src", translated_text="BOUNDEN DUTY!", bubble_id=-1, mask_pts=None)
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    assert hasattr(r, "_box_border_cleaned"), "Colored-glow floating text should be cleaned and get box_border!"
    # Original dark text pixels inside r.bbox must be completely removed
    patch_gray = cv2.cvtColor(out[85:205, 75:255], cv2.COLOR_RGB2GRAY)
    assert int(np.sum(patch_gray < 100)) == 0, "Original dark text was not removed!"
    print("[PASS] 17. colored-glow floating text cleaned & keeps box_border")


def test_prose_resegment_keeps_short_trailing_line():
    inp = _new_inpainter()
    img = np.full((320, 600, 3), 255, dtype=np.uint8)
    # Draw 4 horizontal lines of spaced glyph strokes + short 2-char trailing line ("城。")
    for y in (40, 82, 124, 166):
        for gx in range(180, 535, 18):
            cv2.rectangle(img, (gx, y + 4), (gx + 10, y + 28), (20, 20, 20), -1)
    for gx in (180, 204, 226):
        cv2.rectangle(img, (gx, 212), (gx + 10, 238), (20, 20, 20), -1)
    r_clip = BubbleRegion(175, 35, 370, 170, "src", bubble_id=-1, mask_pts=None)
    import core.paddleocr_wrapper as powrap

    orig_fn = powrap.detect_text_lines_dbnet
    try:
        powrap.detect_text_lines_dbnet = lambda _im, cfg=None: [
            (180, 40, 540, 72),
            (180, 82, 540, 114),
            (180, 124, 540, 156),
            (180, 166, 540, 198),
            (180, 208, 240, 242),
        ]
        out_regs = inp._resegment_horizontal_prose(Image.fromarray(img), [r_clip])
    finally:
        powrap.detect_text_lines_dbnet = orig_fn
    assert len(out_regs) == 1, f"Expected 1 merged prose block, got {len(out_regs)}"
    assert out_regs[0].y + out_regs[0].h >= 242, f"Trailing line clipped: y2={out_regs[0].y + out_regs[0].h}"
    print("[PASS] 18. horizontal prose resegment includes short trailing line")


def test_diagonal_double_bubble_no_creep_and_full_width():
    inp = _new_inpainter(content_mode="manhwa")

    # Case A: top-right + bottom-left diagonal figure-8 (bottom-left must NOT creep into top-right lobe)
    img_a = np.full((600, 600, 3), 205, dtype=np.uint8)
    cv2.ellipse(img_a, (390, 180), (140, 125), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img_a, (215, 385), (140, 110), 0, 0, 360, (255, 255, 255), -1)
    gray_a = np.mean(img_a.astype(np.float32), axis=2)
    cnts_a, _ = cv2.findContours((gray_a >= 245).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly_a = max(cnts_a, key=cv2.contourArea).reshape(-1, 2).tolist()
    r_tr = BubbleRegion(285, 95, 210, 170, "src", translated_text="TOP RIGHT BUBBLE TEXT", bubble_id=0, mask_pts=poly_a, is_bubble_text=True)
    r_bl = BubbleRegion(115, 345, 200, 80, "src", translated_text="LET'S TAKE A LOOK FIRST.", bubble_id=0, mask_pts=poly_a, is_bubble_text=True)
    rs_bl = inp._build_bubble_row_spans(r_bl, use_full_bubble=True, other_regions=[r_tr], img_w=600, img_gray=gray_a, content_mode="manhwa")
    assert rs_bl is not None
    bl_top_abs = rs_bl["base_y"] + rs_bl["top"]
    assert bl_top_abs >= 260, f"Bottom-left bubble crept into top-right lobe: top_y={bl_top_abs}"

    # Case B: small top-left + large bottom-right diagonal figure-8 (top-left must use its full width)
    img_b = np.full((650, 650, 3), 205, dtype=np.uint8)
    cv2.ellipse(img_b, (210, 165), (135, 95), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img_b, (395, 395), (185, 160), 0, 0, 360, (255, 255, 255), -1)
    gray_b = np.mean(img_b.astype(np.float32), axis=2)
    cnts_b, _ = cv2.findContours((gray_b >= 245).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly_b = max(cnts_b, key=cv2.contourArea).reshape(-1, 2).tolist()
    r_tl = BubbleRegion(100, 110, 220, 110, "src", translated_text="BROTHER KAIHONG IS FAR TOO GENEROUS.", bubble_id=0, mask_pts=poly_b, is_bubble_text=True)
    r_br = BubbleRegion(240, 275, 310, 230, "src", translated_text="LONG DIALOGUE IN BOTTOM RIGHT BUBBLE.", bubble_id=0, mask_pts=poly_b, is_bubble_text=True)
    rs_tl = inp._build_bubble_row_spans(r_tl, use_full_bubble=True, other_regions=[r_br], img_w=650, img_gray=gray_b, content_mode="manhwa")
    assert rs_tl is not None
    tl_valid = [s for s in rs_tl["rows"] if s is not None]
    tl_max_x = max(rs_tl["base_x"] + s[1] for s in tl_valid)
    tl_min_x = min(rs_tl["base_x"] + s[0] for s in tl_valid)
    assert tl_max_x - tl_min_x >= 210, f"Top-left bubble width was clipped: span=({tl_min_x}, {tl_max_x})"
    print("[PASS] 19. diagonal figure-8 double bubbles stay inside own lobes & use full width")


def test_horizontal_side_by_side_double_bubble_neck_cut():
    inp = _new_inpainter(content_mode="manhwa")
    img = np.full((320, 620, 3), 205, dtype=np.uint8)
    cv2.ellipse(img, (170, 160), (130, 105), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (400, 160), (130, 105), 0, 0, 360, (255, 255, 255), -1)
    gray = np.mean(img.astype(np.float32), axis=2)
    cnts, _ = cv2.findContours((gray >= 245).astype(np.uint8) * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    poly = max(cnts, key=cv2.contourArea).reshape(-1, 2).tolist()
    r_l = BubbleRegion(80, 90, 180, 140, "src", translated_text="LEFT BUBBLE", bubble_id=0, mask_pts=poly, is_bubble_text=True)
    r_r = BubbleRegion(310, 90, 180, 140, "src", translated_text="RIGHT BUBBLE", bubble_id=0, mask_pts=poly, is_bubble_text=True)
    rs_l = inp._build_bubble_row_spans(r_l, use_full_bubble=True, other_regions=[r_r], img_w=620, img_gray=gray, content_mode="manhwa")
    rs_r = inp._build_bubble_row_spans(r_r, use_full_bubble=True, other_regions=[r_l], img_w=620, img_gray=gray, content_mode="manhwa")
    assert rs_l is not None and rs_r is not None
    l_max_x = max(rs_l["base_x"] + s[1] for s in rs_l["rows"] if s is not None)
    r_min_x = min(rs_r["base_x"] + s[0] for s in rs_r["rows"] if s is not None)
    assert l_max_x <= r_min_x, f"Horizontal double bubble lobes overlap: l_max={l_max_x}, r_min={r_min_x}"
    print("[PASS] 20. horizontal side-by-side double bubble partitions cleanly at neck")


def test_dark_bubble_full_span_and_white_on_black_not_clamped():
    inp = _new_inpainter(content_mode="manhwa")
    # 1. Black bubble on white page must not have its margins clamped by dark-line border check
    img_blk = np.full((340, 380, 3), 255, dtype=np.uint8)
    cv2.ellipse(img_blk, (190, 170), (140, 110), 0, 0, 360, (10, 10, 10), -1)
    gray_blk = np.mean(img_blk.astype(np.float32), axis=2)
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    pts_blk = np.stack([190 + 138 * np.cos(angles), 170 + 108 * np.sin(angles)], axis=1).astype(np.int32).tolist()
    r_blk = BubbleRegion(85, 105, 210, 130, "src", translated_text="BLACK BUBBLE DIALOGUE", bubble_id=0, mask_pts=pts_blk, is_bubble_text=True)
    rs_blk = inp._build_bubble_row_spans(r_blk, use_full_bubble=True, img_w=380, img_gray=gray_blk, content_mode="manhwa")
    assert rs_blk is not None
    blk_h = rs_blk["bottom"] - rs_blk["top"]
    assert blk_h >= 170, f"Black bubble height was clamped down: {blk_h}"

    # 2. White oval on solid black panel must not be clamped by the surrounding black panel background
    img_wob = np.zeros((340, 340, 3), dtype=np.uint8)
    cv2.ellipse(img_wob, (170, 170), (75, 115), 0, 0, 360, (255, 255, 255), -1)
    gray_wob = np.mean(img_wob.astype(np.float32), axis=2)
    pts_wob = np.stack([170 + 75 * np.cos(angles), 170 + 115 * np.sin(angles)], axis=1).astype(np.int32).tolist()
    r_wob = BubbleRegion(115, 105, 110, 130, "src", translated_text="WHITE ON BLACK", bubble_id=0, mask_pts=pts_wob, is_bubble_text=True)
    rs_wob = inp._build_bubble_row_spans(r_wob, use_full_bubble=True, img_w=340, img_gray=gray_wob, content_mode="manhwa")
    assert rs_wob is not None
    wob_h = rs_wob["bottom"] - rs_wob["top"]
    assert wob_h >= 180, f"White oval on black was clamped by black bg: {wob_h}"
    print("[PASS] 21. black bubble & white-oval-on-black keep full interior spans")


def test_colored_gradient_bubble_preserves_gradient():
    inp = _new_inpainter(content_mode="manhwa")
    h, w = 260, 260
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(xx - 130, yy - 130) / 115.0
    t = np.clip(dist, 0.0, 1.0)
    # Warm radial gradient: white center (255,255,250) -> bright yellow outer (255,250,145)
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = 255
    img[:, :, 1] = np.clip(255 - 5 * t, 0, 255).astype(np.uint8)
    img[:, :, 2] = np.clip(250 - 105 * t, 0, 255).astype(np.uint8)
    orig = img.copy()
    cv2.putText(img, "TEXT", (85, 142), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 4)
    rect_pts = [[30, 30], [230, 30], [230, 230], [30, 230]]
    r = BubbleRegion(30, 30, 200, 200, "src", translated_text="GRADIENT", bubble_id=0, mask_pts=rect_pts, is_bubble_text=True)
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    # Outer yellow gradient ring inside box must remain yellow (blue channel < 185), not flattened white
    outer_b = float(np.median(out[40:60, 40:220, 2]))
    assert outer_b < 185.0, f"Colored gradient was flattened to pale/white rectangle (B={outer_b})"
    # Center text must be erased
    assert int(out[105:155, 80:185].min()) > 160
    print("[PASS] 22. colored radial gradient bubble preserves gradient without flat rectangle")


def test_skip_inpaint_guards_in_build_mask_and_rerender_clean():
    inp = _new_inpainter(floating_text_style="box_border")
    img = np.full((240, 280, 3), (180, 180, 180), dtype=np.uint8)
    cv2.putText(img, "ACT", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    cv2.putText(img, "IGN", (145, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 3)
    r_act = BubbleRegion(25, 85, 105, 50, "src", translated_text="ACTIVE", bubble_id=-1, mask_pts=None)
    r_ign = BubbleRegion(135, 85, 110, 50, "ign", translated_text="", bubble_id=-1, mask_pts=None, skip_inpaint=True)
    # 1. _build_inpaint_mask must skip skip_inpaint regions
    m = inp._build_inpaint_mask(Image.fromarray(img), [r_act, r_ign])
    assert int(np.sum(m[85:135, 145:245] > 0)) == 0, "_build_inpaint_mask masked a skip_inpaint region!"
    # 2. _clean_floating_regions_only must not overwrite adjacent skip_inpaint region
    cached = Image.fromarray(img.copy())
    orig = Image.fromarray(img.copy())
    cleaned = np.array(inp._clean_floating_regions_only(cached, orig, [r_act], all_regions=[r_act, r_ign]))
    assert int(cleaned[90:130, 150:240].min()) < 40, "_clean_floating_regions_only erased adjacent skip_inpaint pixels!"
    print("[PASS] 23. skip_inpaint regions protected in _build_inpaint_mask & _clean_floating_regions_only")


def test_starburst_tip_match_and_dark_uniform_mask_kept():
    from core.pipeline.detectors import DetectorMixin

    # 1. Starburst polygon whose tip narrows near corner still matches via _match_bubble_for_box
    angles = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    radii = np.array([120 if i % 2 == 0 else 72 for i in range(24)])
    star = np.stack([200 + radii * np.cos(angles), 200 + radii * np.sin(angles)], axis=1).astype(np.int32)
    bid, mpts = DetectorMixin._match_bubble_for_box(126, 126, 274, 274, [star])
    assert bid == 0 and mpts is not None, "Starburst bubble failed to match text box"

    # 2. Clean uniform dark oval whose corner slightly dips is kept by _strip_partial_mask
    inp = _new_inpainter()
    img = np.full((300, 300, 3), 255, dtype=np.uint8)
    cv2.ellipse(img, (150, 150), (80, 105), 0, 0, 360, (12, 12, 12), -1)
    cv2.putText(img, "HI", (130, 158), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 3)
    ov = np.stack([150 + 78 * np.cos(np.linspace(0, 2 * np.pi, 32, endpoint=False)),
                   150 + 103 * np.sin(np.linspace(0, 2 * np.pi, 32, endpoint=False))], axis=1).astype(np.int32).tolist()
    r = BubbleRegion(82, 58, 136, 184, "src", bubble_id=0, mask_pts=ov, is_bubble_text=True)
    inp._strip_partial_mask(img, r)
    assert r.mask_pts is not None and r.bubble_id == 0, "Clean dark oval mask was wrongly stripped"
    print("[PASS] 24. starburst bubble match & dark uniform oval mask preserved")


def test_unowned_figure8_lobe_isolated():
    """Single-region figure-8 bubble must isolate unowned secondary lobe via DT saddle Voronoi cut."""
    img = np.full((1300, 900), 255, dtype=np.uint8)
    cv2.circle(img, (585, 765), 100, 0, 5)
    cv2.circle(img, (455, 990), 180, 0, 5)
    cv2.circle(img, (585, 765), 95, 255, -1)
    cv2.circle(img, (455, 990), 175, 255, -1)
    m_f8 = np.zeros_like(img)
    cv2.circle(m_f8, (585, 765), 97, 255, -1)
    cv2.circle(m_f8, (455, 990), 177, 255, -1)
    cnts, _ = cv2.findContours(m_f8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = cnts[0].reshape(-1, 2).tolist()
    r = BubbleRegion(
        355,
        935,
        210,
        120,
        "src",
        translated_text="Fine, if we fall short, so be it!",
        bubble_id=0,
        mask_pts=pts,
        is_bubble_text=True,
    )
    inp = _new_inpainter()
    rs = inp._build_bubble_row_spans(r, use_full_bubble=True, other_regions=[r], img_w=900, img_gray=img)
    assert rs is not None, "Expected valid row spans for single-region figure-8 bubble"
    top_y = rs["base_y"] + rs["top"]
    bot_y = rs["base_y"] + rs["bottom"]
    assert top_y >= 820, f"Text crept into unowned top lobe: top_y={top_y}"
    assert bot_y <= 1170, f"Unexpected bottom overflow: bot_y={bot_y}"
    print("[PASS] 25. single-region figure-8 isolates unowned secondary lobe")


def test_hairy_starburst_bubble_mask_no_outline_leak():
    """Hairy spiky bubbles with overshooting/clipped mask_pts must erode and seal spikes cleanly."""
    img = np.full((500, 500, 3), 255, dtype=np.uint8)
    img[220:, 20:] = (20, 15, 15)
    cx, cy, rad = 250, 220, 130
    for deg in range(0, 360, 2):
        ang = np.deg2rad(deg)
        x0, y0 = int(round(cx + (rad - 2) * np.cos(ang))), int(round(cy + (rad - 2) * np.sin(ang)))
        x1, y1 = int(round(cx + (rad + 22) * np.cos(ang))), int(round(cy + (rad + 22) * np.sin(ang)))
        cv2.line(img, (x0, y0), (x1, y1), (10, 10, 10), 2)
    cv2.circle(img, (cx, cy), rad - 1, (255, 255, 255), -1)
    cv2.putText(img, "NO!", (205, 232), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (10, 10, 10), 4)
    ox1, oy1, ox2, oy2 = cx - rad - 18, cy - rad - 18, cx + rad + 35, cy + rad + 28
    overshoot_pts = [[ox1, oy1], [ox2, oy1], [ox2, oy2], [ox1, oy2]]
    r = BubbleRegion(195, 195, 110, 55, "src", translated_text="NO!", bubble_id=0, mask_pts=overshoot_pts, is_bubble_text=True)

    inp = _new_inpainter(inpaint_engine="lama")
    m = inp._build_inpaint_mask(Image.fromarray(img), [r])
    yy, xx = np.ogrid[:500, :500]
    outside_ring = np.hypot(xx - cx, yy - cy) > (rad + 2)
    assert int(np.sum((m > 0) & outside_ring)) == 0, "Inpaint mask leaked outside hairy bubble ring"
    assert float(np.mean(m[r.y : r.y + r.h, r.x : r.x + r.w] > 0)) >= 0.95, "Text box inside hairy bubble not masked"

    img_solid = img.copy()
    inp_solid = _new_inpainter(inpaint_engine="solid")
    inp_solid._clean_region_np(img_solid, r, [r])
    changed_out = np.any(np.abs(img_solid.astype(np.int16) - img.astype(np.int16)) > 20, axis=2) & outside_ring
    assert int(np.sum(changed_out)) == 0, "Solid clean leaked outside hairy bubble ring"
    print("[PASS] 26. hairy spiky bubble mask erodes clipped edges & seals spike barrier")


def test_fake_artwork_burst_sfx_rejected():
    """Giant jagged colored artwork bursts with repeated SFX must not keep bubble_id or pass SFX filter."""
    rng = np.random.default_rng(7)
    img = rng.integers(25, 65, size=(1680, 970, 3), dtype=np.uint8)
    # Jagged (< 0.30 circularity) polygon enclosing (0..440, 632..1428) over mixed red/black artwork
    pts_list = []
    cx, cy = 230, 1020
    for k in range(36):
        ang = 2.0 * np.pi * k / 36.0
        r_pt = 460.0 if (k % 2 == 0) else 320.0
        px = max(0, min(969, int(round(cx + r_pt * 0.95 * np.cos(ang)))))
        py = max(0, min(1679, int(round(cy + r_pt * 1.10 * np.sin(ang)))))
        pts_list.append([px, py])
    pts_burst = np.array(pts_list, dtype=np.int32)
    # Paint heterogeneous red/dark artwork + high-contrast brush strokes (no uniform bubble fill)
    for gy in range(600, 1480, 40):
        col = (195, 40, 40) if ((gy // 40) % 2 == 0) else (35, 30, 35)
        cv2.rectangle(img, (0, gy), (520, gy + 38), col, -1)
    cv2.fillPoly(img, [np.array([[10, 640], [220, 720], [160, 1360], [10, 1360]], dtype=np.int32)], (245, 245, 245))
    cv2.circle(img, (260, 900), 130, (20, 20, 25), -1)

    det = _new_inpainter(content_mode="manhwa", sfx_strictness=0.55)
    bid, mpts = det._match_bubble_for_box(0, 632, 440, 796, [pts_burst], img_np=img)
    assert bid == -1 and mpts is None, f"Fake jagged colored burst mask should be rejected, got bid={bid}"

    reg = BubbleRegion(
        0,
        632,
        440,
        796,
        "嗷嗷嗷!!",
        confidence=0.0,
        bubble_id=0,
        mask_pts=pts_burst.tolist(),
        is_bubble_text=True,
    )
    kept = det._apply_sfx_strictness_filter(Image.fromarray(img), [reg])
    assert len(kept) == 0, f"Giant burst repeated SFX should be dropped by SFX filter, kept={kept}"
    print("[PASS] 27. fake jagged artwork burst mask rejected & giant repeated SFX dropped")


def test_dark_cover_title_jagged_mask_rejected():
    """Jagged cover-title masks darker than exterior artwork must not be treated as translucent bubbles."""
    rng = np.random.default_rng(11)
    img = rng.integers(135, 165, size=(1787, 1280, 3), dtype=np.uint8)
    # Jagged vertical cover strip (< 0.30 circ) with dark/mixed artwork stripes inside
    pts_list = [[0, 90]]
    for y in range(110, 1000, 40):
        pts_list.append([295 if (y // 40) % 2 == 0 else 160, y])
    pts_list.append([0, 1020])
    pts = np.array(pts_list, dtype=np.int32)
    for y in range(90, 1020, 40):
        col = (35, 38, 42) if ((y // 40) % 2 == 0) else (125, 128, 134)
        cv2.rectangle(img, (0, y), (300, y + 38), col, -1)
    det = _new_inpainter(content_mode="manga", sfx_strictness=0.50)
    reg = BubbleRegion(
        12, 99, 211, 834, "こっそりと堂", confidence=0.0, bubble_id=0, mask_pts=pts.tolist(), is_bubble_text=True
    )
    kept = det._apply_sfx_strictness_filter(Image.fromarray(img), [reg])
    assert len(kept) == 0, f"Giant dark cover title strip should be dropped, kept={kept}"
    print("[PASS] 28. dark cover-title jagged mask rejected & dropped by SFX filter")


def test_tapered_bubble_no_exterior_seed_or_margin_leak():
    """Tapered/narrow bubbles must not pick up exterior white background from bbox corners, page edges, or blind widening."""
    inp = _new_inpainter(content_mode="manga")

    # 1. Tall tapered white oval near right edge whose rectangular bbox corner pokes out into white margin below
    img = np.full((600, 320, 3), 255, dtype=np.uint8)
    # Dark left artwork + dark horizontal bar at y=545 bounding the exterior white margin below the bubble
    img[:, :180] = (40, 40, 40)
    img[545:560, 180:] = (20, 20, 20)
    cv2.ellipse(img, (245, 200), (42, 180), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (245, 200), (42, 180), 0, 0, 360, (15, 15, 15), 4)
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    poly = np.stack([245 + 42 * np.cos(angles), 200 + 180 * np.sin(angles)], axis=1).astype(np.int32).tolist()
    r1 = BubbleRegion(
        208, 30, 76, 355, "src",
        translated_text="S-sorry, I was just thinking about something else...",
        bubble_id=0, mask_pts=poly, is_bubble_text=True,
    )
    gray = np.mean(img.astype(np.float32), axis=2)
    rs1 = inp._build_bubble_row_spans(r1, use_full_bubble=True, img_w=320, img_gray=gray, content_mode="manga")
    assert rs1 is not None
    assert rs1["base_y"] + rs1["bottom"] <= 390, f"Row spans leaked below bubble into margin: bot={rs1['base_y'] + rs1['bottom']}"
    rendered1 = np.array(inp.render_text(Image.fromarray(img), [r1]))
    # Region below bubble (y=400..540) must remain completely untouched white
    below_diff = int(np.sum(np.max(np.abs(rendered1[400:540, 185:].astype(int) - img[400:540, 185:].astype(int)), axis=2) > 10))
    assert below_diff == 0, f"Text rendered outside bubble below y=400: {below_diff} px"

    # 2. Bubble not touching left page edge (x=65) with open left side must not expand to x=0
    img2 = np.full((340, 300, 3), 255, dtype=np.uint8)
    cv2.line(img2, (65, 60), (220, 60), (15, 15, 15), 4)
    cv2.line(img2, (220, 60), (220, 270), (15, 15, 15), 4)
    cv2.line(img2, (65, 270), (220, 270), (15, 15, 15), 4)
    poly2 = [[65, 60], [220, 60], [220, 270], [65, 270]]
    r2 = BubbleRegion(85, 80, 115, 170, "src", translated_text="HELLO", bubble_id=0, mask_pts=poly2, is_bubble_text=True)
    rs2 = inp._build_bubble_row_spans(r2, use_full_bubble=True, img_w=300, img_gray=np.mean(img2.astype(np.float32), axis=2), content_mode="manga")
    assert rs2 is not None and rs2["base_x"] >= 60, f"Expansion leaked to page edge: base_x={rs2['base_x'] if rs2 else None}"

    # 3. Maskless narrow speech bubble must not blindly expand horizontally past its dark borders
    img3 = np.full((320, 300, 3), 210, dtype=np.uint8)
    cv2.ellipse(img3, (150, 160), (42, 115), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img3, (150, 160), (42, 115), 0, 0, 360, (15, 15, 15), 4)
    r3 = BubbleRegion(112, 60, 76, 200, "src", translated_text="SOMEHOW EMBARRASSING...", bubble_id=0, mask_pts=None, is_bubble_text=True)
    rs3 = inp._build_bubble_row_spans(r3, use_full_bubble=True, img_w=300, img_gray=np.mean(img3.astype(np.float32), axis=2), content_mode="manga")
    assert rs3 is None, f"Maskless true speech bubble should not blindly expand horizontally: {rs3}"
    print("[PASS] 29. tapered bubble no exterior seed, page-edge leak, or maskless bubble overflow")


def test_narrow_tall_manga_bubble_long_word_split_sizing():
    """Tall narrow manga bubbles with 8-14 letter bottleneck words must split cleanly and scale up instead of staying tiny."""
    inp = _new_inpainter(content_mode="manga")
    img = np.full((320, 200, 3), 255, dtype=np.uint8)
    angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
    poly = np.stack([100 + 52 * np.cos(angles), 160 + 135 * np.sin(angles)], axis=1).astype(np.int32).tolist()
    r1 = BubbleRegion(
        56, 35, 88, 250, "src",
        translated_text="All female students will participate!",
        bubble_id=0, mask_pts=poly, is_bubble_text=True,
    )
    r2 = BubbleRegion(
        56, 35, 88, 250, "src",
        translated_text="I share this responsibility too!",
        bubble_id=0, mask_pts=poly, is_bubble_text=True,
    )
    r3 = BubbleRegion(
        68, 45, 64, 210, "src",
        translated_text="Wonderful!",
        bubble_id=0, mask_pts=np.stack([100 + 36 * np.cos(angles), 150 + 110 * np.sin(angles)], axis=1).astype(np.int32).tolist(),
        is_bubble_text=True,
    )
    gray = np.mean(img.astype(np.float32), axis=2)
    font_path = inp.cfg["default_font"]["family"]
    for reg, min_sz in [(r1, 14), (r2, 18), (r3, 12)]:
        rs = inp._build_bubble_row_spans(reg, use_full_bubble=True, img_w=200, img_gray=gray, content_mode="manga")
        sz = inp._auto_font_size(reg, reg.translated_text, font_path, row_spans=rs, content_mode="manga")
        assert sz >= min_sz and getattr(reg, "_allow_word_split", False), (
            f"Expected word-split sizing >= {min_sz} for {reg.translated_text!r}, got sz={sz} split={getattr(reg, '_allow_word_split', False)}"
        )
    print("[PASS] 30. narrow tall manga bubbles split bottleneck words and scale up")


def test_mixed_kana_dialogue_kept_and_sfx_dropped():
    """Kanji-less mixed Hiragana+Katakana dialogue sentences ending in っ/ー survive SFX filtering, while short/repeated SFX drop."""
    inp = _new_inpainter(sfx_strictness=0.82)
    img = Image.fromarray(np.full((800, 600, 3), 240, dtype=np.uint8))
    cases = [
        ("このオナホはやばいっ", True),
        ("ドキッとさせないでっ", True),
        ("どきっ", False),
        ("ドキっと", False),
        ("ビクッビクッ", False),
        ("ザワザワするっ", False),
        ("ちゅっ...ぷ...", False),
        ("ペロ", False),
    ]
    for txt, should_keep in cases:
        r = BubbleRegion(50, 50, 120, 260, source_text=txt, confidence=0.92, bubble_id=-1)
        kept = inp._apply_sfx_strictness_filter(img, [r])
        assert (len(kept) == 1) == should_keep, f"SFX filter mismatch for {txt!r}: kept={len(kept)}, expected={should_keep}"
    print("[PASS] 31. mixed-kana dialogue kept while short/repeated SFX dropped")


def test_outlined_text_on_halftone_not_rejected_as_screentone():
    """White-outlined black glyph strokes over halftone pass noise check, while pure halftone dots stay rejected."""
    inp = _new_inpainter(sfx_strictness=0.82)
    # Pure regular halftone dot grid (tiny 2-6px dots on mid-gray background)
    ht = np.full((260, 200, 3), 146, dtype=np.uint8)
    for y in range(4, 256, 8):
        for x in range(4, 196, 8):
            cv2.rectangle(ht, (x, y), (x + 1, y + 1), (40, 40, 40), -1)
    assert inp._is_noise_or_speedline_box(ht, 0, 0, 200, 260, 0.285), "Pure halftone grid should still be rejected"

    # Dense white-outlined black strokes over the same halftone background (realistic manga column packing)
    outlined = ht.copy()
    for col_x in (26, 62, 98, 134, 170):
        for row_y in range(24, 244, 28):
            cv2.circle(outlined, (col_x, row_y), 13, (248, 248, 248), -1)
            cv2.line(outlined, (col_x - 8, row_y - 4), (col_x + 8, row_y - 4), (8, 8, 8), 5)
            cv2.line(outlined, (col_x, row_y - 8), (col_x, row_y + 8), (8, 8, 8), 5)
    assert inp._has_outlined_glyph_strokes(outlined), "Outlined glyph strokes should be recognized"
    assert not inp._is_noise_or_speedline_box(outlined, 0, 0, 200, 260, 0.285), "Outlined text over halftone must not be dropped"
    print("[PASS] 32. outlined text on halftone kept while pure halftone grid rejected")


def test_solid_dark_bar_gets_box_border_while_white_bordered_dark_box_kept():
    """Solid borderless dark bar must get cleaned with box_border; white-bordered dark box stays enclosed."""
    inp = _new_inpainter()
    # 1. Borderless tilted/solid black bar over mid-gray art with light/red text
    img = np.full((360, 260, 3), (85, 78, 72), dtype=np.uint8)
    bar_pts = np.array([[10, 40], [180, 15], [220, 340], [50, 355]], dtype=np.int32)
    cv2.fillPoly(img, [bar_pts], (0, 0, 0))
    # Bright skin patch on right rim to mimic rotated bar rim contamination
    cv2.rectangle(img, (195, 40), (260, 350), (220, 175, 150), -1)
    cv2.fillPoly(img, [bar_pts], (0, 0, 0))
    cv2.putText(img, "JP", (65, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (240, 240, 240), 4)
    cv2.putText(img, "RED", (60, 210), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (210, 40, 40), 4)
    r = BubbleRegion(42, 48, 160, 260, "src", translated_text="CLEAN BOX TEXT", bubble_id=-1, mask_pts=None)
    gray_before = np.mean(img.astype(np.float32), axis=2)
    assert not inp._has_enclosing_box_border(gray_before, r.x, r.y, r.x + r.w, r.y + r.h), (
        "Solid black bar without a light border must not be treated as an enclosed box border"
    )
    inpainted = inp.inpaint(Image.fromarray(img), [r])
    assert hasattr(r, "_box_border_cleaned"), "Solid dark bar region must get cleaned and boxed"
    assert r._box_border_cleaned[4] == (0, 0, 0), f"Expected snapped black fill, got {r._box_border_cleaned[4]}"
    inp_arr = np.array(inpainted)
    assert np.all(inp_arr[r.y : r.y + r.h, r.x : r.x + r.w] == 0), "Source text inside dark bar was not erased"
    rendered = np.array(inp.render_text(inpainted, [r]))
    # White oval border should appear at the top apex and mid-left/mid-right edges of the oval
    ox1, oy1, ox2, oy2, _ = r._box_border_cleaned
    omx, omy = (ox1 + ox2) // 2, (oy1 + oy2) // 2
    assert np.any(rendered[oy1 : oy1 + 12, omx - 8 : omx + 8, 0] > 200), "Expected white oval top border"
    assert np.any(rendered[omy - 8 : omy + 8, ox1 : ox1 + 12, 0] > 200), "Expected white oval left border"
    assert np.any(rendered[omy - 8 : omy + 8, ox2 - 12 : ox2, 0] > 200), "Expected white oval right border"

    # 2. Genuine white-bordered dark narration box sitting inside a dark panel remains enclosed
    wbox = np.full((240, 240, 3), (20, 20, 20), dtype=np.uint8)
    cv2.rectangle(wbox, (40, 40), (200, 200), (0, 0, 0), -1)
    cv2.rectangle(wbox, (40, 40), (200, 200), (245, 245, 245), 3)
    wgray = np.mean(wbox.astype(np.float32), axis=2)
    assert inp._has_enclosing_box_border(wgray, 48, 48, 192, 192), (
        "White-bordered dark narration box should still be detected as enclosed"
    )
    print("[PASS] 33. solid dark bar gets black box_border while white-bordered dark box stays enclosed")


def test_hiragana_yabai_and_heart_marked_lines():
    """Keep Hiragana 'やばい' and diverse heart-marked lines while still dropping short/repeated SFX."""
    inp = _new_inpainter(sfx_strictness=0.82)
    img = Image.fromarray(np.full((1791, 1280, 3), 240, dtype=np.uint8))
    cases = [
        ("おほぉっ♥やばいい♥", True),
        ("おっほぉ...♡", True),
        ("ほらほらぁ♡どっぴゅん♡どっぴゅん♡", True),
        ("おまんごぢぬぅ♡", True),
        ("うまぁ♡", True),
        ("びく♡", False),
        ("はぁぁぁ♡", False),
        ("どきどき♡", False),
        ("ぷるぷる♡", False),
        ("どきっ", False),
        ("はぁぁ", False),
        ("わわっ", False),
        ("ざわわ", False),
        ("ちゅっ...ぷ...", False),
    ]
    for txt, should_keep in cases:
        r = BubbleRegion(50, 50, 120, 260, source_text=txt, confidence=0.92, bubble_id=-1)
        kept = inp._apply_sfx_strictness_filter(img, [r])
        assert (len(kept) == 1) == should_keep, f"Hiragana SFX mismatch for {txt!r}: kept={len(kept)}, expected={should_keep}"
    print("[PASS] 34. Hiragana やばい and diverse heart-marked lines kept while SFX stay dropped")


def test_overlapping_tall_column_fragments_merge():
    """Overlapping same-column vertical text fragments merge when no horizontal panel border separates them."""
    inp = _new_inpainter()
    img = np.full((1800, 1000, 3), (255, 160, 190), dtype=np.uint8)
    for y in range(160, 1620, 60):
        cv2.rectangle(img, (150, y), (220, y + 36), (255, 255, 255), -1)
    regs = [
        BubbleRegion(126, 146, 138, 943, ""),
        BubbleRegion(135, 712, 125, 936, ""),
    ]
    merged = inp._merge_nearby_regions(regs, image=Image.fromarray(img))
    assert len(merged) == 1, f"Expected 2 overlapping fragments to merge into 1 column, got {len(merged)}"
    assert merged[0].y == 146 and (merged[0].y + merged[0].h) == 1648

    # Still must NOT merge if a real dark horizontal panel border cuts across the overlap zone
    img_b = img.copy()
    cv2.line(img_b, (0, 900), (1000, 900), (10, 10, 10), 6)
    regs_b = [
        BubbleRegion(126, 146, 138, 943, ""),
        BubbleRegion(135, 712, 125, 936, ""),
    ]
    merged_b = inp._merge_nearby_regions(regs_b, image=Image.fromarray(img_b))
    assert len(merged_b) == 2, "Real horizontal panel border must still block merging"
    print("[PASS] 35. overlapping tall column fragments merge unless blocked by horizontal border")


def test_giant_jagged_shaded_panel_mask_rejected():
    """A jagged monochrome mask covering >=8% of the page with >=12% mid-gray shading is rejected as fake artwork."""
    inp = _new_inpainter()
    img = np.full((1000, 800, 3), 255, dtype=np.uint8)
    # Build a jagged (>=0.30? no, <0.30 circularity) polygon covering >12% of the page with soft gray shading
    pts = []
    for k in range(40):
        ang = 2.0 * np.pi * k / 40.0
        rad = 260 if k % 2 == 0 else 110
        pts.append([int(260 + rad * np.cos(ang)), int(480 + rad * 1.3 * np.sin(ang))])
    poly = np.array(pts, dtype=np.int32)
    cv2.fillPoly(img, [poly], (255, 255, 255))
    cv2.rectangle(img, (120, 380), (400, 720), (175, 175, 175), -1)
    cv2.polylines(img, [poly], True, (20, 20, 20), 6)
    assert inp._is_fake_artwork_mask(img, poly.tolist()), "Giant shaded jagged panel mask must be rejected"
    print("[PASS] 36. giant jagged shaded open-panel mask rejected as fake artwork")


def test_yolo11_frame_mask_rejects_panel_bubble_false_positive():
    """A YOLO11m-seg speech_bubble mask matching a high-conf panel frame (cls=1) must be dropped, keeping real bubbles."""
    from types import SimpleNamespace
    import torch

    inp = _new_inpainter()
    panel_poly = np.array([[0, 100], [400, 100], [400, 700], [0, 700]], dtype=np.float32)
    real_poly = np.array([[50, 140], [190, 140], [190, 260], [50, 260]], dtype=np.float32)
    boxes = [
        SimpleNamespace(cls=torch.tensor([1]), conf=torch.tensor([0.96]), xyxy=torch.tensor([[0, 98, 400, 702]], dtype=torch.float32)),
        SimpleNamespace(cls=torch.tensor([2]), conf=torch.tensor([0.70]), xyxy=torch.tensor([[0, 100, 400, 700]], dtype=torch.float32)),
        SimpleNamespace(cls=torch.tensor([2]), conf=torch.tensor([0.95]), xyxy=torch.tensor([[50, 140, 190, 260]], dtype=torch.float32)),
    ]
    res = [SimpleNamespace(names={0: "character", 1: "frame", 2: "speech_bubble"}, boxes=boxes, masks=SimpleNamespace(xy=[panel_poly, panel_poly, real_poly]))]
    all_b, all_bb, all_sc, all_cl = [], [], [], []
    inp._append_yolo_bubble_masks(res, 0, 1000, 1500, all_b, all_bb, bubble_scores=all_sc, tile_h=1500, img_h=1500, bubble_clipped=all_cl, target_cls_id=2)
    assert len(all_b) == 1, f"Expected only real bubble kept after frame FP filter, got {len(all_b)}"
    assert all_bb[0][0] == 50.0 and all_bb[0][2] == 190.0
    print("[PASS] 37. YOLO11m-seg frame class rejects full-panel bubble false positives")


def test_long_box_border_uses_rounded_rect_instead_of_oval():
    """All floating box_border shapes use tight rounded rectangles (smallest shape hiding original text, no oval bloat)."""
    inp = _new_inpainter()
    img = np.full((1800, 1000, 3), (255, 160, 190), dtype=np.uint8)
    r_tall = BubbleRegion(100, 120, 130, 1450, "src", translated_text="VERY LONG VERTICAL NARRATION TEXT", bubble_id=-1, mask_pts=None)
    r_norm = BubbleRegion(500, 300, 150, 290, "src", translated_text="SHORT LINE", bubble_id=-1, mask_pts=None)
    inpainted = inp.inpaint(Image.fromarray(img), [r_tall, r_norm])
    assert getattr(r_tall, "_box_border_shape", None) == "rect", f"Expected rect for tall banner, got {getattr(r_tall, '_box_border_shape', None)}"
    assert getattr(r_norm, "_box_border_shape", None) == "rect", f"Expected tight rect for normal text, got {getattr(r_norm, '_box_border_shape', None)}"
    # Both rects stay tight around the original text box instead of overshooting like an oval
    _, ty1, _, ty2, _ = r_tall._box_border_cleaned
    assert ty1 >= 112 and ty2 <= 1578, f"Tall rect overshot vertically: {ty1}..{ty2}"
    nx1, ny1, nx2, ny2, _ = r_norm._box_border_cleaned
    assert nx1 >= 492 and nx2 <= 658 and ny1 >= 292 and ny2 <= 598, f"Normal rect bloated: {(nx1, ny1, nx2, ny2)}"
    rendered = np.array(inp.render_text(inpainted, [r_tall, r_norm]))
    # Top-left corner of rounded rect's near-top edge (x=tx1+30, y=ty1) should have border, not just apex
    assert np.any(rendered[ty1 : ty1 + 10, 126:146, 0] < 60), "Expected rounded-rect top border on tall banner"
    print("[PASS] 38. all box_border shapes use tight smallest rounded rectangles without oval bloat")


def test_heal_flat_mask_rejects_drifted_gutter_polygon():
    """_heal_flat_mask must not replace a bubble mask with a white gutter polygon above the panel."""
    inp = _new_inpainter()
    img = np.full((600, 300, 3), 255, dtype=np.uint8)
    # Top panel border separating white gutter (y=0..220) from bubble panel (y=224..580)
    cv2.rectangle(img, (20, 224), (280, 580), (230, 230, 230), -1)
    cv2.line(img, (20, 224), (280, 224), (10, 10, 10), 4)
    cv2.ellipse(img, (150, 355), (42, 74), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (150, 355), (42, 74), 0, 0, 360, (10, 10, 10), 3)
    # Flattened top edge mask right on the real oval
    pts = [[125, 283], [175, 283], [192, 355], [175, 428], [125, 428], [108, 355]]
    r = BubbleRegion(120, 288, 60, 130, "src", translated_text="I-I mean, it's not like...", bubble_id=0, mask_pts=pts, is_bubble_text=True)
    healed = inp._heal_flat_mask(img, r, other_regions=[])
    if healed:
        assert inp._mask_covers_region(r.mask_pts, r), "Healed mask drifted off the text region!"
        ys = [p[1] for p in r.mask_pts]
        assert min(ys) <= r.y + r.h * 0.5 <= max(ys)
    # Also ensure _auto_font_size respects allow_row_spans_rebuild=False (does not widen enclosed white bubble)
    r_fl = BubbleRegion(120, 288, 60, 130, "src", translated_text="I-I mean, it's not like...", bubble_id=-1, mask_pts=None, is_bubble_text=False)
    sz_no_rebuild = inp._auto_font_size(r_fl, r_fl.translated_text, "./fonts/anime_ace.ttf", row_spans=None, content_mode="manga", allow_row_spans_rebuild=False)
    assert sz_no_rebuild <= 14, f"Expected tight font_size without widening rebuild, got {sz_no_rebuild}"
    print("[PASS] 39. _heal_flat_mask rejects drifted gutter polygon and _auto_font_size respects no-rebuild")


def test_solid_white_bubble_erases_text_touching_faint_pink_tint():
    """Isolated dark text touching a pale-pink scan tint (diff~32) at a solid white bubble edge must still erase."""
    inp = _new_inpainter(solid_bg_threshold=30)
    img = np.full((340, 280, 3), 205, dtype=np.uint8)
    cv2.rectangle(img, (30, 30), (250, 310), (255, 255, 255), -1)
    cv2.rectangle(img, (30, 30), (250, 310), (10, 10, 10), 4)
    # Pale-pink white-out strip (RGB 235,224,224 -> diff 31 > threshold 30) touching the right outline
    img[110:280, 212:248] = (235, 224, 224)
    cv2.putText(img, "TXT", (148, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 4)
    poly = [[32, 32], [248, 32], [248, 308], [32, 308]]
    r = BubbleRegion(50, 60, 185, 210, "src", translated_text="OK", bubble_id=0, mask_pts=poly, is_bubble_text=True)
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    # All dark ink inside text area touching the faint pink strip must be erased
    assert int(np.sum(out[120:195, 145:230, 0] < 100)) == 0, "Text touching pale-pink scan tint was left un-erased"
    # Outer dark border stays intact (cv2.rectangle thickness=4 around y=30 spans y=28..32)
    assert float(np.mean(out[29:32, 30:250, 0] < 60)) > 0.98
    print("[PASS] 40. solid white bubble erases isolated text touching faint scan tint")


def test_smooth_white_bubble_erases_thin_border_touching_glyph_stub():
    """Smooth white oval erases thin border-touching glyph stubs strictly inside deep_er & text_mask."""
    inp = _new_inpainter()
    img = np.full((320, 240, 3), 20, dtype=np.uint8)
    cv2.ellipse(img, (120, 160), (75, 130), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(img, (120, 160), (75, 130), 0, 0, 360, (10, 10, 10), 3)
    # Thin horizontal glyph stroke touching the left border and protruding 30px inward
    cv2.rectangle(img, (48, 120), (88, 124), (10, 10, 10), -1)
    cv2.rectangle(img, (62, 114), (66, 138), (10, 10, 10), -1)
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    poly = np.stack([120 + 75 * np.cos(ang), 160 + 130 * np.sin(ang)], axis=1).astype(np.int32).tolist()
    r = BubbleRegion(50, 80, 140, 160, "src", translated_text="OK", bubble_id=0, mask_pts=poly, is_bubble_text=True)
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    # Thin interior stroke (>= 7px inside oval) must be erased
    assert int(np.sum(out[114:138, 60:88, 0] < 100)) == 0, "Thin border-touching glyph stub was not erased"
    # Outer dark border stays intact
    assert float(np.mean(out[155:165, 43:48, 0] < 60)) > 0.70
    print("[PASS] 41. smooth white bubble erases thin border-touching glyph stubs")


def test_narrow_jagged_shaded_panel_mask_rejected():
    """Jagged mask covering 5-8% of page with heavy mid-gray shading (Oniichan p33) is rejected, while <=4.5% starburst stays kept."""
    inp = _new_inpainter()
    # Canvas 1450x2000 (~2.9M px); jagged polygon ~6.2% of page (area ~180k, circ < 0.20), mid-gray luma=170
    h, w = 2000, 1450
    img = np.full((h, w, 3), 170, dtype=np.uint8)
    # Long jagged comb-like strip (~300x700) giving low circularity (< 0.20) and ~6.2% page area
    pts = []
    for k in range(18):
        y = k * 40
        pts.append([1040 + (0 if k % 2 == 0 else 100), y])
    for k in range(17, -1, -1):
        y = k * 40
        pts.append([1430 - (0 if k % 2 == 0 else 100), y])
    pts_arr = np.asarray(pts, dtype=np.int32)
    area = float(cv2.contourArea(pts_arr))
    perim = float(cv2.arcLength(pts_arr, True))
    circ = (4.0 * np.pi * area) / (perim * perim)
    pf = area / float(h * w)
    assert pf >= 0.05 and pf < 0.08 and circ < 0.20, f"Bad test geometry: pf={pf:.3f}, circ={circ:.3f}"
    # Mix white and mid-gray >= 28% inside polygon
    poly_m = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(poly_m, [pts_arr], 255)
    img[(poly_m > 0) & (np.arange(h)[:, None] % 2 == 0)] = (250, 250, 250)
    assert inp._is_fake_artwork_mask(img, pts), "Expected narrow jagged shaded mask (p33) to be rejected"

    # Real smaller starburst (~4.2% of page, white interior + dark spikes) must stay preserved
    img2 = np.full((h, w, 3), 170, dtype=np.uint8)
    cx, cy = 700, 1000
    sb = []
    for i in range(48):
        ang = 2.0 * np.pi * i / 48.0
        r = 250 if i % 2 == 0 else 145
        sb.append([int(cx + r * np.cos(ang)), int(cy + r * np.sin(ang))])
    sb_arr = np.asarray(sb, dtype=np.int32)
    sb_pf = float(cv2.contourArea(sb_arr)) / float(h * w)
    assert sb_pf < 0.05, f"Starburst test geometry too large: pf={sb_pf:.3f}"
    cv2.fillPoly(img2, [sb_arr], (252, 252, 252))
    cv2.polylines(img2, [sb_arr], True, (20, 20, 20), 6)
    assert not inp._is_fake_artwork_mask(img2, sb), "Expected real smaller starburst (<=4.5%) to stay kept"
    print("[PASS] 42. narrow jagged shaded panel mask rejected while smaller starburst kept")


def test_shared_double_bubble_no_span_overlap():
    """Two side-by-side regions sharing one spiky double-bubble mask (Oniichan p36) must partition cleanly with zero span overlap."""
    inp = _new_inpainter()
    h, w = 700, 1200
    img = np.full((h, w), 255, dtype=np.uint8)
    m = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(m, (815, 330), (125, 210), 0, 0, 360, 255, -1)
    cv2.ellipse(m, (1015, 380), (110, 210), 0, 0, 360, 255, -1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts = cnts[0].reshape(-1, 2).tolist()
    r0 = BubbleRegion(745, 176, 140, 305, "src0", translated_text="Onii-chan is going to pour all his sperm into Hikari's pussy......!!", bubble_id=0, mask_pts=pts, is_bubble_text=True)
    r1 = BubbleRegion(953, 218, 121, 332, "src1", translated_text="Onii-chan can't hold it anymore...", bubble_id=0, mask_pts=pts, is_bubble_text=True)
    rs0 = inp._build_bubble_row_spans(r0, use_full_bubble=True, other_regions=[r1], img_w=w, img_gray=img, content_mode="manga")
    rs1 = inp._build_bubble_row_spans(r1, use_full_bubble=True, other_regions=[r0], img_w=w, img_gray=img, content_mode="manga")
    assert rs0 is not None and rs1 is not None
    max_rx0 = max(rs0["base_x"] + s[1] for s in rs0["rows"][rs0["top"] : rs0["bottom"]] if s is not None)
    min_lx1 = min(rs1["base_x"] + s[0] for s in rs1["rows"][rs1["top"] : rs1["bottom"]] if s is not None)
    assert max_rx0 < min_lx1, f"Shared double-bubble row spans overlapped: r0 max_rx={max_rx0} >= r1 min_lx={min_lx1}"
    print("[PASS] 43. shared side-by-side double bubble partitions cleanly with zero span overlap")


def test_adjacent_floating_box_borders_do_not_overlap():
    """Adjacent tall floating box_border regions (Oniichan p31) must both use rounded rects and leave a clean gap between drawn borders."""
    inp = _new_inpainter()
    inp.cfg = dict(inp.cfg or {})
    inp.cfg["floating_text_style"] = "box_border"
    img = Image.fromarray(np.full((700, 600, 3), 120, dtype=np.uint8))
    r_left = BubbleRegion(120, 80, 68, 250, "srcL", translated_text="Onii-chan's cock", bubble_id=-1, is_bubble_text=False)
    r_right = BubbleRegion(251, 140, 114, 415, "srcR", translated_text="It's wrapping even tighter than before...", bubble_id=-1, is_bubble_text=False)
    cleaned = inp.inpaint(img, [r_left, r_right])
    assert getattr(r_left, "_box_border_shape", None) == "rect", "Left tall strip should use rounded rect"
    assert getattr(r_right, "_box_border_shape", None) == "rect", "Right tall strip should use rounded rect"
    out = np.array(inp.render_text(cleaned, [r_left, r_right]))
    # Dark border pixels along the horizontal midline between the two boxes must NOT merge (gap at mid_x ~219)
    mid_x = ((120 + 68) + 251) // 2
    mid_strip = out[180:300, mid_x - 3 : mid_x + 4]
    assert np.all(mid_strip == 120), "Adjacent floating box_border shapes collided across the gap midpoint"
    print("[PASS] 44. adjacent tall floating box_border rects stay separated with clean gap")


def test_offline_fugashi_keeps_jp_dialogue_drops_sfx():
    """Offline fugashi/UniDic-lite keeps unseen Japanese dialogue & slang adjectives (incl. Oniichan p18/p27) while keeping SFX dropped."""
    from core.ocr_postprocessor import is_sfx_or_non_meaningful_floating

    for txt in (
        "おお…いい！！",
        "きっつ・・・ッ",
        "さむっ",
        "はやい",
        "ずるい",
        "くすぐったい",
        "たすけて",
        "わすれた",
        "うそでしょ",
        "くさっ",
        "いいっ",
    ):
        assert not is_sfx_or_non_meaningful_floating(txt), f"Expected fugashi to keep JP dialogue {txt!r}"
    for sfx in (
        "どきっ",
        "ドキっと",
        "ぢゅぽッ",
        "じる",
        "はぁ…っ",
        "びく♡",
        "はぁぁぁ♡",
        "どきどき♡",
        "ぷるぷる♡",
        "ぐちゅっ",
        "ぱんっ",
        "ぎゅっ",
        "ぴくっ",
        "もぐっ",
        "とくん",
        "こくん",
        "ちゅっ...ぷ...",
        "ふらふら",
        "びしょびしょ",
        "ぜぇぜぇ",
    ):
        assert is_sfx_or_non_meaningful_floating(sfx), f"Expected SFX {sfx!r} to stay dropped"
    print("[PASS] 45. offline fugashi/UniDic-lite keeps JP dialogue/slang and drops SFX")


def test_monochrome_heavy_ink_burst_no_blurry_gradient_rect():
    """Heavy-ink monochrome SFX bursts must not trigger _clean_smooth_gradient_bubble_np() blurry gray rectangles outside poly."""
    inp = _new_inpainter()
    img = np.full((340, 300, 3), 90, dtype=np.uint8)
    # Jagged white splash polygon in the middle with thick black brush strokes (>25% dark)
    pts = [
        [90, 40], [160, 70], [210, 45], [200, 120], [240, 180],
        [185, 220], [200, 290], [130, 260], [70, 295], [85, 210],
        [55, 160], [95, 115],
    ]
    pts_arr = np.asarray(pts, dtype=np.int32)
    cv2.fillPoly(img, [pts_arr], (255, 255, 255))
    cv2.polylines(img, [pts_arr], True, (15, 15, 15), 3)
    # Thick black brush strokes dragging interior median down to mid-gray
    cv2.line(img, (110, 80), (170, 230), (10, 10, 10), 28)
    cv2.line(img, (175, 90), (120, 250), (10, 10, 10), 24)
    # _clean_smooth_gradient_bubble_np() itself must never modify pixels outside poly
    r = BubbleRegion(50, 40, 200, 260, "んご...", translated_text="Ngo...", bubble_id=0, mask_pts=pts, is_bubble_text=True)
    test_grad = img.copy()
    inp._clean_smooth_gradient_bubble_np(test_grad, r, pts_arr, (130, 130, 130))
    pm = np.zeros((340, 300), dtype=np.uint8)
    cv2.fillPoly(pm, [pts_arr], 255)
    out_diff = np.max(np.abs(test_grad.astype(np.int16) - img.astype(np.int16)), axis=2)
    assert int(np.sum(out_diff[pm == 0] > 2)) == 0, "Gradient cleaner leaked outside bubble polygon into rectangular tbox"

    # Full inpaint() must not produce a blurry gray rectangle outside poly either
    out = np.array(inp.inpaint(Image.fromarray(img), [r]))
    ext_diff = np.max(np.abs(out.astype(np.int16) - img.astype(np.int16)), axis=2)
    assert int(np.sum(ext_diff[pm == 0] > 5)) == 0, "Heavy-ink monochrome burst painted outside polygon"
    print("[PASS] 46. heavy-ink monochrome burst never smears blurry gradient rectangle outside poly")


def test_jagged_brush_sfx_burst_dropped_while_normal_bubble_kept():
    """Jagged heavy-ink short non-Kanji SFX bursts (e.g. んご..., バ, ドッ) are dropped at strictness>=0.70 while real bubbles stay kept."""
    inp = _new_inpainter()
    inp.cfg = dict(inp.cfg or {})
    inp.cfg["sfx_strictness"] = 0.80
    img = np.full((500, 600, 3), 120, dtype=np.uint8)

    # 1. Jagged low-circ brush-SFX burst (んご...) with heavy black ink (~35%) -> MUST DROP
    sfx_pts = [
        [70, 50], [120, 90], [170, 50], [160, 150], [205, 190],
        [155, 220], [170, 310], [115, 260], [65, 310], [80, 210],
        [45, 160], [85, 120],
    ]
    cv2.fillPoly(img, [np.asarray(sfx_pts, dtype=np.int32)], (255, 255, 255))
    cv2.line(img, (95, 95), (150, 240), (10, 10, 10), 26)
    cv2.line(img, (150, 100), (100, 250), (10, 10, 10), 24)
    r_sfx = BubbleRegion(50, 55, 150, 250, "んご...", translated_text="Ngo...", bubble_id=0, mask_pts=sfx_pts, is_bubble_text=True)

    # 2. Normal white oval dialogue bubble (clean interior, low ink) -> MUST KEEP
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    oval_pts = np.stack([420 + 90 * np.cos(ang), 220 + 130 * np.sin(ang)], axis=1).astype(np.int32).tolist()
    cv2.fillPoly(img, [np.asarray(oval_pts, dtype=np.int32)], (255, 255, 255))
    cv2.polylines(img, [np.asarray(oval_pts, dtype=np.int32)], True, (15, 15, 15), 3)
    cv2.line(img, (410, 150), (410, 260), (15, 15, 15), 3)
    r_dlg = BubbleRegion(360, 120, 120, 200, "ちょっと待って", translated_text="Wait a second", bubble_id=1, mask_pts=oval_pts, is_bubble_text=True)

    # 3. Real dialogue inside a jagged spiky bubble (low ink, meaningful text) -> MUST KEEP
    r_spiky_dlg = BubbleRegion(50, 55, 150, 250, "やめてください！", translated_text="Please stop!", bubble_id=2, mask_pts=sfx_pts, is_bubble_text=True)

    kept = inp._apply_sfx_strictness_filter(Image.fromarray(img), [r_sfx, r_dlg, r_spiky_dlg])
    assert r_sfx not in kept, "Expected jagged brush-SFX burst 'んご...' to be dropped"
    assert r_dlg in kept, "Expected normal dialogue bubble to stay kept"
    assert r_spiky_dlg in kept, "Expected real dialogue inside spiky bubble to stay kept"
    print("[PASS] 47. jagged brush-SFX bursts dropped while normal & spiky dialogue bubbles stay kept")


def test_adjacent_narrow_floating_box_borders_no_rebuild_overlap():
    """Tightly packed narrow floating boxes (Niizuma p24, 6px gap) must not rebuild neighbor-blind row_spans in _draw_text_in_bubble."""
    inp = _new_inpainter()
    inp.cfg = dict(inp.cfg or {})
    inp.cfg["floating_text_style"] = "box_border"
    img = Image.fromarray(np.full((620, 820, 3), 80, dtype=np.uint8))
    r_left = BubbleRegion(537, 263, 88, 268, "srcL", translated_text="I just wanna have normal sex, though...", bubble_id=-1, is_bubble_text=False)
    r_right = BubbleRegion(631, 151, 79, 188, "srcR", translated_text="What's this Polynesian crap", bubble_id=-1, is_bubble_text=False)
    cleaned = inp.inpaint(img, [r_left, r_right])
    out = np.array(inp.render_text(cleaned, [r_left, r_right]))
    # Midpoint gap between x=625 and x=631 is x=628; neither box border may cross x=628!
    assert np.all(out[160:520, 627:630] == 80), "Adjacent narrow floating box_border rects overlapped across 6px gap"
    print("[PASS] 48. narrow floating box_border pair with 6px gap stays cleanly separated (no row_spans rebuild)")


def test_overlapping_floating_box_borders_split_zero_overlap():
    """Even slightly overlapping raw floating bboxes (Niizuma p24 bottom-left & p33) split cleanly with zero border overlap."""
    inp = _new_inpainter()
    inp.cfg = dict(inp.cfg or {})
    inp.cfg["floating_text_style"] = "box_border"
    # 1. Stacked diagonal slight vertical overlap (p24 bottom-left: v_ov=10 < h_ov=27)
    img1 = Image.fromarray(np.full((420, 420, 3), 80, dtype=np.uint8))
    ra = BubbleRegion(141, 100, 94, 142, "srcA", translated_text="I have to hold back for now...", bubble_id=-1, is_bubble_text=False)
    rb = BubbleRegion(109, 232, 59, 108, "srcB", translated_text="Hold back...", bubble_id=-1, is_bubble_text=False)
    cl1 = inp.inpaint(img1, [ra, rb])
    out1 = np.array(inp.render_text(cl1, [ra, rb]))
    mid_y = (232 + 242) // 2  # 237 -> gap at y=236..238
    assert np.all(out1[mid_y - 1 : mid_y + 2, 100:250] == 80), "Stacked slightly-overlapping boxes did not split vertically"

    # 2. Side-by-side slight horizontal overlap (p33: h_ov=7 < v_ov=105)
    img2 = Image.fromarray(np.full((700, 500, 3), 80, dtype=np.uint8))
    rc = BubbleRegion(291, 100, 96, 307, "srcC", translated_text="I can't wait any longer...♡", bubble_id=-1, is_bubble_text=False)
    rd = BubbleRegion(174, 302, 124, 314, "srcD", translated_text="Oh crap, just thinking about it got my nipples hard♡", bubble_id=-1, is_bubble_text=False)
    cl2 = inp.inpaint(img2, [rc, rd])
    out2 = np.array(inp.render_text(cl2, [rc, rd]))
    mid_x = (291 + 298) // 2  # 294 -> gap at x=293..295
    assert np.all(out2[100:620, mid_x : mid_x + 2] == 80), "Side-by-side slightly-overlapping boxes did not split horizontally"
    print("[PASS] 49. slightly overlapping floating box_border pairs split cleanly with zero overlap")


def test_min_area_box_shape_picks_oval_or_rect():
    """_choose_min_area_box_shape picks oval for diamond/tapered strokes where oval area < rect area, and rect for rectangular blocks."""
    inp = _new_inpainter()
    # 1. Diamond/oval text blob inside a padded bbox -> oval area is strictly smaller than rounded rect
    img1 = np.full((200, 200, 3), 240, dtype=np.uint8)
    cv2.ellipse(img1, (100, 100), (42, 62), 0, 0, 360, (10, 10, 10), 6)
    r_oval = BubbleRegion(40, 20, 120, 160, "src", translated_text="OK", bubble_id=-1, is_bubble_text=False)
    sh1, _ = inp._choose_min_area_box_shape(img1, r_oval, 36, 16, 164, 184)
    assert sh1 == "oval", f"Expected oval for elliptical stroke cluster, got {sh1}"

    # 2. Dense rectangular text block filling all 4 corners -> rounded rect has strictly smaller area
    img2 = np.full((220, 140, 3), 240, dtype=np.uint8)
    cv2.rectangle(img2, (22, 22), (118, 198), (10, 10, 10), 4)
    r_rect = BubbleRegion(20, 20, 100, 180, "src", translated_text="LONG COLUMN TEXT", bubble_id=-1, is_bubble_text=False)
    sh2, _ = inp._choose_min_area_box_shape(img2, r_rect, 16, 16, 124, 204)
    assert sh2 == "rect", f"Expected rect for rectangular stroke block, got {sh2}"
    print("[PASS] 50. _choose_min_area_box_shape picks whichever of oval vs rounded rect has smaller area")


def test_tilted_bubble_angle_and_safe_rotation():
    """Slanted elongated bubbles get a subtle matching tilt angle inside the polygon; upright bubbles stay at 0 deg."""
    inp = _new_inpainter()
    # Upright elongated oval -> 0 deg
    ang = np.linspace(0, 2 * np.pi, 36, endpoint=False)
    up_pts = np.stack([150 + 50 * np.cos(ang), 200 + 130 * np.sin(ang)], axis=1).astype(np.int32).tolist()
    r_up = BubbleRegion(110, 100, 80, 200, "src", translated_text="UPRIGHT", bubble_id=0, mask_pts=up_pts, is_bubble_text=True)
    assert abs(inp._compute_bubble_tilt_deg(r_up)) < 1e-6, "Upright bubble should not tilt"

    # Slanted oval bubble WITHOUT text_mask_pts must stay 0 deg (tilt depends strictly on text, not bubble shape)
    cx, cy = 220.0, 240.0
    th = np.deg2rad(18.0)
    lx = 55.0 * np.cos(ang)
    ly = 150.0 * np.sin(ang)
    rx = cx + lx * np.cos(th) + ly * np.sin(th)
    ry = cy - lx * np.sin(th) + ly * np.cos(th)
    tilt_pts = np.stack([rx, ry], axis=1).astype(np.int32).tolist()
    r_bubble_only = BubbleRegion(160, 120, 120, 240, "src", translated_text="Wait—!", bubble_id=1, mask_pts=tilt_pts, is_bubble_text=True)
    assert abs(inp._compute_bubble_tilt_deg(r_bubble_only)) < 1e-6, "Bubble shape alone must never trigger tilt"

    # Slanted text_mask_pts inside the oval tilts safely inside polygon
    tlx = 24.0 * np.cos(ang)
    tly = 120.0 * np.sin(ang)
    trx = cx + tlx * np.cos(th) + tly * np.sin(th)
    try_ = cy - tlx * np.sin(th) + tly * np.cos(th)
    tilt_tpts = np.stack([trx, try_], axis=1).astype(np.int32).tolist()
    r_tilt = BubbleRegion(160, 120, 120, 240, "src", translated_text="Wait—!", bubble_id=1, mask_pts=tilt_pts, text_mask_pts=tilt_tpts, is_bubble_text=True)
    deg = inp._compute_bubble_tilt_deg(r_tilt)
    assert 10.0 <= deg <= 18.0, f"Expected positive slant matching text (~18 deg), got {deg}"
    # Render end-to-end with tilt active (must not crash or escape polygon)
    canvas = Image.fromarray(np.full((480, 440, 3), 80, dtype=np.uint8))
    cv_arr = np.array(canvas)
    cv2.fillPoly(cv_arr, [np.asarray(tilt_pts, dtype=np.int32)], (255, 255, 255))
    rendered = np.array(inp.render_text(Image.fromarray(cv_arr), [r_tilt]))
    pm = np.zeros((480, 440), dtype=np.uint8)
    cv2.fillPoly(pm, [np.asarray(tilt_pts, dtype=np.int32)], 255)
    assert np.all(rendered[pm == 0] == 80), "Rotated text leaked outside tilted bubble polygon"
    print("[PASS] 51. text-only tilt matches slanted text_mask_pts safely inside polygon and ignores bubble shape")


def test_upright_figure8_double_bubble_no_fake_tilt():
    """Upright figure-8 and uneven-column upright text_mask_pts stay 0 deg; slanted text inside upright bubble tilts."""
    import cv2
    inp = _new_inpainter()

    # Upright text_mask_pts inside diagonally staggered upright figure-8 stays 0 deg
    m_up = np.zeros((500, 400), dtype=np.uint8)
    cv2.ellipse(m_up, (235, 175), (45, 115), 0, 0, 360, 255, -1)
    cv2.ellipse(m_up, (165, 290), (45, 125), 0, 0, 360, 255, -1)
    cnts_u, _ = cv2.findContours(m_up, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts_up = cnts_u[0][:, 0, :].tolist()
    tpts_up = [[210, 80], [260, 80], [260, 260], [210, 260]]
    r_fig8_up = BubbleRegion(190, 65, 90, 220, "src", translated_text="I appreciate the offer, but...", bubble_id=1, mask_pts=pts_up, text_mask_pts=tpts_up, is_bubble_text=True)
    deg_up = inp._compute_bubble_tilt_deg(r_fig8_up)
    assert abs(deg_up) < 1e-6, f"Upright figure-8 double bubble must not tilt, got {deg_up}"

    # Uneven multi-column upright text (dead-vertical left edge, stepped right edge) stays 0 deg
    tpts_uneven = [[100, 50], [160, 50], [160, 140], [125, 260], [100, 260]]
    r_uneven = BubbleRegion(95, 45, 75, 225, "src", translated_text="Vertical multi-column", bubble_id=2, mask_pts=pts_up, text_mask_pts=tpts_uneven, is_bubble_text=True)
    assert abs(inp._compute_bubble_tilt_deg(r_uneven)) < 1e-6, "Uneven upright text_mask_pts must stay 0 deg"

    # Genuinely slanted text_mask_pts (both left and right edges lean left / negative) tilts even inside upright mask
    m_rect = np.zeros((400, 300), dtype=np.uint8)
    cv2.rectangle(m_rect, (40, 30), (260, 370), 255, -1)
    cnts_r, _ = cv2.findContours(m_rect, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    pts_rect = cnts_r[0][:, 0, :].tolist()
    tpts_sl = [[170, 50], [210, 50], [150, 310], [110, 310]]
    r_sl_txt = BubbleRegion(105, 45, 110, 270, "src", translated_text="Slanted text!", bubble_id=3, mask_pts=pts_rect, text_mask_pts=tpts_sl, is_bubble_text=True)
    deg_sl = inp._compute_bubble_tilt_deg(r_sl_txt)
    assert -18.0 <= deg_sl <= -9.0, f"Slanted text inside upright bubble should tilt negative, got {deg_sl}"
    print("[PASS] 52. uneven upright text & figure-8 stay 0 deg while slanted text tilts regardless of bubble shape")


def test_continuous_sam_rotated_box_fallback():
    """build_rotated_box_from_mask + apply_continuous_sam_fallback + clean/render rotated rounded rect."""
    import cv2
    from unittest.mock import patch
    from core.sam_wrapper import apply_continuous_sam_fallback, build_rotated_box_from_mask

    # 1. Empty queue must never load SAM (0 ms / 0 VRAM)
    with patch("core.sam_wrapper.get_sam2_model", side_effect=AssertionError("SAM must not load when queue is empty")):
        assert apply_continuous_sam_fallback([{"image": Image.new("RGB", (200, 200), (120, 120, 120)), "regions": [], "valid_regions": []}]) == 0

    # 2. Tilted mask produces crisp rotated_box dict with expected negative PIL CCW tilt
    img_np = np.full((420, 360, 3), 100, dtype=np.uint8)
    m_bool = np.zeros((420, 360), dtype=bool)
    m_u8 = np.zeros((420, 360), dtype=np.uint8)
    cv2.ellipse(m_u8, (180, 210), (70, 130), 16, 0, 360, 255, -1)
    img_np[m_u8 > 0] = 250
    m_bool[m_u8 > 0] = True
    rbox = build_rotated_box_from_mask(m_bool, img_np, pad=3)
    assert rbox is not None and -25.0 <= rbox["angle"] <= -8.0, f"Unexpected rotated_box: {rbox}"
    assert rbox["bg_color"] == [255, 255, 255]

    # 3. Clean + render rotated_box end-to-end leaves unbordered fill in inpaint and crisp border + text in render
    inp = _new_inpainter()
    reg = BubbleRegion(110, 80, 140, 260, "しゃちょ", translated_text="Bosssss...", bubble_id=100, mask_pts=rbox["poly"], is_bubble_text=True, rotated_box=rbox)
    cleaned = inp.inpaint(Image.fromarray(img_np), [reg])
    rendered = inp.render_text(cleaned.copy(), [reg])
    c_arr, r_arr = np.asarray(cleaned), np.asarray(rendered)
    # Cleaned image must be bright white at center and must NOT draw dark border yet
    assert c_arr[210, 180].min() >= 250, "Rotated box center not cleaned white"
    assert not np.any(c_arr.min(axis=2) < 30), "Inpaint must not draw dark border (prevents double border on re-render)"
    # Rendered image must draw dark border + text pixels inside the rotated box
    assert int(np.sum(r_arr.min(axis=2) < 40)) > 400, "Rendered rotated box missing dark border/text"
    print("[PASS] 53. continuous SAM fallback skips empty queues, builds tight rotated_box, cleans unbordered, renders tilted box+text")


def test_raw_ink_tilt_deskew_and_sibling_inheritance():
    """Projection deskew measures actual original Japanese ink strokes (independent of bubble shape) + short sibling inherit."""
    import cv2
    inp = _new_inpainter()

    def _draw_vertical_bars(angle_cw_deg):
        # 2 parallel vertical dotted columns representing Japanese text lines
        arr = np.full((340, 220, 3), 255, dtype=np.uint8)
        layer = np.full((340, 220), 255, dtype=np.uint8)
        for col_x in (88, 132):
            for y0 in range(55, 285, 34):
                cv2.rectangle(layer, (col_x - 8, y0), (col_x + 8, y0 + 20), 20, -1)
        M = cv2.getRotationMatrix2D((110, 170), -angle_cw_deg, 1.0)  # PIL CCW positive = CW negative in cv2
        rot = cv2.warpAffine(layer, M, (220, 340), borderValue=255)
        arr[:, :, :] = rot[:, :, None]
        return arr

    # Upright vertical columns inside a slanted bubble mask must measure 0.0 deg
    up_np = _draw_vertical_bars(0.0)
    r_up = BubbleRegion(20, 20, 180, 300, "せっかくのお誘い", bubble_id=1, is_bubble_text=True)
    assert abs(inp._measure_raw_ink_tilt_deg(up_np, r_up)) < 1e-6, "Upright ink strokes must measure 0 deg"

    # Slanted columns (+12 deg PIL CCW -> top left / bottom right)
    sl_np = _draw_vertical_bars(-12.0)
    r_sl = BubbleRegion(20, 20, 180, 300, "違うんです...っ!", bubble_id=2, is_bubble_text=True)
    ang_pos = inp._measure_raw_ink_tilt_deg(sl_np, r_sl)
    assert 8.0 <= ang_pos <= 16.0, f"Expected ~+12 deg ink tilt, got {ang_pos}"

    # Opposite slant (-12 deg PIL CCW -> top right / bottom left)
    sl_neg_np = _draw_vertical_bars(+12.0)
    r_sl_neg = BubbleRegion(20, 20, 180, 300, "いや...これは...ッ", bubble_id=3, is_bubble_text=True)
    ang_neg = inp._measure_raw_ink_tilt_deg(sl_neg_np, r_sl_neg)
    assert -16.0 <= ang_neg <= -8.0, f"Expected ~-12 deg ink tilt, got {ang_neg}"

    # Short sibling sharing bubble_id=3 inherits -12 deg when its own text_tilt_deg is 0.0
    r_sl_neg.text_tilt_deg = ang_neg
    r_short = BubbleRegion(130, 30, 60, 110, "ちょっ", bubble_id=3, is_bubble_text=True, text_tilt_deg=0.0)
    assert abs(inp._compute_bubble_tilt_deg(r_short, other_regions=[r_sl_neg]) - ang_neg) < 0.01
    # Upright figure-8 sibling stays 0 deg
    r_up.text_tilt_deg = 0.0
    r_up2 = BubbleRegion(90, 80, 80, 220, "流石に夫にも", bubble_id=1, is_bubble_text=True, text_tilt_deg=0.0)
    assert abs(inp._compute_bubble_tilt_deg(r_up2, other_regions=[r_up])) < 1e-6
    print("[PASS] 54. raw-ink projection deskew follows original text strokes (+ sibling inheritance) and keeps upright ink at 0 deg")


if __name__ == "__main__":
    os.environ.setdefault("PYTHONUTF8", "1")
    test_maskless_white_oval()
    test_maskless_starburst()
    test_maskless_narration_box()
    test_overshoot_rect_mask_on_white_oval()
    test_light_gray_235_corner_no_leak()
    test_dark_box_lumpy_white_halo_restored_black()
    test_white_oval_on_black_stays_white()
    test_clipped_bubble_panel_border_clamp()
    test_floating_text_inside_panel_gets_box_border()
    test_floating_white_halo_over_dark_art_gets_box_border()
    test_hallucination_filter()
    test_dark_box_maskless_halo_restored_black()
    test_dark_box_dense_multicol_halo_restored_black()
    test_dense_low_kanji_dialogue_kept_in_sfx_filter()
    test_incomplete_giant_cover_text_dropped()
    test_cjk_repeated_babble_in_bubble_kept()
    test_colored_glow_floating_text_cleaned_not_treated_as_bubble()
    test_prose_resegment_keeps_short_trailing_line()
    test_diagonal_double_bubble_no_creep_and_full_width()
    test_horizontal_side_by_side_double_bubble_neck_cut()
    test_dark_bubble_full_span_and_white_on_black_not_clamped()
    test_colored_gradient_bubble_preserves_gradient()
    test_skip_inpaint_guards_in_build_mask_and_rerender_clean()
    test_starburst_tip_match_and_dark_uniform_mask_kept()
    test_unowned_figure8_lobe_isolated()
    test_hairy_starburst_bubble_mask_no_outline_leak()
    test_fake_artwork_burst_sfx_rejected()
    test_dark_cover_title_jagged_mask_rejected()
    test_tapered_bubble_no_exterior_seed_or_margin_leak()
    test_narrow_tall_manga_bubble_long_word_split_sizing()
    test_mixed_kana_dialogue_kept_and_sfx_dropped()
    test_outlined_text_on_halftone_not_rejected_as_screentone()
    test_solid_dark_bar_gets_box_border_while_white_bordered_dark_box_kept()
    test_hiragana_yabai_and_heart_marked_lines()
    test_overlapping_tall_column_fragments_merge()
    test_giant_jagged_shaded_panel_mask_rejected()
    test_yolo11_frame_mask_rejects_panel_bubble_false_positive()
    test_long_box_border_uses_rounded_rect_instead_of_oval()
    test_heal_flat_mask_rejects_drifted_gutter_polygon()
    test_solid_white_bubble_erases_text_touching_faint_pink_tint()
    test_smooth_white_bubble_erases_thin_border_touching_glyph_stub()
    test_narrow_jagged_shaded_panel_mask_rejected()
    test_shared_double_bubble_no_span_overlap()
    test_adjacent_floating_box_borders_do_not_overlap()
    test_offline_fugashi_keeps_jp_dialogue_drops_sfx()
    test_monochrome_heavy_ink_burst_no_blurry_gradient_rect()
    test_jagged_brush_sfx_burst_dropped_while_normal_bubble_kept()
    test_adjacent_narrow_floating_box_borders_no_rebuild_overlap()
    test_overlapping_floating_box_borders_split_zero_overlap()
    test_min_area_box_shape_picks_oval_or_rect()
    test_tilted_bubble_angle_and_safe_rotation()
    test_upright_figure8_double_bubble_no_fake_tilt()
    test_continuous_sam_rotated_box_fallback()
    test_raw_ink_tilt_deskew_and_sibling_inheritance()
    print("\nALL 54 SHARED REGRESSION TESTS PASSED!")
