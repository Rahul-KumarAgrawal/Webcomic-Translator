"""
core/ocr_postprocessor.py
Local deterministic post-processing for OCR extracted text:
  1. Line-wrap de-hyphenation (rejoining DESPER-\\nTADO -> DESPERTADO before newline flattening)
  2. Artifact & slash-noise filtering (dropping 11//, stray edge digits/symbols)
  3. Deterministic Latin / Spanish all-caps & UI stat-box normalization
"""

import re
from typing import List

_LATIN_LETTER = r"A-Za-zÁÉÍÓÚÜÑáéíóúüñÀÈÌÒÙÃÕÂÊÎÔÛÇàèìòùãõâêîôûç"

# Short valid standalone words (uppercase) that should never be stripped as stray 1-2 char noise
_VALID_SHORT_WORDS = {
    "A", "Y", "O", "U", "E", "I",
    "SI", "SÍ", "NO", "YA", "YO", "TU", "TÚ", "EL", "ÉL", "LA", "LO", "LE",
    "DE", "EN", "ES", "ME", "TE", "SE", "MI", "MÍ", "SU", "UN", "AL", "VA",
    "OH", "AH", "EH", "AY", "UH", "OK", "HA", "JA", "HI", "HE", "SO", "GO",
    "WE", "ME", "MY", "IT", "IS", "IN", "ON", "AT", "TO", "OF", "OR", "BY",
    "UP", "DO", "BE", "AS", "IF", "AN", "AM", "US",
}

_VALID_PURE_PUNCT = {"!", "?", "!!", "??", "!?", "?!", "...", "…", "¡!", "¿?"}

_VALID_NO_VOWEL_ASCII = {
    "HMM", "HM", "MM", "MMM", "NH", "NN", "NG", "SHH", "SH", "PSST", "PST", "ZZZ",
    "TV", "PC", "OK", "VS", "HP", "MP", "XP", "LV", "VIP", "DJ", "MC", "FX",
    "BG", "GM", "PM", "AM", "ID", "GG", "KO", "FPS", "RPG", "NPC", "PVP", "SSR", "SR", "UR",
}

_LATIN_SFX_WORDS = {
    "BOOM", "CRASH", "BANG", "SLAM", "THUD", "THUMP", "WHOOSH", "SWOOSH",
    "CLACK", "CLICK", "TAP", "DRIP", "CREAK", "RUSTLE", "SHATTER", "SMASH",
    "SPLASH", "SNAP", "CRACK", "BEEP", "RING", "BUZZ", "SIGH", "GASP", "GULP",
    "PANT", "HMPH", "PHEW", "UGH", "GRUNT", "GROAN", "SNICKER", "CHUCKLE",
    "GIGGLE", "BLUSH", "STARE", "GLARE", "SHIVER", "TWITCH", "FLINCH",
    "TREMBLE", "NOD", "GRIN", "WOBBLE", "JIGGLE", "SQUISH", "SLURP", "BAM",
    "WHAM", "POW", "ZAP", "POOF", "BONK", "THWACK", "CLATTER", "RATTLE",
    "SCRATCH", "FLUTTER", "SWISH", "ZOOM", "VROOM", "DING", "TONG", "PLOP",
    "SQUELCH", "CRUNCH", "SCRAPE", "RUMBLE", "ROAR", "HOWL", "CREEP", "PAT",
    "STOMP", "STEP", "STEPS", "THROB", "POUND", "BASH", "CLASH", "CLANG", "CLINK",
    "CLANK", "THUNK", "THWUMP", "WHOOOSH", "FWOOSH", "SHING", "SCHING", "SLASH",
    "SLICE", "STAB", "THOOM", "KRAKOOM", "CRACKLE", "RUSTLES", "CREAKS",
    "GRAB", "SQUEEZE", "SHAKE", "SHUDDER", "TREMOR", "GLINT", "SPARKLE", "FLASH",
    "SMIRK", "SNORT", "SCOFF", "WHEEZE", "HMPF", "TCHK", "TSK", "PFF", "PFFT",
    "RUSTLING", "WHOOSHING", "THUMPING", "POUNDING", "TREMBLING",
}

_KOREAN_SFX_WORDS = {
    "탁", "쿵", "쾅", "쓱", "번쩍", "두근", "파앗", "찌릿", "스윽", "후욱",
    "철컥", "콰앙", "타악", "으윽", "크윽", "흡", "헉", "후우", "하아", "푸흡",
    "피식", "씨익", "끄덕", "움찔", "화들짝", "삐빅", "딩동", "철퍽", "뚝", "톡",
    "딱", "쩍", "콱", "퍽", "터엉", "쿠구궁", "우르르", "와장창", "촤악", "휘익",
    "슈욱", "붕", "휙", "샥", "싹", "툭", "촥", "팡", "펑", "콰광", "찌잉",
}

_MEANINGFUL_KATAKANA = {
    "ダメ", "マジ", "ヤバ", "ヤバイ", "ホント", "ウソ", "ゴメン", "アリガト",
    "バカ", "アホ", "エロ", "キス", "トイレ", "スマホ", "メール", "ライン",
    "ニュース", "テレビ", "ドア", "ベッド", "ホテル", "オフィス", "バイト",
    "デート", "ショック", "チャンス", "ピンチ", "アウト", "セーフ", "ストップ",
    "スタート", "クリア", "ゲーム", "レベル", "スキル", "ステータス", "ページ",
    "カフェ", "クラス", "テスト", "バイト", "プロ", "アイドル", "ペット",
}

_MEANINGFUL_HIRAGANA = {
    "ごめん", "ごめんなさい", "ありがとう", "まって", "ちょっと", "なに",
    "なんで", "どうして", "ほんと", "ほんとう", "うそ", "まさか", "だめ",
    "やめて", "やめろ", "そう", "はい", "いいえ", "うん", "ううん", "これ",
    "それ", "あれ", "どれ", "だれ", "いつ", "どこ", "すき", "きらい", "すごい",
    "こわい", "かわいい", "うれしい", "かなしい", "くるしい", "いたい", "くそ",
    "ばか", "あほ", "おはよう", "おやすみ", "さよなら", "ただいま", "おかえり",
    "いらっしゃい", "すみません", "すいません", "おねがい", "だいじょうぶ",
}

_CJK_ONOMATOPOEIA_CHARS = set("轟啪咚咔嚓嘩啦砰咻嗖哐咣叮噹嗡唰噌嘶噗嗒滴答呼呼嘩啦刷轰隆哗")


def is_garbage_ocr_text(text: str, conf: float = 1.0, in_bubble: bool = True) -> bool:
    """Return True when an OCR fragment is pure slash/line noise, gibberish, or low-conf clutter."""
    s = (text or "").strip()
    if not s:
        return True

    compact = re.sub(r"\s+", "", s)
    if not compact:
        return True

    # Pure slash / pipe / backslash hatching artifacts (e.g. "11//", "\\|11}", "///", "|/")
    if any(c in "/\\|" for c in compact):
        non_slash = re.sub(r"[/\\|_\-=.,:;'\"]|[{}()\[\]<>~*]", "", compact)
        if not non_slash or (len(non_slash) <= 3 and all(c in "0123456789lIi!" for c in non_slash)):
            return True

    # Pure punctuation that is not meaningful comic punctuation
    if re.fullmatch(r"[^\w\u3040-\u30ff\u4e00-\u9fff\uac00-\ud7af]+", compact):
        if compact not in _VALID_PURE_PUNCT and not any(c in "♥♡❤★☆♪♫" for c in compact):
            return True

    # Box-drawing / halftone / geometric artifact glyphs hallucinated from borders or screentones
    if any("\u2500" <= c <= "\u259f" or c in "∴∵⋮⋯⋰⋱▪▫■□◆◇●○◎" for c in compact):
        meaningful = re.sub(r"[\u2500-\u259f∴∵⋮⋯⋰⋱▪▫■□◆◇●○◎\s]", "", compact)
        if len(meaningful) <= 1:
            return True

    # Low-confidence mixed symbol+letter gibberish outside bubbles (e.g. "l'/", "._r", "`a;")
    if not in_bubble and len(compact) <= 4 and conf < 0.72:
        alnum_cnt = sum(1 for c in compact if c.isalnum())
        if alnum_cnt <= 1 and not any(c in "!！?？" for c in compact):
            return True

    # Parenthesized tiny digit/letter artifacts like "(1)", "[1]", "(I)"
    if re.fullmatch(r"[\(\[]\s*[0-9Il!]\s*[\)\]]", compact):
        return True

    # Standalone bare numbers / page markers outside bubbles (e.g. "12", "04", "p.5")
    if not in_bubble and re.fullmatch(r"(?:[pP]\.?\s*)?[0-9]{1,3}", compact):
        return True

    # Pure punctuation-only fragments (allow !, ?, ... inside speech bubbles)
    core_no_punct = re.sub(r"[\.\…!！?？~〜\-—–_,，。、；：]+", "", compact)
    if not core_no_punct:
        if not in_bubble or not any(c in compact for c in "!！?？…."):
            return True

    # Low-confidence single/two-char clutter (e.g. bubble border read as "1", "I", "4", "V")
    if len(compact) <= 2 and conf < 0.55:
        if compact.upper() not in _VALID_SHORT_WORDS and compact not in _VALID_PURE_PUNCT:
            if not any("\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" for c in compact):
                return True

    # Very low-confidence Latin noise strings
    if conf < 0.45 and not any("\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" for c in compact):
        return True

    # Consonant-only Latin gibberish (2-6 letters with no vowels, e.g. "SL", "KRT", "JKLP")
    if compact.isascii() and compact.isalpha() and 2 <= len(compact) <= 6:
        up = compact.upper()
        if not any(v in up for v in "AEIOUY") and up not in _VALID_NO_VOWEL_ASCII:
            return True

    # Looping ASCII speedline hallucinations (e.g. "ZIPZIPZIPZIPZIIPZI") while keeping real laughs
    if len(compact) >= 10 and compact.isascii() and compact.isalpha():
        up = compact.upper()
        if not re.fullmatch(r"(HA)+H?|(HE)+H?|(HI)+H?|(HO)+H?|(JA)+J?|(AH)+|(OH)+", up):
            if re.search(r"([A-Z]{2,4})\1{2,}", up):
                return True

    return False


def is_sfx_or_non_meaningful_floating(text: str, conf: float = 1.0) -> bool:
    """
    Classify free-floating text outside bubbles (bubble_id == -1).
    Returns True for sound effects (SFX / onomatopoeia) and non-meaningful fragments,
    while preserving real dialogue, thoughts, whispers, captions, and titles.
    """
    s = (text or "").strip()
    if not s:
        return True
    if is_garbage_ocr_text(s, conf=conf, in_bubble=False):
        return True

    compact = re.sub(r"\s+", "", s)
    core = re.sub(r"^[\.\…!！?？・~〜\-—–「」『』\(\)\[\]]+|[\.\…!！?？・~〜\-—–「」『』\(\)\[\]]+$", "", compact)
    if not core:
        return True

    # Explicit SFX markers
    if re.match(r"^(?:\[|\()?SFX(?:\]|\))?[:：\s]?", s, re.IGNORECASE):
        return True

    # Check scripts present
    has_kanji = any("\u4e00" <= c <= "\u9fff" for c in core)
    has_hira = any("\u3040" <= c <= "\u309f" for c in core)
    has_kata = any("\u30a0" <= c <= "\u30ff" for c in core)
    has_hangul = any("\uac00" <= c <= "\ud7af" for c in core)

    # ABAB or AAA repeated-sound SFX across Kana / Hangul / CJK (e.g. ドキドキ, ゴゴゴ, 두근두근, 轟轟)
    if re.fullmatch(r"(.{1,3})\1+[ッっーァィゥェォぁぃぅぇぉ]?", core):
        return True

    # 1. CJK Kanji: keep real narration/captions/dialogue; drop pure Chinese onomatopoeia
    if has_kanji:
        if not has_hira and not has_kata and len(core) <= 4:
            if all(c in _CJK_ONOMATOPOEIA_CHARS for c in core):
                return True
        return False

    # 2. Pure Japanese Katakana (no Kanji, no Hiragana)
    if has_kata and not has_hira:
        if core in _MEANINGFUL_KATAKANA or any(kw in core for kw in _MEANINGFUL_KATAKANA):
            return False
        # Elongation, sokuon ending, small vowels, or repeated kana => SFX (e.g. ドキッ, バン, シーン, ドォォン)
        if core.endswith(("ッ", "ー", "ァ", "ィ", "ゥ", "ェ", "ォ")) or "ー" in core:
            return True
        if re.search(r"(.)\1", core):
            return True
        if len(core) <= 8:
            return True
        return False

    # 3. Japanese Hiragana (no Kanji)
    if has_hira and not has_kata:
        base_h = core.rstrip("っぁぃぅぇぉー")
        if core in _MEANINGFUL_HIRAGANA or base_h in _MEANINGFUL_HIRAGANA:
            return False
        if any(w in core for w in _MEANINGFUL_HIRAGANA):
            return False
        # Real Hiragana sentences/clauses usually contain grammar endings or >= 5 distinct chars
        if re.search(r"(?:って|かな|だよ|なの|です|ます|ない|いる|ある|から|けど|して|した|った|んだ)", core):
            return False
        # Sighs / stutters / sokuon-ending / short non-lexical Hiragana SFX (e.g. どきっ, びくっ, はぁぁ, わわっ)
        if core.endswith(("っ", "ぁ", "ぃ", "ぅ", "ぇ", "ぉ", "ー")) or re.search(r"(.)\1{1,}", core):
            return True
        if len(core) <= 3:
            return True
        return False

    # Mixed Hiragana + Katakana (e.g. どきっ, ドキっと) without Kanji
    if has_hira and has_kata:
        if any(w in core for w in _MEANINGFUL_HIRAGANA) or any(w in core for w in _MEANINGFUL_KATAKANA):
            return False
        # Preserve longer, diverse mixed-kana clauses/dialogue (e.g. このオナホはやばいっ)
        # even when ending in an emphatic っ/ー, while still dropping short or repeated SFX.
        clean_kana = re.sub(r"[\.\…・~〜\-—–!?！？♡♥]+", "", core)
        hira_cnt = sum(1 for c in clean_kana if "\u3040" <= c <= "\u309f")
        kata_cnt = sum(1 for c in clean_kana if "\u30a0" <= c <= "\u30ff")
        has_repeated_sfx_unit = bool(re.search(r"(.{2,3})\1", clean_kana) or re.search(r"(.)\1{2,}", clean_kana))
        if (
            len(clean_kana) >= 7
            and len(set(clean_kana)) >= 6
            and hira_cnt >= 3
            and kata_cnt >= 2
            and not has_repeated_sfx_unit
        ):
            return False
        if core.endswith(("っ", "ッ", "ー")) or len(core) <= 5:
            return True
        return False

    # 4. Korean Hangul
    if has_hangul:
        words = [w.strip(".,!?~\"'()[]") for w in s.split() if w.strip(".,!?~\"'()[]")]
        if core in _KOREAN_SFX_WORDS or (words and all(w in _KOREAN_SFX_WORDS for w in words)):
            return True
        if len(words) >= 2 and any(len(w) >= 2 for w in words):
            # Multi-word Korean phrase unless every word is a single-syllable SFX
            if not all(w.upper() in _LATIN_SFX_WORDS or len(w) <= 1 for w in words):
                return False
        if len(core) <= 1:
            return True
        # Grammar endings/particles signal meaningful Korean text
        if len(core) >= 4 and re.search(r"[다요야지네고서은는이가을를에의만도면까]$", core):
            return False
        if len(core) <= 4 or re.search(r"(.)\1", core):
            return True
        return False

    # 5. English / Latin
    words = [re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", w) for w in s.split()]
    words = [w for w in words if w]
    if words:
        up_words = [w.upper() for w in words]
        # Every token is a known SFX word (e.g. "BOOM", "THUD", "CLANG CLANG")
        if all(w in _LATIN_SFX_WORDS for w in up_words):
            return True
        # Stretched single scream/sfx word outside bubble (e.g. "AAAAAH", "GRRRRR", "WHOOOOSH")
        if len(words) == 1 and re.search(r"([A-Za-z])\1{3,}", words[0]):
            return True
        # Isolated 1-3 char Latin fragment outside a bubble (e.g. "ZA", "An", "ess", "T?")
        if len(words) == 1 and len(words[0]) <= 3 and words[0].isascii():
            valid_3 = {"YES", "NO", "OK", "END", "WHY", "WHO", "HOW", "HEY", "BYE", "DIE", "RUN", "STOP", "HELP", "WAIT"}
            if words[0].upper() not in valid_3 or conf < 0.70:
                return True
    return False


def filter_ocr_lines(lines_with_conf: List[tuple]) -> List[tuple]:
    """Filter obvious artifact/hallucination lines from [(text, conf, ...), ...]."""
    kept = []
    for item in lines_with_conf:
        txt = (item[0] or "").strip()
        conf = float(item[1]) if len(item) > 1 and item[1] is not None else 1.0
        if is_garbage_ocr_text(txt, conf=conf):
            continue
        kept.append(item)
    return kept


def dehyphenate_multiline_text(text: str) -> str:
    """
    Rejoin words split across lines with a trailing hyphen (DESPER-\\nTADO -> DESPERTADO)
    while preserving inline stutters (E-\\nESTOY -> E-ESTOY) and inline compounds (Level-up).
    """
    if not text or "-" not in text:
        return text

    # Preserve single-letter stutters across line breaks (e.g. "E-\nESTOY" -> "E-ESTOY")
    text = re.sub(
        rf"(?<![{_LATIN_LETTER}])([{_LATIN_LETTER}])-\s*\n+\s*(\1[{_LATIN_LETTER}]+)",
        r"\1-\2",
        text,
        flags=re.IGNORECASE,
    )

    # Rejoin multi-letter word fragments wrapped with hyphen across newline
    text = re.sub(
        rf"([{_LATIN_LETTER}]{{2,}})-\s*\n+\s*([{_LATIN_LETTER}]{{2,}})",
        r"\1\2",
        text,
    )
    return text


def _is_spanish_like(text: str, source_lang: str = "") -> bool:
    sl = (source_lang or "").lower()
    if "spa" in sl or sl == "es" or "spanish" in sl:
        return True
    if any(ch in text for ch in ("¿", "¡", "ñ", "Ñ")):
        return True
    return bool(re.search(r"\b(QUE|UNA|POR|PARA|CON|EST[AÁ]S?|MAS|MÁS|COMO|PERO|TODO|SUS)\b", text))


def normalize_latin_ocr_text(text: str, source_lang: str = "") -> str:
    """Apply safe, deterministic cleanup for Latin comic OCR and UI stat boxes."""
    if not text:
        return ""

    # 1. Dehyphenate line wraps BEFORE collapsing newlines
    out = dehyphenate_multiline_text(text)

    # 2. Collapse newlines/tabs/multiple spaces cleanly
    out = re.sub(r"\s+", " ", out).strip()
    if not out:
        return ""

    # 3. UI / Stat-Box normalization
    if "BWH" in out or "Status" in out:
        out = re.sub(r"\[Status\s*Effect\s*[:B]?\s*", "[Status Effect: ", out)
        out = re.sub(r"\bBWH\s*[8:]\s*", "BWH : ", out)
        # If this BWH line already uses →, normalize stray '-' between stat numbers to →
        if "BWH" in out and "→" in out:
            out = re.sub(r"(\d+)\s*-\s*(\d+)", r"\1→\2", out)

    # 4. Spanish / Latin all-caps OCR artifact cleanup
    if _is_spanish_like(out, source_lang):
        # Standalone uppercase 'À' before a word -> 'A' ("À CASA!" -> "A CASA!")
        out = re.sub(r"(^|[\s¡¿(])À(?=\s+[" + _LATIN_LETTER + "])", r"\1A", out)
        # 'Ã' or 'À' inside an all-caps Spanish word -> 'Á' ("ACÃ?" -> "ACÁ?", "ESTÀ" -> "ESTÁ")
        out = re.sub(r"(?<=[A-ZÁÉÍÓÚÜÑ])[ÃÀ](?=[A-ZÁÉÍÓÚÜÑ?!.,;:\s]|$)", "Á", out)
        out = re.sub(r"^Ã(?=[A-ZÁÉÍÓÚÜÑ])", "Á", out)

        # Leading 'i' (or '|i') misread for '¡' before an all-caps word ("iOH AIKAWA!" -> "¡OH AIKAWA!")
        out = re.sub(r"(^|[\s\"'(\[])\|?i(?=[A-ZÁÉÍÓÚÜÑ]{2,})", r"\1¡", out)

        # Leading ':' before an all-caps question ending in '?' -> '¿'
        out = re.sub(r"(^|[\s\"'(\[])[:;](?=[A-ZÁÉÍÓÚÜÑ¡¿][^?!]*\?)", r"\1¿", out)

        # Strip stray isolated artwork 'V' artifact at very start or end of line (keep 'Lv V')
        out = re.sub(r"^[Vv]\s+(?=[A-ZÁÉÍÓÚÜÑ]{3,}\b)", "", out)
        out = re.sub(r"(?<!\bLv)\s+[Vv]\s*$", "", out)

        # Strip trailing isolated stray single digit like "PERO... 4" (only if preceded by sentence punctuation)
        out = re.sub(r"([.!?…])\s+[41]\s*$", r"\1", out)

        # Deterministic all-caps Spanish 'L' -> 'U' font-thinning repairs (only unambiguous non-words)
        for bad_pat, fixed_word in (
            (r"\bLNA\b", "UNA"),
            (r"\bLINA\b(?=\s+[A-ZÁÉÍÓÚÜÑ]{3,})", "UNA"),
            (r"\bQLE\b", "QUE"),
            (r"\bAUNQLE\b", "AUNQUE"),
            (r"\bMLY\b", "MUY"),
            (r"\bMLIY\b", "MUY"),
            (r"\bYLNA\b", "YUNA"),
            (r"\bSLJETADOR\b", "SUJETADOR"),
            (r"\bVOLUPTOSA\b", "VOLUPTUOSA"),
            (r"\bDESPLES\b", "DESPUÉS"),
        ):
            out = re.sub(bad_pat, fixed_word, out)

    else:
        # Non-Spanish / English SFX stray tail 'V' (e.g. "Grope V", "V WOBBLE", "P HAH V")
        out = re.sub(r"^[Vv]\s+(?=[A-ZÁÉÍÓÚÜÑ]{3,}\b)", "", out)
        out = re.sub(r"(?<!\bLv)\s+[Vv]\s*$", "", out)

    return out.strip()
