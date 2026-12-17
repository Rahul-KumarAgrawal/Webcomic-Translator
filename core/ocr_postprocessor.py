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


def is_garbage_ocr_text(text: str, conf: float = 1.0) -> bool:
    """Return True when an OCR fragment is pure slash/line noise or low-conf edge clutter."""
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

    # Parenthesized tiny digit/letter artifacts like "(1)", "[1]", "(I)"
    if re.fullmatch(r"[\(\[]\s*[0-9Il!]\s*[\)\]]", compact):
        return True

    # Low-confidence single/two-char clutter (e.g. bubble border read as "1", "I", "4", "V")
    if len(compact) <= 2 and conf < 0.55:
        if compact.upper() not in _VALID_SHORT_WORDS and compact not in _VALID_PURE_PUNCT:
            if not any("\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" for c in compact):
                return True

    # Very low-confidence Latin noise strings
    if conf < 0.45 and not any("\u3040" <= c <= "\u9fff" or "\uac00" <= c <= "\ud7af" for c in compact):
        return True

    # Looping ASCII speedline hallucinations (e.g. "ZIPZIPZIPZIPZIIPZI") while keeping real laughs
    if len(compact) >= 10 and compact.isascii() and compact.isalpha():
        up = compact.upper()
        if not re.fullmatch(r"(HA)+H?|(HE)+H?|(HI)+H?|(HO)+H?|(JA)+J?|(AH)+|(OH)+", up):
            if re.search(r"([A-Z]{2,4})\1{2,}", up):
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
