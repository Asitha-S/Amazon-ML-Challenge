"""Rule-based Indic-script -> Latin transliteration (Devanagari, Bengali, Gurmukhi,
Gujarati, Odia, Tamil, Telugu, Kannada, Malayalam). All these blocks share the same
code-point layout, so a single offset table covers them."""
import unicodedata

BLOCKS = [0x0900, 0x0980, 0x0A00, 0x0A80, 0x0B00, 0x0B80, 0x0C00, 0x0C80, 0x0D00]

VOWELS = {0x05: "a", 0x06: "a", 0x07: "i", 0x08: "i", 0x09: "u", 0x0A: "u", 0x0B: "ri",
          0x0C: "l", 0x0D: "e", 0x0E: "e", 0x0F: "e", 0x10: "ai", 0x11: "o", 0x12: "o",
          0x13: "o", 0x14: "au"}
MATRAS = {0x3E: "a", 0x3F: "i", 0x40: "i", 0x41: "u", 0x42: "u", 0x43: "ri", 0x44: "ri",
          0x45: "e", 0x46: "e", 0x47: "e", 0x48: "ai", 0x49: "o", 0x4A: "o", 0x4B: "o",
          0x4C: "au", 0x55: "e", 0x56: "ai", 0x57: "au", 0x62: "l", 0x63: "l"}
CONS = {0x15: "k", 0x16: "kh", 0x17: "g", 0x18: "gh", 0x19: "ng", 0x1A: "ch", 0x1B: "chh",
        0x1C: "j", 0x1D: "jh", 0x1E: "ny", 0x1F: "t", 0x20: "th", 0x21: "d", 0x22: "dh",
        0x23: "n", 0x24: "t", 0x25: "th", 0x26: "d", 0x27: "dh", 0x28: "n", 0x29: "n",
        0x2A: "p", 0x2B: "ph", 0x2C: "b", 0x2D: "bh", 0x2E: "m", 0x2F: "y", 0x30: "r",
        0x31: "r", 0x32: "l", 0x33: "l", 0x34: "l", 0x35: "v", 0x36: "sh", 0x37: "sh",
        0x38: "s", 0x39: "h",
        0x58: "q", 0x59: "kh", 0x5A: "g", 0x5B: "z", 0x5C: "r", 0x5D: "rh", 0x5E: "f", 0x5F: "y"}
SIGNS = {0x01: "n", 0x02: "n", 0x03: "", 0x3C: "", 0x3D: "", 0x4D: "", 0x50: "om", 0x70: "", 0x71: ""}
# Malayalam chillu letters
CHILLU = {0x0D7A: "n", 0x0D7B: "n", 0x0D7C: "r", 0x0D7D: "l", 0x0D7E: "l", 0x0D7F: "k"}
VIRAMA = 0x4D
NUKTA = 0x3C
# Bengali uses ব for v/w and য for j/y: keep table defaults (close enough for fuzzy use)


def is_indic(ch):
    o = ord(ch)
    return 0x0900 <= o <= 0x0DFF


def has_indic(s):
    return any(0x0900 <= ord(c) <= 0x0DFF for c in s)


_ZW = str.maketrans("", "", "‌‍")


def transliterate(s):
    """Transliterate Indic runs inside s; non-Indic characters pass through.
    Zero-width (non-)joiners are removed first (ఎల్‌ఎల్‌పీ -> elelpi, not el-zwnj-el-zwnj-pi)."""
    if not has_indic(s):
        return s
    s = s.translate(_ZW)
    out = []
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        o = ord(ch)
        if not (0x0900 <= o <= 0x0DFF):
            out.append(ch)
            i += 1
            continue
        if o in CHILLU:
            out.append(CHILLU[o]); i += 1; continue
        base = (o - 0x0900) // 0x80 * 0x80 + 0x0900
        off = o - base
        if off in CONS:
            c = CONS[off]
            # nukta modifies the consonant
            if i + 1 < n and ord(s[i + 1]) - base == NUKTA:
                c = {"d": "r", "dh": "rh", "ph": "f", "j": "z", "k": "q"}.get(c, c)
                i += 1
            nxt = ord(s[i + 1]) - base if i + 1 < n else None
            if nxt is not None and (nxt in MATRAS or nxt == VIRAMA):
                out.append(c)  # vowel supplied by the matra / suppressed by virama
            else:
                # inherent 'a' unless word-final; a word-final consonant cluster keeps it (aditya)
                word_end = (i + 1 >= n) or not (0x0900 <= ord(s[i + 1]) <= 0x0DFF) or (nxt in SIGNS and nxt != NUKTA and (i + 2 >= n or not (0x0900 <= ord(s[i + 2]) <= 0x0DFF)))
                in_cluster = i > 0 and ord(s[i - 1]) - base == VIRAMA and c in ("y", "r")
                out.append(c if (word_end and not in_cluster) else c + "a")
            i += 1
            continue
        if off in VOWELS:
            out.append(VOWELS[off])
        elif off in MATRAS:
            out.append(MATRAS[off])
        elif off in SIGNS:
            sg = SIGNS[off]
            if off in (0x01, 0x02) and i + 1 < n and (ord(s[i + 1]) - base) in CONS and CONS[ord(s[i + 1]) - base][0] in "pbm":
                sg = "m"
            out.append(sg)
        elif 0x66 <= off <= 0x6F:
            out.append(str(off - 0x66))
        elif off == 0x64 or off == 0x65:  # danda
            out.append(" ")
        # everything else (rare signs) dropped
        i += 1
    return "".join(out)


# Common business words whose rule-based transliteration differs from English spelling
FIXUPS = {
    "praivet": "private", "praivat": "private", "pravet": "private", "prive": "private",
    "limitedd": "limited", "limitad": "limited", "limted": "limited", "limitet": "limited",
    "kampani": "company", "kampni": "company", "kanpani": "company", "karporeshan": "corporation",
    "inkorporeted": "incorporated", "ink": "inc", "elaelasi": "llc", "elaelapi": "llp", "elelpi": "llp",
    "end": "and", "aind": "and", "sarvisej": "services", "sarvises": "services", "sarvis": "service",
    "indastrij": "industries", "indastri": "industry", "entarpraijej": "enterprises", "entarpraij": "enterprise",
    "tredars": "traders", "tredarsa": "traders", "solyushans": "solutions", "solyushan": "solution",
    "teknolojij": "technologies", "teknoloji": "technology", "grup": "group", "sentar": "center",
    "haspital": "hospital", "skul": "school", "kalej": "college", "vencharsa": "ventures", "venchars": "ventures",
    "phainens": "finance", "fainens": "finance", "riyalti": "realty", "propartij": "properties",
    "modarn": "modern", "inphratek": "infratech", "infratek": "infratech", "ekspots": "exports", "ekspots": "exports",
    "impeks": "impex", "eksports": "exports", "imports": "imports", "phaundeshan": "foundation",
    "trast": "trust", "esosiets": "associates", "esosiet": "associate", "konsaltents": "consultants",
    "konsalting": "consulting", "marketing": "marketing", "bildars": "builders", "developars": "developers",
    "developers": "developers", "kanstrakshan": "construction", "injiniyaring": "engineering",
    "injiniyars": "engineers", "tekstails": "textiles", "phamas": "pharma", "pharma": "pharma",
    "medikal": "medical", "hospitals": "hospitals", "ejukeshan": "education", "sosaiti": "society",
    "samiti": "samiti", "agro": "agro", "phuds": "foods", "phud": "food", "motars": "motors", "motar": "motor",
    "jvelars": "jewellers", "jvelarj": "jewellers", "opisi": "opc", "oisi": "opc",
    "pra": "private", "li": "limited",  # प्रा. लि. (abbreviated Private Limited)
}


# Learned token dictionary (transliterated token -> Latin token) built by learn_translit.py
# from the training ground truth. Applied before FIXUPS; silently empty when missing.
LEARNED = None


def _load_learned():
    global LEARNED
    if LEARNED is None:
        LEARNED = {}
        try:
            import json
            import os
            from paths import WORK_DIR
            path = os.path.join(WORK_DIR, "translit_dict.json")
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    LEARNED = json.load(f)
        except Exception:
            LEARNED = {}
    return LEARNED


_EK_ONKAR = "ੴ"  # Gurmukhi Ik Onkar sign


def _is_om(t):
    """Om written as a symbol, or as vowel O + anusvara in any Indic script (ಓಂ, ఓం, ओं)."""
    t = t.rstrip(".")
    if t == _EK_ONKAR:
        return True
    if len(t) != 2 or not (has_indic(t[0]) and has_indic(t[1])):
        return False
    base = (ord(t[0]) - 0x0900) // 0x80 * 0x80 + 0x0900
    return ord(t[0]) - base == 0x13 and ord(t[1]) - base == 0x02 and (ord(t[1]) - 0x0900) // 0x80 == (ord(t[0]) - 0x0900) // 0x80


def translit_tokens(s):
    """Transliterate, then map transliterated tokens through the learned dictionary and
    the hand-written FIXUPS (learned first)."""
    if not has_indic(s):
        return s
    learned = _load_learned()
    toks = []
    for t in s.split():
        if has_indic(t) and _is_om(t):
            t = "om"
        elif has_indic(t):
            t = transliterate(t)
            key = t.rstrip(".")  # "pra." / "li." look up as "pra" / "li"
            t = learned.get(key) or FIXUPS.get(key, t)
        toks.append(t)
    return " ".join(toks)
