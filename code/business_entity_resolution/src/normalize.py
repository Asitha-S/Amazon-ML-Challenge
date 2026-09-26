"""Text normalisation for business names and addresses.

Everything here is rule-based and self-contained (no external lookups). The maps are
generic abbreviation expansions and administrative-region abbreviations written by hand.
"""
import re
import unicodedata
from anyascii import anyascii
from rapidfuzz.distance import JaroWinkler
from translit import translit_tokens, has_indic

_WS = re.compile(r"\s+")
_NONALNUM = re.compile(r"[^a-z0-9 ]+")
_NULL_TOK = re.compile(r"\b(null|none|nan|n/a|na)\b")

# ---------------------------------------------------------------- names
LEGAL_SUFFIX = {
    "inc", "incorporated", "llc", "ltd", "limited", "pvt", "private", "corp", "corporation",
    "co", "company", "llp", "plc", "lp", "pc", "pllc", "pty", "gmbh", "ag", "nv", "bv",
    "sarl", "sas", "sasu", "eurl", "sa", "sci", "snc", "scp", "scop", "sca", "sem", "se",
    "opc", "public", "pvtltd",
}
HONORIFIC = {"mr", "mrs", "ms", "smt", "shri", "shree", "sri", "dr", "messrs", "mme", "mlle", "m", "mssrs"}
# spelling variants of the same honorific, unified when an honorific has to stay in the core
HONORIFIC_CANON = {"shree": "shri", "sri": "shri", "sree": "shri"}
NAME_NOISE = {"formerly", "fka", "dba", "aka", "the"}
_DOMAIN = re.compile(r"(www\.)?([a-z0-9\-]+)\.(com|net|org|in|co|io|fr|biz|info|us|edu)\b")
_DOMAIN_TAIL = re.compile(r"(\.(?:com|net|org|in|co|io|fr|biz|info|us|edu))\s*(?:-\s*\d{6,}|#\s*\d+)\s*$")
_ID_TAG = re.compile(r"\(\s*id\s*:\s*\d+\s*\)")
_EDGE_JUNK = re.compile(r"^[\s*#><\-.@&,+|]+|[\s*#><\-.@&,+|]+$")
# accented "née" is an alias keyword; plain "nee" is a surname ("Martin, Nee & Fisher"), so née is
# swapped for a sentinel before anyascii would fold it into "nee"
_NEE_ACCENT = re.compile("(?<![\\w/])née(?![\\w/])")
_NEE_SENTINEL = "neealiaskw"
# alias keywords: "<invented prefix> <keyword> <real name>" -> real name
_DBA = re.compile(r"(?<![\w/])(formerly known as|doing business as|also known as|trading as|d/b/a|d\.b\.a\.?|"
                  r"f/k/a|a/k/a|t/a|dba|fka|aka|formerly|" + _NEE_SENTINEL + r")(?![\w/])")
_APOS = re.compile(r"[.'’`]")
# "M/s", "M/S.", "Messrs" at the start of a name, handled before "/" becomes a space
_MS_RE = re.compile(r"^\s*(m/s|messrs|mssrs)\b\.?\s*")
_ORDINAL_TOK = re.compile(r"^\d+(st|nd|rd|th)$")
_DIGIT_RUN = re.compile(r"\d\d")
# misspelt legal suffixes ("primvmate", "privalte") are treated as private / limited
SUFFIX_TYPO_TARGETS = ("private", "limited")
SUFFIX_TYPO_JW = 0.90  # at 0.85 real words (practice, prime, print, price) were stripped


def _suffix_typo(t):
    """Canonical suffix if t looks like a misspelling of one of SUFFIX_TYPO_TARGETS, else ''."""
    best = max(SUFFIX_TYPO_TARGETS, key=lambda x: JaroWinkler.similarity(t, x))
    return best if JaroWinkler.similarity(t, best) >= SUFFIX_TYPO_JW else ""


def _strip_suffix_typos(toks):
    """Map misspelt suffixes to their canonical form: only when the token is the last one or
    next to a real legal suffix, and never the first token."""
    out = list(toks)
    for i, t in enumerate(toks):
        if i == 0 or t in LEGAL_SUFFIX:
            continue
        last = i == len(toks) - 1
        adj = toks[i - 1] in LEGAL_SUFFIX or (i + 1 < len(toks) and toks[i + 1] in LEGAL_SUFFIX)
        if last or adj:
            canon = _suffix_typo(t)
            if canon:
                out[i] = canon
    return out


def _fix_digit_letters(t):
    """Inside a token that is otherwise letters: 5 -> s (5ervices, r5g), and with >= 3 letters
    0 -> o and 1 -> l (pi0neer). Pure numbers, ordinals and tokens with other digits are left alone."""
    if not any(c in "015" for c in t) or _ORDINAL_TOK.match(t):
        return t
    if any(c.isdigit() and c not in "015" for c in t) or _DIGIT_RUN.search(t):  # "complex15", "no50vysya"
        return t
    letters = sum(c.isalpha() for c in t)
    digits = sum(c.isdigit() for c in t)
    if digits >= letters:
        return t
    if letters >= 2:
        t = t.replace("5", "s")
    if letters >= 3:
        t = t.replace("0", "o").replace("1", "l")
    return t


# S1 name-token counts of the current split (set by prep.py); used for the l -> i lookalike repair
NAME_VOCAB = {}
NAME_VOCAB_MIN = 20  # "in the vocabulary" = seen at least this often (S1 itself has typos such as "lnc" x14)


def set_name_vocab(vocab):
    global NAME_VOCAB
    NAME_VOCAB = dict(vocab)


def name_vocab_tokens(raw):
    """Tokenisation used to build NAME_VOCAB from raw S1 names (same token form norm_name sees)."""
    return _NONALNUM.sub(" ", _APOS.sub("", anyascii(raw).lower())).split()


def _fix_l_i(t):
    """lnfra -> infra, lnc -> inc: only when t is not a vocabulary word and the repaired form is.
    The swap is an uppercase I written as l, so only the first letter is repaired, except when the
    result is a legal suffix (llmited, corporatlon, prlvate); elsewhere it turned real rare names
    into common ones (marla -> maria, blanca -> bianca, nettle -> nettie)."""
    if "l" not in t or not NAME_VOCAB or not t.isalpha() or NAME_VOCAB.get(t, 0) >= NAME_VOCAB_MIN:
        return t
    cands = {t[:i] + "i" + t[i + 1:] for i, c in enumerate(t) if c == "l"}
    cands = {c for c in cands if c[0] != t[0] or c in LEGAL_SUFFIX}
    if not cands:
        return t
    best = max(cands, key=lambda c: (NAME_VOCAB.get(c, 0), c))
    return best if NAME_VOCAB.get(best, 0) >= NAME_VOCAB_MIN else t


_EMPTY_NAME = {"full": "", "core": "", "sq": "", "sfx": "", "sq_full": "", "alias": 0, "domain": 0}


def norm_name_ex(raw):
    """Normalise a business name. Returns dict:
    full: normalised name; core: legal suffixes/honorifics/noise removed; sq: core without spaces;
    sfx: legal suffixes; sq_full: full without spaces; alias: 1 if an alias keyword
    ("<prefix> dba <name>") was applied; domain: 1 if the name was domain-style."""
    if not raw:
        return dict(_EMPTY_NAME)
    s = unicodedata.normalize("NFKC", raw).replace("�", "")
    if has_indic(s):
        s = translit_tokens(s)
    s = _NEE_ACCENT.sub(" " + _NEE_SENTINEL + " ", s.lower())
    s = anyascii(s).lower()
    s = _EDGE_JUNK.sub("", _ID_TAG.sub(" ", s))
    s = _MS_RE.sub("", s)
    if "|" in s:  # 'NAME | www.site.com'
        s = s.split("|")[0]
    s = _EDGE_JUNK.sub("", s)
    alias = 0
    m = _DBA.search(s)
    if m and len(s[m.end():].strip()) >= 3:
        prefix = _NONALNUM.sub(" ", _APOS.sub("", s[:m.start()])).split()
        if prefix and not all(t in LEGAL_SUFFIX or t in HONORIFIC for t in prefix):
            s = _EDGE_JUNK.sub("", s[m.end():])  # "<invented prefix> dba <name>" -> name
            alias = 1
        else:  # leading keyword ("Trading As Packaging", or after a moved suffix "LLP Dba ...") -> drop it
            s = s[:m.start()] + " " + s[m.end():]
    s = s.replace(_NEE_SENTINEL, "nee")
    domain = int(bool(_DOMAIN.search(s)))
    s = _DOMAIN.sub(r"\2", _DOMAIN_TAIL.sub(r"\1", s))
    s = s.replace("&", " and ").replace("+", " plus ")
    s = _APOS.sub("", s)  # l.l.c. -> llc, o'neil -> oneil
    s = _NONALNUM.sub(" ", s)
    s = _WS.sub(" ", s).strip()
    toks = ["and" if t == "et" else _fix_l_i(_fix_digit_letters(t)) for t in s.split()]
    full = " ".join(toks)
    kept = _strip_suffix_typos([t for t in toks if t not in HONORIFIC and t not in NAME_NOISE])
    core_toks = [t for t in kept if t not in LEGAL_SUFFIX]
    if len(core_toks) <= 1 and any(t in HONORIFIC for t in toks):
        # removing the honorific would leave a one-word core ("Shree Consultants" -> "consultants")
        kept = _strip_suffix_typos([HONORIFIC_CANON.get(t, t) for t in toks if t not in NAME_NOISE])
        core_toks = [t for t in kept if t not in LEGAL_SUFFIX]
    suffixes = sorted({t for t in kept if t in LEGAL_SUFFIX})
    core = " ".join(core_toks) if core_toks else " ".join(kept)
    return {"full": full, "core": core, "sq": core.replace(" ", ""), "sfx": " ".join(suffixes),
            "sq_full": full.replace(" ", ""), "alias": alias, "domain": domain}


def norm_name(raw):
    """Return (full, core, squashed, suffixes); see norm_name_ex."""
    d = norm_name_ex(raw)
    return d["full"], d["core"], d["sq"], d["sfx"]


# ---------------------------------------------------------------- addresses
# Address abbreviations, split by country (frequencies checked on the raw train/test addresses).
# France gets GENERIC + FR, US gets GENERIC + US, India gets GENERIC + IN, any other country GENERIC.
ABBR_GENERIC = {
    "st": "street", "str": "street", "rd": "road", "ave": "avenue", "av": "avenue", "avn": "avenue",
    "blvd": "boulevard", "pl": "place", "sq": "square", "rte": "route", "ext": "extension", "extn": "extension",
    "apt": "apartment", "apts": "apartment", "apartments": "apartment", "appt": "apartment",
    "fl": "floor", "flr": "floor",
}
ABBR_US = {
    "blv": "boulevard", "bd": "boulevard", "bld": "boulevard", "dr": "drive", "drv": "drive", "ln": "lane",
    "ct": "court", "crt": "court", "cir": "circle", "hwy": "highway", "pkwy": "parkway", "pky": "parkway",
    "ter": "terrace", "terr": "terrace", "trl": "trail", "wy": "way", "pt": "point", "mt": "mount",
    "mtn": "mountain", "hts": "heights", "hgts": "heights", "ne": "northeast", "nw": "northwest",
    "se": "southeast", "sw": "southwest", "cty": "county", "twp": "township", "vlg": "village",
    "jct": "junction", "xing": "crossing", "hl": "hill", "hls": "hills", "lk": "lake", "pk": "park",
    "byp": "bypass", "expy": "expressway", "fwy": "freeway", "plz": "plaza", "cres": "crescent", "cv": "cove",
    "grn": "green", "gdns": "gardens", "gdn": "garden", "mnr": "manor", "rdg": "ridge", "vw": "view",
    "aly": "alley", "anx": "annex", "bch": "beach", "br": "branch", "brg": "bridge", "cyn": "canyon",
    "clf": "cliff", "cmn": "common", "crk": "creek", "est": "estate", "fld": "field", "frst": "forest",
    "gln": "glen", "hbr": "harbor", "holw": "hollow", "mdw": "meadow", "orch": "orchard", "rnch": "ranch",
    "shr": "shore", "spg": "spring", "sta": "station", "vly": "valley", "vis": "vista",
}
ABBR_IN = {
    "ln": "lane", "est": "estate",
    "nr": "near", "opp": "opposite", "bldg": "building", "blg": "building",
    "num": "no", "number": "no", "nos": "no", "ph": "phase", "sec": "sector", "sect": "sector",
    "clny": "colony", "col": "colony", "ngr": "nagar", "nagr": "nagar", "mkt": "market", "indl": "industrial",
    "ind": "industrial", "estt": "estate", "soc": "society", "chs": "society", "twr": "tower", "cplx": "complex",
    "tq": "taluka", "tal": "taluka", "dist": "district", "distt": "district", "vill": "village",
    "vpo": "village", "galli": "gali", "crs": "cross", "mn": "main", "stg": "stage", "blk": "block",
}
ABBR_FR = {
    "r": "rue", "st": "saint", "ste": "sainte", "bd": "boulevard", "bld": "boulevard", "blv": "boulevard",
    "all": "allee", "imp": "impasse", "ch": "chemin", "che": "chemin", "qu": "quai", "crs": "cours",
    "fbg": "faubourg", "fg": "faubourg", "res": "residence", "lot": "lotissement", "za": "zone",
    "zi": "zone", "zac": "zone", "pres": "president", "gen": "general",
}
_ABBR_BY_COUNTRY = {
    "us": {**ABBR_GENERIC, **ABBR_US},
    "india": {**ABBR_GENERIC, **ABBR_IN},
    "france": {**ABBR_GENERIC, **ABBR_FR},
}


def abbr_table(country):
    return _ABBR_BY_COUNTRY.get((country or "").strip().lower(), ABBR_GENERIC)
UNIT_WORDS = {"unit", "apt", "apartment", "suite", "ste", "fl", "floor", "flr", "pmb", "po", "box", "bldg",
              "rm", "room", "ofc", "office", "shop", "gala", "flat", "plot", "no", "hno", "door", "h", "gf",
              "ff", "ground", "first", "second", "third", "wing", "block", "tower", "cabin", "stall", "cts",
              "khasra", "kh", "sy", "survey", "ward", "bis", "ter", "lot", "the", "of", "de", "du", "des",
              "la", "le", "les", "l", "d", "and", "at"}
# French function words dropped from address tokens (apostrophes become spaces first: d'Odan -> d odan)
FR_STOP = {"de", "du", "des", "la", "le", "les", "l", "d"}
# single-letter directionals: expanded only next to a street-type word, or between a house
# number and a street-type word ("1795 n main street"); never before "no" ("s no 41")
DIRECTIONALS = {"n": "north", "s": "south", "e": "east", "w": "west"}
STREET_TYPES = {"street", "road", "avenue", "boulevard", "drive", "lane", "court", "circle", "highway", "parkway",
                "place", "terrace", "trail", "way", "crescent", "cove", "alley", "plaza", "expressway", "freeway",
                "bypass", "route", "loop", "pike", "run", "walk", "marg"}
_DIR_BEFORE_NO = re.compile(r"\b([nsew])(?= no\b)")
_PAREN_DIR = re.compile(r"\(\s*([nsew])\s*\)")  # "andheri (w)" -> "andheri west"
# numbers attached to these words are floor/cross/sector-style qualifiers, not house numbers
AUX_PREV_FIRST = {"floor", "cross", "main", "stage", "km"}   # "2 floor", "1 cross", "13 main", "14 km"
AUX_NEXT_FIRST = {"sector", "phase", "block"}                 # "sector 11", "phase 2", "block 3"
AUX_BOTH = {"floor", "stage", "sector", "phase", "block"}     # fallback to the other side

US_STATES = {
    "alabama": "al", "alaska": "ak", "arizona": "az", "arkansas": "ar", "california": "ca", "colorado": "co",
    "connecticut": "ct", "delaware": "de", "florida": "fl", "georgia": "ga", "hawaii": "hi", "idaho": "id",
    "illinois": "il", "indiana": "in", "iowa": "ia", "kansas": "ks", "kentucky": "ky", "louisiana": "la",
    "maine": "me", "maryland": "md", "massachusetts": "ma", "michigan": "mi", "minnesota": "mn",
    "mississippi": "ms", "missouri": "mo", "montana": "mt", "nebraska": "ne", "nevada": "nv",
    "new hampshire": "nh", "new jersey": "nj", "new mexico": "nm", "new york": "ny", "north carolina": "nc",
    "north dakota": "nd", "ohio": "oh", "oklahoma": "ok", "oregon": "or", "pennsylvania": "pa",
    "rhode island": "ri", "south carolina": "sc", "south dakota": "sd", "tennessee": "tn", "texas": "tx",
    "utah": "ut", "vermont": "vt", "virginia": "va", "washington": "wa", "west virginia": "wv",
    "wisconsin": "wi", "wyoming": "wy", "district of columbia": "dc", "puerto rico": "pr",
}
IN_STATES = {
    "andhra pradesh": "ap", "andhr pradesh": "ap", "arunachal pradesh": "ar", "assam": "as", "asam": "as",
    "bihar": "br", "chhattisgarh": "cg", "chattisgarh": "cg", "chhattisagarh": "cg", "goa": "ga", "gova": "ga",
    "gujarat": "gj", "haryana": "hr", "hariyana": "hr", "himachal pradesh": "hp", "jharkhand": "jh",
    "jharakhand": "jh", "karnataka": "ka", "karnatak": "ka", "kerala": "kl", "keral": "kl", "keralam": "kl",
    "madhya pradesh": "mp", "madhy pradesh": "mp", "maharashtra": "mh", "maharashtr": "mh", "manipur": "mn",
    "meghalaya": "ml", "mizoram": "mz", "nagaland": "nl", "odisha": "od", "orissa": "od", "punjab": "pb",
    "panjab": "pb", "rajasthan": "rj", "sikkim": "sk", "tamil nadu": "tn", "tamilnadu": "tn", "tamilnatu": "tn",
    "telangana": "tg", "telangan": "tg", "tripura": "tr", "uttar pradesh": "up", "uttarakhand": "uk",
    "uttaranchal": "uk", "west bengal": "wb", "pashchim bangal": "wb", "pashchimabangg": "wb",
    "pashchimbangg": "wb", "delhi": "dl", "new delhi": "dl", "dilli": "dl", "chandigarh": "ch",
    "puducherry": "py", "pondicherry": "py", "jammu and kashmir": "jk", "jammu kashmir": "jk", "ladakh": "la",
    "andaman and nicobar islands": "an", "dadra and nagar haveli": "dn", "daman and diu": "dd",
    "lakshadweep": "ld",
}
# Indian state abbreviations that appear in the data ("TG" and "TS" both mean Telangana)
IN_ABBR_ALIAS = {"ts": "tg", "or": "od", "ut": "uk", "ua": "uk"}
STATE_MAP = dict(US_STATES)
STATE_MAP.update(IN_STATES)
STATE_ABBRS = set(STATE_MAP.values()) | set(IN_ABBR_ALIAS)

# ---------------------------------------------------------------- France: regions and departments
# The 13 metropolitan regions and every metropolitan department mapped to its region.
# Keys are in the normalised form used for address components (ascii, lowercase,
# punctuation and hyphens replaced by spaces).
FR_REGIONS = {
    "auvergne rhone alpes", "bourgogne franche comte", "bretagne", "centre val de loire", "corse", "grand est",
    "hauts de france", "ile de france", "normandie", "nouvelle aquitaine", "occitanie", "pays de la loire",
    "provence alpes cote d azur",
}
_ARA, _BFC, _BRE, _CVL, _COR, _GE, _HDF, _IDF, _NOR, _NA, _OCC, _PDL, _PACA = (
    "auvergne rhone alpes", "bourgogne franche comte", "bretagne", "centre val de loire", "corse", "grand est",
    "hauts de france", "ile de france", "normandie", "nouvelle aquitaine", "occitanie", "pays de la loire",
    "provence alpes cote d azur")
FR_DEPARTMENTS = {
    "ain": _ARA, "aisne": _HDF, "allier": _ARA, "alpes de haute provence": _PACA, "hautes alpes": _PACA,
    "alpes maritimes": _PACA, "ardeche": _ARA, "ardennes": _GE, "ariege": _OCC, "aube": _GE, "aude": _OCC,
    "aveyron": _OCC, "bouches du rhone": _PACA, "calvados": _NOR, "cantal": _ARA, "charente": _NA,
    "charente maritime": _NA, "cher": _CVL, "correze": _NA, "corse du sud": _COR, "haute corse": _COR,
    "cote d or": _BFC, "cotes d armor": _BRE, "creuse": _NA, "dordogne": _NA, "doubs": _BFC, "drome": _ARA,
    "eure": _NOR, "eure et loir": _CVL, "finistere": _BRE, "gard": _OCC, "haute garonne": _OCC, "gers": _OCC,
    "gironde": _NA, "herault": _OCC, "ille et vilaine": _BRE, "indre": _CVL, "indre et loire": _CVL,
    "isere": _ARA, "jura": _BFC, "landes": _NA, "loir et cher": _CVL, "loire": _ARA, "haute loire": _ARA,
    "loire atlantique": _PDL, "loiret": _CVL, "lot": _OCC, "lot et garonne": _NA, "lozere": _OCC,
    "maine et loire": _PDL, "manche": _NOR, "marne": _GE, "haute marne": _GE, "mayenne": _PDL,
    "meurthe et moselle": _GE, "meuse": _GE, "morbihan": _BRE, "moselle": _GE, "nievre": _BFC, "nord": _HDF,
    "oise": _HDF, "orne": _NOR, "pas de calais": _HDF, "puy de dome": _ARA, "pyrenees atlantiques": _NA,
    "hautes pyrenees": _OCC, "pyrenees orientales": _OCC, "bas rhin": _GE, "haut rhin": _GE, "rhone": _ARA,
    "haute saone": _BFC, "saone et loire": _BFC, "sarthe": _PDL, "savoie": _ARA, "haute savoie": _ARA,
    "paris": _IDF, "seine maritime": _NOR, "seine et marne": _IDF, "yvelines": _IDF, "deux sevres": _NA,
    "somme": _HDF, "tarn": _OCC, "tarn et garonne": _OCC, "var": _PACA, "vaucluse": _PACA, "vendee": _PDL,
    "vienne": _NA, "haute vienne": _NA, "vosges": _GE, "yonne": _BFC, "territoire de belfort": _BFC,
    "essonne": _IDF, "hauts de seine": _IDF, "seine saint denis": _IDF, "val de marne": _IDF, "val d oise": _IDF,
}
FR_REGION_MAP = {r: r for r in FR_REGIONS}
FR_REGION_MAP.update(FR_DEPARTMENTS)

_LEAD_ZERO = re.compile(r"\b0+(\d)")
_ORDINAL = re.compile(r"\b(\d+)(st|nd|rd|th)\b")
_UNIT_RE = re.compile(
    r"\b(unit|apt|apartment|suite|ste|fl|floor|flr|pmb|po box|p o box|rm|room|ofc|office|bldg|cabin|stall|"
    r"cts no|kh no|khasra no|sy no|survey no|ward no|ward number)\s*[a-z]?\s*[#\-]?\s*\d+[a-z]?\b")
_HNO_RE = re.compile(r"\b(h ?no|hno|d ?no|door no|house no|plot no|gala no|shop no|flat no|office no|no)\b")
_KEEP = re.compile(r"[^a-z0-9,/\- ]+")
_APOS_ADDR = re.compile(r"['’`]")
# a "number-ish" token: optional single letter, then a digit, then digits/letters/-/ chains
_NUMISH = re.compile(r"^[a-z]?-?\d[a-z0-9/\-]*$")
_DIGITS = re.compile(r"\d")


def _addr_tokens(comp):
    """Split one address component into tokens. Tokens with digits keep their internal
    '-' and '/' (22-3-894, 3532/a, n38579); letter-only tokens split on them
    (hauts-de-france -> hauts de france)."""
    out = []
    for raw in comp.split():
        raw = raw.strip("-/")
        if not raw:
            continue
        if _DIGITS.search(raw):
            if _NUMISH.match(raw):
                out.append(raw)
            else:  # e.g. "sector-11": split, the digits become their own token
                out.extend(p for p in re.split(r"[-/]", raw) if p)
        else:
            out.extend(p for p in re.split(r"[-/]", raw) if p)
    return out


def norm_addr(raw, country=""):
    """Return dict: full (normalised string), toks, nums (digit tokens, leading zeros
    stripped, unit / floor-style numbers removed), aux_nums (floor, cross, sector, ...
    numbers), hnum (first house-number-like token), hnum_digits (its digits only), state
    (canonical abbr or ''), region (canonical French region or ''), street (tokens after
    the house number up to next comma). `country` selects the abbreviation table."""
    empty = {"full": "", "toks": [], "nums": [], "aux_nums": [], "hnum": "", "hnum_digits": "", "state": "",
             "region": "", "street": ""}
    if not raw:
        return empty
    s = unicodedata.normalize("NFKC", raw).replace("�", "")
    if has_indic(s):
        s = translit_tokens(s)
    s = anyascii(s).lower()
    s = re.sub(r"<\s*null\s*>", " ", s)
    s = s.replace("&", " and ").replace(".", " ")
    s = _PAREN_DIR.sub(lambda m: " " + DIRECTIONALS[m.group(1)] + " ", s)
    s = _APOS_ADDR.sub(" ", s)
    s = _KEEP.sub(" ", s)
    s = re.sub(r"\s*,\s*", " , ", s)
    s = _WS.sub(" ", s).strip(" ,")
    s = _NULL_TOK.sub(" ", s)
    state = ""
    comps = [c.strip() for c in s.split(",") if c.strip()]
    kept = []
    for c in comps:
        if c in STATE_MAP:
            state = state or STATE_MAP[c]
            continue
        if len(c) == 2 and c in STATE_ABBRS:
            state = state or IN_ABBR_ALIAS.get(c, c)
            continue
        kept.append(c)
    region = ""
    if not state:  # French region / department components (only when no US/India state was found)
        kept2 = []
        for c in kept:
            key = _WS.sub(" ", re.sub(r"[-/]", " ", c)).strip()
            if key in FR_REGION_MAP:
                region = region or FR_REGION_MAP[key]
                continue
            kept2.append(c)
        kept = kept2
    # uppercase marks a directional letter that precedes "no", so it is never expanded
    kept = [_DIR_BEFORE_NO.sub(lambda m: m.group(1).upper(), c) for c in kept]
    kept = [_HNO_RE.sub(" ", _UNIT_RE.sub(" ", c)) for c in kept]
    comps = [_WS.sub(" ", c).strip() for c in kept]
    abbr = abbr_table(country)
    out_comps = []
    for c in comps:
        if not c:
            continue
        c = _LEAD_ZERO.sub(r"\1", c)
        c = _ORDINAL.sub(r"\1", c)
        toks = []
        for t in _addr_tokens(c):
            if t == "et":
                t = "and"
            if t in FR_STOP:
                continue
            toks.append(abbr.get(t, t))
        for i, t in enumerate(toks):
            if t in DIRECTIONALS:
                prev = toks[i - 1] if i > 0 else ""
                nxt = toks[i + 1] if i + 1 < len(toks) else ""
                if (prev in STREET_TYPES or nxt in STREET_TYPES
                        or (prev and _NUMISH.match(prev) and any(x in STREET_TYPES for x in toks[i + 1:]))):
                    toks[i] = DIRECTIONALS[t]
            elif len(t) == 1 and t.isupper():
                toks[i] = t.lower()
        if toks:
            out_comps.append(toks)
    # floor / cross / sector style numbers
    aux = set()
    for c in out_comps:
        for i, t in enumerate(c):
            if t not in AUX_PREV_FIRST and t not in AUX_NEXT_FIRST:
                continue
            j = i - 1
            if j > 0 and len(c[j]) == 1 and c[j].isalpha():  # "13 h main road"
                j -= 1
            prev_ok = j >= 0 and c[j].isdigit()
            next_ok = i + 1 < len(c) and c[i + 1].isdigit()
            if t in AUX_PREV_FIRST:
                if prev_ok:
                    aux.add((id(c), j))
                elif next_ok and t in AUX_BOTH:
                    aux.add((id(c), i + 1))
            else:
                if next_ok:
                    aux.add((id(c), i + 1))
                elif prev_ok:
                    aux.add((id(c), j))
    all_toks = [t for c in out_comps for t in c]
    nums, aux_nums = [], []
    for c in out_comps:
        for i, t in enumerate(c):
            if _DIGITS.search(t):
                (aux_nums if (id(c), i) in aux else nums).append(t)
    hnum = ""
    street = ""
    for c in out_comps:
        for i, t in enumerate(c):
            if _NUMISH.match(t) and (id(c), i) not in aux:
                hnum = t
                street = " ".join(x for x in c[i + 1:] if not _DIGITS.search(x))
                break
        if hnum:
            break
    toks = [t for t in all_toks if t not in UNIT_WORDS]
    return {"full": " ".join(toks), "toks": toks, "nums": nums, "aux_nums": aux_nums, "hnum": hnum,
            "hnum_digits": "".join(ch for ch in hnum if ch.isdigit()), "state": state, "region": region,
            "street": street}


# ---------------------------------------------------------------- phonetic key
_PH_RULES = [
    (re.compile(r"^yu"), "u"), (re.compile(r"ph"), "f"), (re.compile(r"ck"), "k"), (re.compile(r"c(?=[eiy])"), "s"),
    (re.compile(r"g(?=[eiy])"), "j"), (re.compile(r"c"), "k"), (re.compile(r"q"), "k"), (re.compile(r"x"), "ks"),
    (re.compile(r"w"), "v"), (re.compile(r"z"), "j"), (re.compile(r"sh"), "s"), (re.compile(r"[tdbgk]h"), lambda m: m.group(0)[0]),
    (re.compile(r"(?<=.)[aeiouy]"), ""), (re.compile(r"^[aeiouy]+"), "a"), (re.compile(r"(.)\1+"), r"\1"),
]
# looser key: fold voiced/unvoiced pairs and the sibilant/affricate family
_PH2_RULES = [
    (re.compile(r"ch"), "s"), (re.compile(r"j"), "s"), (re.compile(r"v"), "p"), (re.compile(r"b"), "p"),
    (re.compile(r"d"), "t"), (re.compile(r"g"), "k"), (re.compile(r"(.)\1+"), r"\1"),
]


def phon_token(t):
    if not t or any(ch.isdigit() for ch in t):
        return t
    for rx, rep in _PH_RULES:
        t = rx.sub(rep, t)
    return t or ""


def phon_key(name_core):
    """Crude language-agnostic consonant skeleton of every token, e.g. 'green jain products' ->
    'grn jn prdkts'. Transliterated Indic names collapse onto the same keys as their Latin form."""
    return " ".join(phon_token(t) for t in name_core.split())


def phon_token2(t):
    if not t or any(ch.isdigit() for ch in t):
        return t
    t = phon_token(t.replace("ch", "s"))  # ch -> s before key1 would turn it into k
    for rx, rep in _PH2_RULES:
        t = rx.sub(rep, t)
    return t


def phon_key2(name_core):
    """Looser key than phon_key: additionally folds p/b, t/d, k/g, ch/j/s and v/bh/b."""
    return " ".join(phon_token2(t) for t in name_core.split())
