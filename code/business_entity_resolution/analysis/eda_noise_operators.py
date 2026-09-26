"""EDA: which noise operators turn a Source-1 record into its matched S2/S3 records?

Samples 5,000 ground-truth (S1, matched) pairs per (country, source), diffs names and
addresses, and labels each pair with every operator that fires (multi-label). Also
reviews Indic-script name tokens that the current dictionary leaves unresolved.
Writes work/noise_operators.md and work/unresolved_translit_review.tsv.
Analysis only: nothing here is used by the pipeline.
"""
import os
import random
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
sys.path.insert(0, SRC)
import translit  # noqa: E402
from normalize import (norm_name, norm_addr, phon_key2, LEGAL_SUFFIX, HONORIFIC, NAME_NOISE, STATE_MAP,  # noqa: E402
                       STATE_ABBRS, abbr_table, _DBA, _suffix_typo)
from paths import DATA_DIR, WORK_DIR  # noqa: E402

N_PER_CELL = 5000
SEED = 0
EVAL_N, EVAL_SEED = 20000, 0  # block_eval.py India sample, excluded from the dictionary review
CELLS = [("US", "S2"), ("US", "S3"), ("India", "S2"), ("India", "S3")]
SUFFIX_CANON = {"pvt": "private", "ltd": "limited", "incorporated": "inc", "corporation": "corp",
                "company": "co", "pvtltd": "private"}
TLD = r"(com|net|org|in|co|io|biz|info|fr|us)"
_DOMAIN_RE = re.compile(r"\b[a-z0-9\-]+\." + TLD + r"\b")
_BRACKET_SFX = re.compile(r"[\[\(]\s*(" + "|".join(sorted(LEGAL_SUFFIX, key=len, reverse=True)) +
                          r"|l\.?l\.?c|pvt|ltd|inc)\.?\s*[\]\)]", re.I)
_NULL_COMP = {"null", "<null>", "none", "nan", ""}
# every alias keyword form seen in the raw S2/S3 names (the pipeline's _DBA covers only some of them)
ALIAS_RE = re.compile(r"(?<![\w/])(formerly known as|doing business as|also known as|trading as|d/b/a|d\.b\.a\.?|"
                      r"f/k/a|a/k/a|t/a|dba|fka|aka|formerly|nee)(?![\w/])", re.I)
ID_TAG = re.compile(r"\(\s*id:\s*\d+\s*\)", re.I)
_TOK = re.compile(r"[a-z0-9]+")
LANDMARK = {"near", "opp", "opposite", "behind", "above", "beside", "nr"}
UNIT_MARK = re.compile(r"\b(pmb|p\.?\s?o\.?\s?box|unit|suite|ste|fl|floor|apt|bldg)\b\.?\s*#?\s*\w*\d", re.I)


def case_style(s):
    letters = [c for c in s if c.isalpha() and c.isascii()]
    if not letters:
        return "none"
    if all(c.isupper() for c in letters):
        return "upper"
    if all(c.islower() for c in letters):
        return "lower"
    return "mixed"


def raw_toks(s):
    return _TOK.findall(s.lower())


def comps(a):
    return [c.strip() for c in a.split(",") if c.strip().lower() not in _NULL_COMP]


def state_form(a):
    """Form in which the state/region is written: full / abbr / script / none."""
    for c in reversed(comps(a)):
        cl = c.strip().lower()
        if translit.has_indic(cl):
            return "script"
        if cl in STATE_MAP:
            return "full"
        if len(cl) == 2 and cl in STATE_ABBRS:
            return "abbr"
    return "none"


# ---------------------------------------------------------------- name operators
def align(t1, t2):
    """Greedy alignment of matched-name tokens t2 onto S1 tokens t1.
    Returns list of (i2, i1, kind) with kind in exact/typo/merged, plus unmatched sets."""
    used1 = set()
    out = []
    for i2, w in enumerate(t2):
        hit = next((i1 for i1, v in enumerate(t1) if i1 not in used1 and v == w), None)
        if hit is not None:
            used1.add(hit); out.append((i2, hit, "exact")); continue
        # merged tokens: "valleysports" == "valley" + "sports"
        merged = None
        for a in range(len(t1)):
            for b in range(a + 2, len(t1) + 1):
                if "".join(t1[a:b]) == w and not used1 & set(range(a, b)):
                    merged = (a, b); break
            if merged:
                break
        if merged:
            used1 |= set(range(*merged)); out.append((i2, merged[0], "merged")); continue
        best, bd = None, 99
        for i1, v in enumerate(t1):
            if i1 in used1 or min(len(v), len(w)) < 3:
                continue
            d = Levenshtein.distance(v, w)
            if d < bd:
                best, bd = i1, d
        if best is not None and bd <= 2:
            used1.add(best); out.append((i2, best, "typo")); continue
        if best is not None and bd <= max(3, len(w) // 2):
            used1.add(best); out.append((i2, best, "corrupt"))
    un1 = [i for i in range(len(t1)) if i not in used1]
    un2 = [i for i in range(len(t2)) if i not in {x[0] for x in out}]
    return out, un1, un2


def suffix_surface(raw):
    """Surface forms of legal-suffix tokens (lowercase, punctuation kept, e.g. 'l.l.c.')."""
    out = []
    for w in re.findall(r"[\w.]+", raw.lower()):
        k = w.replace(".", "")
        if k in LEGAL_SUFFIX:
            out.append(w)
    return out


S1_VOCAB = {}


def name_ops(raw1, raw2, vocab):
    ops = set()
    f1, c1, _, x1 = norm_name(raw1)
    f2, c2, _, x2 = norm_name(raw2)
    r1, r2 = raw1.strip(), raw2.strip()
    if translit.has_indic(raw2):
        ops.add("N transliterated script")
    if case_style(r2) != case_style(r1) and case_style(r2) in ("upper", "lower"):
        ops.add(f"N case changed ({case_style(r1)}->{case_style(r2)})")
    lead = re.match(r"^([^\w\s(\[]+)\s*", r2)
    if lead and not re.match(r"^[^\w\s(\[]", r1):
        ops.add("N decorative symbol prefix"); vocab["symbol_prefix"][lead.group(1)] += 1
    trail = re.search("\\s*([^\\w\\s)\\].ऀ-෿]+)$", r2)  # Indic vowel signs are not decoration
    if trail and not re.search(r"[^\w\s)\].]$", r1):
        ops.add("N decorative symbol suffix"); vocab["symbol_suffix"][trail.group(1)] += 1
    if "  " in r2 and "  " not in r1:
        ops.add("N double space")
    low2 = r2.lower()
    if r2.startswith("#") and not r1.startswith("#"):
        ops.add("N hashtag-style name")
    if r2.startswith("@") and not r1.startswith("@"):
        ops.add("N @handle-style name")
    dm = _DOMAIN_RE.search(low2)
    if dm and not _DOMAIN_RE.search(r1.lower()):
        vocab["tld"][dm.group(1)] += 1
        if "|" in r2:
            ops.add("N domain appended ( | www.x.com)")
        else:
            ops.add("N domain-style name")
            tail = low2[dm.end():].strip()
            if tail:
                ops.add("N domain + trailing id/number")
                vocab["domain_tail"][re.sub(r"\d+", "<num>", tail)] += 1
    if ID_TAG.search(r2) and not ID_TAG.search(r1):
        ops.add("N '(ID: n)' tag appended")
    core_src = ID_TAG.sub(" ", r2)
    m = ALIAS_RE.search(low2)
    if m and not ALIAS_RE.search(r1.lower()):
        kw = m.group(1).lower()
        prefix = low2[:m.start()].strip(" -,")
        if prefix:
            ops.add("N invented prefix + alias keyword (formerly/dba/...)")
        else:
            ops.add("N alias keyword at start (no prefix)")
        pm = _DBA.search(low2)
        if not pm or pm.start() != m.start() or kw == "formerly known as":
            ops.add("N alias form not handled by norm_name")
            vocab["alias_missed"][kw] += 1
        vocab["dba_keyword"][kw] += 1
        vocab["dba_shape"][f"<{len(prefix.split())} word(s)> {kw} <name>"] += 1
        for w in prefix.split():
            vocab["dba_prefix_word"][w] += 1
            if len(w) >= 5:
                vocab["dba_prefix_ending"][w[-4:]] += 1
        core_src = ID_TAG.sub(" ", r2[m.end():])
    c2 = norm_name(core_src)[1]
    def honorifics(r):
        rl = r.lower()
        h = set(raw_toks(rl.replace("m/s", " "))) & HONORIFIC
        return h | ({"m/s"} if "m/s" in rl else set())
    hon1, hon2 = honorifics(r1), honorifics(r2)
    for h in hon2 - hon1:
        ops.add("N honorific added"); vocab["honorific"][h] += 1
    # legal suffixes
    s1 = {SUFFIX_CANON.get(t, t) for t in x1.split()}
    s2 = {SUFFIX_CANON.get(t, t) for t in x2.split()}
    if s1 - s2:
        ops.add("N legal suffix dropped")
    if s2 - s1:
        ops.add("N legal suffix added"); vocab["suffix_added"][" ".join(sorted(s2 - s1))] += 1
    ft2 = f2.split()
    noise = LEGAL_SUFFIX | HONORIFIC | NAME_NOISE | {"known", "as", "d", "b", "a", "t", "k", "f", "nee", "id", "s"}
    typo_sfx = [t for t in ft2 if t not in noise and t not in c2.split() and t not in c1.split() and _suffix_typo(t)]
    if s1 & s2 and not translit.has_indic(raw2) and not typo_sfx:
        sf1, sf2 = suffix_surface(r1), suffix_surface(r2)
        if sorted(sf1) != sorted(sf2) and s1 == s2:
            ops.add("N legal suffix form changed"); vocab["suffix_form"][f"{' '.join(sf1)} -> {' '.join(sf2)}"] += 1
    core_idx = [i for i, t in enumerate(ft2) if t not in LEGAL_SUFFIX]
    sfx_idx = [i for i, t in enumerate(ft2) if t in LEGAL_SUFFIX]
    ft1 = f1.split()
    s1_sfx_idx = [i for i, t in enumerate(ft1) if t in LEGAL_SUFFIX]
    s1_core_idx = [i for i, t in enumerate(ft1) if t not in LEGAL_SUFFIX]
    moved2 = bool(sfx_idx and core_idx and min(sfx_idx) < max(core_idx))
    moved1 = bool(s1_sfx_idx and s1_core_idx and min(s1_sfx_idx) < max(s1_core_idx))
    if moved2 and not moved1:
        ops.add("N legal suffix moved (not at end)")
    if _BRACKET_SFX.search(r2) and not _BRACKET_SFX.search(r1):
        ops.add("N legal suffix bracketed")
    if typo_sfx:
        ops.add("N legal suffix misspelt"); vocab["suffix_typo"].update(typo_sfx)
    c2t = c2.split()
    if c2t and _suffix_typo(c2t[0]) and c2t[0] not in c1.split():
        ops.add("N misspelt suffix as first token (kept by first-token rule)")
        vocab["suffix_typo_front"][c2t[0]] += 1
    # core tokens (transliterated names are excluded: differences there are transliteration artefacts)
    if not translit.has_indic(raw2) and "N domain-style name" not in ops:
        t1, t2 = c1.split(), c2.split()
        al, un1, un2 = align(t1, t2)
        kinds = Counter(k for _, _, k in al)
        if kinds["typo"]:
            ops.add("N typo (edit distance 1-2)")
            for i2, i1, k in al:
                if k == "typo":
                    vocab["typo_kind"][typo_kind(t1[i1], t2[i2])] += 1
        if kinds["corrupt"]:
            ops.add("N token heavily corrupted (edit >2)")
        if kinds["merged"]:
            ops.add("N tokens merged (no space)")
        c1n, c2n = Counter(t1), Counter(t2)
        if any(c2n[w] > c1n[w] and c1n[w] > 0 for w in c2n):
            ops.add("N token duplicated")
        order = [i1 for _, i1, _ in sorted(al)]
        if any(b < a for a, b in zip(order, order[1:])):
            ops.add("N tokens reordered")
        for i1 in un1:
            ops.add("N token dropped"); vocab["dropped"][t1[i1]] += 1
        dup_words = {w for w in c2n if c2n[w] > c1n[w] and c1n[w] > 0}
        extra = [i for i in un2 if t2[i] not in dup_words]
        if al and extra:
            for i2 in extra:
                w = t2[i2]
                if i2 == len(t2) - 1 or all(j in extra for j in range(i2, len(t2))):
                    ops.add("N word appended"); vocab["appended"][w] += 1
                    cls = "number" if w.isdigit() else ("known S1 word" if S1_VOCAB.get(w, 0) >= 20 else "unknown/garbage")
                    vocab["appended_class"][cls] += 1
                    if cls == "unknown/garbage":
                        vocab["appended_garbage"][w] += 1
                elif i2 == 0 or all(j in extra for j in range(0, i2 + 1)):
                    ops.add("N word prepended"); vocab["prepended"][w] += 1
                else:
                    ops.add("N word inserted"); vocab["inserted"][w] += 1
        if t1 and t2 and not al:
            ops.add("N name replaced (no token overlap)")
    return ops


def typo_kind(a, b):
    ops = Levenshtein.editops(a, b)
    kinds = sorted({o.tag for o in ops})
    if len(a) == len(b) and len(ops) == 2 and {o.tag for o in ops} == {"replace"} and \
            sorted(a) == sorted(b):
        return "transposition"
    if "replace" in kinds and len(ops) == 1:
        x, y = a[ops[0].src_pos], b[ops[0].dest_pos]
        if (x, y) in {("o", "0"), ("i", "1"), ("l", "1"), ("s", "5"), ("e", "3"), ("a", "4"), ("i", "l"), ("l", "i")}:
            return f"lookalike {x}->{y}"
    return "+".join(kinds)


# ---------------------------------------------------------------- address operators
def addr_ops(a1, a2, country, vocab):
    ops = set()
    if not a2.strip():
        ops.add("A address empty")
        return ops
    if not a1.strip():
        return ops
    if translit.has_indic(a2) and not translit.has_indic(a1):
        ops.add("A native script (some component)")
    if re.search(r"<\s*null\s*>|\bnull\b", a2, re.I) and not re.search(r"<\s*null\s*>|\bnull\b", a1, re.I):
        ops.add("A null placeholder inserted")
    if case_style(a2) != case_style(a1) and case_style(a2) in ("upper", "lower"):
        ops.add(f"A case changed ({case_style(a1)}->{case_style(a2)})")
    k1, k2 = comps(a1), comps(a2)
    if len(k2) < len(k1):
        ops.add("A truncated (fewer components)")
        vocab["trunc_to_n"][f"{len(k1)} -> {len(k2)}"] += 1
        vocab["trunc_n"][len(k2)] += 1
    elif len(k2) > len(k1):
        ops.add("A components added")
    d1, d2 = norm_addr(a1, country), norm_addr(a2, country)
    # component order: map each S2 component to the best-overlapping S1 component
    sets1 = [set(raw_toks(c)) for c in k1]
    seq = []
    for c in k2:
        s = set(raw_toks(c))
        if not s:
            continue
        j, best = None, 0.0
        for i, s1 in enumerate(sets1):
            ov = len(s & s1) / len(s | s1) if s | s1 else 0
            if ov > best:
                j, best = i, ov
        if best >= 0.5:
            seq.append(j)
    if any(b < a for a, b in zip(seq, seq[1:])):
        ops.add("A components reordered")
    h1, h2 = d1["hnum_digits"], d2["hnum_digits"]
    if h1 and not h2:
        ops.add("A house number dropped")
    if h1 and h2 and h1 != h2:
        ops.add("A house number changed")
        if h1 in h2 or h2 in h1:
            vocab["hnum_change"]["one contains the other"] += 1
        elif Levenshtein.distance(h1, h2) == 1:
            vocab["hnum_change"]["1 digit edit"] += 1
        else:
            vocab["hnum_change"]["different number"] += 1
    if re.search(r"\b0\d", a2) and not re.search(r"\b0\d", a1):
        ops.add("A leading zero added to number")
    lz1, lz2 = a1.lower(), a2.lower()
    pref = re.compile(r"(h\.?\s?no\b|door no\b|#|house no\b|no\.\s?#*)")
    if pref.search(lz2) and not pref.search(lz1):
        ops.add("A house-number prefix added (H.no/#/Door No)")
    n1, n2 = set(d1["nums"]), set(d2["nums"])
    new_nums = {n for n in n2 - n1 if not any(n in m or m in n for m in n1)}
    if new_nums:
        ops.add("A invented extra number")
    sf1, sf2 = state_form(a1), state_form(a2)
    if sf1 != sf2:
        ops.add(f"A state form {sf1}->{sf2}")
    tab = abbr_table(country)
    t1, t2 = set(raw_toks(a1)), set(raw_toks(a2))
    for k, v in tab.items():
        if v in t1 and k in t2 and k not in t1:
            ops.add("A street word abbreviated"); vocab["abbreviated"][f"{v}->{k}"] += 1
        if k in t1 and v in t2 and v not in t1:
            ops.add("A street word expanded"); vocab["expanded"][f"{k}->{v}"] += 1
    if UNIT_MARK.search(a2) and not UNIT_MARK.search(a1):
        ops.add("A unit/PO box/PMB/floor added")
    if (t1 & LANDMARK) and not (t2 & LANDMARK):
        ops.add("A landmark phrase dropped")
    w1 = {w for w in d1["toks"] if w.isalpha() and len(w) >= 4}
    w2 = {w for w in d2["toks"] if w.isalpha() and len(w) >= 4}
    for w in w2 - w1:
        if any(Levenshtein.distance(w, v) <= 2 for v in w1 - w2):
            ops.add("A typo in word (edit 1-2)")
            break
    return ops


# ---------------------------------------------------------------- driver
def load():
    gt = pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False)
    gt = gt[gt.matched_entity_ids != ""]
    gt["m"] = gt.matched_entity_ids.str.split(",")
    links = gt[["source1_entity_id", "m"]].explode("m").rename(columns={"source1_entity_id": "s1"})
    links["src"] = links.m.str[:2]
    s1c = pd.read_parquet(f"{WORK_DIR}/train_s1.parquet", columns=["entity_id", "country"])
    links = links.merge(s1c.rename(columns={"entity_id": "s1"}), on="s1")
    return links


def sample_pairs(links):
    parts = [links[(links.country == c) & (links.src == s)].sample(N_PER_CELL, random_state=SEED) for c, s in CELLS]
    smp = pd.concat(parts, ignore_index=True)
    cols = ["entity_id", "business_name", "business_address"]
    a = pd.read_parquet(f"{WORK_DIR}/train_s1.parquet", columns=cols, filters=[("entity_id", "in", smp.s1.unique().tolist())])
    b = pd.read_parquet(f"{WORK_DIR}/train_s23.parquet", columns=cols, filters=[("entity_id", "in", smp.m.unique().tolist())])
    smp = smp.merge(a.rename(columns={"entity_id": "s1", "business_name": "n1", "business_address": "a1"}), on="s1")
    smp = smp.merge(b.rename(columns={"entity_id": "m", "business_name": "n2", "business_address": "a2"}), on="m")
    return smp


def translit_review(links):
    """Indic tokens in matched names that the current dictionary does not turn into a word
    of the paired S1 name. Excludes the block_eval India sample."""
    s1i = pd.read_parquet(f"{WORK_DIR}/train_s1.parquet", columns=["entity_id", "country", "name_full"],
                          filters=[("country", "==", "India")]).reset_index(drop=True)
    rng = np.random.default_rng(EVAL_SEED)
    excl = set(s1i.entity_id.values[np.sort(rng.choice(len(s1i), EVAL_N, replace=False))])
    s23 = pd.read_parquet(f"{WORK_DIR}/train_s23.parquet", columns=["entity_id", "business_name", "country"],
                          filters=[("country", "==", "India")])
    s23 = s23[s23.business_name.map(translit.has_indic)]
    lk = links[(links.country == "India") & ~links.s1.isin(excl)]
    lk = lk.merge(s23.rename(columns={"entity_id": "m", "business_name": "n2"})[["m", "n2"]], on="m")
    lk = lk.merge(s1i.rename(columns={"entity_id": "s1", "name_full": "f1"})[["s1", "f1"]], on="s1")
    learned = translit._load_learned()
    ph_cache = {}

    def ph(w):
        if w not in ph_cache:
            ph_cache[w] = phon_key2(w)
        return ph_cache[w]

    affix_words = LEGAL_SUFFIX | HONORIFIC | NAME_NOISE
    stats = defaultdict(lambda: {"script": Counter(), "n": 0, "unres": 0, "affix": 0, "cand": Counter(), "ex": None})
    for f1, n2 in zip(lk.f1.tolist(), lk.n2.tolist()):
        s1_set = set(f1.split())
        s1_toks = [w for w in f1.split() if w not in affix_words] or f1.split()
        for tok in n2.split():
            if not translit.has_indic(tok):
                continue
            raw = translit.transliterate(tok)
            key = raw.rstrip(".")
            out = norm_name(translit.translit_tokens(tok))[0].split()
            st = stats[key]
            st["n"] += 1
            st["script"][tok] += 1
            # legal suffixes / honorifics are stripped from the core, so their spelling does not matter
            if out and all(w in affix_words for w in out):
                st["affix"] += 1
                continue
            if out and all(w in s1_set for w in out):
                continue
            st["unres"] += 1
            k2 = ph(key)
            best = min(s1_toks, key=lambda w: (ph(w) != k2, Levenshtein.distance(key, w)), default="")
            st["cand"][best] += 1
            if st["ex"] is None:
                st["ex"] = (n2, f1)
    rows = []
    for key, st in stats.items():
        if not st["unres"]:
            continue
        cand, cc = st["cand"].most_common(1)[0]
        rows.append({
            "translit_token": key,
            "script_token": st["script"].most_common(1)[0][0],
            "occurrences": st["n"],
            "unresolved": st["unres"],
            "unresolved_frac": round(st["unres"] / st["n"], 3),
            "current_mapping": learned.get(key) or translit.FIXUPS.get(key, ""),
            "best_s1_candidate": cand,
            "candidate_support": round(cc / st["unres"], 3),
            "phon_key2_token": ph(key),
            "phon_key2_candidate": ph(cand),
            "phon_key2_match": ph(key) == ph(cand),
            "edit_distance": Levenshtein.distance(key, cand),
            "example_matched_name": st["ex"][0],
            "example_s1_name": st["ex"][1],
            "decision": "",
        })
    df = pd.DataFrame(rows).sort_values("unresolved", ascending=False)
    total = sum(st["n"] for st in stats.values())
    unres = sum(st["unres"] for st in stats.values())
    affix = sum(st["affix"] for st in stats.values())
    return df, total, unres, affix, len(lk)


def distractor_vocab():
    """Name-core tokens that occur in unmatched S2/S3 records but never in a matched one (train),
    with their counts in test, per country."""
    gt = pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False)
    matched = {x for v in gt.matched_entity_ids for x in v.split(",") if x}
    out = {}
    for country in ("US", "India"):
        tr = pd.read_parquet(f"{WORK_DIR}/train_s23.parquet", columns=["entity_id", "name_core"],
                             filters=[("country", "==", country)])
        is_m = tr.entity_id.isin(matched).values
        cm, cu = Counter(), Counter()
        for core, m in zip(tr.name_core.tolist(), is_m):
            (cm if m else cu).update(set(core.split()))
        s1 = Counter()
        for core in pd.read_parquet(f"{WORK_DIR}/train_s1.parquet", columns=["name_core"],
                                    filters=[("country", "==", country)]).name_core:
            s1.update(set(core.split()))
        only = {w: c for w, c in cu.items() if cm[w] == 0 and c >= 100}
        te = Counter()
        for core in pd.read_parquet(f"{WORK_DIR}/test_s23.parquet", columns=["name_core"],
                                    filters=[("country", "==", country)]).name_core:
            te.update(w for w in set(core.split()) if w in only)
        n_unm = int((~is_m).sum())
        hit = sum(1 for core, m in zip(tr.name_core.tolist(), is_m) if not m and any(w in only for w in core.split()))
        out[country] = {"only": only, "s1": s1, "test": te, "n_unmatched": n_unm, "n_matched": int(is_m.sum()),
                        "unmatched_with_token": hit}
        del tr
    return out


def fmt_ex(r):
    return (f"S1 `{r.n1}` \\| `{r.a1}`<br>{r.src} `{r.n2}` \\| `{r.a2 or '(empty)'}`")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    links = load()
    for core in pd.read_parquet(f"{WORK_DIR}/train_s1.parquet", columns=["name_core"]).name_core:
        for w in core.split():
            S1_VOCAB[w] = S1_VOCAB.get(w, 0) + 1
    smp = sample_pairs(links)
    vocab = defaultdict(Counter)
    cell_vocab = defaultdict(lambda: defaultdict(Counter))
    labels = []
    for r in smp.itertuples(index=False):
        v = defaultdict(Counter)
        ops = name_ops(r.n1, r.n2, v) | addr_ops(r.a1, r.a2, r.country, v)
        labels.append(ops)
        for k, c in v.items():
            vocab[k].update(c)
            cell_vocab[(r.country, r.src)][k].update(c)
    smp["ops"] = labels
    all_ops = sorted({o for s in labels for o in s}, key=lambda o: (o[0], o))
    freq = {}
    for c, s in CELLS:
        sub = smp[(smp.country == c) & (smp.src == s)]
        freq[(c, s)] = Counter(o for ops in sub.ops for o in ops)
    random.seed(SEED)
    examples = {}
    idx_by_op = defaultdict(list)
    for i, ops in enumerate(labels):
        for o in ops:
            idx_by_op[o].append(i)
    for o, idx in idx_by_op.items():
        by_cell = defaultdict(list)
        for i in idx:
            by_cell[(smp.country[i], smp.src[i])].append(i)
        pick = []
        cells = list(by_cell)
        random.shuffle(cells)
        while len(pick) < 3 and any(by_cell.values()):
            for cc in cells:
                if by_cell[cc] and len(pick) < 3:
                    pick.append(by_cell[cc].pop(random.randrange(len(by_cell[cc]))))
        examples[o] = [smp.iloc[i] for i in pick]

    review, tot_tok, unres_tok, affix_tok, n_pairs = translit_review(links)
    review.to_csv(f"{WORK_DIR}/unresolved_translit_review.tsv", sep="\t", index=False)
    dvoc = distractor_vocab()

    L = []
    L.append("# Noise operators: S1 vs matched S2/S3 records (train ground truth)\n")
    L.append(f"Sample: {N_PER_CELL:,} matched pairs per (country, source), seed {SEED}. Each pair gets every operator "
             "that fires (multi-label), so columns do not sum to 100%. Percentages are of the pairs in that cell.\n")
    L.append("Direction: the operator describes how the matched record differs from the S1 record. S1 itself is "
             "noisy too (typos, suffix variants), so some operators run in both directions.\n")
    L.append("Name token operators (dropped / appended / typo / reordered ...) are computed on normalised cores and "
             "skip transliterated and domain-style names, whose differences are artefacts of those operators.\n")
    L.append("## Operator frequency\n")
    L.append("| operator | US S2 | US S3 | India S2 | India S3 |")
    L.append("|---|---:|---:|---:|---:|")
    for o in all_ops:
        L.append(f"| {o} | " + " | ".join(f"{100 * freq[cs][o] / N_PER_CELL:.1f}%" for cs in CELLS) + " |")
    L.append("\n## Examples (3 real pairs per operator)\n")
    for o in all_ops:
        L.append(f"### {o}\n")
        for r in examples[o]:
            L.append(f"- [{r.country} {r.src}] " + fmt_ex(r))
        L.append("")
    L.append("## Vocabularies\n")
    names = {
        "appended": "Words appended to the name (after the S1 tokens)",
        "prepended": "Words prepended to the name",
        "inserted": "Words inserted inside the name",
        "dropped": "S1 name tokens dropped",
        "appended_class": "Appended word class (known S1 word = seen >= 20 times in S1 names)",
        "appended_garbage": "Appended words never/rarely seen in S1 names",
        "dba_keyword": "Alias keyword",
        "alias_missed": "Alias forms the pipeline's norm_name does not handle",
        "dba_shape": "Invented-prefix shape",
        "dba_prefix_word": "Invented prefix words",
        "dba_prefix_ending": "Invented prefix word endings (last 4 chars)",
        "tld": "Domain TLDs",
        "domain_tail": "Text after a domain-style name",
        "honorific": "Honorifics added",
        "symbol_prefix": "Decorative prefixes",
        "symbol_suffix": "Decorative suffixes",
        "suffix_added": "Legal suffixes added",
        "suffix_form": "Legal suffix surface changes",
        "suffix_typo": "Misspelt legal suffix tokens",
        "suffix_typo_front": "Misspelt legal suffix as the first core token",
        "typo_kind": "Name typo edit kinds",
        "trunc_n": "Address truncated to N components",
        "trunc_to_n": "Address component count S1 -> matched",
        "hnum_change": "House number change kind",
        "abbreviated": "Street words abbreviated",
        "expanded": "Street words expanded",
    }
    for k, title in names.items():
        c = vocab.get(k)
        if not c:
            continue
        L.append(f"### {title}\n")
        L.append(f"{sum(c.values())} occurrences, {len(c)} distinct. Top 40:\n")
        L.append(", ".join(f"`{w}` {n}" for w, n in c.most_common(40)) + "\n")
        if k in ("appended", "prepended", "dba_keyword", "tld"):
            L.append("By cell: " + "; ".join(
                f"{c_} {s_}: " + ", ".join(f"`{w}` {n}" for w, n in cell_vocab[(c_, s_)][k].most_common(8))
                for c_, s_ in CELLS) + "\n")
    L.append("## Unresolved Indic tokens (dictionary review)\n")
    L.append(f"India matched pairs with an Indic-script name (block_eval sample excluded): {n_pairs:,}. "
             f"Indic tokens: {tot_tok:,}. Legal-suffix / honorific tokens (stripped from the core, so their spelling "
             f"does not matter): {affix_tok:,}. Remaining tokens not turned into a word of the paired S1 name: "
             f"{unres_tok:,} ({unres_tok / tot_tok:.1%}), {len(review)} distinct transliterations. "
             "Full list: `work/unresolved_translit_review.tsv` (column `decision` left blank for review).\n")
    L.append("Top 40 by unresolved occurrences:\n")
    L.append("| translit | script | occ | unresolved | current map | best S1 word | support | phon2 match | edit |")
    L.append("|---|---|---:|---:|---|---|---:|---|---:|")
    for r in review.head(40).itertuples(index=False):
        L.append(f"| {r.translit_token} | {r.script_token} | {r.occurrences} | {r.unresolved} | {r.current_mapping} | "
                 f"{r.best_s1_candidate} | {r.candidate_support:.2f} | {r.phon_key2_match} | {r.edit_distance} |")
    L.append("\n## Distractor-only vocabulary (train)\n")
    L.append("Name-core tokens that occur in >= 100 unmatched S2/S3 records but in no matched record. "
             "Columns: unmatched S2/S3 records (train), S1 records (train), S2/S3 records (test).\n")
    for country, d in dvoc.items():
        only = d["only"]
        L.append(f"### {country}\n")
        L.append(f"{len(only)} tokens; unmatched records containing one: {d['unmatched_with_token']:,} of "
                 f"{d['n_unmatched']:,} ({d['unmatched_with_token'] / max(1, d['n_unmatched']):.1%}); "
                 f"matched records containing one: 0 of {d['n_matched']:,} (by construction).\n")
        L.append("| token | unmatched (train) | S1 (train) | S2/S3 (test) |")
        L.append("|---|---:|---:|---:|")
        for w, c in sorted(only.items(), key=lambda x: -x[1])[:40]:
            L.append(f"| {w} | {c} | {d['s1'].get(w, 0)} | {d['test'].get(w, 0)} |")
        L.append("")
    with open(f"{WORK_DIR}/noise_operators.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"wrote {WORK_DIR}/noise_operators.md and unresolved_translit_review.tsv ({len(review)} rows)")
    print("\n".join(L[:len(all_ops) + 8]))


if __name__ == "__main__":
    main()
