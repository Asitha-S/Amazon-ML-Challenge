"""Pairwise features for (S1 record, candidate record) pairs, vectorised over whole columns.

String similarities run as rapidfuzz.process.cpdist over the paired columns (C++, all cores).
Token-set features: the tokens of every column of a chunk share one pyarrow dictionary, a token
set becomes sorted int64 keys (pair * V + token), and sizes / intersections are numpy bincounts.
Same FEATURE_NAMES, order and values as the previous per-pair Python version (bench_features.py
checks equality within 1e-6 on real candidate pairs). Threads only, no worker processes:
chunks of 100k pairs run 4 at a time.
"""
import os
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from rapidfuzz import fuzz, process
from rapidfuzz.distance import JaroWinkler, Levenshtein, Prefix

from blocking import uniq, run_starts
from normalize import phon_token

FIELDS = ["name_core", "name_sq", "name_full", "name_sfx", "addr_full", "addr_nums", "addr_hnum",
          "addr_state", "addr_street", "addr_region"]

FEATURE_NAMES = [
    "n_jw", "n_ratio", "n_tsr", "n_tsort", "n_partial", "n_sq_ratio", "n_full_ratio", "n_lev",
    "n_jacc", "n_ovl", "n_ntok_a", "n_ntok_b", "n_ntok_diff", "n_first_eq", "n_acro", "n_num_a",
    "n_num_b", "n_num_conf", "n_num_eq", "n_prefix", "n_len_a", "n_len_b", "n_sub",
    "sfx_a", "sfx_b", "sfx_eq", "sfx_conf",
    "a_has_a", "a_has_b", "a_tsr", "a_partial", "a_jacc", "a_ovl", "a_ntok_a", "a_ntok_b",
    "a_lev_ratio", "hn_a", "hn_b", "hn_eq", "hn_conf", "hn_ratio", "num_jacc", "num_conf",
    "num_a", "num_b", "st_a", "st_b", "st_eq", "st_conf", "street_a", "street_b", "street_ratio",
    "street_eq", "city_tok_ovl", "ph_ratio", "ph_jacc", "ph_tsr",
]

_SP = pa.scalar(" ", pa.large_string())

# Appended feature groups {name: {"names": [...], "fields": [...], "fn": ..., "prep": ...}}, filled below;
# append_features.py computes a group for the cached train/test pairs into a row-aligned sidecar parquet.
GROUPS = {}


def _large(a):
    if isinstance(a, pa.ChunkedArray):
        a = a.combine_chunks()
    return pc.fill_null(a.cast(pa.large_string()), "")


def _split(a):
    """Python str.split() semantics: -> (pair index per token, token values), empty tokens dropped."""
    lists = pc.utf8_split_whitespace(a)
    vals = pc.list_flatten(lists)
    par = np.asarray(pc.list_parent_indices(lists), dtype=np.int64)
    keep = pc.greater(pc.utf8_length(vals), 0)
    return par[np.asarray(keep, dtype=bool)], vals.filter(keep)


def phon_key_col(a):
    """phon_key over a whole string column (phon_token evaluated once per unique token)."""
    a = _large(a)
    par, vals = _split(a)
    enc = pc.dictionary_encode(vals)
    mapped = pa.array([phon_token(u) for u in enc.dictionary.to_pylist()], pa.large_string()).take(enc.indices)
    offsets = np.zeros(len(a) + 1, dtype=np.int64)
    np.cumsum(np.bincount(par, minlength=len(a)), out=offsets[1:])
    return pc.binary_join(pa.LargeListArray.from_arrays(pa.array(offsets), mapped), _SP)


class _Tokens:
    """Token lists of several columns over one shared dictionary."""

    def __init__(self, cols, n):
        self.n = n
        names = list(cols)
        parts = [_split(cols[k]) for k in names]
        enc = pa.chunked_array([pc.dictionary_encode(v) for _, v in parts]).unify_dictionaries()
        self.words = enc.chunks[0].dictionary
        self.V = len(self.words)
        self.par = {k: p for k, (p, _) in zip(names, parts)}
        self.tok = {k: np.asarray(ch.indices, dtype=np.int64) for k, ch in zip(names, enc.chunks)}
        self._digit = None

    def digit(self):
        if self._digit is None:
            self._digit = np.array([any(c.isdigit() for c in w) for w in self.words.to_pylist()], dtype=bool)
        return self._digit

    def keys(self, k, keep=None):
        """Sorted unique (pair * V + token) keys: the token SET of every pair; keep = mask over tokens."""
        p, t = self.par[k], self.tok[k]
        if keep is not None:
            m = keep[t]
            p, t = p[m], t[m]
        return uniq(p * self.V + t)

    def size(self, keys):
        return np.bincount(keys // self.V, minlength=self.n).astype(np.float64)

    def inter(self, ka, kb):
        return self.size(np.intersect1d(ka, kb, assume_unique=True))

    def ntok(self, k):
        return np.bincount(self.par[k], minlength=self.n).astype(np.float64)

    def first(self, k):
        out = np.full(self.n, -1, dtype=np.int64)
        rows, idx = run_starts(self.par[k])
        out[rows] = self.tok[k][idx]
        return out


def _cp(scorer, a, b):
    return process.cpdist(a, b, scorer=scorer, dtype=np.float64, workers=-1)


def _nz(a):
    return np.asarray(pc.greater(pc.utf8_length(a), 0), dtype=bool)


def _eq(a, b):
    return np.asarray(pc.equal(a, b), dtype=bool)


def _acronym(toks):
    return "".join(t[0] for t in toks if t)


def chunk_features(A, B):
    """A, B: dicts field -> pyarrow large_string array (FIELDS + 'name_ph'), aligned by pair.
    Returns float32 array (n, len(FEATURE_NAMES))."""
    n = len(A["name_core"])
    f = {}
    L = {k: (A[k].to_pylist(), B[k].to_pylist()) for k in
         ("name_core", "name_sq", "name_full", "addr_full", "addr_hnum", "addr_street", "name_ph")}
    na, nb = L["name_core"]
    T = _Tokens({"na": A["name_core"], "nb": B["name_core"], "aa": A["addr_full"], "ab": B["addr_full"],
                 "ma": A["addr_nums"], "mb": B["addr_nums"], "ra": A["addr_street"], "rb": B["addr_street"],
                 "pa": A["name_ph"], "pb": B["name_ph"]}, n)
    # ---- name strings
    f["n_jw"] = _cp(JaroWinkler.normalized_similarity, na, nb)
    f["n_ratio"] = _cp(fuzz.ratio, na, nb) / 100
    f["n_tsr"] = _cp(fuzz.token_set_ratio, na, nb) / 100
    f["n_tsort"] = _cp(fuzz.token_sort_ratio, na, nb) / 100
    f["n_partial"] = _cp(fuzz.partial_ratio, na, nb) / 100
    f["n_sq_ratio"] = _cp(fuzz.ratio, *L["name_sq"]) / 100
    f["n_full_ratio"] = _cp(fuzz.ratio, *L["name_full"]) / 100
    f["n_lev"] = _cp(Levenshtein.normalized_similarity, na, nb)
    # ---- name token sets
    ka, kb = T.keys("na"), T.keys("nb")
    sa, sb, it = T.size(ka), T.size(kb), T.inter(ka, kb)
    f["n_jacc"] = it / np.maximum(1, sa + sb - it)
    f["n_ovl"] = it / np.maximum(1, np.minimum(sa, sb))
    la, lb = T.ntok("na"), T.ntok("nb")
    f["n_ntok_a"], f["n_ntok_b"], f["n_ntok_diff"] = la, lb, np.abs(la - lb)
    fa, fb = T.first("na"), T.first("nb")
    f["n_first_eq"] = ((fa >= 0) & (fa == fb)).astype(np.float64)
    acro = np.zeros(n)
    for i in np.flatnonzero(((la >= 2) & (lb == 1)) | ((lb >= 2) & (la == 1))):
        ta, tb = na[i].split(), nb[i].split()
        if (len(ta) >= 2 and len(tb) == 1 and _acronym(ta) == tb[0]) or \
                (len(tb) >= 2 and len(ta) == 1 and _acronym(tb) == ta[0]):
            acro[i] = 1.0
    f["n_acro"] = acro
    dig = T.digit()
    ka, kb = T.keys("na", dig), T.keys("nb", dig)
    sa, sb, it = T.size(ka), T.size(kb), T.inter(ka, kb)
    f["n_num_a"], f["n_num_b"] = sa, sb
    f["n_num_conf"] = ((sa > 0) & (sb > 0) & (it == 0)).astype(np.float64)
    f["n_num_eq"] = (it > 0).astype(np.float64)
    lena = np.asarray(pc.utf8_length(A["name_core"]), dtype=np.float64)
    lenb = np.asarray(pc.utf8_length(B["name_core"]), dtype=np.float64)
    f["n_prefix"] = _cp(Prefix.similarity, na, nb) / np.maximum(1, np.minimum(lena, lenb))
    f["n_len_a"], f["n_len_b"] = lena, lenb
    f["n_sub"] = np.fromiter((bool(x) and bool(y) and (x in y or y in x) for x, y in zip(na, nb)),
                             dtype=np.float64, count=n)
    # ---- legal suffix
    xa, xb = A["name_sfx"], B["name_sfx"]
    ha, hb, e = _nz(xa), _nz(xb), _eq(xa, xb)
    f["sfx_a"], f["sfx_b"] = ha * 1.0, hb * 1.0
    f["sfx_eq"], f["sfx_conf"] = (ha & e) * 1.0, (ha & hb & ~e) * 1.0
    # ---- address
    aa, ab = L["addr_full"]
    ha, hb = _nz(A["addr_full"]), _nz(B["addr_full"])
    both = ha & hb
    f["a_has_a"], f["a_has_b"] = ha * 1.0, hb * 1.0
    f["a_tsr"] = np.where(both, _cp(fuzz.token_set_ratio, aa, ab) / 100, 0.0)
    f["a_partial"] = np.where(both, _cp(fuzz.partial_ratio, aa, ab) / 100, 0.0)
    ka, kb = T.keys("aa"), T.keys("ab")
    sa, sb, it = T.size(ka), T.size(kb), T.inter(ka, kb)
    f["a_jacc"] = it / np.maximum(1, sa + sb - it)
    f["a_ovl"] = it / np.maximum(1, np.minimum(sa, sb))
    f["a_ntok_a"], f["a_ntok_b"] = T.ntok("aa"), T.ntok("ab")
    f["a_lev_ratio"] = np.where(both, _cp(Levenshtein.normalized_similarity, aa, ab), 0.0)
    ha, hb, e = _nz(A["addr_hnum"]), _nz(B["addr_hnum"]), _eq(A["addr_hnum"], B["addr_hnum"])
    f["hn_a"], f["hn_b"], f["hn_eq"], f["hn_conf"] = ha * 1.0, hb * 1.0, (ha & e) * 1.0, (ha & hb & ~e) * 1.0
    f["hn_ratio"] = np.where(ha & hb, _cp(fuzz.ratio, *L["addr_hnum"]) / 100, 0.0)
    ka, kb = T.keys("ma"), T.keys("mb")
    sa, sb, it = T.size(ka), T.size(kb), T.inter(ka, kb)
    f["num_jacc"] = it / np.maximum(1, sa + sb - it)
    f["num_conf"] = ((sa > 0) & (sb > 0) & (it == 0)) * 1.0
    f["num_a"], f["num_b"] = sa, sb
    ha, hb, e = _nz(A["addr_state"]), _nz(B["addr_state"]), _eq(A["addr_state"], B["addr_state"])
    f["st_a"], f["st_b"], f["st_eq"], f["st_conf"] = ha * 1.0, hb * 1.0, (ha & e) * 1.0, (ha & hb & ~e) * 1.0
    ha, hb, e = _nz(A["addr_street"]), _nz(B["addr_street"]), _eq(A["addr_street"], B["addr_street"])
    f["street_a"], f["street_b"] = ha * 1.0, hb * 1.0
    f["street_ratio"] = np.where(ha & hb, _cp(fuzz.ratio, *L["addr_street"]) / 100, 0.0)
    f["street_eq"] = (ha & e) * 1.0
    # alphabetic (non-street, non-number) address tokens: city / locality words
    alpha = ~dig
    ca = np.setdiff1d(T.keys("aa", alpha), T.keys("ra"), assume_unique=True)
    cb = np.setdiff1d(T.keys("ab", alpha), T.keys("rb"), assume_unique=True)
    sa, sb, it = T.size(ca), T.size(cb), T.inter(ca, cb)
    f["city_tok_ovl"] = np.where((sa > 0) & (sb > 0), it / np.maximum(1, np.minimum(sa, sb)), 0.0)
    # ---- phonetic keys of the name
    pa_, pb_ = L["name_ph"]
    f["ph_ratio"] = _cp(fuzz.ratio, pa_, pb_) / 100
    ka, kb = T.keys("pa"), T.keys("pb")
    sa, sb, it = T.size(ka), T.size(kb), T.inter(ka, kb)
    f["ph_jacc"] = it / np.maximum(1, sa + sb - it)
    f["ph_tsr"] = _cp(fuzz.token_set_ratio, pa_, pb_) / 100
    return np.column_stack([f[k] for k in FEATURE_NAMES]).astype(np.float32)


def _cols(tbl):
    """FIELDS columns as large_string; st_* compare the admin area: addr_state, or addr_region where
    no state was parsed (France has regions, not states; India / US never fill addr_region)."""
    cols = {k: _large(tbl[k]) for k in FIELDS if k in tbl.column_names}
    reg = cols.pop("addr_region", None)
    if reg is not None:
        st = cols["addr_state"]
        cols["addr_state"] = pc.if_else(pc.greater(pc.utf8_length(st), 0), st, reg)
    return cols


def compute_features(s1_tbl, s23_tbl, s1_idx, c_idx, workers=None, chunk=100_000, log=None):
    """s1_tbl, s23_tbl: pyarrow Tables with FIELDS columns. s1_idx, c_idx: int arrays.
    workers = number of chunks computed concurrently in threads (default 4; cpdist inside each
    chunk also uses all cores; numpy / pyarrow release the GIL). No worker processes."""
    n = len(s1_idx)
    s1_idx, c_idx = np.asarray(s1_idx), np.asarray(c_idx)
    cols1, cols23 = _cols(s1_tbl), _cols(s23_tbl)
    # phon_key only for the records the pairs use
    u1, u23 = uniq(s1_idx), uniq(c_idx)
    ph1 = phon_key_col(cols1["name_core"].take(pa.array(u1)))
    ph23 = phon_key_col(cols23["name_core"].take(pa.array(u23)))
    out = np.empty((n, len(FEATURE_NAMES)), dtype=np.float32)

    def job(a):
        b = min(a + chunk, n)
        ia, ib = pa.array(s1_idx[a:b]), pa.array(c_idx[a:b])
        A = {k: v.take(ia) for k, v in cols1.items()}
        B = {k: v.take(ib) for k, v in cols23.items()}
        A["name_ph"] = ph1.take(pa.array(np.searchsorted(u1, s1_idx[a:b])))
        B["name_ph"] = ph23.take(pa.array(np.searchsorted(u23, c_idx[a:b])))
        out[a:b] = chunk_features(A, B)
        return b

    with ThreadPoolExecutor(workers or 4) as ex:
        for i, b in enumerate(ex.map(job, range(0, n, chunk))):
            if log and (i + 1) % 50 == 0:
                log(f"      features {b}/{n}")
    return out


# ================================================================ appended feature groups
# Vocabularies are learned per split and country from UNLABELED records (prep sees the whole country's
# S1 and S2/S3 tables of that split); nothing uses the country itself as a feature.
from normalize import LEGAL_SUFFIX, HONORIFIC  # noqa: E402

GENERIC_APPENDED = {"center", "centre", "services", "service", "partners", "enterprises", "plus"}
DISTRACTOR_MIN_S23 = 100
# learned appended-word vocabulary (appended_vocab.py): name_full tokens much more frequent in S2/S3 than in S1
# R = 1.2: the largest R whose lists contain center/services/service/partners on train India AND US and the
# expected French appended words on test France (appended_vocab.py; work/appended_vocab_R1.2.log)
APPENDED_R, APPENDED_MIN_DF23, APPENDED_EPS = 1.2, 100, 1e-6
# French legal forms counted as legal-suffix-like difference tokens (feature level only, not LEGAL_SUFFIX)
FR_LEGAL = {"ei", "eirl", "cie", "sarl", "sas", "sasu", "eurl", "sci", "snc", "sa"}


ALIAS_KEYWORDS = {"dba", "aka", "fka", "formerly", "known", "nee", "née"}
_LEGAL3 = sorted(s for s in LEGAL_SUFFIX if len(s) >= 3)


def appended_ratios(names1, names23, R=None, min_df23=None):
    """Unsupervised per split + country: {token: ratio} for tokens with (df23 / n23) / (df1 / n1 + EPS) >= R,
    df23 >= MIN_DF23, not purely digits (document frequencies of name_full tokens; no labels)."""
    R = APPENDED_R if R is None else R
    min_df23 = APPENDED_MIN_DF23 if min_df23 is None else min_df23
    df1, df23 = _doc_freq(names1), _doc_freq(names23)
    n1, n23 = len(names1), len(names23)
    out = {}
    for w, c in df23.items():
        if c >= min_df23 and not w.isdigit():
            r = (c / n23) / (df1.get(w, 0) / n1 + APPENDED_EPS)
            if r >= R:
                out[w] = r
    return out


def appended_words(names1, names23, R=None):
    return set(appended_ratios(names1, names23, R))


def appended_exclusion(w, ctx):
    """Why a learned appended candidate is NOT a generic appended word (None = keep). Group B v3 filter."""
    if any(ch.isdigit() for ch in w):
        return "digit"
    if w in ctx["pw_words"] or any(w.endswith(e) for e in ctx["endings"]):
        return "pseudo-word"
    if w in ctx["distract"]:
        return "distractor"
    if w in HONORIFIC:
        return "honorific"
    if len(w) <= 2:
        return "short"
    if w in FR_LEGAL or max(JaroWinkler.normalized_similarity(w, s) for s in _LEGAL3) >= 0.9:
        return "legal"
    if w in ALIAS_KEYWORDS:
        return "alias keyword"
    return None
PW_MIN_WORDS, PW_MIN_SHARE, PW_S1_COMMON = 10, 0.8, 5
# Corpus-size fix (group Cr, group F v2): count thresholds become rates. A count threshold t, tuned on train, is
# applied as t * n / REF_N (n = records of that split + country, REF_N = mean train country size), i.e. the same
# share of the corpus: France test (1.43M S2/S3) needs 28 S2/S3 names for a distractor instead of 100.
REF_N1, REF_N23 = (883_188 + 1_323_633) / 2, (4_133_346 + 6_186_873) / 2


def _doc_freq(a):
    """Number of records containing each token of a string column -> dict token -> count."""
    par, vals = _split(a)
    enc = pc.dictionary_encode(vals)
    words = enc.dictionary.to_pylist()
    u = uniq(par * len(words) + np.asarray(enc.indices, dtype=np.int64))
    return dict(zip(words, np.bincount(u % len(words), minlength=len(words)).tolist()))


def _alias_prefix_words(names, alias_flag):
    """First word (letters only, lower case) of the raw names of alias records: the pseudo-words."""
    out = []
    for n in pc.filter(names, pa.array(np.asarray(alias_flag) == 1)).to_pylist():
        w = "".join(ch for ch in (n.split() or [""])[0].lower() if ch.isalpha())
        if len(w) >= 5:
            out.append(w)
    return out


def prep_vocab(t1, t23, log=print, rates=False):
    """Distractor tokens and pseudo-word endings, from unlabeled records of one split and country.
    rates=True (group Cr / F v2): every count threshold is scaled by the corpus size (see REF_N1 / REF_N23)."""
    df1, df23 = _doc_freq(t1["name_core"]), _doc_freq(t23["name_core"])
    k1 = len(t1["name_core"]) / REF_N1 if rates else 1.0
    k23 = len(t23["name_core"]) / REF_N23 if rates else 1.0
    distract = {w for w, c in df23.items() if c >= DISTRACTOR_MIN_S23 * k23 and df1.get(w, 0) == 0}
    pw = set(_alias_prefix_words(t23["business_name"], t23["name_alias_flag"]))
    s1_words = {w for w, c in df1.items() if c >= 1 and w.isalpha()}
    endings = set()
    for L in (3, 4, 5):
        cp, cs = {}, {}
        for w in pw:
            cp[w[-L:]] = cp.get(w[-L:], 0) + 1
        for w in s1_words:
            if len(w) > L:
                cs[w[-L:]] = cs.get(w[-L:], 0) + 1
        endings |= {e for e, c in cp.items() if c >= PW_MIN_WORDS * k23 and c / (c + cs.get(e, 0)) >= PW_MIN_SHARE}
    s1_common = {w for w, c in df1.items() if c >= max(1.0, PW_S1_COMMON * k1)}
    log(f"    vocab{' (rates: S1 x%.2f, S2/S3 x%.2f)' % (k1, k23) if rates else ''}: {len(distract)} distractor tokens, "
        f"{len(pw)} alias pseudo-words, {len(endings)} pseudo endings (e.g. {sorted(endings)[:12]})")
    ctx = dict(distract=distract, endings=endings, s1_common=s1_common, pw_words=pw, appended=set(), appended_ratio={},
               appended_dropped={})
    if "name_full" in t1:
        ratio = appended_ratios(t1["name_full"], t23["name_full"], min_df23=APPENDED_MIN_DF23 * k23)
        why = {w: appended_exclusion(w, ctx) for w in ratio}
        ctx["appended"] = {w for w, y in why.items() if y is None}
        ctx["appended_ratio"] = {w: ratio[w] for w in ctx["appended"]}
        ctx["appended_dropped"] = {w: y for w, y in why.items() if y is not None}
        log(f"    appended-word vocabulary (R={APPENDED_R}): {len(ratio)} candidates -> {len(ctx['appended'])} kept")
    return ctx


def _is_pseudo(w, ctx):
    return (len(w) >= 5 and w.isalpha() and w not in ctx["s1_common"]
            and (w in ctx["pw_words"] or any(w.endswith(e) for e in ctx["endings"])))


def _word_mask(T, fn):
    return np.array([fn(w) for w in T.words.to_pylist()], dtype=bool)


def group_c(A, B, ctx):
    n = len(A["name_core"])
    T = _Tokens({"aa": A["addr_full"], "ab": B["addr_full"], "na": A["name_core"], "nb": B["name_core"]}, n)
    f = {}
    ka, kb = T.keys("aa"), T.keys("ab")
    sa, sb, it = T.size(ka), T.size(kb), T.inter(ka, kb)
    f["a_in_b"] = np.where(sa > 0, it / np.maximum(sa, 1), 0.0)
    f["b_in_a"] = np.where(sb > 0, it / np.maximum(sb, 1), 0.0)
    ha, hb = A["addr_hnum_digits"], B["addr_hnum_digits"]
    both = _nz(ha) & _nz(hb)
    eq = _eq(ha, hb)
    la, lb = ha.to_pylist(), hb.to_pylist()
    f["hd_eq"] = (both & eq) * 1.0
    f["hd_contain"] = np.fromiter((bool(x) and bool(y) and x != y and (x in y or y in x) for x, y in zip(la, lb)),
                                  dtype=np.float64, count=n)
    f["hd_edit1"] = np.where(both & ~eq, _cp(Levenshtein.distance, la, lb) == 1, False) * 1.0
    pa1, pb1 = phon_key_col(A["name_core"]).to_pylist(), phon_key_col(B["name_core"]).to_pylist()
    r1 = _cp(fuzz.ratio, pa1, pb1)
    r2 = _cp(fuzz.ratio, A["name_ph2"].to_pylist(), B["name_ph2"].to_pylist())
    f["ph_max"] = np.maximum(r1, r2) / 100
    f["alias_a"], f["alias_b"] = np.asarray(A["name_alias_flag"]) * 1.0, np.asarray(B["name_alias_flag"]) * 1.0
    f["dom_a"], f["dom_b"] = np.asarray(A["name_had_domain"]) * 1.0, np.asarray(B["name_had_domain"]) * 1.0
    dmask = _word_mask(T, lambda w: w in ctx["distract"])
    f["dist_b"] = (T.size(T.keys("nb", dmask)) > 0) * 1.0
    pmask = _word_mask(T, lambda w: _is_pseudo(w, ctx))
    for side in ("a", "b"):
        nt = T.ntok("n" + side)
        npw = T.size(T.keys("n" + side, pmask))
        f[f"pw_{side}"] = ((nt > 0) & (npw >= T.size(T.keys("n" + side)))) * 1.0
    return f


def group_b(A, B, ctx):
    n = len(A["name_core"])
    T = _Tokens({"na": A["name_core"], "nb": B["name_core"], "aa": A["addr_full"], "ab": B["addr_full"]}, n)
    words = T.words.to_pylist()
    dig = T.digit()
    jw = process.cdist(words, _LEGAL3, scorer=JaroWinkler.normalized_similarity, dtype=np.float32, workers=-1)
    if ctx.get("b_version", GROUPS["B"]["version"]) == 1:
        # version 1 (models v2): hand-written India/US appended list, precedence gen > leg > pw > oth
        gen = np.array([w in GENERIC_APPENDED for w in words], dtype=bool)
        leg = (jw.max(axis=1) >= 0.9) & ~dig & ~gen
        pw = np.array([_is_pseudo(w, ctx) for w in words], dtype=bool) & ~gen & ~leg
    else:
        # version 3: num > leg > pw > distractor (counted in oth) > gen (learned appended words) > oth
        fr_leg = np.array([w in FR_LEGAL for w in words], dtype=bool)
        leg = (fr_leg | (jw.max(axis=1) >= 0.9)) & ~dig
        pw = np.array([_is_pseudo(w, ctx) for w in words], dtype=bool) & ~dig & ~leg
        dist = np.array([w in ctx["distract"] for w in words], dtype=bool) & ~dig & ~leg & ~pw
        gen = np.array([w in ctx["appended"] for w in words], dtype=bool) & ~dig & ~leg & ~pw & ~dist
    oth = ~(dig | gen | leg | pw)
    f = {}
    ka, kb = T.keys("na"), T.keys("nb")
    da, db = np.setdiff1d(ka, kb, assume_unique=True), np.setdiff1d(kb, ka, assume_unique=True)
    for name, m in (("gen", gen), ("num", dig), ("leg", leg), ("pw", pw), ("oth", oth)):
        for side, d in (("a", da), ("b", db)):
            f[f"nd_{name}_{side}"] = T.size(d[m[d % T.V]])
    ka, kb = T.keys("aa"), T.keys("ab")
    da, db = np.setdiff1d(ka, kb, assume_unique=True), np.setdiff1d(kb, ka, assume_unique=True)
    for side, d in (("a", da), ("b", db)):
        f[f"ad_num_{side}"] = T.size(d[dig[d % T.V]])
        f[f"ad_word_{side}"] = T.size(d[~dig[d % T.V]])
    return f


GROUPS["C"] = dict(
    names=["a_in_b", "b_in_a", "hd_eq", "hd_contain", "hd_edit1", "ph_max", "alias_a", "alias_b", "dom_a", "dom_b",
           "dist_b", "pw_a", "pw_b"],
    fields=["name_core", "name_ph2", "addr_full", "addr_hnum_digits", "name_alias_flag", "name_had_domain", "business_name"],
    fn=group_c, prep=prep_vocab)
# group Cr = group C with the corpus-size fix (rate thresholds); same column names, own sidecar (.Cr.parquet), so C
# (models v2-v8, dec.py) stays as it is. Use --groups Cr,B,... instead of C,B,...
GROUPS["Cr"] = dict(GROUPS["C"], prep=lambda t1, t23, log=print: prep_vocab(t1, t23, log, rates=True), version=1)
GROUPS["B"] = dict(
    names=[f"nd_{t}_{s}" for t in ("gen", "num", "leg", "pw", "oth") for s in ("a", "b")]
    + ["ad_num_a", "ad_num_b", "ad_word_a", "ad_word_b"],
    fields=["name_core", "name_full", "addr_full", "name_alias_flag", "business_name"],
    fn=group_b, prep=prep_vocab, version=1)  # default = v1 (models v2); v3b logic via --version 3
# B versions: 1 = hand-written India/US appended list (models v2); 2 = raw learned list (v3, rejected);
# 3 = learned list minus digits / pseudo-words / distractors / honorifics / short / legal / alias keywords, with
#     precedence num > leg > pw > distractor (oth) > gen > oth (v3b)


# ================================================================ group F: explainability + uniqueness
# a. candidate name tokens aligned one-to-one to S1 tokens (exact, then typo-tolerant: Levenshtein <= 2 (<= 1 for
#    tokens under 5 chars) or JW >= 0.9 after the lookalike map); unaligned candidate tokens labelled, unaligned S1
#    tokens counted as dropped. b. address tokens aligned the same way, house-number relation as a code.
# c. uniqueness of the candidate name (same-name counts in S1 and S2/S3 of the split + country), IDF-weighted overlap.
F_LOOK = str.maketrans({"5": "s", "0": "o", "1": "l"})
F_LABELS = ["leg", "hon", "gen", "pw", "alias", "dig", "unexp"]
HN_REL = {"equal": 0, "contains": 1, "edit1": 2, "leading_zero": 3, "extra_number": 4, "different": 5, "missing": 6}
_F_CTX = {}


def _f_init(ctx):
    _F_CTX.clear()
    _F_CTX.update(ctx)


def _typo_ok(t, u):
    if min(len(t), len(u)) < 3:
        return False
    variants = {t, t.translate(F_LOOK), t.translate(F_LOOK).replace("l", "i")}
    lim = 2 if min(len(t), len(u)) >= 5 else 1
    return any(Levenshtein.distance(v, u) <= lim or JaroWinkler.normalized_similarity(v, u) >= 0.9 for v in variants)


def _align(A, B):
    """one-to-one alignment of token lists -> (n_exact, n_typo, unaligned B tokens, unaligned A tokens)."""
    free = list(A)
    rest, n_ex = [], 0
    for t in B:
        if t in free:
            free.remove(t)
            n_ex += 1
        else:
            rest.append(t)
    unal, n_ty = [], 0
    for t in rest:
        j = next((i for i, u in enumerate(free) if _typo_ok(t, u)), -1)
        if j >= 0:
            free.pop(j)
            n_ty += 1
        else:
            unal.append(t)
    return n_ex, n_ty, unal, free


def _label(t):
    if any(ch.isdigit() for ch in t):
        return "dig"
    if t in LEGAL_SUFFIX or t in FR_LEGAL or (len(t) >= 3 and max(JaroWinkler.normalized_similarity(t, s) for s in _LEGAL3) >= 0.9):
        return "leg"
    if t in HONORIFIC:
        return "hon"
    if t in GENERIC_APPENDED:
        return "gen"
    if t in ALIAS_KEYWORDS:
        return "alias"
    if _is_pseudo(t, _F_CTX):
        return "pw"
    return "unexp"


def _hn_rel(ha, hb, nums_a, nums_b, raw_b):
    if not ha or not hb:
        return HN_REL["missing"]
    if ha == hb:
        extra = set(nums_b.split()) - set(nums_a.split())
        if extra:
            return HN_REL["extra_number"]
        if any(tok.lstrip("#(").startswith("0") and tok.strip("#()").lstrip("0") == ha for tok in raw_b.split()):
            return HN_REL["leading_zero"]
        return HN_REL["equal"]
    if ha in hb or hb in ha:
        return HN_REL["contains"]
    if len(ha) == len(hb) and Levenshtein.distance(ha, hb) == 1:
        return HN_REL["edit1"]
    return HN_REL["different"]


def _f_chunk(args):
    na, nb, aa, ab, ha, hb, ma, mb, rb = args
    n = len(na)
    out = np.zeros((n, 11 + 4 + 1), dtype=np.float32)
    unexp, dropped = [], []
    for i in range(n):
        ex, ty, un, fr = _align(na[i].split(), nb[i].split())
        labs = [_label(t) for t in un]
        out[i, 0], out[i, 1] = ex, ty
        for j, L in enumerate(F_LABELS):
            out[i, 2 + j] = labs.count(L)
        out[i, 9] = len(fr)
        unexp.append(" ".join(t for t, L in zip(un, labs) if L == "unexp"))
        dropped.append(" ".join(fr))
        aex, aty, aun, afr = _align(aa[i].split(), ab[i].split())
        out[i, 11], out[i, 12] = aex, aty
        out[i, 13] = sum(1 for t in aun if not any(ch.isdigit() for ch in t))
        out[i, 14] = len(afr)
        out[i, 15] = _hn_rel(ha[i], hb[i], ma[i], mb[i], rb[i])
    return out, unexp, dropped


def prep_f(t1, t23, log=print):
    """v1: raw counts and idf = log(n23 / df). v2 (corpus-size fix): rate vocabulary thresholds, same-name counts as
    shares of the split + country (fu_s1_same / n1, fu_s23_same / n23), idf / log(n23) (1 = unseen token)."""
    v2 = GROUPS["F"]["version"] >= 2
    ctx = prep_vocab(t1, t23, log, rates=v2)
    n1, n23 = len(t1["name_core"]), len(t23["name_core"])
    df23 = _doc_freq(t23["name_core"])
    z = float(np.log(n23)) if v2 else 1.0
    ctx["idf"] = {w: float(np.log(n23 / c)) / z for w, c in df23.items()}
    ctx["idf_max"] = float(np.log(n23)) / z
    c1 = pd.Series(np.asarray(t1["name_core"], dtype=object)).value_counts()
    c23 = pd.Series(np.asarray(t23["name_core"], dtype=object)).value_counts()
    if v2:
        c1, c23 = c1 / n1, c23 / n23
    ctx["cnt1"], ctx["cnt23"] = c1, c23
    ctx["_pool"] = Pool(max(1, (os.cpu_count() or 4) - 2), initializer=_f_init,
                        initargs=({k: ctx[k] for k in ("pw_words", "endings", "s1_common")},))
    log(f"    group F: idf over {len(ctx['idf'])} name tokens; {len(c1)} distinct S1 names, {len(c23)} distinct S2/S3 names")
    return ctx


def _max_idf(strings, idf, default):
    return np.array([max((idf.get(t, default) for t in s.split()), default=0.0) for s in strings], dtype=np.float32)


def group_f(A, B, ctx):
    n = len(A["name_core"])
    cols = [A["name_core"], B["name_core"], A["addr_full"], B["addr_full"], A["addr_hnum_digits"],
            B["addr_hnum_digits"], A["addr_nums"], B["addr_nums"], B["business_address"]]
    L = [c.to_pylist() for c in cols]
    step = 20_000
    jobs = [tuple(x[a:a + step] for x in L) for a in range(0, n, step)]
    parts = ctx["_pool"].map(_f_chunk, jobs)
    M = np.vstack([p[0] for p in parts])
    unexp = [s for p in parts for s in p[1]]
    dropped = [s for p in parts for s in p[2]]
    names = ["fn_exact", "fn_typo"] + [f"fn_{L_}" for L_ in F_LABELS] + ["fn_dropped"]
    f = {k: M[:, j] for j, k in enumerate(names)}
    f["fn_unexp_maxidf"] = _max_idf(unexp, ctx["idf"], ctx["idf_max"])
    f["fn_dropped_maxidf"] = _max_idf(dropped, ctx["idf"], ctx["idf_max"])
    f["fa_exact"], f["fa_typo"], f["fa_unexp"], f["fa_dropped"], f["fa_hn_rel"] = (M[:, j] for j in range(11, 16))
    nb = pd.Series(L[1], dtype=object)
    f["fu_s1_same"] = nb.map(ctx["cnt1"]).fillna(0).to_numpy(np.float32)
    f["fu_s23_same"] = nb.map(ctx["cnt23"]).fillna(0).to_numpy(np.float32)
    T = _Tokens({"na": A["name_core"], "nb": B["name_core"]}, n)
    w = np.array([ctx["idf"].get(t, ctx["idf_max"]) for t in T.words.to_pylist()], dtype=np.float64)
    ka, kb = T.keys("na"), T.keys("nb")
    wsum = lambda k: np.bincount(k // T.V, weights=w[k % T.V], minlength=n)
    it = np.intersect1d(ka, kb, assume_unique=True)
    wa, wb, wi = wsum(ka), wsum(kb), wsum(it)
    f["fu_wjacc"] = np.where(wa + wb - wi > 0, wi / np.maximum(wa + wb - wi, 1e-9), 0.0)
    f["fu_wcont_ab"] = np.where(wa > 0, wi / np.maximum(wa, 1e-9), 0.0)
    f["fu_wcont_ba"] = np.where(wb > 0, wi / np.maximum(wb, 1e-9), 0.0)
    f["fu_empty_exact"] = (~_nz(B["addr_full"]) & _eq(A["name_core"], B["name_core"]) & _nz(A["name_core"])) * 1.0
    return f


F_NAMES = (["fn_exact", "fn_typo"] + [f"fn_{L_}" for L_ in F_LABELS] + ["fn_dropped", "fn_unexp_maxidf",
           "fn_dropped_maxidf", "fa_exact", "fa_typo", "fa_unexp", "fa_dropped", "fa_hn_rel", "fu_s1_same",
           "fu_s23_same", "fu_wjacc", "fu_wcont_ab", "fu_wcont_ba", "fu_empty_exact"])
GROUPS["F"] = dict(names=F_NAMES,
                   fields=["name_core", "addr_full", "addr_hnum_digits", "addr_nums", "business_address",
                           "name_alias_flag", "business_name"],
                   fn=group_f, prep=prep_f, version=2)  # v1: raw counts (rejected); v2: rates


# ================================================================ group CE: cross-encoder scores (Kaggle GPU run)
# kaggle_ce/ce_train_score.py writes ce_<tag>_train_oof.parquet (out-of-fold, fold halves {0,1} / {2,3}) and
# ce_<tag>_test.parquet (mean of both models), keyed by (s1_id, cand_id). Download them to work/kaggle_ce/out/.
# The scored pairs are the v7 kept set (th:0.01:12), so the per-S1 / per-candidate aggregates are over that set:
#   ce_rank    : rank of ce_score among the S1's scored candidates (1 = best)
#   ce_gap     : the S1's max ce_score - ce_score
#   ce_rev_gap : the candidate's max ce_score over its scored S1s - ce_score (train: sampled S1 only)
# Pairs without a score (not in the exported kept set) get NaN and has_ce = 0.
CE_TAG = os.environ.get("CE_TAG", "e5s")
CE_COLS = ["ce_score", "ce_rank", "ce_gap", "ce_rev_gap"]
_CE_CACHE = {}


def _id_num(ids):
    """'S1-123' -> 123, 'S2-5' -> 5, 'S3-5' -> 2**30 + 5 (one int64 per record id). ids: list or pyarrow array."""
    import pyarrow.compute as pc
    a = ids if isinstance(ids, (pa.Array, pa.ChunkedArray)) else pa.array(ids, pa.large_string())
    num = pc.cast(pc.utf8_slice_codeunits(a, 3), pa.int64()).to_numpy(zero_copy_only=False)
    s3 = pc.starts_with(a, "S3").to_numpy(zero_copy_only=False)
    return num + (s3.astype(np.int64) << 30)


def _pair_key(s1_ids, cand_ids):
    return (_id_num(s1_ids) << 32) | _id_num(cand_ids)


def prep_ce(t1, t23, log=print, split="train", tag=None, cols=None, has="has_ce"):
    from paths import WORK_DIR
    tag, cols = tag or CE_TAG, cols or CE_COLS
    f = f"{WORK_DIR}/kaggle_ce/out/ce_{tag}_{'train_oof' if split == 'train' else 'test'}.parquet"
    if (f, tuple(cols)) in _CE_CACHE:  # one load per process (append_features calls prep once per country / file)
        return _CE_CACHE[(f, tuple(cols))]
    import pyarrow.parquet as pq
    if "+" in tag:  # e.g. "e5s+lite": first file wins where both scored a pair (CEL: e5s, then CE-lite for new pairs)
        ts = [pq.read_table(f"{WORK_DIR}/kaggle_ce/out/ce_{x}_{'train_oof' if split == 'train' else 'test'}.parquet",
                            columns=["s1_id", "cand_id", "score"]) for x in tag.split("+")]
        d = pd.concat([x.to_pandas() for x in ts], ignore_index=True).drop_duplicates(["s1_id", "cand_id"], keep="first")
        t = pa.Table.from_pandas(d, preserve_index=False)
        del ts, d
    else:
        t = pq.read_table(f, columns=["s1_id", "cand_id", "score"])
    a, b = _id_num(t["s1_id"]), _id_num(t["cand_id"])
    d = pd.DataFrame({"a": a, "b": b, "ce_score": t["score"].to_numpy().astype(np.float32)})
    del t
    d["ce_rank"] = d.groupby("a").ce_score.rank(ascending=False, method="min").astype(np.float32)
    d["ce_gap"] = (d.groupby("a").ce_score.transform("max") - d.ce_score).astype(np.float32)
    d["ce_rev_gap"] = (d.groupby("b").ce_score.transform("max") - d.ce_score).astype(np.float32)
    key = (d.a.values << 32) | d.b.values
    order = np.argsort(key)
    log(f"    CE scores {f}: {len(d)} pairs, {int(np.isfinite(d.ce_score.values).sum())} scored")
    ctx = dict(key=key[order], cols=list(cols), has=has, **{c2: d[c].values[order] for c, c2 in zip(CE_COLS, cols)})
    _CE_CACHE[(f, tuple(cols))] = ctx
    return ctx


def group_ce(A, B, ctx):
    key = _pair_key(A["entity_id"], B["entity_id"])
    pos = np.minimum(np.searchsorted(ctx["key"], key), len(ctx["key"]) - 1)
    hit = ctx["key"][pos] == key
    cols = ctx.get("cols", CE_COLS)
    out = {c: np.where(hit, ctx[c][pos], np.nan).astype(np.float32) for c in cols}
    out[ctx.get("has", "has_ce")] = np.isfinite(out[cols[0]]).astype(np.float32)
    return out


GROUPS["CE"] = dict(names=CE_COLS + ["has_ce"], fields=["entity_id"], fn=group_ce, prep=prep_ce, version=2)
# CE2: the second cross-encoder (paraphrase-multilingual-MiniLM-L12-v2, kernel amazon-ml-ce-mml, files ce_mml_*),
# same columns with prefix ce2_
CE2_COLS = ["ce2_score", "ce2_rank", "ce2_gap", "ce2_rev_gap"]
# CEL: CE columns from e5s scores plus the CE-lite scores (kernel amazon-ml-ce-lite) of the dense-new pairs
GROUPS["CEL"] = dict(names=CE_COLS + ["has_ce"], fields=["entity_id"], fn=group_ce, version=1,
                     prep=lambda t1, t23, log=print, split="train": prep_ce(t1, t23, log, split, "e5s+lite"))
GROUPS["CE2"] = dict(names=CE2_COLS + ["has_ce2"], fields=["entity_id"], fn=group_ce, version=1,
                     prep=lambda t1, t23, log=print, split="train": prep_ce(t1, t23, log, split, "mml", CE2_COLS, "has_ce2"))


# ================================================================ group DENSE: bi-encoder similarity (Kaggle dense run)
# kaggle_ce/dense_retrieve.py (multilingual-e5-small, query/passage, mean pooling) -> work/dense/out/:
#   dense_cos_existing_<split>.parquet : cosine of every kept pair; dense_pairs_<split>.parquet : dense top-k pairs
# dense_rank_fwd: rank of the candidate in the S1's dense top-10 (11 = not in it); dense_rank_rev: rank of the S1 in
# the candidate's top-3 over all S1 of the country (4 = not in it). Pairs without a cosine get NaN.
DENSE_COLS = ["dense_cos", "dense_rank_fwd", "dense_rank_rev"]
_DENSE_CACHE = {}


def prep_dense(t1, t23, log=print, split="train"):
    import pyarrow.parquet as pq
    from paths import WORK_DIR
    if split in _DENSE_CACHE:
        return _DENSE_CACHE[split]
    d = f"{WORK_DIR}/dense/out"
    e = pq.read_table(f"{d}/dense_cos_existing_{split}.parquet")
    ek = _pair_key(e["s1_id"], e["cand_id"])
    ecos = e["dense_cos"].to_numpy().astype(np.float32)
    del e
    p = pq.read_table(f"{d}/dense_pairs_{split}.parquet")
    pk = _pair_key(p["s1_id"], p["cand_id"])
    pf, pr, pc_ = p["rank_fwd"].to_numpy(), p["rank_rev"].to_numpy(), p["dense_cos"].to_numpy().astype(np.float32)
    del p
    key = np.concatenate([ek, pk])
    cos = np.concatenate([ecos, pc_])
    rf = np.concatenate([np.zeros(len(ek), np.int8), pf])
    rr = np.concatenate([np.zeros(len(ek), np.int8), pr])
    df = pd.DataFrame({"key": key, "cos": cos, "rf": rf, "rr": rr})
    df = df.groupby("key", sort=True).agg(cos=("cos", "max"), rf=("rf", "max"), rr=("rr", "max"))
    ctx = dict(key=df.index.values, dense_cos=df.cos.values.astype(np.float32),
               dense_rank_fwd=np.where(df.rf.values > 0, df.rf.values, 11).astype(np.float32),
               dense_rank_rev=np.where(df.rr.values > 0, df.rr.values, 4).astype(np.float32))
    log(f"    DENSE {split}: {len(ek)} kept-pair cosines ({int(np.isfinite(ecos).sum())} finite), {len(pk)} dense pairs")
    _DENSE_CACHE[split] = ctx
    return ctx


def group_dense(A, B, ctx):
    key = _pair_key(A["entity_id"], B["entity_id"])
    pos = np.minimum(np.searchsorted(ctx["key"], key), len(ctx["key"]) - 1)
    hit = ctx["key"][pos] == key
    out = {c: np.where(hit, ctx[c][pos], np.nan).astype(np.float32) for c in DENSE_COLS}
    for c, k in (("dense_rank_fwd", 11), ("dense_rank_rev", 4)):
        out[c] = np.where(np.isnan(out[c]) & np.isfinite(out["dense_cos"]), k, out[c]).astype(np.float32)
    return out


GROUPS["DENSE"] = dict(names=DENSE_COLS, fields=["entity_id"], fn=group_dense, prep=prep_dense, version=1)


# group DI: dense columns written INTO the dense-augmented candidate caches by build_dense.py (no sidecar): they are
# pruner features (train.py --prune-dense) and model features. train.py reads them from the pairs file, predict.py
# from the candidate file (test_cands_<country>_d.parquet).
DENSE_INFILE = ["dense_cos", "dense_rank_fwd", "dense_rank_rev", "is_dense_new", "cand_nonlatin", "en40_rank"]
GROUPS["DI"] = dict(names=DENSE_INFILE, fields=[], fn=None, infile=True, version=1)


# CE3: third cross-encoder family (xlm-roberta-base, kernel amazon-ml-ce-xlmr, files ce_xlmr_*) scored only on the
# uncertain pairs (v9 calibrated p in [0.02, 0.98]); ce3_rank is the rank among the S1's scored band pairs.
# Pairs outside the band: NaN, has_ce3 = 0 (train and test alike).
CE3_COLS = ["ce3_score", "ce3_rank", "ce3_gap", "ce3_rev_gap"]
GROUPS["CE3"] = dict(names=["ce3_score", "ce3_rank", "has_ce3"], fields=["entity_id"], fn=group_ce, version=1,
                     prep=lambda t1, t23, log=print, split="train": prep_ce(t1, t23, log, split, "xlmr", CE3_COLS, "has_ce3"))
