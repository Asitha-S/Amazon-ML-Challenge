"""Pairwise features for (S1 record, candidate record) pairs, vectorised over whole columns.

String similarities run as rapidfuzz.process.cpdist over the paired columns (C++, all cores).
Token-set features: the tokens of every column of a chunk share one pyarrow dictionary, a token
set becomes sorted int64 keys (pair * V + token), and sizes / intersections are numpy bincounts.
Same FEATURE_NAMES, order and values as the previous per-pair Python version (bench_features.py
checks equality within 1e-6 on real candidate pairs). Threads only, no worker processes:
chunks of 100k pairs run 4 at a time.
"""
from concurrent.futures import ThreadPoolExecutor

import numpy as np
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
