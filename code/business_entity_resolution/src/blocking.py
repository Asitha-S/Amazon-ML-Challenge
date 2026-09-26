"""Candidate generation, run per country, in the REVERSE direction: every S1 record of the
country is indexed, and every S2/S3 record queries its top-R S1 records. Since each S2/S3
record matches at most one S1, "which S1 does this record belong to" is the natural question;
the pairs are then inverted into per-S1 candidate lists.

Blockers (each yields (s1_idx, c_idx) pairs):
  rev_full / rev_name / rev_addr : word TF-IDF top-R over the S1 index
      full : normalised name + squashed name + ~phon_key + ~~phon_key2 + address
      name : the same name parts plus name_sq_full, without the address
      addr : normalised address
  hnum   : exact key addr_hnum_digits + admin area
  phcity : exact key first phon_key token of the name + admin area + first city-like address token
  stname : name TF-IDF top-R restricted to S1 records of the query's admin area
  (admin area = addr_state, or addr_region where no state was parsed: French regions)
  fwd_*  : the previous direction: each S1 queries its top-K S2/S3 (same three vectorizers)
Exact-key blockers skip keys shared by more than KEY_CAP records (S1 + S2/S3 of the country).
CONFIG is the production mix of blockers and cut-offs (hnum, phcity, rev_name, fwd_name failed the
marginal-recall rule and are off; the code stays for evaluation).

TF-IDF is computed with pyarrow/numpy instead of sklearn (same definition: vocabulary and idf
fitted on the S2/S3 records, max_df, smooth idf, sublinear tf, l2 rows; checked equal with
bench_blocking.py --check). Every union pair then gets its exact cosine under the three
vectorizers (sc_*), its rank among the S1 entity's candidates (rk_*), and the candidate's best
and second-best S1 cosine (rev1_*, rev2_*), taken from its own reverse top-R query.
"""
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import scipy.sparse as sp
from sparse_dot_topn import sp_matmul_topn

from normalize import phon_token, STREET_TYPES, UNIT_WORDS, DIRECTIONALS, FR_STOP

KINDS = ("full", "name", "addr")
TEXT_PARTS = {
    # name_sq_full is left out of "full": there it cost 1.6 pts recall (v4 ablation)
    "full": ("name_core", "name_sq", "name_ph", "name_ph2t", "addr_full"),
    "name": ("name_core", "name_sq", "name_sq_full", "name_ph", "name_ph2t"),
    "addr": ("addr_full",),
}
# production configuration {blocker: cut-off}, chosen on India + US train samples with
# block_eval.py / block_select.py (recall >= 0.975 at <= 50 cands/S1 in both countries, every blocker
# >= 0.3% recall per 5 cands/S1 it adds; see CLAUDE.md)
CONFIG = {"rev_full": 3, "rev_addr": 1, "stname": 1, "fwd_full": 30, "fwd_addr": 5}
REV_FEAT_KINDS, REV_FEAT_R = ("full", "name"), 2  # reverse top-2 cosines are model features (rev1_*, rev2_*)
# default settings of the evaluation tables: reverse top-R, previous forward blocker (full30 + name10 + addr10)
REV_R = 5
FWD_K = {"full": 30, "name": 10, "addr": 10}
MAX_DF = 0.005
THRESH = 0.05
N_THREADS = -1
Q_CHUNK = 200_000
KEY_CAP = 200
# city-like address token: alphabetic, frequent in S1 and concentrated in one state
CITY_MIN_S1 = 30
CITY_MIN_STATE_SHARE = 0.5
CITY_STOP = set(STREET_TYPES) | set(UNIT_WORDS) | set(DIRECTIONALS.values()) | set(FR_STOP)
BLOCKER_COLS = ["name_core", "name_sq", "name_sq_full", "name_ph2", "addr_full", "addr_state", "addr_region",
                "addr_hnum_digits"]


# ---------------------------------------------------------------- loading
def load_country(split, country, cols):
    """S1 and S2/S3 dataframes of one country with the given columns. Reads row group by row
    group (a filtered read_parquet materialises every country first: ~3x the peak RAM)."""
    from paths import WORK_DIR
    out = []
    for name in ("s1", "s23"):
        f = pq.ParquetFile(f"{WORK_DIR}/{split}_{name}.parquet")
        parts = []
        for i in range(f.num_row_groups):
            rg = f.read_row_group(i, columns=list(cols) + ["country"])
            parts.append(rg.filter(pc.equal(rg["country"], country)).drop_columns(["country"]))
            del rg
            pa.default_memory_pool().release_unused()
        t = pa.concat_tables(parts).combine_chunks()
        del parts
        out.append(t.to_pandas())
        del t
        pa.default_memory_pool().release_unused()
    return out[0], out[1]


# ---------------------------------------------------------------- arrow helpers
def uniq(a, return_counts=False):
    """np.unique by sort + dedupe (numpy 2.5's hash-based np.unique is ~40x slower on int64 keys)."""
    a = np.sort(a)
    m = np.empty(len(a), dtype=bool)
    if len(a):
        m[0] = True
        np.not_equal(a[1:], a[:-1], out=m[1:])
    if return_counts:
        return a[m], np.diff(np.r_[np.flatnonzero(m), len(a)])
    return a[m]


def run_starts(a):
    """a non-decreasing -> (distinct values, index of their first occurrence)."""
    m = np.empty(len(a), dtype=bool)
    if len(a):
        m[0] = True
        np.not_equal(a[1:], a[:-1], out=m[1:])
    return a[m], np.flatnonzero(m)


def _LS(x):
    return pa.scalar(x, pa.large_string())


def _arr(df, col):
    a = df[col] if isinstance(df, pa.Table) else pa.array(df[col])
    if isinstance(a, pa.ChunkedArray):
        a = a.combine_chunks()
    return pc.fill_null(a.cast(pa.large_string()), "")


def _split(a):
    """-> (parent row per token, token values); empty tokens dropped."""
    lists = pc.utf8_split_whitespace(a)
    vals = pc.list_flatten(lists)
    par = pc.list_parent_indices(lists)
    keep = pc.greater(pc.utf8_length(vals), 0)
    return np.asarray(par.filter(keep), dtype=np.int32), vals.filter(keep)


def _map_tokens(a, fn):
    """Apply fn to every whitespace token of every string (fn evaluated once per unique token);
    returns the re-joined strings."""
    lists = pc.utf8_split_whitespace(a)
    enc = pc.dictionary_encode(pc.list_flatten(lists))
    mapped = pa.array([fn(u) if u else "" for u in enc.dictionary.to_pylist()], type=pa.large_string())
    vals = mapped.take(enc.indices)
    rebuilt = type(lists).from_arrays(lists.offsets, vals)
    return pc.binary_join(rebuilt, _LS(" "))


def _set_col(df, col, arr):
    df[col] = pd.arrays.ArrowExtensionArray(arr)


def add_phonetic(df):
    """Phonetic-key tokens (prefixed with '~' / '~~' so they never collide with real words):
    name_ph = '~' + phon_key(name_core) tokens, name_ph2t = '~~' + name_ph2 tokens."""
    if "name_ph" not in df.columns:
        _set_col(df, "name_ph", _map_tokens(_arr(df, "name_core"),
                                            lambda u: " ".join("~" + p for p in phon_token(u).split())))
    if "name_ph2t" not in df.columns:
        src = _arr(df, "name_ph2") if "name_ph2" in df.columns else pa.array([""] * len(df), pa.large_string())
        _set_col(df, "name_ph2t", _map_tokens(src, lambda u: "~~" + u))
    return df


# ---------------------------------------------------------------- TF-IDF
def _doc_tokens(df, kind):
    """-> per text part: (parent row per token, dictionary-encoded tokens); each part's strings
    are dropped as soon as they are encoded."""
    out = []
    for col in TEXT_PARTS[kind]:
        p, v = _split(_arr(df, col))
        out.append((p, pc.dictionary_encode(v)))
        del v
    return out


def _csr(doc, tok, cnt, idf, n_rows, n_cols):
    """doc-sorted (doc, tok, count) triples -> l2-normalised sublinear tf-idf CSR (float32)."""
    data = (1.0 + np.log(cnt)) * idf[tok]
    norm = np.sqrt(np.bincount(doc, weights=data * data, minlength=n_rows))
    data /= np.where(norm > 0, norm, 1.0)[doc]
    indptr = np.zeros(n_rows + 1, dtype=np.int64)
    np.cumsum(np.bincount(doc, minlength=n_rows), out=indptr[1:])
    return sp.csr_matrix((data.astype(np.float32), tok.astype(np.int32), indptr), shape=(n_rows, n_cols))


def _count(key, V0):
    """Sorts key (= row * V0 + token) in place -> unique (row, token) and their counts."""
    key.sort()
    first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    cnt = np.diff(np.r_[first, len(key)])
    u = key[first]
    return (u // V0).astype(np.int32), (u % V0).astype(np.int32), cnt


def tfidf(s1, s23, kind, max_df=MAX_DF):
    """Vocabulary and idf fitted on s23 (as sklearn TfidfVectorizer(token_pattern=r'\\S+',
    lowercase=False, sublinear_tf=True, max_df=max_df, norm='l2')); returns X1, X23, vocab size."""
    parts23, parts1 = _doc_tokens(s23, kind), _doc_tokens(s1, kind)
    n23, n1 = len(s23), len(s1)
    # one shared dictionary over all parts (S2/S3 parts first), no concatenated copy of the tokens
    enc = pa.chunked_array([v for _, v in parts23 + parts1]).unify_dictionaries()
    V0 = len(enc.chunks[0].dictionary)
    pars = [p for p, _ in parts23 + parts1]
    del parts23, parts1

    def keys(parts):  # row * V0 + token, written part by part into one array
        out = np.empty(sum(len(pars[i]) for i in parts), dtype=np.int64)
        o = 0
        for i in parts:
            seg = out[o:o + len(pars[i])]
            np.multiply(pars[i], V0, out=seg, dtype=np.int64)
            seg += np.asarray(enc.chunks[i].indices)
            o += len(pars[i])
            pars[i] = None
        return out

    k = len(TEXT_PARTS[kind])
    key23 = keys(range(k))
    key1 = keys(range(k, 2 * k))
    del enc, pars
    pa.default_memory_pool().release_unused()
    d23, t23, k23 = _count(key23, V0)
    del key23
    df = np.bincount(t23, minlength=V0)
    valid = (df >= 1) & (df <= max_df * n23)
    new_id = np.full(V0, -1, dtype=np.int32)
    V = int(valid.sum())
    new_id[valid] = np.arange(V, dtype=np.int32)
    idf = np.log((1.0 + n23) / (1.0 + df[valid])) + 1.0
    m = valid[t23]
    X23 = _csr(d23[m], new_id[t23[m]], k23[m], idf, n23, V)
    del d23, t23, k23, m
    d1, t1, k1 = _count(key1, V0)
    m = valid[t1]
    X1 = _csr(d1[m], new_id[t1[m]], k1[m], idf, n1, V)
    del d1, t1, k1, m
    pa.default_memory_pool().release_unused()
    return X1, X23, V


def build_matrices(s1, s23, log=print, max_df=MAX_DF):
    """-> {kind: (X1, X23)} for all S1 / S2S3 rows of the country, plus timings."""
    t0 = time.time()
    add_phonetic(s1)
    add_phonetic(s23)
    times = {"phonetic": time.time() - t0}
    log(f"    phonetic keys {times['phonetic']:.0f}s")
    mats = {}
    for kind in KINDS:
        t = time.time()
        X1, X23, V = tfidf(s1, s23, kind, max_df)
        times[f"tfidf_{kind}"] = time.time() - t
        log(f"    [{kind}] vocab={V} nnz1={X1.nnz} nnz23={X23.nnz} tfidf {times[f'tfidf_{kind}']:.0f}s")
        mats[kind] = (X1, X23)
    return mats, times


# ---------------------------------------------------------------- blockers
def _topn_rows(Q, BT, r):
    C = sp_matmul_topn(Q, BT, top_n=r, threshold=THRESH, sort=True, n_threads=N_THREADS)
    cnt = np.diff(C.indptr)
    rank = (np.arange(C.nnz) - np.repeat(C.indptr[:-1], cnt)).astype(np.int16)
    return np.repeat(np.arange(Q.shape[0], dtype=np.int32), cnt), C.indices.astype(np.int32), C.data, rank


def reverse_topr(X1, X23, q_rows, r=REV_R, chunk=Q_CHUNK):
    """Each queried S2/S3 row -> its top-r S1 rows. Returns c_idx, s1_idx, score, rank (0 = best)."""
    X1T = X1.T.tocsr()
    out = []
    for a in range(0, len(q_rows), chunk):
        q = q_rows[a:a + chunk]
        qi, s, sc, rk = _topn_rows(X23[q], X1T, r)
        out.append((q[qi], s, sc, rk))
    return tuple(np.concatenate(x) for x in zip(*out)) if out else (np.empty(0, np.int32),) * 4


def forward_topk(X1, X23, sel, k, chunk=Q_CHUNK):
    """Previous direction: each selected S1 row -> its top-k S2/S3 rows. Returns s1_idx, c_idx, rank."""
    X23T = X23.T.tocsr()
    out = []
    for a in range(0, len(sel), chunk):
        q = sel[a:a + chunk]
        qi, c, _, rk = _topn_rows(X1[q], X23T, k)
        out.append((q[qi], c, rk))
    return tuple(np.concatenate(x) for x in zip(*out))


def state_name_topr(X1, X23, st1, st23, q_rows, r=REV_R, chunk=Q_CHUNK):
    """Name TF-IDF top-r restricted to S1 rows of the query's state: the limit of the name
    vector with an infinitely weighted state token (a finite weight would make every same-state
    S1 a nonzero candidate of every query). Queries without a state are skipped.
    Returns s1_idx, c_idx, rank."""
    st1 = np.asarray(st1, dtype=object)
    st23q = np.asarray(st23, dtype=object)[q_rows]
    codes, uniq = pd.factorize(np.concatenate([st1, st23q]))
    c1, cq = codes[:len(st1)], codes[len(st1):]
    order1 = np.argsort(c1, kind="stable")
    b1 = np.searchsorted(c1[order1], np.arange(len(uniq) + 1))
    orderq = np.argsort(cq, kind="stable")
    bq = np.searchsorted(cq[orderq], np.arange(len(uniq) + 1))
    out = []
    for k, st in enumerate(uniq):
        if not st:
            continue
        rows1 = order1[b1[k]:b1[k + 1]]
        qs = q_rows[orderq[bq[k]:bq[k + 1]]]
        if len(rows1) == 0 or len(qs) == 0:
            continue
        BT = X1[rows1].T.tocsr()
        for a in range(0, len(qs), chunk):
            q = qs[a:a + chunk]
            qi, s, _, rk = _topn_rows(X23[q], BT, r)
            out.append((rows1[s].astype(np.int32), q[qi], rk))
    if not out:
        return np.empty(0, np.int32), np.empty(0, np.int32), np.empty(0, np.int16)
    return tuple(np.concatenate(x) for x in zip(*out))


def admin_area(df):
    """State code, or the region where no state was parsed (France has regions, not states;
    India / US never fill addr_region). Used by every state-based blocker."""
    st = _arr(df, "addr_state")
    if "addr_region" not in df.columns:
        return st
    return pc.if_else(pc.greater(pc.utf8_length(st), 0), st, _arr(df, "addr_region"))


def _first_ph_token(df):
    a = pc.utf8_trim_whitespace(_arr(df, "name_ph"))
    return pc.fill_null(pc.list_element(pc.utf8_split_whitespace(a, max_splits=1), 0), "")


def city_tokens(s1):
    """Alphabetic address tokens (>= 3 chars, not street/unit words) seen in >= CITY_MIN_S1 S1
    records with >= CITY_MIN_STATE_SHARE of them in a single state. Learned from S1, no labels."""
    par, vals = _split(_arr(s1, "addr_full"))
    enc = pc.dictionary_encode(vals)
    tok = np.asarray(enc.indices, dtype=np.int64)
    words = enc.dictionary.to_pylist()
    st, _ = pd.factorize(np.asarray(admin_area(s1), dtype=object))
    ns = st.max() + 1
    u = uniq(tok * len(s1) + par)  # one count per (token, record)
    t, r = u // len(s1), u % len(s1)
    tot = np.bincount(t, minlength=len(words))
    ts = uniq(t * ns + st[r], return_counts=True)
    best = np.zeros(len(words), dtype=np.int64)
    np.maximum.at(best, ts[0] // ns, ts[1])
    keep = (tot >= CITY_MIN_S1) & (best >= CITY_MIN_STATE_SHARE * np.maximum(tot, 1))
    return {w for w, k in zip(words, keep) if k and len(w) >= 3 and w.isalpha() and w not in CITY_STOP}


def _first_city(df, cities):
    par, vals = _split(_arr(df, "addr_full"))
    is_c = np.asarray(pc.is_in(vals, value_set=pa.array(sorted(cities), pa.large_string())), dtype=bool)
    out = np.full(len(df), "", dtype=object)
    rows, first = run_starts(par[is_c])
    out[rows] = np.asarray(vals.filter(pa.array(is_c)), dtype=object)[first]
    return pa.array(out, pa.large_string())


def _join_keys(parts):
    ok = None
    for p in parts:
        nz = pc.greater(pc.utf8_length(p), 0)
        ok = nz if ok is None else pc.and_(ok, nz)
    return pc.if_else(ok, pc.binary_join_element_wise(*parts, _LS("|")), _LS(""))


def hnum_keys(df):
    return _join_keys([_arr(df, "addr_hnum_digits"), admin_area(df)])


def phcity_keys(df, cities):
    return _join_keys([_first_ph_token(df), admin_area(df), _first_city(df, cities)])


def key_pairs(k1, k23, q_rows, cap=KEY_CAP):
    """All (S1, queried S2/S3) pairs sharing a non-empty key; keys held by more than `cap`
    records (S1 + all S2/S3 of the country) are skipped. Returns s1_idx, c_idx."""
    n1 = len(k1)
    enc = pc.dictionary_encode(pa.concat_arrays([k1, k23]))
    codes = np.asarray(enc.indices, dtype=np.int64)
    ok = np.bincount(codes, minlength=len(enc.dictionary)) <= cap
    empty = pc.index(enc.dictionary, _LS("")).as_py()
    if empty >= 0:
        ok[empty] = False
    c1, cq = codes[:n1], codes[n1:][q_rows]
    order = np.argsort(c1, kind="stable")
    sc = c1[order]
    lo, hi = np.searchsorted(sc, cq, "left"), np.searchsorted(sc, cq, "right")
    m = ok[cq] & (hi > lo)
    lo, ln, q = lo[m], (hi - lo)[m], q_rows[m]
    rep = np.repeat(np.arange(len(q)), ln)
    pos = np.arange(ln.sum()) - np.repeat(np.cumsum(ln) - ln, ln) + lo[rep]
    return order[pos].astype(np.int32), q[rep].astype(np.int32)


def run_blockers(s1, s23, mats, q_rows, config=None, fwd_rows=None, log=print):
    """Run the blockers of config {blocker: cut-off} (reverse / stname: top-R, forward: top-K, key
    blockers: 1 = on). q_rows: S2/S3 rows that query the S1 index; fwd_rows: S1 rows that query
    all S2/S3 (default all). Reverse full/name always run to at least R=REV_FEAT_R for the
    rev1/rev2 features. -> sets {blocker: (s1_idx, c_idx)}, rev {kind: (rev1, rev2)}, times."""
    config = CONFIG if config is None else config
    sets, rev, times = {}, {}, {}
    q_rows = np.asarray(q_rows, dtype=np.int32)
    fwd_rows = np.arange(len(s1), dtype=np.int32) if fwd_rows is None else np.asarray(fwd_rows, dtype=np.int32)
    for kind in KINDS:
        r = config.get(f"rev_{kind}", 0)
        rq = max(r, REV_FEAT_R if kind in REV_FEAT_KINDS else 0)
        if rq:
            t = time.time()
            X1, X23 = mats[kind]
            c, s, sc, rk = reverse_topr(X1, X23, q_rows, rq)
            if r:
                sets[f"rev_{kind}"] = (s[rk < r], c[rk < r])
            if kind in REV_FEAT_KINDS:
                r1 = np.zeros(len(s23), dtype=np.float32)
                r2 = np.zeros(len(s23), dtype=np.float32)
                r1[c[rk == 0]] = sc[rk == 0]
                r2[c[rk == 1]] = sc[rk == 1]
                rev[kind] = (r1, r2)
            times[f"rev_{kind}"] = time.time() - t
            log(f"    [rev_{kind}] top{rq} for {len(q_rows)} queries: {int((rk < r).sum())} pairs kept (R={r}) "
                f"({times[f'rev_{kind}']:.0f}s)")
        k = config.get(f"fwd_{kind}", 0)
        if k:
            t = time.time()
            X1, X23 = mats[kind]
            s, c, _ = forward_topk(X1, X23, fwd_rows, k)
            sets[f"fwd_{kind}"] = (s, c)
            times[f"fwd_{kind}"] = time.time() - t
            log(f"    [fwd_{kind}] top{k} for {len(fwd_rows)} S1: {len(s)} pairs ({times[f'fwd_{kind}']:.0f}s)")
    if config.get("hnum"):
        t = time.time()
        sets["hnum"] = key_pairs(hnum_keys(s1), hnum_keys(s23), q_rows)
        times["hnum"] = time.time() - t
        log(f"    [hnum] {len(sets['hnum'][0])} pairs ({times['hnum']:.0f}s)")
    if config.get("phcity"):
        t = time.time()
        cities = city_tokens(s1)
        sets["phcity"] = key_pairs(phcity_keys(s1, cities), phcity_keys(s23, cities), q_rows)
        times["phcity"] = time.time() - t
        log(f"    [phcity] {len(cities)} city-like tokens, {len(sets['phcity'][0])} pairs ({times['phcity']:.0f}s)")
    if config.get("stname"):
        t = time.time()
        X1, X23 = mats["name"]
        r = config["stname"]
        sets["stname"] = state_name_topr(X1, X23, admin_area(s1), admin_area(s23), q_rows, r)[:2]
        times["stname"] = time.time() - t
        log(f"    [stname] top{r}: {len(sets['stname'][0])} pairs ({times['stname']:.0f}s)")
    return sets, rev, times


# ---------------------------------------------------------------- union + pair attributes
def union_pairs(sets, n23):
    """{name: (s1_idx, c_idx)} -> DataFrame s1_idx, c_idx, hit_<name>, sorted by (s1_idx, c_idx)."""
    names = list(sets)
    key = np.concatenate([s.astype(np.int64) * n23 + c for s, c in sets.values()])
    src = np.concatenate([np.full(len(s), i, dtype=np.int8) for i, (s, c) in enumerate(sets.values())])
    ukey, inv = np.unique(key, return_inverse=True)
    df = pd.DataFrame({"s1_idx": (ukey // n23).astype(np.int32), "c_idx": (ukey % n23).astype(np.int32)})
    hits = {}
    for i, name in enumerate(names):
        h = np.zeros(len(ukey), dtype=bool)
        h[inv[src == i]] = True
        hits[name] = h
    # hit_full / hit_name / hit_addr: found by that vectorizer in either direction (model features)
    for kind in KINDS:
        h = np.zeros(len(ukey), dtype=bool)
        for d in ("rev", "fwd"):
            if f"{d}_{kind}" in hits:
                h |= hits[f"{d}_{kind}"]
        df[f"hit_{kind}"] = h
    for name, h in hits.items():
        df[f"hit_{name}"] = h
    return df


def pair_cosine(X1, X23, s1_idx, c_idx, chunk=2_000_000):
    out = np.empty(len(s1_idx), dtype=np.float32)
    for a in range(0, len(s1_idx), chunk):
        b = min(a + chunk, len(s1_idx))
        out[a:b] = np.asarray(X1[s1_idx[a:b]].multiply(X23[c_idx[a:b]]).sum(axis=1)).ravel()
    return out


def add_pair_attributes(df, mats, rev, log=print):
    t = time.time()
    for kind in KINDS:
        X1, X23 = mats[kind]
        df[f"sc_{kind}"] = pair_cosine(X1, X23, df["s1_idx"].values, df["c_idx"].values)
        df[f"rk_{kind}"] = df.groupby("s1_idx")[f"sc_{kind}"].rank(ascending=False, method="first").astype(np.int16)
        if kind in rev:
            r1, r2 = rev[kind]
            df[f"rev1_{kind}"] = r1[df["c_idx"].values]
            df[f"rev2_{kind}"] = r2[df["c_idx"].values]
    log(f"    cosines+ranks for {len(df)} pairs {time.time() - t:.0f}s")
    return df


def block_country(s1_all, s23, sel=None, log=print, max_df=MAX_DF, config=None):
    """s1_all, s23: dataframes of one country (positional index = idx). Every S2/S3 row queries the
    index of all S1 rows (reverse blockers), and the S1 rows of sel (default all) query all S2/S3
    (forward blockers); the returned pairs are those of sel. config: {blocker: cut-off}, default
    CONFIG. Returns candidate pairs with s1_idx (into s1_all), c_idx (into s23), hit_*, sc_*,
    rk_*, rev1_*, rev2_*."""
    t0 = time.time()
    config = CONFIG if config is None else config
    mats, _ = build_matrices(s1_all, s23, log, max_df)
    fwd_rows = None if sel is None else np.sort(np.asarray(sel, dtype=np.int32))
    sets, rev, _ = run_blockers(s1_all, s23, mats, np.arange(len(s23), dtype=np.int32), config, fwd_rows, log)
    df = union_pairs(sets, len(s23))
    del sets
    n_sel = len(s1_all) if sel is None else len(fwd_rows)
    if sel is not None:
        keep = np.zeros(len(s1_all), dtype=bool)
        keep[fwd_rows] = True
        df = df[keep[df["s1_idx"].values]].reset_index(drop=True)
    log(f"    union pairs={len(df)} for {n_sel} S1 ({len(df) / max(1, n_sel):.1f}/S1) {time.time() - t0:.0f}s")
    df = add_pair_attributes(df, mats, rev, log)
    log(f"    blocking done {time.time() - t0:.0f}s")
    return df
