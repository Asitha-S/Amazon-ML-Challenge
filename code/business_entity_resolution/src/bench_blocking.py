"""Blocking benchmarks on a seed-0 sample of S1 records (the same sample as block_eval.py).

  python bench_blocking.py <country> <n_s1>          time split of the PREVIOUS forward blocking
                                                     (sklearn fit on S2/S3, transform, top-k query)
  python bench_blocking.py <country> <n_s1> --check  new pyarrow/numpy TF-IDF + phonetic columns vs the
                                                     sklearn/Python originals on a subset (values must
                                                     agree), and the new TF-IDF timing on the full country
"""
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sparse_dot_topn import sp_matmul_topn

import blocking
from normalize import phon_key
from paths import WORK_DIR

COLS = ["entity_id", "name_core", "name_sq", "name_sq_full", "name_ph2", "addr_full"]
OLD_K = {"full": 30, "name": 10, "addr": 10}


def old_add_phonetic(df):
    df["name_ph"] = [" ".join("~" + t for t in phon_key(x).split()) for x in df["name_core"].fillna("").tolist()]
    df["name_ph2t"] = [" ".join("~~" + t for t in x.split()) for x in df["name_ph2"].fillna("").tolist()]
    return df


def old_texts(df, kind):
    cols = blocking.TEXT_PARTS[kind]
    s = df[cols[0]]
    for c in cols[1:]:
        s = s + " " + df[c]
    return s.fillna("").tolist()


def old_vectorizer():
    return TfidfVectorizer(token_pattern=r"\S+", lowercase=False, sublinear_tf=True, max_df=blocking.MAX_DF,
                           dtype=np.float32, norm="l2")


def time_old(s1s, s23, n, n1_all):
    t = time.time()
    old_add_phonetic(s1s)
    old_add_phonetic(s23)
    print(f"phonetic keys {time.time() - t:.1f}s", flush=True)
    tot = {"texts": 0.0, "fit": 0.0, "transform_s23": 0.0, "transform_s1": 0.0, "topk": 0.0}
    for kind in blocking.KINDS:
        t = time.time()
        T23, T1 = old_texts(s23, kind), old_texts(s1s, kind)
        d_txt = time.time() - t
        vec = old_vectorizer()
        t = time.time()
        vec.fit(T23)
        d_fit = time.time() - t
        t = time.time()
        X23 = vec.transform(T23)
        d_t23 = time.time() - t
        t = time.time()
        X1 = vec.transform(T1)
        d_t1 = time.time() - t
        t = time.time()
        C = sp_matmul_topn(X1, X23.T.tocsr(), top_n=OLD_K[kind], threshold=blocking.THRESH, sort=False, n_threads=16)
        d_topk = time.time() - t
        for k, v in zip(tot, (d_txt, d_fit, d_t23, d_t1, d_topk)):
            tot[k] += v
        print(f"[{kind}] texts {d_txt:.1f}s  fit {d_fit:.1f}s  transform S23 {d_t23:.1f}s  transform S1({n}) {d_t1:.2f}s"
              f"  top{OLD_K[kind]} {d_topk:.1f}s  (vocab {len(vec.vocabulary_)}, pairs {C.nnz})", flush=True)
        del X1, X23, vec, T23, T1
    print("TOTAL " + "  ".join(f"{k} {v:.1f}s" for k, v in tot.items()))
    print(f"top-k extrapolated to all {n1_all} S1: {tot['topk'] * n1_all / n / 60:.1f} min "
          f"(fixed vectorizer cost {(tot['texts'] + tot['fit'] + tot['transform_s23']) / 60:.1f} min)")


def check_new(s1, s23, n_sub=400_000):
    """Equality of the new TF-IDF (and phonetic columns) with the sklearn / Python originals."""
    rng = np.random.default_rng(1)
    a = s23.iloc[np.sort(rng.choice(len(s23), min(n_sub, len(s23)), replace=False))].reset_index(drop=True)
    b = s1.iloc[np.sort(rng.choice(len(s1), min(n_sub // 4, len(s1)), replace=False))].reset_index(drop=True)
    old_a, old_b = old_add_phonetic(a.copy()), old_add_phonetic(b.copy())
    blocking.add_phonetic(a)
    blocking.add_phonetic(b)
    for col in ("name_ph", "name_ph2t"):
        for new, old in ((a, old_a), (b, old_b)):
            same = [x.split() == y.split() for x, y in zip(new[col].astype(str).tolist(), old[col].tolist())]
            assert all(same), f"{col}: {len(same) - sum(same)} rows differ"
    print(f"phonetic columns identical on {len(a)} S2/S3 + {len(b)} S1 rows", flush=True)
    for kind in blocking.KINDS:
        X1, X23, V = blocking.tfidf(b, a, kind)
        vec = old_vectorizer()
        Y23 = vec.fit_transform(old_texts(old_a, kind))
        Y1 = vec.transform(old_texts(old_b, kind))
        assert V == len(vec.vocabulary_), (V, len(vec.vocabulary_))
        # align the new column order (first appearance) to sklearn's (sorted) by the token strings
        pa_, pb_ = blocking._doc_tokens(a, kind), blocking._doc_tokens(b, kind)
        enc = pa.chunked_array([v for _, v in pa_ + pb_]).unify_dictionaries()
        k = len(pa_)
        p = np.concatenate([x for x, _ in pa_])
        codes = np.concatenate([np.asarray(ch.indices) for ch in enc.chunks[:k]])
        words = np.asarray(enc.chunks[0].dictionary.to_pylist(), dtype=object)
        # new column id of each word = rank of its first appearance among surviving words
        dfc = np.bincount(np.unique(p.astype(np.int64) * len(words) + codes) % len(words), minlength=len(words))
        valid = (dfc >= 1) & (dfc <= blocking.MAX_DF * len(a))
        perm = np.array([vec.vocabulary_[w] for w in words[valid]])
        for X, Y, tag in ((X23, Y23, "S23"), (X1, Y1, "S1")):
            Xp = sp.csr_matrix((X.data, perm[X.indices], X.indptr), shape=Y.shape)
            Xp.sort_indices()
            Y = Y.tocsr()
            Y.sort_indices()
            d = abs(Xp - Y)
            mx = d.max() if d.nnz else 0.0
            assert Xp.nnz == Y.nnz and mx < 1e-5, (kind, tag, Xp.nnz, Y.nnz, mx)
            print(f"[{kind}] {tag}: nnz {Y.nnz} identical pattern, max |diff| {mx:.2e}", flush=True)


def time_new(s1, s23):
    for c in ("name_ph", "name_ph2t"):
        s1.drop(columns=c, errors="ignore", inplace=True)
        s23.drop(columns=c, errors="ignore", inplace=True)
    mats, times = blocking.build_matrices(s1, s23, log=lambda m: print(m, flush=True))
    print("NEW " + "  ".join(f"{k} {v:.1f}s" for k, v in times.items()) + f"  total {sum(times.values()):.1f}s")


def main():
    country, n = sys.argv[1], int(sys.argv[2])
    t0 = time.time()
    s1 = pd.read_parquet(f"{WORK_DIR}/train_s1.parquet", columns=COLS, filters=[("country", "==", country)])
    s23 = pd.read_parquet(f"{WORK_DIR}/train_s23.parquet", columns=COLS, filters=[("country", "==", country)])
    print(f"{country}: S1={len(s1)} S23={len(s23)} loaded {time.time() - t0:.0f}s", flush=True)
    if "--check" in sys.argv:
        check_new(s1, s23)
        time_new(s1, s23)
        return
    rng = np.random.default_rng(0)
    sel = np.sort(rng.choice(len(s1), n, replace=False))
    time_old(s1.iloc[sel].reset_index(drop=True), s23, n, len(s1))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
