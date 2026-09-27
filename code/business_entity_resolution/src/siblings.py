"""Stage-2 sibling-support features. For candidate c of S1 s, the siblings are the OTHER candidates of s
with p1 >= SIB_P1 (likely co-matches: each S1 has 3.46 matches on average, and true matches of one S1 tend
to agree with each other). Features:
  sib_n        number of siblings (excluding c)
  sib_maxp1    highest sibling p1
  sib_name_max / sib_name_mean   name similarity c vs siblings (rapidfuzz token_set_ratio of name_core;
               stage 2 does not hold the TF-IDF vectors, so this stands in for the name cosine)
  sib_addr_max address containment c vs siblings (shared address tokens / smaller token set)
  sib_hn       1 if some sibling has the same non-empty addr_hnum_digits
  sib_src_diff 1 if c's source (S2/S3) differs from its best sibling's
Training uses OOF p1 (train.py passes it); predict.py calls sib_core with the same logic."""
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from rapidfuzz import fuzz

from blocking import load_country
from features import _Tokens, _cp, _large

SIB_P1 = 0.7
SIB_NAMES = ["sib_n", "sib_maxp1", "sib_name_max", "sib_name_mean", "sib_addr_max", "sib_hn", "sib_src_diff"]
SIB_FIELDS = ["name_core", "addr_full", "addr_hnum_digits", "src"]
_TEXT = {}


def s23_texts(split, country):
    if (split, country) not in _TEXT:
        _, s23 = load_country(split, country, SIB_FIELDS)
        _TEXT[(split, country)] = {k: (_large(pa.array(s23[k].to_numpy(), pa.large_string())) if k != "src"
                                       else s23[k].to_numpy()) for k in SIB_FIELDS}
    return _TEXT[(split, country)]


def sib_core(s1, c, p1, t23):
    """s1, c (S2/S3 row in t23), p1: aligned per pair of ONE country -> DataFrame of SIB_NAMES."""
    n = len(s1)
    out = pd.DataFrame(0.0, index=np.arange(n), columns=SIB_NAMES, dtype=np.float32)
    sib = np.flatnonzero(p1 >= SIB_P1)
    if len(sib) == 0:
        return out
    L = pd.DataFrame({"s1": s1, "i": np.arange(n)})
    R = pd.DataFrame({"s1": s1[sib], "j": sib, "pj": p1[sib]})
    M = L.merge(R, on="s1")
    M = M[M["i"].values != M["j"].values]
    if len(M) == 0:
        return out
    i, j = M["i"].values, M["j"].values
    ci, cj = pa.array(c[i]), pa.array(c[j])
    na, nb = t23["name_core"].take(ci), t23["name_core"].take(cj)
    M["name"] = _cp(fuzz.token_set_ratio, na.to_pylist(), nb.to_pylist()) / 100
    T = _Tokens({"a": t23["addr_full"].take(ci), "b": t23["addr_full"].take(cj)}, len(M))
    ka, kb = T.keys("a"), T.keys("b")
    sa, sb, it = T.size(ka), T.size(kb), T.inter(ka, kb)
    M["addr"] = np.where((sa > 0) & (sb > 0), it / np.maximum(np.minimum(sa, sb), 1), 0.0)
    ha, hb = t23["addr_hnum_digits"].take(ci), t23["addr_hnum_digits"].take(cj)
    M["hn"] = (np.asarray(pc.equal(ha, hb)) & (np.asarray(pc.utf8_length(ha)) > 0)) * 1.0
    src = t23["src"]
    M["srcdiff"] = (src[c[i]] != src[c[j]]) * 1.0
    g = M.groupby("i")
    agg = g.agg(sib_n=("j", "size"), sib_maxp1=("pj", "max"), sib_name_max=("name", "max"),
                sib_name_mean=("name", "mean"), sib_addr_max=("addr", "max"), sib_hn=("hn", "max"))
    best = M.sort_values(["i", "pj"], ascending=[True, False]).drop_duplicates("i").set_index("i")["srcdiff"]
    agg["sib_src_diff"] = best
    out.loc[agg.index, SIB_NAMES] = agg[SIB_NAMES].values.astype(np.float32)
    return out


def sibling_features(D, rows, p1):
    """train.py hook: rows of D (complete S1 groups), p1 aligned with rows -> DataFrame of SIB_NAMES."""
    out = pd.DataFrame(0.0, index=np.arange(len(rows)), columns=SIB_NAMES, dtype=np.float32)
    for country in np.unique(D.ctry[rows]):
        m = np.flatnonzero(D.ctry[rows] == country)
        r = rows[m]
        t23 = s23_texts("train", country)
        if len(t23["src"]) == 0:  # pseudo-labelled test country (France, frpl.py): its records are in the test split
            t23 = s23_texts("test", country)
        S = sib_core(D.s1[r], D.local[r, 1], np.asarray(p1)[m], t23)
        out.iloc[m] = S.values
    return out
