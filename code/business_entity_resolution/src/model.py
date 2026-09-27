"""Pair-level model: LightGBM stage 1 on pair features, stage 2 adds group-relative
features derived from stage-1 probabilities. Calibration by isotonic regression.
Set decoding by expected-F0.5 maximisation plus a one-S1-per-candidate constraint."""
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.isotonic import IsotonicRegression

from features import FEATURE_NAMES
from metric import f05_expected_set

# hit_name dropped: no name blocker is in blocking.CONFIG, so it is always False
BLOCK_FEATS = ["sc_full", "sc_name", "sc_addr", "rk_full", "rk_name", "rk_addr", "hit_full", "hit_addr",
               "rev1_full", "rev2_full", "rev1_name", "rev2_name", "src"]
STAGE1_FEATS = FEATURE_NAMES + BLOCK_FEATS + ["n_cand", "gap_full", "gap_name", "gap_addr", "gap_tsr", "gap_atsr",
                                              "revgap_full", "revgap_name", "max_full", "max_name", "max_addr"]
# p1_cmax / p1_cgap (best p1 the candidate gets from another S1) were dropped: in a training sample of S1 most
# competing S1 are absent, on test all are present (train/test shift), and they would need a second pass
# across predict.py's S1 chunks. rev1_* / revgap_* (computed over all S1 of the country) cover that signal.
STAGE2_EXTRA = ["p1", "p1_max", "p1_gap", "p1_rank", "p1_sum", "p1_n05", "p1_n09"]

PARAMS = dict(objective="binary", learning_rate=0.05, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=16, max_bin=255)


def add_block_group_features(df):
    """Group features from blocking columns only (n_cand, gap/max of the cosines, revgap), computed on
    the full blocking candidate list (also when a pruner later drops pairs)."""
    g = df.groupby("s1_idx")
    df["n_cand"] = g["c_idx"].transform("size").astype(np.int16)
    for col, name in (("sc_full", "full"), ("sc_name", "name"), ("sc_addr", "addr")):
        m = g[col].transform("max")
        df[f"gap_{name}"] = (m - df[col]).astype(np.float32)
        df[f"max_{name}"] = m.astype(np.float32)
    df["revgap_full"] = (df["rev1_full"] - df["sc_full"]).astype(np.float32)
    df["revgap_name"] = (df["rev1_name"] - df["sc_name"]).astype(np.float32)
    return df


def add_string_group_features(df):
    """Group features from pair string features (gap_tsr, gap_atsr), over the pairs that are scored."""
    g = df.groupby("s1_idx")
    for col, name in (("n_tsr", "tsr"), ("a_tsr", "atsr")):
        df[f"gap_{name}"] = (g[col].transform("max") - df[col]).astype(np.float32)
    return df


def add_group_features(df):
    """Group-relative features within each S1's candidate list and across the reverse direction."""
    return add_string_group_features(add_block_group_features(df))


STAGE2_CE = ["ce_oth_max", "ce_minus_oth", "ce_n09"]
CE_SIB_P1 = 0.7


def stage2_ce_features(s1, p1, ce):
    """Stage-2 cross-encoder collective features (train.py --ce2 / predict.py), per pair of complete S1 groups:
    ce_oth_max   max ce_score among the S1's OTHER candidates with p1 >= 0.7 (NaN if none)
    ce_minus_oth ce_score - ce_oth_max
    ce_n09       number of the S1's candidates with ce_score >= 0.9 (NaN ce_score counts as below)"""
    s1, p1, ce = np.asarray(s1), np.asarray(p1), np.asarray(ce, dtype=np.float64)
    n = len(s1)
    q = np.where((p1 >= CE_SIB_P1) & np.isfinite(ce), ce, -np.inf)
    order = np.lexsort((-q, s1))
    ss, qs = s1[order], q[order]
    start = np.r_[True, ss[1:] != ss[:-1]]
    gid = np.cumsum(start) - 1
    first = np.flatnonzero(start)
    top1 = qs[first]
    has2 = np.r_[first[1:], n] - first >= 2
    top2 = np.where(has2, qs[np.minimum(first + 1, n - 1)], -np.inf)
    g = np.empty(n, dtype=np.int64)
    g[order] = gid
    is_top = np.zeros(n, dtype=bool)
    is_top[order[first]] = True
    oth = np.where(is_top, top2[g], top1[g])
    oth = np.where(np.isfinite(oth), oth, np.nan)
    hi = np.nan_to_num(ce, nan=0.0) >= 0.9
    cnt = np.zeros(len(first))
    np.add.at(cnt, g, hi)
    return pd.DataFrame({"ce_oth_max": oth.astype(np.float32), "ce_minus_oth": (ce - oth).astype(np.float32),
                         "ce_n09": cnt[g].astype(np.float32)})


def add_stage2_features(df, p1):
    """Group-relative features of the stage-1 probability within each S1's candidate list."""
    df["p1"] = p1.astype(np.float32)
    g = df.groupby("s1_idx")["p1"]
    df["p1_max"] = g.transform("max")
    df["p1_gap"] = df["p1_max"] - df["p1"]
    df["p1_rank"] = g.rank(ascending=False, method="first").astype(np.int16)
    df["p1_sum"] = g.transform("sum")
    for th, name in ((0.5, "p1_n05"), (0.9, "p1_n09")):
        df[name] = (df["p1"] > th).astype(np.int16).groupby(df["s1_idx"]).transform("sum").astype(np.int16)
    return df


def train_lgb(X, y, X_val=None, y_val=None, rounds=2000, params=None):
    params = dict(PARAMS, **(params or {}))
    dtr = lgb.Dataset(X, y, free_raw_data=False)
    if X_val is not None:
        dva = lgb.Dataset(X_val, y_val, reference=dtr)
        return lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return lgb.train(params, dtr, rounds)


def fit_calibrator(p, y):
    ir = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    ir.fit(p, y)
    return ir


def assign_unique(s1_idx, c_idx, p):
    """One S1 per candidate: keep, for every candidate, only its pair with the highest probability."""
    order = np.lexsort((-p, c_idx))
    first = np.r_[True, c_idx[order][1:] != c_idx[order][:-1]]
    keep = np.zeros(len(p), dtype=bool)
    keep[order[first]] = True
    return keep


def decode_sets(s1_idx, p, miss_rate=0.0, p_min=1e-3):
    """Expected-F0.5 set per S1 over the given pairs. Candidates below p_min are left out of the
    optimisation (they are never selected and barely move the expectation). Returns bool 'selected'."""
    order = np.lexsort((-p, s1_idx))
    s_sorted, p_sorted = s1_idx[order], p[order]
    sel = np.zeros(len(p), dtype=bool)
    starts = np.flatnonzero(np.r_[True, s_sorted[1:] != s_sorted[:-1]])
    ends = np.r_[starts[1:], len(order)]
    for a, b in zip(starts, ends):
        m = b - a
        while m > 0 and p_sorted[a + m - 1] < p_min:
            m -= 1
        if m == 0:
            continue
        k, _ = f05_expected_set(p_sorted[a:a + m], miss_rate=miss_rate)
        if k:
            sel[order[a:a + k]] = True
    return sel


def decode(df, prob_col, miss_rate=0.0, unique=True):
    """df: pairs with s1_idx, c_idx, prob. One S1 per candidate first (unique=True), then the
    expected-F0.5 decoder per S1 on the remaining pairs. Returns boolean array 'selected'."""
    p = df[prob_col].values.astype(np.float64)
    s1 = df["s1_idx"].values
    keep = assign_unique(s1, df["c_idx"].values, p) if unique else np.ones(len(p), dtype=bool)
    sel = np.zeros(len(p), dtype=bool)
    idx = np.flatnonzero(keep)
    sel[idx[decode_sets(s1[idx], p[idx], miss_rate)]] = True
    return sel


def predictions_to_map(df, sel, s1_ids, cand_ids):
    out = {}
    sub = df.loc[sel]
    for s, c in zip(s1_ids[sub["s1_idx"].values], cand_ids[sub["c_idx"].values]):
        out.setdefault(s, []).append(c)
    return out
