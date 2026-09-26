"""Cheap pruning stage between blocking and the final model. It uses ONLY blocking-stage columns
(cosines, ranks, reverse top-2, hit flags, group gaps, n_cand), no string similarity and no model
probability. Settings (the kept set per S1):
  top:K          the K best pruner scores
  th:T:KMAX      pruner score >= T, at least the best 1, at most KMAX
  cfg:b=c,...    a sub-configuration of blocking.CONFIG (per-blocker ranks recovered from the columns)
Usage: python pruner.py fit    -> trains on all cached training pairs, saves work/pruner.pkl"""
import glob
import pickle
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from paths import WORK_DIR

PRUNE_FEATS = ["sc_full", "sc_name", "sc_addr", "rk_full", "rk_name", "rk_addr", "rev1_full", "rev2_full",
               "rev1_name", "rev2_name", "revgap_full", "revgap_name", "gap_full", "gap_name", "gap_addr",
               "hit_full", "hit_addr", "hit_rev_full", "hit_fwd_full", "hit_rev_addr", "hit_fwd_addr", "hit_stname",
               "n_cand"]
PRUNE_PARAMS = dict(objective="binary", learning_rate=0.2, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.9,
                    bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=16)
PRUNE_TREES = 50


def fit(Xp, y):
    return lgb.train(PRUNE_PARAMS, lgb.Dataset(Xp, y), PRUNE_TREES)


def rank_within(s1, score, method="first"):
    """1-based rank of each pair by descending score within its S1 (method 'first' or 'min')."""
    return pd.Series(score).groupby(np.asarray(s1)).rank(ascending=False, method=method).values.astype(np.int32)


def keep_mask(df, setting, score=None):
    """df: blocking columns of ALL candidate pairs (s1_idx + PRUNE_FEATS); score: pruner scores."""
    kind, _, arg = setting.partition(":")
    s1 = df["s1_idx"].values
    if kind == "top":
        return rank_within(s1, score) <= int(arg)
    if kind == "th":
        t, kmax = arg.split(":")
        rk = rank_within(s1, score)
        return ((score >= float(t)) | (rk == 1)) & (rk <= int(kmax))
    if kind == "cfg":
        cuts = {k: int(v) for k, v in (x.split("=") for x in arg.split(","))}
        return config_mask(df, cuts)
    raise ValueError(setting)


def config_mask(df, cuts, tol=1e-5):
    """Pairs a sub-configuration of CONFIG would have produced. Forward rank over all S2/S3 = rank of
    the cosine among the S1's candidates ('min' for ties); reverse rank from sc_full vs rev1/rev2."""
    s1 = df["s1_idx"].values
    sc = df["sc_full"].values
    rk_full = rank_within(s1, sc, "min")
    rk_addr = rank_within(s1, df["sc_addr"].values, "min")
    rev = np.where(np.abs(sc - df["rev1_full"].values) < tol, 1, np.where(np.abs(sc - df["rev2_full"].values) < tol, 2, 3))
    h = {c: df[c].values.astype(bool) for c in ("hit_rev_full", "hit_fwd_full", "hit_rev_addr", "hit_fwd_addr", "hit_stname")}
    m = h["hit_rev_full"] & (rev <= cuts.get("rev_full", 0))
    m |= h["hit_fwd_full"] & (rk_full <= cuts.get("fwd_full", 0))
    m |= h["hit_fwd_addr"] & (rk_addr <= cuts.get("fwd_addr", 0))
    if cuts.get("rev_addr"):
        m |= h["hit_rev_addr"]
    if cuts.get("stname"):
        m |= h["hit_stname"]
    return m


def main():
    if sys.argv[1:] != ["fit"]:
        sys.exit(__doc__)
    files = [f for f in sorted(glob.glob(f"{WORK_DIR}/train_pairs_*_0.parquet"))]
    t = pd.concat([pq.read_table(f, columns=PRUNE_FEATS + ["label"]).to_pandas() for f in files], ignore_index=True)
    m = fit(t[PRUNE_FEATS].to_numpy(np.float32), t["label"].values)
    with open(f"{WORK_DIR}/pruner.pkl", "wb") as f:
        pickle.dump({"model": m, "feats": PRUNE_FEATS}, f)
    print(f"pruner trained on {len(t)} pairs ({PRUNE_TREES} trees), saved work/pruner.pkl")


if __name__ == "__main__":
    main()
