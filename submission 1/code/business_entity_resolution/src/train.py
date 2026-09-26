"""Train the two-stage model on build_pairs.py output. Usage:
    python train.py "work/train_pairs_*_0.parquet" --final

--final: inner 3-fold (GroupKFold by S1) stage-1 OOF -> stage-1 on all -> stage-2 on OOF p1 features
(inner 3-fold OOF for calibration) -> stage-2 on all -> isotonic calibration on OOF p2 -> save
work/models.pkl. It prints the inner-OOF macro-F0.5 over ALL sampled S1 (S1 without candidates and
singletons included), per country and overall, after one-S1-per-candidate + expected-F0.5 decoding.

Memory: one Fortran-ordered float32 matrix holds stage-1 + stage-2 columns; LightGBM Datasets are
built on column slices of it (no copy) and folds use Dataset.subset.
(The leave-country-out / 4-fold evaluation is not implemented in this version.)
"""
import glob
import os
import pickle
import re
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

from metric import macro_f05_counts
from model import STAGE1_FEATS, STAGE2_EXTRA, add_stage2_features, decode
from paths import WORK_DIR

PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=16, max_bin=255)
MAX_ROUNDS, EARLY_STOP, N_INNER = 1500, 50, 3


def log(m):
    print(m, flush=True)


def load(pattern):
    """-> X (n, stage1+stage2 cols, F-order float32), y, s1 (global S1 id), cand (global candidate
    id), country per row, and the sampled-S1 table (global id, n_truth, country)."""
    files = [f for f in sorted(glob.glob(pattern)) if not f.endswith("_s1.parquet")]
    n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
    k1 = len(STAGE1_FEATS)
    X = np.empty((n, k1 + len(STAGE2_EXTRA)), dtype=np.float32, order="F")
    y = np.empty(n, dtype=np.int8)
    s1 = np.empty(n, dtype=np.int64)
    cand = np.empty(n, dtype=np.int64)
    ctry = np.empty(n, dtype=object)
    s1_tabs = []
    o = off1 = off23 = 0
    for f in files:
        country = re.match(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1)
        t = pq.read_table(f, columns=STAGE1_FEATS + ["label", "s1_idx", "c_idx"])
        m = t.num_rows
        for j, c in enumerate(STAGE1_FEATS):
            X[o:o + m, j] = t[c].to_numpy()
        y[o:o + m] = t["label"].to_numpy()
        s1[o:o + m] = t["s1_idx"].to_numpy().astype(np.int64) + off1
        cand[o:o + m] = t["c_idx"].to_numpy().astype(np.int64) + off23
        ctry[o:o + m] = country
        st = pd.read_parquet(f.replace(".parquet", "_s1.parquet"))
        st["s1"] = st["s1_idx"].astype(np.int64) + off1
        st["country"] = country
        s1_tabs.append(st[["s1", "n_truth", "country"]])
        off1 = int(max(s1[o:o + m].max(), st["s1"].max())) + 1
        off23 = int(cand[o:o + m].max()) + 1
        o += m
        del t
        log(f"  {os.path.basename(f)}: {m} pairs, {len(st)} sampled S1, {int(y[o - m:o].sum())} positives")
    return X, y, s1, cand, ctry, pd.concat(s1_tabs, ignore_index=True)


def predict_rows(booster, X, rows, k, chunk=1_000_000, num_iteration=None):
    out = np.empty(len(rows), dtype=np.float64)
    for a in range(0, len(rows), chunk):
        out[a:a + chunk] = booster.predict(X[rows[a:a + chunk], :k], num_iteration=num_iteration)
    return out


def oof_and_full(X, y, k, folds, tag):
    """Inner-fold OOF predictions (early stopping on the held-out fold) + a model on all rows with
    1.1 x the mean best iteration."""
    ds = lgb.Dataset(X[:, :k], y, free_raw_data=False, params={"max_bin": PARAMS["max_bin"]}).construct()
    oof = np.zeros(len(y))
    best = []
    for i, (a, b) in enumerate(folds):
        t = time.time()
        m = lgb.train(PARAMS, ds.subset(a), MAX_ROUNDS, valid_sets=[ds.subset(b)],
                      callbacks=[lgb.early_stopping(EARLY_STOP, verbose=False)])
        oof[b] = predict_rows(m, X, b, k, num_iteration=m.best_iteration)
        best.append(m.best_iteration)
        log(f"  [{tag}] inner fold {i}: best iteration {m.best_iteration} ({time.time() - t:.0f}s)")
    rounds = int(np.mean(best) * 1.1)
    t = time.time()
    full = lgb.train(PARAMS, ds, rounds)
    log(f"  [{tag}] full model {rounds} rounds ({time.time() - t:.0f}s)")
    del ds
    return oof, full


def evaluate(p, y, s1, cand, ctry, s1_tab, tag):
    df = pd.DataFrame({"s1_idx": s1, "c_idx": cand, "p": p})
    sel = decode(df, "p")
    res = {}
    for c in list(s1_tab["country"].unique()) + ["ALL"]:
        st = s1_tab if c == "ALL" else s1_tab[s1_tab["country"] == c]
        rm = np.ones(len(p), bool) if c == "ALL" else (ctry == c)
        pos = pd.Index(st["s1"].values)
        i = pos.get_indexer(s1[rm & sel])
        k = np.bincount(i, minlength=len(st))
        tp = np.bincount(pos.get_indexer(s1[rm & sel & (y == 1)]), minlength=len(st))
        nt = st["n_truth"].values
        f = macro_f05_counts(k, tp, nt)
        res[c] = f
        log(f"  [{tag}] {c:6s}: macro-F0.5 {f:.4f} | S1 {len(st)} | predicted/S1 {k.mean():.2f} vs true {nt.mean():.2f} | "
            f"empty predictions {(k == 0).mean():.2%} vs singletons {(nt == 0).mean():.2%} | "
            f"pair precision {tp.sum() / max(1, k.sum()):.4f} recall {tp.sum() / max(1, nt.sum()):.4f}")
    return res


def main():
    pattern = sys.argv[1]
    if "--final" not in sys.argv:
        sys.exit("only --final is implemented in this version (CV / leave-country-out come next)")
    t0 = time.time()
    X, y, s1, cand, ctry, s1_tab = load(pattern)
    k1 = len(STAGE1_FEATS)
    log(f"pairs {len(y)}, positives {int(y.sum())}, sampled S1 {len(s1_tab)}, stage-1 features {k1} "
        f"({time.time() - t0:.0f}s)")
    folds = list(GroupKFold(n_splits=N_INNER).split(np.zeros(len(y)), groups=s1))
    oof1, m1 = oof_and_full(X, y, k1, folds, "stage1")
    evaluate(oof1, y, s1, cand, ctry, s1_tab, "stage-1 OOF, uncalibrated")
    st2 = add_stage2_features(pd.DataFrame({"s1_idx": s1}), oof1)
    for j, c in enumerate(STAGE2_EXTRA):
        X[:, k1 + j] = st2[c].values
    del st2
    oof2, m2 = oof_and_full(X, y, X.shape[1], folds, "stage2")
    cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof2, y)
    evaluate(cal.predict(oof2), y, s1, cand, ctry, s1_tab, "final: stage-2 OOF, isotonic on OOF (inner-OOF estimate)")
    imp = pd.Series(m2.feature_importance("gain"), index=STAGE1_FEATS + STAGE2_EXTRA).sort_values(ascending=False)
    log("top 20 features (stage-2 gain): " + ", ".join(f"{k} {v / imp.sum():.1%}" for k, v in imp.head(20).items()))
    with open(f"{WORK_DIR}/models.pkl", "wb") as f:
        pickle.dump({"m1": m1, "m2": m2, "cal": cal, "feats1": STAGE1_FEATS, "feats2": STAGE1_FEATS + STAGE2_EXTRA}, f)
    log(f"saved models.pkl, total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
