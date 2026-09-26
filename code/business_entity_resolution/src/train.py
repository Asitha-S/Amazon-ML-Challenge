"""Two-stage LightGBM on the cached training pairs (build_pairs.py + append_features.py). Usage:
    python train.py [--cv] [--loco] [--final] [--groups C,B] [--prune SETTING] [--sib] [--tag T] [--pattern GLOB]

One fold assignment (GroupKFold by S1, 4 folds) is computed once on all pairs and reused everywhere.
  --cv    : stage-1 OOF over the 4 folds; stage 2 trained on OOF p1 (4 folds); isotonic calibration fitted
            on the other folds' OOF p2. Macro-F0.5 over ALL sampled S1 per country + overall.
            Saves work/oof_<tag>.parquet (tag default "baseline").
  --loco  : train on one country (stage-2 inputs and calibration out-of-fold within it), score the other.
  --final : models on all pairs (stage-2 inputs = the 4-fold OOF p1, calibration on the 4-fold OOF p2) ->
            work/models<_tag>.pkl (with feature groups, pruning setting and a pruner fitted on all pairs).
  --prune : train / evaluate on the kept set of a pruner setting (pruner.py); the pruner's scores on the
            training pairs are out-of-fold on the same folds. Blocking-stage group features stay computed on
            the full candidate list; string group features and stage 2 on the kept pairs (as predict.py).
  --sib   : add the stage-2 sibling-support features (siblings.py).
Fixed round counts (R1, R2) at lr 0.1 so that every configuration is trained identically.
Datasets use free_raw_data=True: with False, every Dataset.subset() materialises a fancy-indexed copy of the
raw matrix (~2 GB per fold here); predictions use the matrix held by Data instead.
"""
import glob
import json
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

import cache
import pruner
from features import GROUPS
from metric import macro_f05_counts
from model import STAGE1_FEATS, STAGE2_EXTRA, add_stage2_features, decode
from paths import WORK_DIR

PARAMS = dict(objective="binary", learning_rate=0.1, num_leaves=127, min_data_in_leaf=100, feature_fraction=0.8,
              bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=16, max_bin=255)
R1, R2 = 750, 100
N_FOLDS = 4
DEFAULT_PATTERN = f"{WORK_DIR}/train_pairs_*_0.parquet"


def log(m):
    print(m, flush=True)


def peak_gb():
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 1e9


def mem(tag):
    import psutil
    mi = psutil.Process().memory_info()
    log(f"    [mem] {tag}: RSS {mi.rss / 1e9:.1f} GB, peak {getattr(mi, 'peak_wset', mi.rss) / 1e9:.1f} GB")


def stage1_features(groups):
    extra = [n for g in groups for n in GROUPS[g]["names"]]
    return STAGE1_FEATS[:len(STAGE1_FEATS)] + extra


class Data:
    """All cached training pairs in one F-ordered float32 matrix + row metadata."""

    def __init__(self, pattern, groups, n_extra_stage2):
        files = [f for f in sorted(glob.glob(pattern)) if re.search(r"train_pairs_[A-Za-z]+_\d+(_smoke)?\.parquet$", f)]
        self.files = files
        self.feats1 = stage1_features(groups)
        n = sum(pq.ParquetFile(f).metadata.num_rows for f in files)
        k1 = len(self.feats1)
        self.X = np.empty((n, k1 + n_extra_stage2), dtype=np.float32, order="F")
        self.y = np.empty(n, dtype=np.int8)
        self.s1 = np.empty(n, dtype=np.int64)
        self.cand = np.empty(n, dtype=np.int64)
        self.ctry = np.empty(n, dtype=object)
        self.local = np.empty((n, 2), dtype=np.int32)  # s1_idx, c_idx within the country tables
        base_cols = [c for c in self.feats1 if not any(c in GROUPS[g]["names"] for g in groups)]
        tabs, o, off1, off23 = [], 0, 0, 0
        for f in files:
            assert cache.valid(f), f"{f} is stale for code hash {cache.code_hash()}"
            country = re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1)
            t = pq.read_table(f, columns=base_cols + ["label", "s1_idx", "c_idx"])
            m = t.num_rows
            for c in base_cols:
                self.X[o:o + m, self.feats1.index(c)] = t[c].to_numpy()
            for g in groups:
                gp = cache.group_path(f, g, "train")
                assert cache.valid(gp, rows=m), f"feature group {g} missing for {f}: run append_features.py {g} train"
                gt = pq.read_table(gp)
                for c in GROUPS[g]["names"]:
                    self.X[o:o + m, self.feats1.index(c)] = gt[c].to_numpy()
            self.y[o:o + m] = t["label"].to_numpy()
            self.local[o:o + m, 0] = t["s1_idx"].to_numpy()
            self.local[o:o + m, 1] = t["c_idx"].to_numpy()
            self.s1[o:o + m] = self.local[o:o + m, 0].astype(np.int64) + off1
            self.cand[o:o + m] = self.local[o:o + m, 1].astype(np.int64) + off23
            self.ctry[o:o + m] = country
            st = pd.read_parquet(f.replace(".parquet", "_s1.parquet"))
            st["s1"] = st["s1_idx"].astype(np.int64) + off1
            st["country"] = country
            tabs.append(st[["s1", "s1_idx", "n_truth", "country"]])
            off1 = int(max(self.s1[o:o + m].max(), st["s1"].max())) + 1
            off23 = int(self.cand[o:o + m].max()) + 1
            o += m
            del t
            log(f"  {os.path.basename(f)}: {m} pairs, {len(st)} sampled S1, {int(self.y[o - m:o].sum())} positives")
        self.s1_tab = pd.concat(tabs, ignore_index=True)
        # one fold assignment per S1, on all pairs
        self.fold = np.empty(n, dtype=np.int8)
        for i, (_, b) in enumerate(GroupKFold(n_splits=N_FOLDS).split(np.zeros(n), groups=self.s1)):
            self.fold[b] = i
        self.rows = np.arange(n)

    def block_cols(self, cols):
        parts = [pq.read_table(f, columns=cols).to_pandas() for f in self.files]
        return pd.concat(parts, ignore_index=True)


def apply_prune(D, setting):
    """Restrict D.rows to the kept set; pruner scores on the training pairs are out-of-fold."""
    B = D.block_cols(["s1_idx"] + pruner.PRUNE_FEATS)
    B["s1_idx"] = D.s1
    score = None
    if not setting.startswith("cfg:"):
        Xp = B[pruner.PRUNE_FEATS].to_numpy(np.float32)
        score = np.zeros(len(D.y))
        for i in range(N_FOLDS):
            tr, te = D.fold != i, D.fold == i
            score[te] = pruner.fit(Xp[tr], D.y[tr]).predict(Xp[te])
    keep = pruner.keep_mask(B, setting, score)
    D.rows = np.flatnonzero(keep)
    # string group features over the kept pairs (predict.py computes them the same way)
    for col, name in (("n_tsr", "gap_tsr"), ("a_tsr", "gap_atsr")):
        j, jg = D.feats1.index(col), D.feats1.index(name)
        v = pd.Series(D.X[D.rows, j]).groupby(D.s1[D.rows]).transform("max").values - D.X[D.rows, j]
        D.X[D.rows, jg] = v
    log(f"pruning {setting}: kept {len(D.rows)} of {len(D.y)} pairs ({len(D.rows) / len(D.s1_tab):.2f}/S1), "
        f"positives kept {D.y[D.rows].sum() / D.y.sum():.4f}")
    return score


def train_rows(ds, rows, rounds):
    return lgb.train(PARAMS, ds.subset(np.sort(rows)), rounds)


def predict(m, X, rows, k, chunk=1_000_000):
    out = np.empty(len(rows))
    for a in range(0, len(rows), chunk):
        out[a:a + chunk] = m.predict(X[rows[a:a + chunk], :k])
    return out


def fill_stage2(D, rows, p1, sib=None):
    """Stage-2 extra columns for rows (complete S1 groups) from p1."""
    k1 = len(D.feats1)
    st2 = add_stage2_features(pd.DataFrame({"s1_idx": D.s1[rows]}), p1)
    for j, c in enumerate(STAGE2_EXTRA):
        D.X[rows, k1 + j] = st2[c].values
    if sib is not None:
        S = sib(D, rows, p1)
        for j, c in enumerate(S.columns):
            D.X[rows, k1 + len(STAGE2_EXTRA) + j] = S[c].values


def oof_two_stage(D, rows, sib=None, tag=""):
    """Stage-1 OOF p1 and stage-2 OOF p2 over `rows` using the global folds restricted to them."""
    k1 = len(D.feats1)
    mem(f"{tag} before stage-1 Dataset")
    ds1 = lgb.Dataset(D.X[:, :k1], D.y, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
    mem(f"{tag} after stage-1 Dataset")
    p1 = np.zeros(len(D.y))
    for i in range(N_FOLDS):
        t = time.time()
        tr, te = rows[D.fold[rows] != i], rows[D.fold[rows] == i]
        m = train_rows(ds1, tr, R1)
        if i == 0:
            mem(f"{tag} after fold-0 training")
        p1[te] = predict(m, D.X, te, k1)
        log(f"  {tag} stage-1 fold {i}: {len(tr)} train rows ({time.time() - t:.0f}s, peak RSS {peak_gb():.1f} GB)")
    del ds1
    fill_stage2(D, rows, p1[rows], sib)
    k2 = D.X.shape[1]
    ds2 = lgb.Dataset(D.X, D.y, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
    p2 = np.zeros(len(D.y))
    for i in range(N_FOLDS):
        tr, te = rows[D.fold[rows] != i], rows[D.fold[rows] == i]
        p2[te] = predict(train_rows(ds2, tr, R2), D.X, te, k2)
    del ds2
    return p1, p2


def calibrate_oof(D, rows, p2):
    p = np.zeros(len(D.y))
    for i in range(N_FOLDS):
        tr, te = rows[D.fold[rows] != i], rows[D.fold[rows] == i]
        p[te] = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p2[tr], D.y[tr]).predict(p2[te])
    return p


def evaluate(D, rows, p, tag, miss_rate=0.0, countries=None):
    df = pd.DataFrame({"s1_idx": D.s1[rows], "c_idx": D.cand[rows], "p": p[rows]})
    sel = np.zeros(len(D.y), dtype=bool)
    sel[rows[decode(df, "p", miss_rate=miss_rate)]] = True
    pos = pd.Index(D.s1_tab["s1"].values)
    n = len(pos)
    k = np.bincount(pos.get_indexer(D.s1[sel]), minlength=n)
    tp = np.bincount(pos.get_indexer(D.s1[sel & (D.y == 1)]), minlength=n)
    nt = D.s1_tab["n_truth"].values
    res = {}
    for c in (countries or list(D.s1_tab["country"].unique()) + ["ALL"]):
        m = np.ones(n, bool) if c == "ALL" else (D.s1_tab["country"].values == c)
        r = dict(f=macro_f05_counts(k[m], tp[m], nt[m]), pred=float(k[m].mean()), true=float(nt[m].mean()),
                 empty=float((k[m] == 0).mean()), single=float((nt[m] == 0).mean()),
                 P=float(tp[m].sum() / max(1, k[m].sum())), R=float(tp[m].sum() / max(1, nt[m].sum())))
        res[c] = r
        log(f"  [{tag}] {c:6s}: macro-F0.5 {r['f']:.4f} | predicted/S1 {r['pred']:.2f} vs true {r['true']:.2f} | "
            f"empty {r['empty']:.2%} vs singletons {r['single']:.2%} | pair P {r['P']:.4f} R {r['R']:.4f}")
    return res


def main():
    args = sys.argv[1:]
    opt = lambda k, d: args[args.index(k) + 1] if k in args else d
    groups = [g for g in opt("--groups", "").split(",") if g]
    prune = opt("--prune", None)
    tag = opt("--tag", "baseline")
    sib = None
    n_extra = len(STAGE2_EXTRA)
    if "--sib" in args:
        import siblings
        sib = siblings.sibling_features
        n_extra += len(siblings.SIB_NAMES)
    t0 = time.time()
    D = Data(opt("--pattern", DEFAULT_PATTERN), groups, n_extra)
    mem("after loading")
    log(f"pairs {len(D.y)}, positives {int(D.y.sum())}, sampled S1 {len(D.s1_tab)}, stage-1 features {len(D.feats1)}, "
        f"groups {groups}, prune {prune}, sib {sib is not None} ({time.time() - t0:.0f}s)")
    if prune:
        apply_prune(D, prune)
    rows_all = D.rows
    results = {}
    if "--cv" in args or "--final" in args:
        p1, p2 = oof_two_stage(D, rows_all, sib, "cv")
        cv_p1, cv_p2 = p1, p2
        p = calibrate_oof(D, rows_all, p2)
        results["cv"] = evaluate(D, rows_all, p, f"CV {tag}")
        results["cv_mr002"] = evaluate(D, rows_all, p, f"CV {tag}, miss_rate 0.02", miss_rate=0.02)
        pd.DataFrame({"s1": D.s1[rows_all], "cand": D.cand[rows_all], "s1_idx": D.local[rows_all, 0],
                      "c_idx": D.local[rows_all, 1], "country": D.ctry[rows_all], "fold": D.fold[rows_all],
                      "label": D.y[rows_all], "p1": p1[rows_all].astype(np.float32), "p2": p2[rows_all].astype(np.float32),
                      "p": p[rows_all].astype(np.float32)}).to_parquet(f"{WORK_DIR}/oof_{tag}.parquet", index=False)
    if "--loco" in args:
        for tr_c, te_c in (("US", "India"), ("India", "US")):
            t = time.time()
            rtr = rows_all[D.ctry[rows_all] == tr_c]
            rte = rows_all[D.ctry[rows_all] == te_c]
            p1, p2 = oof_two_stage(D, rtr, sib, f"loco {tr_c}->{te_c}")
            cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p2[rtr], D.y[rtr])
            k1 = len(D.feats1)
            ds1 = lgb.Dataset(D.X[:, :k1], D.y, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
            m1 = train_rows(ds1, rtr, R1)
            del ds1
            fill_stage2(D, rtr, p1[rtr], sib)
            ds2 = lgb.Dataset(D.X, D.y, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
            m2 = train_rows(ds2, rtr, R2)
            del ds2
            q1 = predict(m1, D.X, rte, k1)
            fill_stage2(D, rte, q1, sib)
            q = np.zeros(len(D.y))
            q[rte] = cal.predict(predict(m2, D.X, rte, D.X.shape[1]))
            results[f"loco_{te_c}"] = evaluate(D, rte, q, f"LOCO train {tr_c} -> {te_c}", countries=[te_c])[te_c]
            log(f"  LOCO {tr_c}->{te_c} done ({time.time() - t:.0f}s)")
    if "--final" in args:
        # cv_p1 / cv_p2 are the CV OOF predictions over rows_all
        k1 = len(D.feats1)
        ds1 = lgb.Dataset(D.X[:, :k1], D.y, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
        m1 = train_rows(ds1, rows_all, R1)
        del ds1
        fill_stage2(D, rows_all, cv_p1[rows_all], sib)
        ds2 = lgb.Dataset(D.X, D.y, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
        m2 = train_rows(ds2, rows_all, R2)
        del ds2
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(cv_p2[rows_all], D.y[rows_all])
        prune_model = None
        if prune and not prune.startswith("cfg:"):
            B = D.block_cols(pruner.PRUNE_FEATS)
            prune_model = pruner.fit(B.to_numpy(np.float32), D.y)
        feats2 = D.feats1 + STAGE2_EXTRA + (list(__import__("siblings").SIB_NAMES) if sib else [])
        imp = pd.Series(m2.feature_importance("gain"), index=feats2).sort_values(ascending=False)
        log("top 20 features (stage-2 gain): " + ", ".join(f"{k} {v / imp.sum():.1%}" for k, v in imp.head(20).items()))
        out = f"{WORK_DIR}/models_{tag}.pkl"
        with open(out, "wb") as f:
            pickle.dump({"m1": m1, "m2": m2, "cal": cal, "feats1": D.feats1, "feats2": feats2, "groups": groups,
                         "prune": prune, "pruner": prune_model, "sib": sib is not None, "cv": results.get("cv")}, f)
        log(f"saved {out}")
    with open(f"{WORK_DIR}/train_results_{tag}.json", "w") as f:
        json.dump(results, f, indent=1)
    log(f"total {time.time() - t0:.0f}s, peak RSS {peak_gb():.1f} GB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
