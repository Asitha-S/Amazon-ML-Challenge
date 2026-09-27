"""Two-stage LightGBM on the cached training pairs (build_pairs.py + append_features.py). Usage:
    python train.py [--cv] [--loco] [--final] [--groups C,B] [--group-version B=3] [--prune SETTING] [--sib] [--tag T]
                    [--pattern GLOB] [--ce2] [--lgb num_leaves=255,min_data_in_leaf=50,learning_rate=0.05]
                    [--rounds-mult 2] [--prune-dense] [--pseudo-loco]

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
  --ce2   : add the stage-2 cross-encoder collective features (model.STAGE2_CE; needs group CE).
  --lgb / --rounds-mult : override LightGBM parameters of both stages / multiply R1 and R2.
  --pseudo-loco : LOCO US -> India only, then the same with confident India pairs (p >= 0.99 / <= 0.01, weight 0.5)
                  added to the US training set (France pseudo-label proxy); results loco_India / loco_pl_India.
  --prune-dense : the pruner also uses the dense columns (features.DENSE_INFILE) of the dense-augmented caches
                  (build_dense.py: train_pairs_<country>_1[01]); models remember prune_feats and cands_suffix "_d".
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
from model import STAGE1_FEATS, STAGE2_CE, STAGE2_EXTRA, add_stage2_features, decode, stage2_ce_features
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
    """Cached training pairs -> one F-ordered float32 matrix + row metadata. Pruning (optional) is decided
    first, on all pairs (light metadata + blocking columns; OOF pruner scores on the global folds), and feature
    columns are then read one at a time for the KEPT rows only (peak RAM ~ kept rows, not all pairs)."""

    def __init__(self, pattern, groups, n_extra_stage2, prune=None, keep_prune_data=False, prune_feats=None):
        files = [f for f in sorted(glob.glob(pattern)) if re.search(r"train_pairs_[A-Za-z]+_\d+(_smoke)?\.parquet$", f)]
        self.files = files
        self.feats1 = stage1_features(groups)
        self.prune_feats = list(prune_feats or pruner.PRUNE_FEATS)
        # 1. light metadata of all pairs. Ids are offset per COUNTRY (not per file), so the same S2/S3 record in
        #    two sample files (seed 0 / seed 1) is the same candidate; the S1 samples of the files are disjoint.
        ys, s1s, cands, ccodes, locs, tabs, sizes, ws = [], [], [], [], [], [], [], []
        countries = sorted({re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1) for f in files})
        for f in files:
            assert cache.valid(f), f"{f} is stale for code hash {cache.code_hash()}"
            country = re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1)
            ci = countries.index(country)
            off1, off23 = ci * 10_000_000, ci * 100_000_000
            t = pq.read_table(f, columns=["label", "s1_idx", "c_idx"])
            m = t.num_rows
            # pseudo-labelled files (build_frpl.py) carry a sample weight; real training pairs weigh 1
            ws.append(pq.read_table(f, columns=["pl_weight"])["pl_weight"].to_numpy().astype(np.float32)
                      if "pl_weight" in pq.ParquetFile(f).schema_arrow.names else np.ones(m, dtype=np.float32))
            loc = np.stack([t["s1_idx"].to_numpy(), t["c_idx"].to_numpy()], axis=1).astype(np.int32)
            ys.append(t["label"].to_numpy().astype(np.int8))
            s1s.append(loc[:, 0].astype(np.int64) + off1)
            cands.append(loc[:, 1].astype(np.int64) + off23)
            ccodes.append(np.full(m, ci, dtype=np.int8))
            locs.append(loc)
            st = pd.read_parquet(f.replace(".parquet", "_s1.parquet"))
            st["s1"] = st["s1_idx"].astype(np.int64) + off1
            st["country"] = country
            tabs.append(st[["s1", "s1_idx", "n_truth", "country"]])
            sizes.append(m)
            log(f"  {os.path.basename(f)}: {m} pairs, {len(st)} sampled S1, {int(ys[-1].sum())} positives")
        y, s1 = np.concatenate(ys), np.concatenate(s1s)
        n = len(y)
        self.s1_tab = pd.concat(tabs, ignore_index=True)
        assert self.s1_tab["s1"].is_unique, "S1 samples of the files overlap (use build_pairs --exclude-seed)"
        # 2. one fold assignment per S1, on all pairs
        fold = np.empty(n, dtype=np.int8)
        for i, (_, b) in enumerate(GroupKFold(n_splits=N_FOLDS).split(np.zeros(n), groups=s1)):
            fold[b] = i
        # 3. pruning on all pairs (one binned Dataset, folds via subset: no raw copies)
        keep = np.ones(n, dtype=bool)
        self.prune_fit = None
        if prune:
            if prune.startswith("cfg:"):
                B = pd.concat([pq.read_table(f, columns=self.prune_feats).to_pandas() for f in files], ignore_index=True)
                B["s1_idx"] = s1
                keep = pruner.keep_mask(B, prune, None)
                del B
            else:
                Xp = np.empty((n, len(self.prune_feats)), dtype=np.float32)
                o = 0
                for f, m in zip(files, sizes):
                    for j, c in enumerate(self.prune_feats):
                        Xp[o:o + m, j] = pq.read_table(f, columns=[c])[c].to_numpy()
                    o += m
                dsp = lgb.Dataset(Xp, y, free_raw_data=True).construct()
                score = np.zeros(n)
                for i in range(N_FOLDS):
                    tr, te = np.flatnonzero(fold != i), np.flatnonzero(fold == i)
                    mdl = lgb.train(pruner.PRUNE_PARAMS, dsp.subset(tr), pruner.PRUNE_TREES)
                    for a in range(0, len(te), 2_000_000):
                        score[te[a:a + 2_000_000]] = mdl.predict(Xp[te[a:a + 2_000_000]])
                del dsp
                if keep_prune_data:
                    self.prune_fit = (Xp, y)
                del Xp
                keep = pruner.keep_mask(pd.DataFrame({"s1_idx": s1}), prune, score)
            log(f"pruning {prune}: kept {int(keep.sum())} of {n} pairs ({keep.sum() / len(self.s1_tab):.2f}/S1), "
                f"positives kept {y[keep].sum() / y.sum():.4f}")
        kept = np.flatnonzero(keep)
        self.n_all, self.y_all_pos = n, int(y.sum())
        self.y, self.s1, self.fold = y[kept], s1[kept], fold[kept]
        self.w = np.concatenate(ws)[kept]
        self.has_pl = bool((self.w != 1).any())
        self.cand = np.concatenate(cands)[kept]
        self.ctry = np.asarray(countries, dtype=object)[np.concatenate(ccodes)[kept]]
        self.local = np.concatenate(locs)[kept]
        # 4. features of the kept rows, column by column
        k1 = len(self.feats1)
        self.X = np.empty((len(kept), k1 + n_extra_stage2), dtype=np.float32, order="F")
        base_cols = [c for c in self.feats1 if not any(c in GROUPS[g]["names"] for g in groups)]
        starts = np.r_[0, np.cumsum(sizes)]
        for fi, f in enumerate(files):
            lo, hi = np.searchsorted(kept, [starts[fi], starts[fi + 1]])
            idx = kept[lo:hi] - starts[fi]
            srcs = [(f, base_cols, None)] + [(f, GROUPS[g]["names"], None) if GROUPS[g].get("infile") else
                                             (cache.group_path(f, g, "train"), GROUPS[g]["names"], GROUPS[g].get("version", 1))
                                             for g in groups]
            for path, cols, ver in srcs:
                ok = cache.valid(path, rows=sizes[fi]) if ver is None else cache.group_valid(path, sizes[fi], ver)
                assert ok, f"{path} missing, stale or wrong group version: run append_features.py"
                for c in cols:
                    self.X[lo:hi, self.feats1.index(c)] = pq.read_table(path, columns=[c])[c].to_numpy()[idx]
        if prune:  # string group features over the kept pairs (predict.py computes them the same way)
            for col, name in (("n_tsr", "gap_tsr"), ("a_tsr", "gap_atsr")):
                j, jg = self.feats1.index(col), self.feats1.index(name)
                self.X[:, jg] = pd.Series(self.X[:, j]).groupby(self.s1).transform("max").values - self.X[:, j]
        self.rows = np.arange(len(kept))


def train_rows(ds, rows, rounds):
    return lgb.train(PARAMS, ds.subset(np.sort(rows)), rounds)


def predict(m, X, rows, k, chunk=1_000_000):
    out = np.empty(len(rows))
    for a in range(0, len(rows), chunk):
        out[a:a + chunk] = m.predict(X[rows[a:a + chunk], :k])
    return out


CE2 = False  # --ce2


def fill_stage2(D, rows, p1, sib=None):
    """Stage-2 extra columns for rows (complete S1 groups) from p1: STAGE2_EXTRA, [SIB_NAMES], [STAGE2_CE]."""
    k1 = len(D.feats1)
    st2 = add_stage2_features(pd.DataFrame({"s1_idx": D.s1[rows]}), p1)
    for j, c in enumerate(STAGE2_EXTRA):
        D.X[rows, k1 + j] = st2[c].values
    o = k1 + len(STAGE2_EXTRA)
    if sib is not None:
        S = sib(D, rows, p1)
        for j, c in enumerate(S.columns):
            D.X[rows, o + j] = S[c].values
        o += S.shape[1]
    if CE2:
        S = stage2_ce_features(D.s1[rows], p1, D.X[rows, D.feats1.index("ce_score")])
        for j, c in enumerate(STAGE2_CE):
            D.X[rows, o + j] = S[c].values


def oof_two_stage(D, rows, sib=None, tag="", y=None, w=None):
    """Stage-1 OOF p1 and stage-2 OOF p2 over `rows` using the global folds restricted to them.
    y / w: training labels / sample weights (default D.y, unweighted; --pseudo-loco passes pseudo-labels)."""
    k1 = len(D.feats1)
    y = D.y if y is None else y
    mem(f"{tag} before stage-1 Dataset")
    ds1 = lgb.Dataset(D.X[:, :k1], y, weight=w, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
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
    ds2 = lgb.Dataset(D.X, y, weight=w, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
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
    global CE2, R1, R2
    args = sys.argv[1:]
    opt = lambda k, d: args[args.index(k) + 1] if k in args else d
    for kv in [x for x in opt("--lgb", "").split(",") if x]:
        k, v = kv.split("=")
        PARAMS[k] = type(PARAMS[k])(v) if k in PARAMS else float(v)
    R1, R2 = int(R1 * float(opt("--rounds-mult", 1))), int(R2 * float(opt("--rounds-mult", 1)))
    log(f"LightGBM {PARAMS}; R1 {R1}, R2 {R2}")
    groups = [g for g in opt("--groups", "").split(",") if g]
    for gv in [x for x in opt("--group-version", "").split(",") if x]:  # e.g. B=3: train on that group version
        g, v = gv.split("=")
        GROUPS[g]["version"] = int(v)
        log(f"feature group {g}: version {v}")
    prune = opt("--prune", None)
    tag = opt("--tag", "baseline")
    sib = None
    n_extra = len(STAGE2_EXTRA)
    if "--sib" in args:
        import siblings
        sib = siblings.sibling_features
        n_extra += len(siblings.SIB_NAMES)
    if "--ce2" in args:
        assert any("ce_score" in GROUPS[g]["names"] for g in groups), "--ce2 needs a group with ce_score (CE / CEL)"
        CE2 = True
        n_extra += len(STAGE2_CE)
    t0 = time.time()
    from features import DENSE_INFILE
    prune_feats = pruner.PRUNE_FEATS + DENSE_INFILE if "--prune-dense" in args else pruner.PRUNE_FEATS
    D = Data(opt("--pattern", DEFAULT_PATTERN), groups, n_extra, prune, keep_prune_data="--final" in args,
             prune_feats=prune_feats)
    mem("after loading")
    log(f"pairs {len(D.y)}, positives {int(D.y.sum())}, sampled S1 {len(D.s1_tab)}, stage-1 features {len(D.feats1)}, "
        f"groups {groups}, prune {prune}, sib {sib is not None} ({time.time() - t0:.0f}s)")
    rows_all = D.rows
    results = {}
    W = D.w if D.has_pl else None  # sample weights only when pseudo-labelled pairs are present
    rows_cal = rows_all[D.w[rows_all] == 1] if D.has_pl else rows_all  # calibration on true labels only
    if D.has_pl:
        log(f"pseudo-labelled pairs: {int((D.w != 1).sum())} (weight {float(D.w[D.w != 1].mean()):.2f}); "
            f"calibration on {len(rows_cal)} true-label pairs")
    if "--cv" in args or "--final" in args:
        p1, p2 = oof_two_stage(D, rows_all, sib, "cv", w=W)
        cv_p1, cv_p2 = p1, p2
        p = calibrate_oof(D, rows_cal, p2)
        results["cv"] = evaluate(D, rows_all, p, f"CV {tag}")
        results["cv_mr002"] = evaluate(D, rows_all, p, f"CV {tag}, miss_rate 0.02", miss_rate=0.02)
        pd.DataFrame({"s1": D.s1[rows_all], "cand": D.cand[rows_all], "s1_idx": D.local[rows_all, 0],
                      "c_idx": D.local[rows_all, 1], "country": D.ctry[rows_all], "fold": D.fold[rows_all],
                      "label": D.y[rows_all], "p1": p1[rows_all].astype(np.float32), "p2": p2[rows_all].astype(np.float32),
                      "p": p[rows_all].astype(np.float32)}).to_parquet(f"{WORK_DIR}/oof_{tag}.parquet", index=False)
    def loco_fit(rows_fit, rte, rcal, tag_, y=None, w=None):
        """Two-stage fit on rows_fit (labels y, weights w), isotonic on the OOF p2 of rcal (true labels), scores rte."""
        yy = D.y if y is None else y
        p1, p2 = oof_two_stage(D, rows_fit, sib, tag_, y=yy, w=w)
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(p2[rcal], D.y[rcal])
        k1 = len(D.feats1)
        ds1 = lgb.Dataset(D.X[:, :k1], yy, weight=w, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
        m1 = train_rows(ds1, rows_fit, R1)
        del ds1
        fill_stage2(D, rows_fit, p1[rows_fit], sib)
        ds2 = lgb.Dataset(D.X, yy, weight=w, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
        m2 = train_rows(ds2, rows_fit, R2)
        del ds2
        q1 = predict(m1, D.X, rte, k1)
        fill_stage2(D, rte, q1, sib)
        q = np.zeros(len(D.y))
        q[rte] = cal.predict(predict(m2, D.X, rte, D.X.shape[1]))
        return q

    if "--loco" in args or "--pseudo-loco" in args:
        pairs = (("US", "India"), ("India", "US")) if "--loco" in args else (("US", "India"),)
        for tr_c, te_c in pairs:
            t = time.time()
            rtr = rows_all[D.ctry[rows_all] == tr_c]
            rte = rows_all[D.ctry[rows_all] == te_c]
            q = loco_fit(rtr, rte, rtr, f"loco {tr_c}->{te_c}")
            results[f"loco_{te_c}"] = evaluate(D, rte, q, f"LOCO train {tr_c} -> {te_c}", countries=[te_c])[te_c]
            log(f"  LOCO {tr_c}->{te_c} done ({time.time() - t:.0f}s)")
            if "--pseudo-loco" in args and tr_c == "US":
                # France pseudo-label proxy: confident target-country pairs (p >= 0.99 -> 1, p <= 0.01 -> 0, weight
                # 0.5) join the source training set; retrain; re-score the target country (calibration: source only)
                t = time.time()
                pl = rte[(q[rte] >= 0.99) | (q[rte] <= 0.01)]
                y2 = D.y.copy()
                y2[pl] = (q[pl] >= 0.99).astype(D.y.dtype)
                w = np.ones(len(D.y), dtype=np.float32)
                w[pl] = 0.5
                wrong = int((y2[pl] != D.y[pl]).sum())
                log(f"  pseudo-labels: {len(pl)} of {len(rte)} {te_c} pairs ({int(y2[pl].sum())} positive), "
                    f"{wrong} disagree with the true labels ({wrong / max(1, len(pl)):.2%})")
                q2 = loco_fit(np.sort(np.concatenate([rtr, pl])), rte, rtr, f"pl {tr_c}->{te_c}", y=y2, w=w)
                r = evaluate(D, rte, q2, f"LOCO+pseudo-labels train {tr_c} -> {te_c}", countries=[te_c])[te_c]
                results[f"loco_pl_{te_c}"] = r
                log(f"  pseudo-label proxy: {te_c} {results[f'loco_{te_c}']['f']:.4f} -> {r['f']:.4f} "
                    f"({r['f'] - results[f'loco_{te_c}']['f']:+.4f}; GO needs >= +0.002) ({time.time() - t:.0f}s)")
    if "--final" in args:
        # cv_p1 / cv_p2 are the CV OOF predictions over rows_all
        k1 = len(D.feats1)
        ds1 = lgb.Dataset(D.X[:, :k1], D.y, weight=W, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
        m1 = train_rows(ds1, rows_all, R1)
        del ds1
        fill_stage2(D, rows_all, cv_p1[rows_all], sib)
        ds2 = lgb.Dataset(D.X, D.y, weight=W, free_raw_data=True, params={"max_bin": PARAMS["max_bin"]}).construct()
        m2 = train_rows(ds2, rows_all, R2)
        del ds2
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(cv_p2[rows_cal], D.y[rows_cal])
        prune_model = None
        if prune and not prune.startswith("cfg:"):
            prune_model = pruner.fit(*D.prune_fit)  # all training pairs (not only the kept ones)
        feats2 = D.feats1 + STAGE2_EXTRA + (list(__import__("siblings").SIB_NAMES) if sib else []) + (STAGE2_CE if CE2 else [])
        imp = pd.Series(m2.feature_importance("gain"), index=feats2).sort_values(ascending=False)
        log("top 20 features (stage-2 gain): " + ", ".join(f"{k} {v / imp.sum():.1%}" for k, v in imp.head(20).items()))
        out = f"{WORK_DIR}/models_{tag}.pkl"
        with open(out, "wb") as f:
            pickle.dump({"m1": m1, "m2": m2, "cal": cal, "feats1": D.feats1, "feats2": feats2, "groups": groups,
                         "group_versions": {g: GROUPS[g].get("version", 1) for g in groups}, "prune": prune, "pruner": prune_model, "prune_feats": D.prune_feats, "sib": sib is not None, "ce2": CE2,
                         "params": dict(PARAMS), "cands_suffix": "_d" if "--prune-dense" in args or "DI" in groups else "",
                         "rounds": (R1, R2), "cv": results.get("cv")}, f)
        log(f"saved {out}")
    with open(f"{WORK_DIR}/train_results_{tag}.json", "w") as f:
        json.dump(results, f, indent=1)
    log(f"total {time.time() - t0:.0f}s, peak RSS {peak_gb():.1f} GB")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
