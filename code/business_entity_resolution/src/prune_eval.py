"""Candidate-set size vs macro-F0.5 on the cached training pairs (work/train_pairs_*_0.parquet).
Usage: python prune_eval.py [--reuse]

1. Baseline = work/oof_<tag>.parquet from `train.py --cv` (GroupKFold by S1, 4 folds, stage 2 on OOF p1,
   isotonic calibration fitted on the other folds' OOF p2); its fold column is reused for the pruner.
2. Option A: tighter sub-configurations of blocking.CONFIG chosen on the block_eval pools at
   10/15/20/25 cands/S1, applied to the OOF pairs (per-blocker ranks recovered from rk_* / rev*_*).
3. Option B: a cheap pruner (LightGBM <= 50 trees, <= 31 leaves) on blocking-stage columns only,
   trained out-of-fold on the same folds; keep top-K or score >= t (at least 1, at most K_max).
Every setting restricts the OOF pairs to the kept set and re-decodes (one S1 per candidate, then
expected-F0.5); the models are not retrained. The smallest setting within 0.002 of the baseline's overall
macro-F0.5 is adopted: written to work/prune_choice.json (pruner.py syntax).
Usage: python prune_eval.py [oof tag=baseline] [--smoke]
"""
import itertools
import re
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.isotonic import IsotonicRegression
from sklearn.model_selection import GroupKFold

import block_select
from metric import macro_f05_counts
from model import STAGE1_FEATS, STAGE2_EXTRA, add_stage2_features, decode
from paths import WORK_DIR
import json

PATTERN = f"{WORK_DIR}/train_pairs_*_0" + ("_smoke" if "--smoke" in sys.argv else "") + ".parquet"
TAG = "_smoke" if "--smoke" in sys.argv else ""
N_FOLDS = 4
PRUNE_FEATS = ["sc_full", "sc_name", "sc_addr", "rk_full", "rk_name", "rk_addr", "rev1_full", "rev2_full",
               "rev1_name", "rev2_name", "revgap_full", "revgap_name", "gap_full", "gap_name", "gap_addr",
               "hit_full", "hit_addr", "hit_rev_full", "hit_fwd_full", "hit_rev_addr", "hit_fwd_addr", "hit_stname",
               "n_cand"]
PRUNE_PARAMS = dict(objective="binary", learning_rate=0.2, num_leaves=31, min_data_in_leaf=200, feature_fraction=0.9,
                    bagging_fraction=0.8, bagging_freq=1, verbose=-1, num_threads=16)
PRUNE_TREES = 50


def log(m):
    print(m, flush=True)


def load_block_cols(files):
    parts = [pq.read_table(f, columns=PRUNE_FEATS).to_pandas() for f in files]
    return pd.concat(parts, ignore_index=True)


def oof_baseline(X, y, s1, folds, models):
    k1 = len(STAGE1_FEATS)
    r1, r2 = models["m1"].num_trees(), models["m2"].num_trees()
    log(f"baseline: stage 1 {r1} rounds, stage 2 {r2} rounds, {N_FOLDS} folds")
    ds1 = lgb.Dataset(X[:, :k1], y, free_raw_data=False, params={"max_bin": PARAMS["max_bin"]}).construct()
    oof1 = np.zeros(len(y))
    for i, (a, b) in enumerate(folds):
        t = time.time()
        m = lgb.train(PARAMS, ds1.subset(a), r1)
        oof1[b] = predict_rows(m, X, b, k1)
        log(f"  stage-1 fold {i} ({time.time() - t:.0f}s)")
    del ds1
    st2 = add_stage2_features(pd.DataFrame({"s1_idx": s1}), oof1)
    for j, c in enumerate(STAGE2_EXTRA):
        X[:, k1 + j] = st2[c].values
    del st2
    ds2 = lgb.Dataset(X, y, free_raw_data=False, params={"max_bin": PARAMS["max_bin"]}).construct()
    oof2 = np.zeros(len(y))
    for i, (a, b) in enumerate(folds):
        t = time.time()
        m = lgb.train(PARAMS, ds2.subset(a), r2)
        oof2[b] = predict_rows(m, X, b, X.shape[1])
        log(f"  stage-2 fold {i} ({time.time() - t:.0f}s)")
    del ds2
    p = np.zeros(len(y))
    fold_of = np.empty(len(y), dtype=np.int8)
    for i, (a, b) in enumerate(folds):
        fold_of[b] = i
    for i, (a, b) in enumerate(folds):  # calibration fitted out-of-fold
        cal = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(oof2[a], y[a])
        p[b] = cal.predict(oof2[b])
    return p, oof1, fold_of


def pruner_oof(B, y, folds):
    Xp = B[PRUNE_FEATS].to_numpy(np.float32)
    score = np.zeros(len(y))
    for i, (a, b) in enumerate(folds):
        m = lgb.train(PRUNE_PARAMS, lgb.Dataset(Xp[a], y[a]), PRUNE_TREES)
        score[b] = m.predict(Xp[b])
    imp = pd.Series(m.feature_importance("gain"), index=PRUNE_FEATS).sort_values(ascending=False)
    log("pruner gain (last fold): " + ", ".join(f"{k} {v / imp.sum():.0%}" for k, v in imp.head(8).items()))
    return score


def rank_within(s1, score):
    """1-based rank of each pair by descending score within its S1."""
    order = np.lexsort((-score, s1))
    ss = s1[order]
    start = np.r_[0, np.flatnonzero(ss[1:] != ss[:-1]) + 1]
    first = np.repeat(start, np.diff(np.r_[start, len(ss)]))
    rk = np.empty(len(s1), dtype=np.int32)
    rk[order] = np.arange(len(ss)) - first + 1
    return rk


class Evaluator:
    def __init__(self, s1, cand, y, ctry, p, s1_tab):
        self.s1, self.cand, self.y, self.ctry, self.p, self.tab = s1, cand, y, ctry, p, s1_tab
        self.pos = pd.Index(s1_tab["s1"].values)
        self.idx = self.pos.get_indexer(s1)
        self.base = None

    def __call__(self, keep):
        sub = np.flatnonzero(keep)
        df = pd.DataFrame({"s1_idx": self.s1[sub], "c_idx": self.cand[sub], "p": self.p[sub]})
        sel = np.zeros(len(self.y), dtype=bool)
        sel[sub[decode(df, "p")]] = True
        n = len(self.tab)
        k = np.bincount(self.idx[sel], minlength=n)
        tp = np.bincount(self.idx[sel & (self.y == 1)], minlength=n)
        kept = np.bincount(self.idx[keep], minlength=n)
        kept_tp = np.bincount(self.idx[keep & (self.y == 1)], minlength=n)
        nt = self.tab["n_truth"].values
        out = {}
        for c in ("India", "US", "ALL"):
            m = np.ones(n, bool) if c == "ALL" else (self.tab["country"].values == c)
            out[c] = dict(f=macro_f05_counts(k[m], tp[m], nt[m]), cands=kept[m].mean(),
                          p99=float(np.percentile(kept[m], 99)), recall=kept_tp[m].sum() / nt[m].sum(),
                          pred=k[m].mean(), empty=(k[m] == 0).mean())
        return out


def main():
    t0 = time.time()
    tag = next((a for a in sys.argv[1:] if not a.startswith("--")), "baseline" + TAG)
    o = pd.read_parquet(f"{WORK_DIR}/oof_{tag}.parquet")
    files = [f for f in sorted(__import__("glob").glob(PATTERN)) if not f.endswith("_s1.parquet")]
    B = load_block_cols(files)
    assert len(B) == len(o), "OOF rows must be the full (unpruned) training pairs in file order"
    s1, cand, y, ctry, p = o["s1"].values, o["cand"].values, o["label"].values.astype(np.int8), o["country"].values,         o["p"].values.astype(np.float64)
    folds = [(np.flatnonzero(o["fold"].values != i), np.flatnonzero(o["fold"].values == i)) for i in range(N_FOLDS)]
    tabs = []
    for f in files:
        country = re.search(r"train_pairs_([A-Za-z]+)_", f).group(1)
        m = o["country"].values == country
        off = int((o["s1"].values[m] - o["s1_idx"].values[m]).min())
        st = pd.read_parquet(f.replace(".parquet", "_s1.parquet"))
        tabs.append(pd.DataFrame({"s1": st["s1_idx"].values.astype(np.int64) + off, "n_truth": st["n_truth"].values,
                                  "country": country}))
    s1_tab = pd.concat(tabs, ignore_index=True)
    log(f"{len(y)} pairs, {len(s1_tab)} sampled S1, baseline OOF {tag} ({time.time() - t0:.0f}s)")
    ev = Evaluator(s1, cand, y, ctry, p, s1_tab)
    rows = []

    def add(option, setting, keep, machine=None):
        t = time.time()
        r = ev(keep)
        rows.append((option, setting, r, machine))
        log(f"  {option:9s} {setting:34s} cands India {r['India']['cands']:5.1f} US {r['US']['cands']:5.1f} "
            f"p99 {r['ALL']['p99']:5.0f} | F0.5 India {r['India']['f']:.4f} US {r['US']['f']:.4f} "
            f"ALL {r['ALL']['f']:.4f} | recall {r['ALL']['recall']:.4f} ({time.time() - t:.0f}s)")

    add("baseline", "CONFIG (all candidates)", np.ones(len(y), dtype=bool))

    # ---- option A: sub-configurations of CONFIG
    # forward rank over all S2/S3 = rank among the S1's candidates (every better-scoring record is itself a
    # forward candidate); "min" ranking so that tied cosines (identical addresses) do not push pairs past K
    g = pd.DataFrame({"s1": s1, "f": B["sc_full"].values, "a": B["sc_addr"].values}).groupby("s1")
    rk_full = g["f"].rank(ascending=False, method="min").values
    rk_addr = g["a"].rank(ascending=False, method="min").values
    del g
    tol = 1e-5
    rev_rank = np.where(np.abs(B["sc_full"].values - B["rev1_full"].values) < tol, 1,
                        np.where(np.abs(B["sc_full"].values - B["rev2_full"].values) < tol, 2, 3))
    hrf, hff, hra, hfa, hst = (B[c].values.astype(bool) for c in
                               ("hit_rev_full", "hit_fwd_full", "hit_rev_addr", "hit_fwd_addr", "hit_stname"))
    log(f"rank recovery check: forward-full pairs with rk_full > 30: {int((hff & (rk_full > 30)).sum())}, "
        f"forward-addr pairs with rk_addr > 5: {int((hfa & (rk_addr > 5)).sum())}, "
        f"reverse-full rank distribution {np.bincount(rev_rank[hrf])[1:].tolist()}")

    def sub_mask(cuts):
        m = np.zeros(len(y), dtype=bool)
        m |= hrf & (rev_rank <= cuts.get("rev_full", 0))
        m |= hff & (rk_full <= cuts.get("fwd_full", 0))
        if cuts.get("rev_addr"):
            m |= hra
        if cuts.get("stname"):
            m |= hst
        m |= hfa & (rk_addr <= cuts.get("fwd_addr", 0))
        return m

    sels = {c: block_select.Sel(*block_select.load(c, "20000")) for c in ("India", "US")}
    grid = {"rev_full": [1, 2, 3], "rev_addr": [0, 1], "stname": [0, 1], "fwd_full": [0, 3, 5, 8, 10, 15, 20, 30],
            "fwd_addr": [0, 1, 3, 5]}
    cands = []
    for combo in itertools.product(*grid.values()):
        cuts = dict(zip(grid, combo))
        st = [S.stats(cuts) for S in sels.values()]
        cands.append((cuts, float(np.mean([r for r, _ in st])), max(k for _, k in st)))
    for budget in (10, 15, 20, 25):
        ok = [c for c in cands if c[2] <= budget]
        cuts, rec, k = max(ok, key=lambda c: c[1])
        log(f"option A @ {budget}: {block_select.fmt(cuts)} (pools: mean recall {rec:.4f}, max cands {k:.1f})")
        add("A", f"<={budget}: {block_select.fmt(cuts)}".replace("rev_", "r").replace("fwd_", "f"), sub_mask(cuts),
            "cfg:" + ",".join(f"{k}={v}" for k, v in cuts.items() if v))

    # ---- option B: pruner
    t = time.time()
    score = pruner_oof(B, y, folds)
    prk = rank_within(s1, score)
    log(f"pruner OOF trained in {time.time() - t:.0f}s")
    idx = ev.idx
    nt = s1_tab["n_truth"].values
    for c in ("India", "US"):
        m = ctry == c
        mt = s1_tab["country"].values == c
        rec = {K: (y[m] & (prk[m] <= K)).sum() / nt[mt].sum() for K in (1, 2, 3, 5, 8, 10, 15, 20)}
        log(f"pruner OOF recall@K {c}: " + ", ".join(f"@{K} {v:.4f}" for K, v in rec.items())
            + f" (all candidates {y[m].sum() / nt[mt].sum():.4f})")
    for K in (3, 5, 8, 10, 15):
        add("B top-K", f"K={K}", prk <= K, f"top:{K}")
    for kmax in (8, 10, 15):
        for th in (0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3):
            add("B thresh", f"score>={th}, min 1, max {kmax}", ((score >= th) | (prk == 1)) & (prk <= kmax),
                f"th:{th}:{kmax}")

    # ---- summary table
    base = rows[0][2]["ALL"]["f"]
    best = None
    for opt, sett, r, mach in rows[1:]:
        if r["ALL"]["f"] >= base - 0.002 and (best is None or r["ALL"]["cands"] < best[2]["ALL"]["cands"]):
            best = (opt, sett, r, mach)
    log("\n| option | setting | cands/S1 India | cands/S1 US | p99 | F0.5 India | F0.5 US | F0.5 all | delta all | recall | pred/S1 | empty |")
    log("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for opt, sett, r, mach in rows:
        mark = " **<- smallest within 0.002**" if best and (opt, sett) == best[:2] else ""
        log(f"| {opt} | {sett}{mark} | {r['India']['cands']:.1f} | {r['US']['cands']:.1f} | {r['ALL']['p99']:.0f} | "
            f"{r['India']['f']:.4f} | {r['US']['f']:.4f} | {r['ALL']['f']:.4f} | {r['ALL']['f'] - base:+.4f} | "
            f"{r['ALL']['recall']:.4f} | {r['ALL']['pred']:.2f} | {r['ALL']['empty']:.2%} |")
    pd.DataFrame({"s1": s1, "cand": cand, "score": score.astype(np.float32), "prk": prk}).to_parquet(
        f"{WORK_DIR}/pruner_oof_{tag}.parquet", index=False)
    choice = dict(setting=best[3], option=best[0], label=best[1], baseline_f=base, f=best[2]["ALL"]["f"],
                  delta=best[2]["ALL"]["f"] - base, cands_india=best[2]["India"]["cands"], cands_us=best[2]["US"]["cands"],
                  p99=best[2]["ALL"]["p99"], oof=tag)
    with open(f"{WORK_DIR}/prune_choice{TAG}.json", "w") as f:
        json.dump(choice, f, indent=1)
    log(f"ADOPTED: {choice}")
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
