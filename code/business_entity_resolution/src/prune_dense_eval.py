"""Pruner settings on the dense-augmented training caches (train_pairs_<country>_1[01].parquet), with the dense
pruner features (pruner.PRUNE_FEATS + features.DENSE_INFILE; train.py --prune-dense). The pruner is trained
out-of-fold on the same folds as train.py (GroupKFold by S1 over all pairs). For each setting: kept cands/S1,
positives kept (share of the positives among the candidates) and recall after pruning (share of all true links of
the sampled S1). Picks the setting with the best positive retention at <= MAX_CANDS kept cands/S1 (mean over
countries) -> work/prune_choice_dense.json.
Usage: python prune_dense_eval.py [--pattern GLOB] [--max-cands 9]"""
import glob
import json
import os
import re
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold

import pruner
from features import DENSE_INFILE
from paths import WORK_DIR

SETTINGS = ["th:0.01:12", "th:0.005:12", "th:0.005:14", "th:0.003:14", "th:0.003:16", "th:0.002:16", "th:0.01:14",
            "th:0.02:12", "top:8", "top:9", "top:10"]


def main():
    args = sys.argv[1:]
    pattern = args[args.index("--pattern") + 1] if "--pattern" in args else f"{WORK_DIR}/train_pairs_*_1[01].parquet"
    max_c = float(args[args.index("--max-cands") + 1]) if "--max-cands" in args else 9.0
    files = [f for f in sorted(glob.glob(pattern)) if re.search(r"train_pairs_[A-Za-z]+_\d+\.parquet$", f)]
    feats = pruner.PRUNE_FEATS + DENSE_INFILE
    countries = sorted({re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1) for f in files})
    t0 = time.time()
    sizes = [pq.ParquetFile(f).metadata.num_rows for f in files]
    n = sum(sizes)
    Xp = np.empty((n, len(feats)), dtype=np.float32)
    y, s1, ctry = np.empty(n, np.int8), np.empty(n, np.int64), np.empty(n, np.int8)
    ntruth = {}
    o = 0
    for f, m in zip(files, sizes):
        c = re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1)
        ci = countries.index(c)
        t = pq.read_table(f, columns=["s1_idx", "label"])
        s1[o:o + m] = t["s1_idx"].to_numpy().astype(np.int64) + ci * 10_000_000
        y[o:o + m] = t["label"].to_numpy()
        ctry[o:o + m] = ci
        for j, col in enumerate(feats):
            Xp[o:o + m, j] = pq.read_table(f, columns=[col])[col].to_numpy()
        st = pd.read_parquet(f.replace(".parquet", "_s1.parquet"))
        ntruth[c] = ntruth.get(c, 0) + int(st.n_truth.sum())
        ntruth[c + "_s1"] = ntruth.get(c + "_s1", 0) + len(st)
        o += m
        print(f"{os.path.basename(f)}: {m} pairs, {int(t['label'].to_numpy().sum())} positives", flush=True)
    fold = np.empty(n, dtype=np.int8)
    for i, (_, b) in enumerate(GroupKFold(n_splits=4).split(np.zeros(n), groups=s1)):
        fold[b] = i
    ds = lgb.Dataset(Xp, y, free_raw_data=True).construct()
    score = np.zeros(n)
    for i in range(4):
        tr, te = np.flatnonzero(fold != i), np.flatnonzero(fold == i)
        mdl = lgb.train(pruner.PRUNE_PARAMS, ds.subset(tr), pruner.PRUNE_TREES)
        for a in range(0, len(te), 2_000_000):
            score[te[a:a + 2_000_000]] = mdl.predict(Xp[te[a:a + 2_000_000]])
    del ds
    imp = pd.Series(mdl.feature_importance("gain"), index=feats).sort_values(ascending=False)
    print("pruner gain (last fold): " + ", ".join(f"{k} {v / imp.sum():.1%}" for k, v in imp.head(12).items()))
    print(f"OOF pruner done ({time.time() - t0:.0f}s)")
    df = pd.DataFrame({"s1_idx": s1})
    rows = []
    for st in SETTINGS:
        keep = pruner.keep_mask(df, st, score)
        r = {"setting": st}
        for ci, c in enumerate(countries):
            m = ctry == ci
            r[f"cands_{c}"] = keep[m].sum() / ntruth[c + "_s1"]
            r[f"pos_kept_{c}"] = y[m & keep].sum() / max(1, y[m].sum())
            r[f"recall_{c}"] = y[m & keep].sum() / ntruth[c]
        r["cands"] = np.mean([r[f"cands_{c}"] for c in countries])
        r["pos_kept"] = np.mean([r[f"pos_kept_{c}"] for c in countries])
        rows.append(r)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(R.round(4).to_string(index=False))
    ok = R[R.cands <= max_c]
    best = ok.sort_values("pos_kept", ascending=False).iloc[0] if len(ok) else R.sort_values("cands").iloc[0]
    print(f"CHOICE (best positive retention at <= {max_c} cands/S1): {best.setting} "
          f"({best.cands:.2f} cands/S1, positives kept {best.pos_kept:.4f})")
    with open(f"{WORK_DIR}/prune_choice_dense.json", "w") as f:
        json.dump({"setting": best.setting, "cands": float(best.cands), "pos_kept": float(best.pos_kept),
                   "table": R.to_dict(orient="records")}, f, indent=1)


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
