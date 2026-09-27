"""Macro-F0.5 of an OOF prediction file (work/oof_<tag>.parquet from train.py --cv) for any probability column,
decoded exactly as train.evaluate (one S1 per candidate, then the expected-F0.5 decoder). The denominators are ALL
sampled S1 of the training files (S1 without kept pairs count as empty predictions).
Usage: python oofeval.py TAG [TAG2 ...]   (prints each model's CV and, for 2+ tags, the mean-probability ensemble)"""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

from metric import macro_f05_counts
from model import decode
from paths import WORK_DIR

PATTERN = f"{WORK_DIR}/train_pairs_*_[01]_s1.parquet"


def s1_table(pattern=PATTERN):
    """s1 (train.py offset id), n_truth, country of every sampled S1 (ids offset per country as in train.Data)."""
    files = sorted(f for f in glob.glob(pattern) if re.search(r"train_pairs_[A-Za-z]+_\d+_s1\.parquet$", f))
    countries = sorted({re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1) for f in files})
    tabs = []
    for f in files:
        c = re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1)
        st = pd.read_parquet(f, columns=["s1_idx", "n_truth"])
        tabs.append(pd.DataFrame({"s1": st.s1_idx.values.astype(np.int64) + countries.index(c) * 10_000_000,
                                  "n_truth": st.n_truth.values, "country": c}))
    return pd.concat(tabs, ignore_index=True)


def score(oof, p, tab=None):
    """oof: DataFrame with s1, cand, label (train.py OOF file rows); p: probabilities aligned -> {country: F0.5}."""
    tab = s1_table() if tab is None else tab
    df = pd.DataFrame({"s1_idx": oof.s1.values, "c_idx": oof.cand.values, "p": np.asarray(p, dtype=np.float64)})
    sel = decode(df, "p")
    pos = pd.Index(tab.s1.values)
    n = len(pos)
    k = np.bincount(pos.get_indexer(oof.s1.values[sel]), minlength=n)
    tp = np.bincount(pos.get_indexer(oof.s1.values[sel & (oof.label.values == 1)]), minlength=n)
    nt = tab.n_truth.values
    out = {}
    for c in list(tab.country.unique()) + ["ALL"]:
        m = np.ones(n, bool) if c == "ALL" else tab.country.values == c
        out[c] = macro_f05_counts(k[m], tp[m], nt[m])
    return out


def main():
    tags = sys.argv[1:]
    tab = s1_table()
    oofs = [pd.read_parquet(f"{WORK_DIR}/oof_{t}.parquet", columns=["s1", "cand", "label", "p"]) for t in tags]
    for t, o in zip(tags, oofs):
        print(f"{t}: " + ", ".join(f"{k} {v:.4f}" for k, v in score(o, o.p.values, tab).items()))
    if len(oofs) >= 2:
        m = oofs[0][["s1", "cand", "label"]].copy()
        m["p0"] = oofs[0].p.values
        for i, o in enumerate(oofs[1:], 1):
            m = m.merge(o[["s1", "cand", "p"]].rename(columns={"p": f"p{i}"}), on=["s1", "cand"], how="inner")
        pm = m[[f"p{i}" for i in range(len(oofs))]].mean(axis=1).values
        print(f"shared pairs {len(m)} (of {[len(o) for o in oofs]})")
        print("ensemble (mean p): " + ", ".join(f"{k} {v:.4f}" for k, v in score(m, pm, tab).items()))


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
