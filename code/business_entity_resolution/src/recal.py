"""Per-country recalibration (decoding only): an isotonic map g_c(p) per training country, fitted on the pooled-
calibrated OOF p of that country (France and any other unseen country keep the pooled p).
Usage: python recal.py TAG            -> cross-fitted CV (for each fold, g_c fitted on the other folds) vs pooled
       python recal.py TAG --apply    -> fits g_c on all OOF rows, rewrites work/test_scored_<c>_<TAG>_rc.parquet for
                                          India / US (France copied) and prints the countries' new p summary
Keep only if the cross-fitted CV gain is >= +0.0002."""
import pickle
import sys

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression

from oofeval import s1_table, score
from paths import WORK_DIR

COUNTRIES = ("India", "US")


def iso():
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)


def main():
    tag = sys.argv[1]
    o = pd.read_parquet(f"{WORK_DIR}/oof_{tag}.parquet", columns=["s1", "cand", "country", "fold", "label", "p"])
    p0 = o.p.values.astype(np.float64)
    q = p0.copy()
    for c in COUNTRIES:
        mc = o.country.values == c
        for i in range(4):
            tr, te = mc & (o.fold.values != i), mc & (o.fold.values == i)
            q[te] = iso().fit(p0[tr], o.label.values[tr]).predict(p0[te])
    tab = s1_table()
    a, b = score(o, p0, tab), score(o, q, tab)
    for c in a:
        print(f"  {c:6s}: pooled {a[c]:.5f} -> per-country {b[c]:.5f} ({b[c] - a[c]:+.5f})")
    keep = b["ALL"] - a["ALL"] >= 0.0002
    print(f"KEEP (>= +0.0002): {keep}")
    if "--apply" in sys.argv:
        maps = {c: iso().fit(p0[o.country.values == c], o.label.values[o.country.values == c]) for c in COUNTRIES}
        with open(f"{WORK_DIR}/recal_{tag}.pkl", "wb") as f:
            pickle.dump(maps, f)
        for c in ("France", "India", "US"):
            t = pd.read_parquet(f"{WORK_DIR}/test_scored_{c}_{tag}.parquet")
            if c in maps:
                t["p"] = maps[c].predict(t.p.values.astype(np.float64)).astype(np.float32)
            t.to_parquet(f"{WORK_DIR}/test_scored_{c}_{tag}_rc.parquet", index=False)
            print(f"[{c}] {'recalibrated' if c in maps else 'unchanged (pooled)'}: mean p {t.p.mean():.4f}")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
