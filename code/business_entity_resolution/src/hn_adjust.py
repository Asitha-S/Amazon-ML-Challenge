"""House-number decode adjustment (decoding only): after calibration, p += DELTA when the first house numbers
(addr_hnum_digits) of S1 and candidate are exactly equal, p -= DELTA when both are numeric and 1 <= |a - b| <= 5.
Evaluated on an OOF file (train.py --cv): python hn_adjust.py TAG [DELTA=0.05]
Also used by apply_hn(): the same rule on test scored pairs (s1_idx, c_idx local to a test country)."""
import sys

import numpy as np
import pandas as pd

from blocking import load_country
from oofeval import s1_table, score
from paths import WORK_DIR

DELTA = 0.05


def hn_shift(ha, hb, delta=DELTA):
    """ha, hb: house-number digit strings aligned per pair -> additive shift of p."""
    ha, hb = pd.Series(ha, dtype=object).fillna(""), pd.Series(hb, dtype=object).fillna("")
    eq = (ha.values == hb.values) & (ha.str.len().values > 0)
    na, nb = pd.to_numeric(ha, errors="coerce").values, pd.to_numeric(hb, errors="coerce").values
    d = np.abs(na - nb)
    near = np.isfinite(d) & (d >= 1) & (d <= 5)
    return np.where(eq, delta, 0.0) - np.where(near & ~eq, delta, 0.0)


def pair_hnums(split, country, s1_idx, c_idx):
    s1, s23 = load_country(split, country, ["addr_hnum_digits"])
    return s1.addr_hnum_digits.to_numpy()[s1_idx], s23.addr_hnum_digits.to_numpy()[c_idx]


def apply_hn(split, country, s1_idx, c_idx, p, delta=DELTA):
    ha, hb = pair_hnums(split, country, s1_idx, c_idx)
    return np.clip(np.asarray(p, dtype=np.float64) + hn_shift(ha, hb, delta), 0.0, 1.0)


def main():
    tag = sys.argv[1]
    delta = float(sys.argv[2]) if len(sys.argv) > 2 else DELTA
    oof = pd.read_parquet(f"{WORK_DIR}/oof_{tag}.parquet", columns=["s1", "cand", "s1_idx", "c_idx", "country", "label", "p"])
    q = oof.p.values.astype(np.float64).copy()
    shift = np.zeros(len(oof))
    for c in oof.country.unique():
        m = np.flatnonzero(oof.country.values == c)
        ha, hb = pair_hnums("train", c, oof.s1_idx.values[m], oof.c_idx.values[m])
        shift[m] = hn_shift(ha, hb, delta)
    tab = s1_table()
    base = score(oof, q, tab)
    adj = score(oof, np.clip(q + shift, 0, 1), tab)
    print(f"pairs {len(oof)}: +{delta} on {int((shift > 0).sum())} (pos rate {oof.label.values[shift > 0].mean():.3f}), "
          f"-{delta} on {int((shift < 0).sum())} (pos rate {oof.label.values[shift < 0].mean():.3f})")
    for c in base:
        print(f"  {c:6s}: OOF {base[c]:.5f} -> adjusted {adj[c]:.5f} ({adj[c] - base[c]:+.5f})")
    keep = adj["ALL"] - base["ALL"] >= 0.0002
    print(f"KEEP (>= +0.0002): {keep}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
