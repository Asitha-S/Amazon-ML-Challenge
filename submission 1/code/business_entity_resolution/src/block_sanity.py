"""Label-free blocking sanity check with the production CONFIG on a sample of S1 records.
Usage: python block_sanity.py <split> <country> [n_s1=20000]

The sampled S1 get their exact candidate lists: forward blockers run for the sampled S1, reverse
blockers query ALL S2/S3 records of the country against ALL S1 (the reverse direction cannot be
restricted to a sample without changing the lists). No candidate set is written for the other S1.
Reports the candidates-per-S1 distribution, % of S1 with zero candidates, per-blocker shares, and
10 random S1 records with their top-3 candidates (by full-text cosine)."""
import json
import sys
import time

import numpy as np
import pandas as pd
import psutil
import pyarrow.dataset as ds

from blocking import BLOCKER_COLS, CONFIG, block_country, load_country
from paths import WORK_DIR

BUCKETS = [0, 1, 6, 11, 21, 31, 41, 51, 76, 101]


def log(m):
    print(m, flush=True)


def main():
    split, country = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 20000
    t0 = time.time()
    s1, s23 = load_country(split, country, ["entity_id"] + BLOCKER_COLS)
    N1, N23 = len(s1), len(s23)
    log(f"[{split} {country}] S1={N1} S23={N23} loaded {time.time() - t0:.0f}s; CONFIG {CONFIG}")
    sel = np.sort(np.random.default_rng(0).choice(N1, min(n, N1), replace=False)).astype(np.int32)
    t = time.time()
    df = block_country(s1, s23, sel=sel, log=log)
    dt = time.time() - t
    cnt = np.bincount(df["s1_idx"].values, minlength=N1)[sel]
    pct = np.percentile(cnt, [10, 25, 50, 75, 90, 99])
    hist = np.histogram(cnt, bins=BUCKETS + [cnt.max() + 2])[0]
    labels = ["0", "1-5", "6-10", "11-20", "21-30", "31-40", "41-50", "51-75", "76-100", ">100"]
    hits = [c for c in df.columns if c.startswith("hit_") and c[4:] in CONFIG]
    summary = dict(split=split, country=country, n=len(sel), N1=N1, N23=N23, mean=float(cnt.mean()),
                   zero_pct=float((cnt == 0).mean() * 100), pct=dict(zip(["p10", "p25", "p50", "p75", "p90", "p99"],
                                                                         pct.tolist())),
                   max=int(cnt.max()), hist=dict(zip(labels, (hist / len(sel) * 100).round(2).tolist())),
                   per_blocker={h[4:]: float(df[h].sum() / len(sel)) for h in hits},
                   only_blocker={h[4:]: float((df[h] & (df[hits].sum(axis=1) == 1)).sum() / len(sel)) for h in hits},
                   s23_per_s1=N23 / N1, seconds=dt, peak_rss_gb=psutil.Process().memory_info().peak_wset / 1e9)
    log(f"\n### {split} {country}: candidates per S1 over {len(sel)} random S1 (exact lists)")
    log(f"mean {summary['mean']:.1f} | zero {summary['zero_pct']:.2f}% | " +
        " ".join(f"{k} {v:.0f}" for k, v in summary["pct"].items()) + f" | max {summary['max']}")
    log("histogram (% of S1): " + ", ".join(f"{k}: {v}" for k, v in summary["hist"].items()))
    log("cands/S1 found by blocker: " + ", ".join(f"{k} {v:.1f}" for k, v in summary["per_blocker"].items()))
    log("cands/S1 found ONLY by blocker: " + ", ".join(f"{k} {v:.1f}" for k, v in summary["only_blocker"].items()))
    log(f"S2/S3 per S1 in this country: {summary['s23_per_s1']:.2f}; blocking {dt:.0f}s; peak RSS {summary['peak_rss_gb']:.1f} GB")
    with open(f"{WORK_DIR}/block_sanity_{split}_{country}.json", "w") as f:
        json.dump(summary, f, indent=1)

    # 10 random S1 with their top-3 candidates by full-text cosine
    pick = np.sort(np.random.default_rng(1).choice(sel, 10, replace=False))
    top = (df[df["s1_idx"].isin(pick)].sort_values(["s1_idx", "sc_full"], ascending=[True, False])
           .groupby("s1_idx").head(3))
    ids1 = s1["entity_id"].to_numpy()[pick]
    ids23 = s23["entity_id"].to_numpy()[top["c_idx"].values]
    cols = ["entity_id", "business_name", "business_address"]
    raw1 = ds.dataset(f"{WORK_DIR}/{split}_s1.parquet").to_table(
        columns=cols, filter=ds.field("entity_id").isin(list(ids1))).to_pandas().set_index("entity_id")
    raw23 = ds.dataset(f"{WORK_DIR}/{split}_s23.parquet").to_table(
        columns=cols, filter=ds.field("entity_id").isin(list(ids23))).to_pandas().set_index("entity_id")
    log(f"\n### {split} {country}: 10 random S1 and their top-3 candidates (sc = full/name/addr cosine)")
    for i, e in zip(pick, ids1):
        r = raw1.loc[e]
        k = int((df["s1_idx"].values == i).sum())
        log(f"S1 {e} ({k} candidates): {r.business_name} || {r.business_address}")
        for _, c in top[top["s1_idx"] == i].iterrows():
            ce = s23["entity_id"].iat[c.c_idx]
            y = raw23.loc[ce]
            by = ",".join(h[4:] for h in hits if c[h])
            log(f"   {ce:<14s} sc {c.sc_full:.2f}/{c.sc_name:.2f}/{c.sc_addr:.2f} [{by}]  {y.business_name} || {y.business_address}")
        log("")
    log(f"total {time.time() - t0:.0f}s")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
