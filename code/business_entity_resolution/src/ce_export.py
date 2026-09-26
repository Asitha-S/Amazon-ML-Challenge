"""Export training pairs for a cross-encoder on another machine. Usage: python ce_export.py [cap=500000] [oof tag]

Rows: all positives + hard negatives (0.02 < OOF p < 0.98) from the cached 100k-S1 India + US training pairs.
All positives alone exceed the cap (~678k), so whole S1 groups are sampled in random order (seed 0) until the
cap: every included S1 keeps ALL its positives and hard negatives. Columns: s1_id, cand_id, country, fold
(the train.py GroupKFold folds), label, raw business_name / business_address of both sides, oof_p.
Training data only (no test records). -> work/ce_export.parquet"""
import sys

import numpy as np
import pandas as pd

from blocking import load_country
from paths import WORK_DIR


def main():
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 500_000
    tag = sys.argv[2] if len(sys.argv) > 2 else "baseline"
    o = pd.read_parquet(f"{WORK_DIR}/oof_{tag}.parquet")
    hard = (o["label"] == 1) | ((o["p"] > 0.02) & (o["p"] < 0.98))
    o = o[hard]
    print(f"candidates: {int((o.label == 1).sum())} positives + {int((o.label == 0).sum())} hard negatives "
          f"over {o.s1.nunique()} S1")
    per = o.groupby("s1").size()
    order = per.sample(frac=1.0, random_state=0)
    keep_s1 = order.index[np.cumsum(order.values) <= cap]
    o = o[o["s1"].isin(keep_s1)]
    parts = []
    for country, g in o.groupby("country"):
        s1, s23 = load_country("train", country, ["entity_id", "business_name", "business_address"])
        a, b = s1.iloc[g["s1_idx"].values], s23.iloc[g["c_idx"].values]
        parts.append(pd.DataFrame({
            "s1_id": a["entity_id"].values, "cand_id": b["entity_id"].values, "country": country,
            "fold": g["fold"].values, "label": g["label"].values.astype(np.int8),
            "s1_name": a["business_name"].values, "s1_address": a["business_address"].values,
            "cand_name": b["business_name"].values, "cand_address": b["business_address"].values,
            "oof_p": g["p"].values}))
        del s1, s23
    df = pd.concat(parts, ignore_index=True)
    out = f"{WORK_DIR}/ce_export.parquet"
    df.to_parquet(out, index=False)
    import os
    print(f"wrote {out}: {len(df)} rows ({int(df.label.sum())} positives, {int((df.label == 0).sum())} hard negatives), "
          f"{df.s1_id.nunique()} S1 of {per.size} ({df.s1_id.nunique() / per.size:.1%}), "
          f"countries {df.country.value_counts().to_dict()}, folds {df.fold.value_counts().sort_index().to_dict()}, "
          f"{os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
