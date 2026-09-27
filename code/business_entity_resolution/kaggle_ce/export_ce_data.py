"""Export the cross-encoder inputs for Kaggle (private dataset). Usage: python export_ce_data.py
work/kaggle_ce/data/
  train_pairs.parquet : s1_id, cand_id, country, fold, label  -- the kept v7 train pairs (seeds 0+1, pruner th:0.01:12),
                        taken from work/oof_v7.parquet (fold = train.py GroupKFold fold)
  test_pairs.parquet  : s1_id, cand_id, country               -- the kept v7 test pairs (work/test_scored_<country>.parquet)
  records.parquet     : entity_id, business_name, business_address, country (raw text) for every record in the pairs"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zip layout: src/kaggle_ce/
from blocking import load_country  # noqa: E402
from paths import WORK_DIR  # noqa: E402

OUT = os.path.join(WORK_DIR, "kaggle_ce", "data")
RAW = ["entity_id", "business_name", "business_address"]


def main():
    os.makedirs(OUT, exist_ok=True)
    recs, train_parts, test_parts = [], [], []
    oof = pd.read_parquet(f"{WORK_DIR}/oof_v7.parquet", columns=["country", "s1_idx", "c_idx", "fold", "label"])
    for split, countries in (("train", ("India", "US")), ("test", ("France", "India", "US"))):
        for c in countries:
            s1, s23 = load_country(split, c, RAW)
            if split == "train":
                o = oof[oof.country == c]
                pairs = pd.DataFrame({"s1_id": s1["entity_id"].to_numpy()[o.s1_idx.values],
                                      "cand_id": s23["entity_id"].to_numpy()[o.c_idx.values], "country": c,
                                      "fold": o.fold.values.astype(np.int8), "label": o.label.values.astype(np.int8)})
                train_parts.append(pairs)
                i1, i23 = np.unique(o.s1_idx.values), np.unique(o.c_idx.values)
            else:
                sc = pd.read_parquet(f"{WORK_DIR}/test_scored_{c}.parquet", columns=["s1_idx", "c_idx"])
                pairs = pd.DataFrame({"s1_id": s1["entity_id"].to_numpy()[sc.s1_idx.values],
                                      "cand_id": s23["entity_id"].to_numpy()[sc.c_idx.values], "country": c})
                test_parts.append(pairs)
                i1, i23 = np.unique(sc.s1_idx.values), np.unique(sc.c_idx.values)
            for t, idx in ((s1, i1), (s23, i23)):
                r = t.iloc[idx][RAW].reset_index(drop=True)
                r["country"] = c
                recs.append(r)
            print(f"[{split} {c}] {len(pairs)} pairs, {len(i1)} S1 + {len(i23)} S2/S3 records", flush=True)
            del s1, s23
    tr, te = pd.concat(train_parts, ignore_index=True), pd.concat(test_parts, ignore_index=True)
    R = pd.concat(recs, ignore_index=True)
    dup = R.duplicated("entity_id")
    R = R[~dup].reset_index(drop=True)
    missing = (set(tr.s1_id) | set(tr.cand_id) | set(te.s1_id) | set(te.cand_id)) - set(R.entity_id)
    assert not missing, f"{len(missing)} pair ids without a record"
    tr.to_parquet(f"{OUT}/train_pairs.parquet", index=False)
    te.to_parquet(f"{OUT}/test_pairs.parquet", index=False)
    R.to_parquet(f"{OUT}/records.parquet", index=False)
    for f in ("train_pairs", "test_pairs", "records"):
        print(f"{f}.parquet: {os.path.getsize(f'{OUT}/{f}.parquet') / 1e6:.1f} MB")
    print(f"train pairs {len(tr)} (positives {int(tr.label.sum())}, folds {tr.fold.value_counts().sort_index().to_dict()}); "
          f"test pairs {len(te)}; records {len(R)} ({int(dup.sum())} duplicate ids across splits dropped)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
