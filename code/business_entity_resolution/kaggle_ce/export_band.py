"""Export the uncertain band of a model for a third cross-encoder (CE3). Usage: python export_band.py [TAG=v9] [LO HI]
Band = calibrated p in [LO, HI] (default 0.02-0.98): train from work/oof_<TAG>.parquet (fold = that run's train.py
fold, label), test from work/test_scored_<country>_<TAG>.parquet. -> work/kaggle_ce/xlmr_data/:
train_pairs.parquet (s1_id, cand_id, country, fold, label), test_pairs.parquet (s1_id, cand_id, country),
records.parquet (entity_id, business_name, business_address, country)."""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from blocking import load_country  # noqa: E402
from paths import WORK_DIR  # noqa: E402

OUT = os.path.join(WORK_DIR, "kaggle_ce", "xlmr_data")


def main():
    tag = sys.argv[1] if len(sys.argv) > 1 else "v9"
    lo, hi = (float(sys.argv[2]), float(sys.argv[3])) if len(sys.argv) > 3 else (0.02, 0.98)
    os.makedirs(OUT, exist_ok=True)
    o = pd.read_parquet(f"{WORK_DIR}/oof_{tag}.parquet", columns=["s1_idx", "c_idx", "country", "fold", "label", "p"])
    o = o[(o.p >= lo) & (o.p <= hi)]
    tr, te = [], []
    for c in ("France", "India", "US"):
        ids1, ids23 = (x.entity_id.to_numpy() for x in load_country("train" if c != "France" else "test", c, ["entity_id"]))
        if c != "France":
            t = o[o.country == c]
            tr.append(pd.DataFrame({"s1_id": ids1[t.s1_idx.values], "cand_id": ids23[t.c_idx.values], "country": c,
                                    "fold": t.fold.values.astype(np.int8), "label": t.label.values.astype(np.int8)}))
            ids1, ids23 = (x.entity_id.to_numpy() for x in load_country("test", c, ["entity_id"]))
        s = pd.read_parquet(f"{WORK_DIR}/test_scored_{c}_{tag}.parquet")
        s = s[(s.p >= lo) & (s.p <= hi)]
        te.append(pd.DataFrame({"s1_id": ids1[s.s1_idx.values], "cand_id": ids23[s.c_idx.values], "country": c}))
        print(f"[{c}] band: train {len(tr[-1]) if c != 'France' else 0}, test {len(s)}", flush=True)
    tr, te = pd.concat(tr, ignore_index=True), pd.concat(te, ignore_index=True)
    need = pa.array(sorted(set(tr.s1_id) | set(tr.cand_id) | set(te.s1_id) | set(te.cand_id)), pa.large_string())
    recs = []
    for split in ("train", "test"):
        for src in ("s1", "s23"):
            pf = pq.ParquetFile(f"{WORK_DIR}/dense/data/{split}_{src}.parquet")
            for i in range(pf.num_row_groups):
                t = pf.read_row_group(i, columns=["entity_id", "business_name", "business_address", "country"])
                recs.append(t.filter(pc.is_in(pc.cast(t["entity_id"], pa.large_string()), value_set=need)).to_pandas())
    R = pd.concat(recs, ignore_index=True).drop_duplicates("entity_id")
    assert len(R) == len(need), (len(R), len(need))
    tr.to_parquet(f"{OUT}/train_pairs.parquet", index=False)
    te.to_parquet(f"{OUT}/test_pairs.parquet", index=False)
    R.to_parquet(f"{OUT}/records.parquet", index=False)
    print(f"band [{lo}, {hi}] of {tag}: train {len(tr)} (positives {int(tr.label.sum())}, folds "
          f"{tr.fold.value_counts().sort_index().to_dict()}), test {len(te)} {te.country.value_counts().to_dict()}; "
          f"records {len(R)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
