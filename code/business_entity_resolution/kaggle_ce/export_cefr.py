"""Export the France-adapted cross-encoder data (moonshot, self-training). Usage: python export_cefr.py [N_ANCHOR=400000]
work/kaggle_ce/cefr_data/ (private dataset asithasrithar/amazon-ml-cefr-data):
  train_pairs.parquet : s1_id, cand_id, country, fold, label, w -- the refined France pseudo-labels
                        (work/train_pairs_France_20.parquet, w = pl_weight) + N_ANCHOR sampled India / US kept train
                        pairs (w = 1); fold = random per S1 (the kernel's two models train on halves {0,1} / {2,3})
  test_pairs.parquet  : s1_id, cand_id, country -- every v9-kept France test pair (test_scored_France_v9)
  records.parquet     : entity_id, business_name, business_address, country"""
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

OUT = os.path.join(WORK_DIR, "kaggle_ce", "cefr_data")


def main():
    n_anchor = int(sys.argv[1]) if len(sys.argv) > 1 else 400_000
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(0)
    ids1, ids23 = (x.entity_id.to_numpy() for x in load_country("test", "France", ["entity_id"]))
    f = pq.read_table(f"{WORK_DIR}/train_pairs_France_20.parquet", columns=["s1_idx", "c_idx", "label", "pl_weight"]).to_pandas()
    fr = pd.DataFrame({"s1_id": ids1[f.s1_idx.values], "cand_id": ids23[f.c_idx.values], "country": "France",
                       "label": f.label.values.astype(np.int8), "w": f.pl_weight.values.astype(np.float32)})
    an = pd.read_parquet(f"{WORK_DIR}/kaggle_ce/data/train_pairs.parquet", columns=["s1_id", "cand_id", "country", "label"])
    an = an.iloc[np.sort(rng.choice(len(an), min(n_anchor, len(an)), replace=False))].reset_index(drop=True)
    an["label"] = an.label.astype(np.int8)
    an["w"] = np.float32(1.0)
    tr = pd.concat([fr, an], ignore_index=True)
    s1u = tr.s1_id.unique()
    fold = pd.Series(rng.integers(0, 4, len(s1u)).astype(np.int8), index=s1u)
    tr["fold"] = fold.reindex(tr.s1_id.values).values
    sc = pd.read_parquet(f"{WORK_DIR}/test_scored_France_v9.parquet", columns=["s1_idx", "c_idx"])
    te = pd.DataFrame({"s1_id": ids1[sc.s1_idx.values], "cand_id": ids23[sc.c_idx.values], "country": "France"})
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
    print(f"train: France pseudo {len(fr)} ({int(fr.label.sum())} pos, mean w {fr.w.mean():.3f}) + anchor {len(an)} India/US "
          f"({int(an.label.sum())} pos); folds {tr.fold.value_counts().sort_index().to_dict()}; test France {len(te)}; "
          f"records {len(R)}")
    for x in ("train_pairs", "test_pairs", "records"):
        print(f"  {x}.parquet {os.path.getsize(f'{OUT}/{x}.parquet') / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
