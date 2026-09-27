"""Export the dense-retrieval inputs for Kaggle (private dataset). Usage: python export_dense_data.py
Streams parquet row groups (peak RAM well under 2 GB). work/dense/data/ (zstd parquet):
  {train,test}_{s1,s23}.parquet : entity_id, business_name, business_address, country (raw text), all records
  sampled_s1.parquet            : entity_id, country of the train S1 sampled in train_pairs_<country>_{0,1}
  train_kept_pairs.parquet      : s1_id, cand_id -- kept v7 train pairs (as work/kaggle_ce/data/train_pairs.parquet)
  test_kept_pairs.parquet       : s1_id, cand_id -- kept v7 test pairs"""
import glob
import os
import re
import sys

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zip layout: src/kaggle_ce/
from blocking import load_country  # noqa: E402
from paths import WORK_DIR  # noqa: E402

OUT = os.path.join(WORK_DIR, "dense", "data")
RAW = ["entity_id", "business_name", "business_address", "country"]


def log(m):
    print(m, flush=True)


def copy_stream(src, dst, cols):
    f = pq.ParquetFile(src)
    w = None
    n = 0
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=cols)
        w = w or pq.ParquetWriter(dst, t.schema, compression="zstd")
        w.write_table(t)
        n += t.num_rows
        del t
        pa.default_memory_pool().release_unused()
    w.close()
    return n


def main():
    os.makedirs(OUT, exist_ok=True)
    for split in ("train", "test"):
        for name in ("s1", "s23"):
            n = copy_stream(f"{WORK_DIR}/{split}_{name}.parquet", f"{OUT}/{split}_{name}.parquet", RAW)
            log(f"{split}_{name}.parquet: {n} records")
    parts = []
    for c in ("India", "US"):
        ids = load_country("train", c, ["entity_id"])[0]["entity_id"].to_numpy()
        for f in sorted(glob.glob(f"{WORK_DIR}/train_pairs_{c}_[01]_s1.parquet")):
            idx = pd.read_parquet(f, columns=["s1_idx"])["s1_idx"].to_numpy()
            parts.append(pd.DataFrame({"entity_id": ids[idx], "country": c}))
            log(f"{os.path.basename(f)}: {len(idx)} sampled S1")
    s = pd.concat(parts, ignore_index=True)
    assert s.entity_id.is_unique
    s.to_parquet(f"{OUT}/sampled_s1.parquet", index=False, compression="zstd")
    for split in ("train", "test"):
        n = copy_stream(f"{WORK_DIR}/kaggle_ce/data/{split}_pairs.parquet", f"{OUT}/{split}_kept_pairs.parquet",
                        ["s1_id", "cand_id"])
        log(f"{split}_kept_pairs.parquet: {n} pairs")
    tot = 0
    for f in sorted(os.listdir(OUT)):
        if f.endswith(".parquet"):
            sz = os.path.getsize(f"{OUT}/{f}")
            tot += sz
            log(f"  {f}: {sz / 1e6:.0f} MB")
    log(f"total {tot / 1e6:.0f} MB")
    import psutil
    mi = psutil.Process().memory_info()
    log(f"peak RSS {getattr(mi, 'peak_wset', mi.rss) / 1e9:.2f} GB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
