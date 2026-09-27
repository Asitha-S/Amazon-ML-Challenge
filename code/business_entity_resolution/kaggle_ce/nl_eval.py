"""Recall gain of the non-Latin second dense pass (dense_nl_pairs_train.parquet: forward ranks 11-50 to non-Latin
candidates, reverse ranks 4-50 of non-Latin S2/S3) on top of blocking + dense (fwd<=K0, rev<=R0), India train.
Usage: python nl_eval.py [K0=5] [R0=1]  -> table of cut-offs (nl fwd <= K, nl rev <= R): gain (pt), added cands/S1."""
import os
import sys

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from dense_eval import ids_of, isin_sorted, keys, stream_keys  # noqa: E402
from features import _id_num  # noqa: E402
from paths import DATA_DIR, WORK_DIR  # noqa: E402


def main():
    K0 = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    R0 = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    import pyarrow.csv as pcsv
    c = "India"
    gt = pcsv.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", parse_options=pcsv.ParseOptions(delimiter="\t"),
                       convert_options=pcsv.ConvertOptions(column_types={"source1_entity_id": pa.string(),
                                                                         "matched_entity_ids": pa.string()}))
    ids1, ids23 = ids_of("train_s1.parquet", c), ids_of("train_s23.parquet", c)
    num1, num23 = _id_num(ids1), _id_num(ids23)
    blk, sel = [], []
    for seed in (0, 1):
        f = f"{WORK_DIR}/train_pairs_{c}_{seed}.parquet"
        t = pq.read_table(f, columns=["s1_idx", "c_idx"])
        blk.append((num1[t["s1_idx"].to_numpy()] << 32) | num23[t["c_idx"].to_numpy()])
        sel.append(pd.read_parquet(f.replace(".parquet", "_s1.parquet"))["s1_idx"].to_numpy())
    blk, sel = np.concatenate(blk), np.concatenate(sel)
    g = gt.filter(pc.is_in(gt["source1_entity_id"], value_set=ids1.take(pa.array(sel))))
    lst = pc.split_pattern(g["matched_entity_ids"], ",")
    flat, parent = pc.list_flatten(lst), pc.list_parent_indices(lst)
    ok = pc.not_equal(flat, "")
    truth = np.unique((_id_num(g["source1_entity_id"].take(parent.filter(ok))) << 32) | _id_num(flat.filter(ok)))
    dk, ex = stream_keys(f"{WORK_DIR}/dense/out/dense_pairs_train.parquet", ("rank_fwd", "rank_rev"))
    m = ((ex["rank_fwd"] >= 1) & (ex["rank_fwd"] <= K0)) | ((ex["rank_rev"] >= 1) & (ex["rank_rev"] <= R0))
    base = np.sort(np.concatenate([blk, dk[m & isin_sorted(dk >> 32, np.sort(num1[sel]))]]))
    hit0 = isin_sorted(truth, base)
    nk, nx = stream_keys(f"{WORK_DIR}/dense/out/dense_nl_pairs_train.parquet", ("rank_fwd", "rank_rev"))
    new = ~isin_sorted(nk, base)
    print(f"India: {len(sel)} sampled S1, {len(truth)} links; blocking + dense(fwd<={K0}, rev<={R0}) recall {hit0.mean():.4f}; "
          f"non-Latin pairs {len(nk)} ({int(new.sum())} new)")
    print("| nl fwd <= | nl rev <= | recall | gain pt | added cands/S1 |")
    for K in (0, 20, 30, 50):
        for R in (0, 5, 10, 20, 50):
            if not K and not R:
                continue
            mm = new & (((nx["rank_fwd"] >= 1) & (nx["rank_fwd"] <= K)) | ((nx["rank_rev"] >= 1) & (nx["rank_rev"] <= R)))
            add = np.sort(nk[mm])
            h = hit0 | isin_sorted(truth, add)
            print(f"| {K} | {R} | {h.mean():.4f} | {(h.mean() - hit0.mean()) * 100:+.3f} | {len(add) / len(sel):.2f} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
