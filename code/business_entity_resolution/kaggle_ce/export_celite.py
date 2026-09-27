"""Export the CE-lite inputs (cross-encoder scores for the dense-new pairs) for Kaggle. Usage: python export_celite.py
work/kaggle_ce/lite_data/ (private dataset asithasrithar/amazon-ml-celite-data):
  train_pairs.parquet : s1_id, cand_id, country, fold, label, is_new -- every dense-new train pair (is_new = 1) plus a
                        sample of the other kept v7 pairs (is_new = 0) so that about 1M pairs can be trained on;
                        fold = the train.py GroupKFold fold over work/train_pairs_*_1[01].parquet (same order as
                        train.Data), so the half {0,1} / {2,3} protocol stays out-of-fold for the v9+ models
  test_pairs.parquet  : s1_id, cand_id, country -- every dense-new test pair (work/test_cands_<country>_d.parquet)
  records.parquet     : entity_id, business_name, business_address, country for all records of these pairs
Run kaggle_ce/ce_train_score.py on it with --train-max 500000 (1M training pairs over the two models)."""
import glob
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from sklearn.model_selection import GroupKFold

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from blocking import load_country  # noqa: E402
from paths import WORK_DIR  # noqa: E402

OUT = os.path.join(WORK_DIR, "kaggle_ce", "lite_data")
N_OLD = 1_200_000  # sample of the other kept pairs (plus all dense-new) -> ~1M after negative subsampling


def main():
    os.makedirs(OUT, exist_ok=True)
    files = [f for f in sorted(glob.glob(f"{WORK_DIR}/train_pairs_*_1[01].parquet"))
             if re.search(r"train_pairs_[A-Za-z]+_\d+\.parquet$", f)]
    countries = sorted({re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1) for f in files})
    parts, s1s = [], []
    for f in files:  # identical order and ids as train.Data -> identical GroupKFold folds
        c = re.search(r"train_pairs_([A-Za-z]+)_", os.path.basename(f)).group(1)
        t = pq.read_table(f, columns=["s1_idx", "c_idx", "label", "is_dense_new"]).to_pandas()
        t["country"] = c
        s1s.append(t.s1_idx.values.astype(np.int64) + countries.index(c) * 10_000_000)
        parts.append(t)
    T = pd.concat(parts, ignore_index=True)
    s1 = np.concatenate(s1s)
    fold = np.empty(len(T), dtype=np.int8)
    for i, (_, b) in enumerate(GroupKFold(n_splits=4).split(np.zeros(len(T)), groups=s1)):
        fold[b] = i
    T["fold"] = fold
    new = T[T.is_dense_new == 1]
    # old kept pairs: the v7 kept set of the CE export (same S1 sample), refolded with the v9 folds
    ce = pd.read_parquet(f"{WORK_DIR}/kaggle_ce/data/train_pairs.parquet", columns=["s1_id", "cand_id", "country", "label"])
    rng = np.random.default_rng(0)
    ce = ce.iloc[np.sort(rng.choice(len(ce), min(N_OLD, len(ce)), replace=False))].reset_index(drop=True)
    out_tr = []
    for c in countries:
        s1t, s23t = load_country("train", c, ["entity_id"])
        ids1, ids23 = s1t.entity_id.to_numpy(), s23t.entity_id.to_numpy()
        n = new[new.country == c]
        f_by_s1 = pd.Series(T.fold.values[T.country.values == c], index=T.s1_idx.values[T.country.values == c])
        f_by_s1 = f_by_s1[~f_by_s1.index.duplicated()]
        out_tr.append(pd.DataFrame({"s1_id": ids1[n.s1_idx.values], "cand_id": ids23[n.c_idx.values], "country": c,
                                    "fold": n.fold.values, "label": n.label.values.astype(np.int8), "is_new": np.int8(1)}))
        o = ce[ce.country == c]
        pos1 = pd.Index(ids1).get_indexer(o.s1_id.values)
        fo = f_by_s1.reindex(pos1).values
        ok = np.isfinite(fo)
        out_tr.append(pd.DataFrame({"s1_id": o.s1_id.values[ok], "cand_id": o.cand_id.values[ok], "country": c,
                                    "fold": fo[ok].astype(np.int8), "label": o.label.values[ok].astype(np.int8),
                                    "is_new": np.int8(0)}))
        print(f"[train {c}] dense-new {len(n)} ({int(n.label.sum())} positives), old kept sample {int(ok.sum())}", flush=True)
    tr = pd.concat(out_tr, ignore_index=True)
    te_parts = []
    for c in ("France", "India", "US"):
        f = f"{WORK_DIR}/test_cands_{c}_d.parquet"
        t = pq.read_table(f, columns=["s1_idx", "c_idx", "is_dense_new"])
        t = t.filter(pc.equal(t["is_dense_new"], 1.0))
        s1t, s23t = load_country("test", c, ["entity_id"])
        te_parts.append(pd.DataFrame({"s1_id": s1t.entity_id.to_numpy()[t["s1_idx"].to_numpy()],
                                      "cand_id": s23t.entity_id.to_numpy()[t["c_idx"].to_numpy()], "country": c}))
        print(f"[test {c}] dense-new {t.num_rows}", flush=True)
    te = pd.concat(te_parts, ignore_index=True)
    need = set(tr.s1_id) | set(tr.cand_id) | set(te.s1_id) | set(te.cand_id)
    recs = []
    for split in ("train", "test"):
        for src in ("s1", "s23"):
            pf = pq.ParquetFile(f"{WORK_DIR}/dense/data/{split}_{src}.parquet")
            want = pa.array(sorted(need), pa.large_string())
            for i in range(pf.num_row_groups):
                t = pf.read_row_group(i, columns=["entity_id", "business_name", "business_address", "country"])
                t = t.filter(pc.is_in(pc.cast(t["entity_id"], pa.large_string()), value_set=want))
                recs.append(t.to_pandas())
    R = pd.concat(recs, ignore_index=True).drop_duplicates("entity_id")
    missing = need - set(R.entity_id)
    assert not missing, f"{len(missing)} ids without a record"
    tr.to_parquet(f"{OUT}/train_pairs.parquet", index=False)
    te.to_parquet(f"{OUT}/test_pairs.parquet", index=False)
    R.to_parquet(f"{OUT}/records.parquet", index=False)
    print(f"train pairs {len(tr)} (dense-new {int(tr.is_new.sum())}, positives {int(tr.label.sum())}, folds "
          f"{tr.fold.value_counts().sort_index().to_dict()}); test pairs {len(te)}; records {len(R)}")
    for f in ("train_pairs", "test_pairs", "records"):
        print(f"  {f}.parquet {os.path.getsize(f'{OUT}/{f}.parquet') / 1e6:.0f} MB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
