"""Candidate channel "empty_name40": every S2/S3 record with an EMPTY address queries the name TF-IDF index (the
blocking "name" vectorizer, blocking.tfidf) of all S1 of its country -> top-40 S1 (reverse retrieval).
Usage: python empty_channel.py train|test [--countries India,US]
  train: measures the recall gain over the CONFIG blocking candidates (train_pairs_<country>_{0,1}) on the sampled
         S1, and the added cands/S1; writes work/empty_name40_train_<country>.parquet (s1_idx, c_idx, en40_rank,
         en40_cos) for the sampled S1.
  test : writes work/empty_name40_test_<country>.parquet for all S1.
blocking.py is only imported (never changed), so every blocking cache stays valid."""
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from blocking import BLOCKER_COLS, add_phonetic, load_country, reverse_topr, tfidf
from metric import parse_gt
from paths import DATA_DIR, WORK_DIR

R = 40


def log(m):
    print(m, flush=True)


def channel(split, c):
    t0 = time.time()
    s1, s23 = load_country(split, c, sorted(set(BLOCKER_COLS) | {"entity_id"}))
    add_phonetic(s1)
    add_phonetic(s23)
    X1, X23, V = tfidf(s1, s23, "name")
    q = np.flatnonzero(s23["addr_full"].fillna("").str.strip().str.len().values == 0).astype(np.int32)
    cc, ss, sc, rk = reverse_topr(X1, X23, q, R)
    log(f"[{split} {c}] {len(q)} of {len(s23)} S2/S3 with an empty address -> {len(cc)} pairs (top-{R}, "
        f"vocab {V}) {time.time() - t0:.0f}s")
    return s1, s23, pd.DataFrame({"s1_idx": ss.astype(np.int32), "c_idx": cc.astype(np.int32),
                                  "en40_rank": (rk + 1).astype(np.int16), "en40_cos": sc.astype(np.float32)})


def main():
    split = sys.argv[1]
    countries = sys.argv[sys.argv.index("--countries") + 1].split(",") if "--countries" in sys.argv else \
        (["India", "US"] if split == "train" else ["France", "India", "US"])
    gt = parse_gt(pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str,
                              keep_default_na=False)) if split == "train" else None
    for c in countries:
        s1, s23, E = channel(split, c)
        n23 = len(s23)
        if split == "train":
            blk, sel = [], []
            for seed in (0, 1):
                f = f"{WORK_DIR}/train_pairs_{c}_{seed}.parquet"
                t = pq.read_table(f, columns=["s1_idx", "c_idx"])
                blk.append(t["s1_idx"].to_numpy().astype(np.int64) * n23 + t["c_idx"].to_numpy())
                sel.append(pd.read_parquet(f.replace(".parquet", "_s1.parquet"))["s1_idx"].to_numpy())
            blk, sel = np.sort(np.concatenate(blk)), np.concatenate(sel)
            is_sel = np.zeros(len(s1), dtype=bool)
            is_sel[sel] = True
            E = E[is_sel[E.s1_idx.values]].reset_index(drop=True)
            ids1 = s1.entity_id.to_numpy()
            pos23 = pd.Index(s23.entity_id.to_numpy())
            ti = np.repeat(sel, [len(gt[e]) for e in ids1[sel]])
            tc = pos23.get_indexer([m for e in ids1[sel] for m in gt[e]])
            truth = np.unique(ti.astype(np.int64) * n23 + tc)
            ek = E.s1_idx.values.astype(np.int64) * n23 + E.c_idx.values

            def isin(x, s):
                return s[np.minimum(np.searchsorted(s, x), len(s) - 1)] == x
            new = ~isin(ek, blk)
            hit_b = isin(truth, blk)
            en = np.sort(ek[new])
            hit_u = hit_b | isin(truth, en) if len(en) else hit_b
            for r in (10, 20, 40):
                enr = np.sort(ek[new & (E.en40_rank.values <= r)])
                hr = hit_b | (isin(truth, enr) if len(enr) else False)
                log(f"  [{c}] rank <= {r}: recall {hit_b.mean():.4f} -> {hr.mean():.4f} (+{(hr.mean() - hit_b.mean()) * 100:.2f} pt), "
                    f"+{len(enr) / len(sel):.2f} cands/S1, finds {int((hr & ~hit_b).sum())} of {int((~hit_b).sum())} misses")
            log(f"  [{c}] empty_name40 pairs for sampled S1: {len(E)} ({int(new.sum())} not in blocking); "
                f"recall +{(hit_u.mean() - hit_b.mean()) * 100:.2f} pt")
        E.to_parquet(f"{WORK_DIR}/empty_name40_{split}_{c}.parquet", index=False)
        del s1, s23, E


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
