"""Build labelled training pairs for one country with the production blocking CONFIG: sample S1
entities, run the reverse blockers over ALL S2/S3 of the country (index = all S1) and the forward
blockers for the sampled S1, compute pair + group features, label with ground truth.

Usage: python build_pairs.py <country> <n_s1> [seed=0] [--smoke] [--force]
  Skips when the output is cached and valid (cache.code_hash unchanged).
  --smoke : a quick end-to-end slice: the sampled S1 + 20k other S1, their linked S2/S3 + 60k others.
Writes work/train_pairs_<country>_<seed>[_smoke].parquet (pairs) and ..._s1.parquet (every sampled
S1 with its number of true links, so the metric can include S1 without candidates)."""
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import psutil

import cache
from blocking import BLOCKER_COLS, block_country, load_country
from features import compute_features, FEATURE_NAMES, FIELDS
from metric import parse_gt
from model import add_group_features
from paths import WORK_DIR, DATA_DIR


def log(m):
    print(m, flush=True)


def rss():
    return psutil.Process().memory_info().peak_wset / 1e9


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    country, n = args[0], int(args[1])
    seed = int(args[2]) if len(args) > 2 else 0
    smoke = "--smoke" in sys.argv
    tag = f"{country}_{seed}" + ("_smoke" if smoke else "")
    out = f"{WORK_DIR}/train_pairs_{tag}.parquet"
    if cache.valid(out) and "--force" not in sys.argv:
        log(f"{out} is cached and valid (code hash {cache.code_hash()}); nothing to do (--force rebuilds)")
        return
    t0 = time.time()
    ids1, ids23 = load_country("train", country, ["entity_id"])
    ids1, ids23 = ids1["entity_id"].to_numpy(), ids23["entity_id"].to_numpy()
    gt = parse_gt(pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False))
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(len(ids1), min(n, len(ids1)), replace=False)).astype(np.int32)
    pos23 = pd.Index(ids23)
    ti = np.repeat(sel, [len(gt[e]) for e in ids1[sel]])
    tc = pos23.get_indexer([m for e in ids1[sel] for m in gt[e]])
    assert (tc >= 0).all()
    rows1, rows23 = np.arange(len(ids1)), np.arange(len(ids23))
    if smoke:  # restrict the country to a small consistent slice
        others1 = np.setdiff1d(rows1, sel)
        rows1 = np.sort(np.r_[sel, rng.choice(others1, min(20000, len(others1)), replace=False)])
        others23 = np.setdiff1d(rows23, tc)
        rows23 = np.sort(np.r_[np.unique(tc), rng.choice(others23, min(60000, len(others23)), replace=False)])
    del gt, pos23
    log(f"{country}: S1={len(rows1)} S23={len(rows23)} sampled {len(sel)} S1 with {len(tc)} true links "
        f"({time.time() - t0:.0f}s)")

    # phase 1: blocking (blocking columns only)
    s1, s23 = load_country("train", country, BLOCKER_COLS)
    if smoke:
        s1, s23 = s1.iloc[rows1].reset_index(drop=True), s23.iloc[rows23].reset_index(drop=True)
    sel_l = np.searchsorted(rows1, sel).astype(np.int32)  # positions in the (possibly sliced) tables
    pairs = block_country(s1, s23, sel=sel_l, log=log)
    del s1, s23
    log(f"blocking done: {len(pairs)} pairs ({len(pairs) / len(sel):.1f}/S1), peak RSS {rss():.1f} GB")

    # labels: (sampled S1 row, candidate row) keys
    n23 = len(rows23)
    truth = np.unique(np.searchsorted(rows1, ti).astype(np.int64) * n23 + np.searchsorted(rows23, tc))
    key = pairs["s1_idx"].values.astype(np.int64) * n23 + pairs["c_idx"].values
    pairs["label"] = np.isin(key, truth).astype(np.int8)
    log(f"true links {len(truth)}, retrieved {int(pairs.label.sum())} -> blocking recall "
        f"{pairs.label.sum() / len(truth):.4f}")

    # phase 2: features
    t = time.time()
    s1, s23 = load_country("train", country, FIELDS + ["src"])
    if smoke:
        s1, s23 = s1.iloc[rows1].reset_index(drop=True), s23.iloc[rows23].reset_index(drop=True)
    pairs["src"] = s23["src"].values[pairs["c_idx"].values].astype(np.int8)
    s1_tbl = pa.Table.from_pandas(s1[FIELDS], preserve_index=False)
    s23_tbl = pa.Table.from_pandas(s23[FIELDS], preserve_index=False)
    del s1, s23
    F = compute_features(s1_tbl, s23_tbl, pairs["s1_idx"].values, pairs["c_idx"].values, log=log)
    del s1_tbl, s23_tbl
    feat = pd.DataFrame(F, columns=FEATURE_NAMES, copy=False)
    del F
    pairs = pd.concat([pairs, feat], axis=1)
    del feat
    pairs = add_group_features(pairs)
    for c in pairs.columns:
        if pairs[c].dtype == bool:
            pairs[c] = pairs[c].astype(np.int8)
    log(f"features {len(FEATURE_NAMES)} + group features in {time.time() - t:.0f}s, peak RSS {rss():.1f} GB")
    pq.write_table(pa.Table.from_pandas(pairs, preserve_index=False), out)
    cache.write_meta(out, n_s1=int(len(sel)), seed=seed)
    nt = np.bincount(np.searchsorted(sel, ti), minlength=len(sel))
    pd.DataFrame({"s1_idx": sel_l, "n_truth": nt.astype(np.int16)}).to_parquet(
        f"{WORK_DIR}/train_pairs_{tag}_s1.parquet", index=False)
    log(f"saved {len(pairs)} pairs x {pairs.shape[1]} cols, total {time.time() - t0:.0f}s, peak RSS {rss():.1f} GB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
