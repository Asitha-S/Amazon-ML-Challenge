"""Inference on the test set, per country:
  1. blocking once for ALL S1 of the country (blocking.CONFIG),
  2. per chunk of S1 (default 100k): pair features + group features -> stage-1 -> stage-2 ->
     isotonic calibration; only (s1_idx, c_idx, p) is kept (written to work/test_scored_<country>.parquet),
  3. after all chunks: one S1 per candidate (highest p), then the expected-F0.5 decoder per S1.
Writes output/candidate_pairs.tsv and output/matching_results.tsv (every S1 gets a row, empty = no match).

Usage: python predict.py [--countries India,US,France] [--chunk 50000] [--miss-rate 0.0] [--smoke]
                         [--reuse-blocking] [--prune SETTING]
  --smoke          : 3k random S1 + 60k random S2/S3 per country, outputs to work/smoke_*.tsv only.
  --reuse-blocking : load work/test_blocking_<country>.parquet (written by every run) instead of re-blocking.
  --prune SETTING  : pruner stage (pruner.py: top:K | th:T:KMAX | cfg:...) after blocking; the final model
                     scores only the kept pairs, and candidate_pairs.tsv is exactly that kept set.
Blocking-stage group features (n_cand, gap/max of cosines, revgap) are computed on the full blocking list,
as in training; the string-based group features and stage 2 on the scored pairs."""
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd
import psutil
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from blocking import BLOCKER_COLS, block_country, load_country
from features import compute_features, FEATURE_NAMES, FIELDS
import pruner
from model import (add_block_group_features, add_string_group_features, add_stage2_features, assign_unique,
                   decode_sets, STAGE2_EXTRA)
from paths import WORK_DIR, OUT_DIR



def log(m):
    print(m, flush=True)


def rss():
    mi = psutil.Process().memory_info()
    return mi.rss / 1e9, mi.peak_wset / 1e9


def _join_ids(ids, owner, n_owner, order_key=None):
    """ids (pa.Array) grouped by owner (int array, 0..n_owner-1) -> one comma-joined string per owner."""
    order = np.lexsort((order_key, owner)) if order_key is not None else np.argsort(owner, kind="stable")
    offsets = np.zeros(n_owner + 1, dtype=np.int64)
    np.cumsum(np.bincount(owner, minlength=n_owner), out=offsets[1:])
    lists = pa.LargeListArray.from_arrays(pa.array(offsets), ids.take(pa.array(order)))
    return pc.binary_join(lists, pa.scalar(",", pa.large_string()))


def score_chunk(sub, F, models, k1):
    """sub: blocking columns of the chunk's pairs (DataFrame), F: pair features -> calibrated p."""
    n = len(sub)
    feats2 = models["feats2"]
    g = pd.DataFrame({"s1_idx": sub["s1_idx"].values, "n_tsr": F[:, FEATURE_NAMES.index("n_tsr")],
                      "a_tsr": F[:, FEATURE_NAMES.index("a_tsr")]})
    g = add_string_group_features(g)
    X = np.empty((n, len(feats2)), dtype=np.float32, order="F")
    fi = {c: j for j, c in enumerate(FEATURE_NAMES)}
    for j, c in enumerate(feats2[:k1]):
        if c in fi:
            X[:, j] = F[:, fi[c]]
        elif c in g.columns:
            X[:, j] = g[c].values
        else:
            X[:, j] = sub[c].values
    del g
    p1 = models["m1"].predict(X[:, :k1])
    st2 = add_stage2_features(pd.DataFrame({"s1_idx": sub["s1_idx"].values}), p1)
    for j, c in enumerate(STAGE2_EXTRA):
        X[:, k1 + j] = st2[c].values
    del st2
    p2 = models["m2"].predict(X)
    return models["cal"].predict(p2).astype(np.float32)


def run_country(country, models, miss_rate, chunk, smoke, reuse=False, prune=None, prune_model=None):
    t0 = time.time()
    k1 = len(models["feats1"])
    s1, s23 = load_country("test", country, BLOCKER_COLS)
    rows1, rows23 = np.arange(len(s1)), np.arange(len(s23))
    if smoke:
        rng = np.random.default_rng(0)
        rows1 = np.sort(rng.choice(len(s1), min(3000, len(s1)), replace=False))
        rows23 = np.sort(rng.choice(len(s23), min(60000, len(s23)), replace=False))
        s1, s23 = s1.iloc[rows1].reset_index(drop=True), s23.iloc[rows23].reset_index(drop=True)
    n1 = len(s1)
    log(f"[{country}] S1={n1} S23={len(s23)} loaded {time.time() - t0:.0f}s")
    cache = f"{WORK_DIR}/test_blocking_{country}{'_smoke' if smoke else ''}.parquet"
    if reuse:
        del s1, s23
        pairs = pd.read_parquet(cache)
    else:
        pairs = block_country(s1, s23, log=log)
        del s1, s23
        for c in pairs.columns:
            if pairs[c].dtype == bool:
                pairs[c] = pairs[c].astype(np.int8)
        pairs.to_parquet(cache, index=False)
    pairs = add_block_group_features(pairs)
    n_block = len(pairs)
    log(f"[{country}] blocking: {n_block} pairs ({n_block / n1:.1f}/S1) {time.time() - t0:.0f}s, "
        f"RSS {rss()[0]:.1f} GB (peak {rss()[1]:.1f})")
    if prune:
        score = prune_model["model"].predict(pairs[prune_model["feats"]].to_numpy(np.float32)) if prune_model else None
        keep = pruner.keep_mask(pairs, prune, score)
        pairs = pairs[keep].reset_index(drop=True)
        log(f"[{country}] pruner {prune}: kept {len(pairs)} of {n_block} pairs ({len(pairs) / n1:.2f}/S1)")
    pairs = pairs[[c for c in pairs.columns if c in set(models["feats1"]) | {"s1_idx", "c_idx"}]]

    s1, s23 = load_country("test", country, ["entity_id"] + FIELDS + ["src"])
    if smoke:
        s1, s23 = s1.iloc[rows1].reset_index(drop=True), s23.iloc[rows23].reset_index(drop=True)
    ids1 = pa.array(s1["entity_id"].to_numpy(), pa.large_string())
    ids23 = pa.array(s23["entity_id"].to_numpy(), pa.large_string())
    pairs["src"] = s23["src"].values[pairs["c_idx"].values].astype(np.int8)
    s1_tbl = pa.Table.from_pandas(s1[FIELDS], preserve_index=False)
    s23_tbl = pa.Table.from_pandas(s23[FIELDS], preserve_index=False)
    del s1, s23

    s1_arr = pairs["s1_idx"].values
    p = np.empty(len(pairs), dtype=np.float32)
    bounds = np.searchsorted(s1_arr, np.arange(0, n1 + chunk, chunk))  # pairs are sorted by s1_idx
    scored_path = f"{WORK_DIR}/test_scored_{country}{'_smoke' if smoke else ''}.parquet"
    writer = None
    for i in range(len(bounds) - 1):
        lo, hi = int(bounds[i]), int(bounds[i + 1])
        if hi <= lo:
            continue
        t = time.time()
        sub = pairs.iloc[lo:hi]
        F = compute_features(s1_tbl, s23_tbl, sub["s1_idx"].values, sub["c_idx"].values)
        p[lo:hi] = score_chunk(sub, F, models, k1)
        del F, sub
        part = pa.table({"s1_idx": s1_arr[lo:hi], "c_idx": pairs["c_idx"].values[lo:hi], "p": p[lo:hi]})
        writer = writer or pq.ParquetWriter(scored_path, part.schema)
        writer.write_table(part)
        log(f"[{country}] chunk {i + 1}/{len(bounds) - 1}: {hi - lo} pairs scored ({time.time() - t:.0f}s), "
            f"RSS {rss()[0]:.1f} GB (peak {rss()[1]:.1f})")
    if writer:
        writer.close()
    c_arr = pairs["c_idx"].values.copy()
    del pairs, s1_tbl, s23_tbl

    # one S1 per candidate (across all chunks), then the expected-F0.5 set per S1
    t = time.time()
    keep = assign_unique(s1_arr, c_arr, p.astype(np.float64))
    sel = np.zeros(len(p), dtype=bool)
    idx = np.flatnonzero(keep)
    sel[idx[decode_sets(s1_arr[idx], p[idx].astype(np.float64), miss_rate)]] = True
    n_match = np.bincount(s1_arr[sel], minlength=n1)
    log(f"[{country}] decoded {int(sel.sum())} matches ({time.time() - t:.0f}s): {n_match.mean():.2f} per S1, "
        f"empty predictions {(n_match == 0).mean():.2%}")
    cands = _join_ids(ids23.take(pa.array(c_arr)), s1_arr, n1, -p)
    matches = _join_ids(ids23.take(pa.array(c_arr[sel])), s1_arr[sel], n1, -p[sel])
    kept = np.bincount(s1_arr, minlength=n1)
    stats = dict(country=country, n_s1=n1, block_pairs=n_block, block_cands_per_s1=n_block / n1, pairs=len(p),
                 cands_per_s1=len(p) / n1, cands_p99=float(np.percentile(kept, 99)), zero_cand_s1=int((kept == 0).sum()), matches_per_s1=float(n_match.mean()),
                 empty_pct=float((n_match == 0).mean() * 100), seconds=time.time() - t0, peak_rss_gb=rss()[1])
    return pa.table({"source1_entity_id": ids1, "candidate_entity_ids": cands}), \
        pa.table({"source1_entity_id": ids1, "matched_entity_ids": matches}), stats


def write_tsv(tables, path, header):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(header) + "\n")
        for t in tables:
            for a in range(0, t.num_rows, 100_000):
                s = t.slice(a, 100_000)
                f.writelines(f"{x}\t{y}\n" for x, y in zip(s.column(0).to_pylist(), s.column(1).to_pylist()))


def main():
    args = sys.argv[1:]
    smoke = "--smoke" in args
    chunk = int(args[args.index("--chunk") + 1]) if "--chunk" in args else 50_000
    reuse = "--reuse-blocking" in args
    prune = args[args.index("--prune") + 1] if "--prune" in args else None
    prune_model = None
    if prune and not prune.startswith("cfg:"):
        with open(f"{WORK_DIR}/pruner.pkl", "rb") as f:
            prune_model = pickle.load(f)
    miss_rate = float(args[args.index("--miss-rate") + 1]) if "--miss-rate" in args else 0.0
    with open(f"{WORK_DIR}/models.pkl", "rb") as f:
        models = pickle.load(f)
    all_c = pd.read_parquet(f"{WORK_DIR}/test_s1.parquet", columns=["country"])["country"].unique().tolist()
    countries = args[args.index("--countries") + 1].split(",") if "--countries" in args else sorted(all_c)
    t0 = time.time()
    cand_t, match_t, stats = [], [], []
    for c in countries:
        ct, mt, st = run_country(c, models, miss_rate, chunk, smoke, reuse, prune, prune_model)
        cand_t.append(ct)
        match_t.append(mt)
        stats.append(st)
    out_dir = WORK_DIR if smoke else OUT_DIR
    pre = "smoke_" if smoke else ""
    os.makedirs(out_dir, exist_ok=True)
    if smoke or set(countries) == set(all_c):
        write_tsv(cand_t, f"{out_dir}/{pre}candidate_pairs.tsv", ["source1_entity_id", "candidate_entity_ids"])
        write_tsv(match_t, f"{out_dir}/{pre}matching_results.tsv", ["source1_entity_id", "matched_entity_ids"])
        log(f"wrote {out_dir}/{pre}candidate_pairs.tsv and {pre}matching_results.tsv")
    pd.DataFrame(stats).to_csv(f"{WORK_DIR}/{pre}predict_stats.tsv", sep="\t", index=False)
    log(pd.DataFrame(stats).to_string(index=False))
    log(f"total {time.time() - t0:.0f}s, peak RSS {rss()[1]:.1f} GB")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
