"""Dense-augmented candidate caches (separate files; the existing caches are never touched).
Usage: python build_dense.py train <country> <seed>   -> work/train_pairs_<country>_<seed+10>.parquet (+ _s1.parquet)
       python build_dense.py test <country>           -> work/test_cands_<country>_d.parquet, test_feats_<country>_d.parquet
       [--fwd K] [--rev R] [--nl-fwd K2 --nl-rev R2] [--en40 R3]

Candidates = the CONFIG blocking pairs of the existing cache  UNION  dense pairs (work/dense/out/dense_pairs_<split>:
rank_fwd <= K or rank_rev <= R) [UNION non-Latin second pass (dense_nl_pairs_<split>: rank_fwd <= K2 or rank_rev
<= R2)] [UNION empty-address channel (work/empty_name40_<split>_<country>: rank <= R3)].
New pairs get: hit_* = 0, sc_* = TF-IDF cosines (blocking.build_matrices), rev1/rev2 (the candidate's reverse top-2
cosines: copied from the blocking pairs of that candidate, else computed), base features (features.compute_features)
and, on train, labels from the ground truth. rk_* and the block-group features are recomputed over the union.
Every row gets the dense columns (DENSE_INFILE): dense_cos (dense pair cosine, else the kept-pair cosine, else NaN),
dense_rank_fwd / dense_rank_rev (best rank in any dense pass; 51 = not found), is_dense_new,
cand_nonlatin (candidate name without a Latin letter), en40_rank (41 = not found)."""
import os
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import cache
from blocking import BLOCKER_COLS, KINDS, build_matrices, load_country, pair_cosine, reverse_topr
from features import DENSE_INFILE, FEATURE_NAMES, FIELDS, _id_num, compute_features
from metric import parse_gt
from model import add_block_group_features, add_string_group_features
from paths import DATA_DIR, WORK_DIR

BLOCK_COLS = ["s1_idx", "c_idx", "hit_full", "hit_name", "hit_addr", "hit_rev_full", "hit_fwd_full", "hit_rev_addr",
              "hit_fwd_addr", "hit_stname", "sc_full", "rk_full", "rev1_full", "rev2_full", "sc_name", "rk_name",
              "rev1_name", "rev2_name", "sc_addr", "rk_addr"]
TEST_CHUNK = 50_000  # predict.CHUNK_S1


def log(m):
    print(f"{time.strftime('%H:%M:%S')} {m}", flush=True)


def opt(k, d):
    return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d


def rss():
    import psutil
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 1e9


def isin_sorted(x, s):
    if len(s) == 0:
        return np.zeros(len(x), dtype=bool)
    return s[np.minimum(np.searchsorted(s, x), len(s) - 1)] == x


def dense_tables(split, num1, num23):
    """-> DataFrame (s1_idx, c_idx local to the country, cos, rf, rr, src_nl) of dense pairs of this country."""
    out = []
    for name, nl in (("dense_pairs", False), ("dense_nl_pairs", True)):
        f = f"{WORK_DIR}/dense/out/{name}_{split}.parquet"
        if not os.path.exists(f):
            continue
        t = pq.read_table(f)
        a, b = _id_num(t["s1_id"]), _id_num(t["cand_id"])
        s1_sorted, o1 = np.sort(num1), np.argsort(num1)
        c_sorted, o23 = np.sort(num23), np.argsort(num23)
        i1 = np.minimum(np.searchsorted(s1_sorted, a), len(s1_sorted) - 1)
        i2 = np.minimum(np.searchsorted(c_sorted, b), len(c_sorted) - 1)
        m = (s1_sorted[i1] == a) & (c_sorted[i2] == b)
        out.append(pd.DataFrame({"s1_idx": o1[i1[m]].astype(np.int32), "c_idx": o23[i2[m]].astype(np.int32),
                                 "cos": t["dense_cos"].to_numpy()[m], "rf": t["rank_fwd"].to_numpy()[m].astype(np.int16),
                                 "rr": t["rank_rev"].to_numpy()[m].astype(np.int16), "nlpass": nl}))
        log(f"  {name}_{split}: {int(m.sum())} pairs of this country")
    return pd.concat(out, ignore_index=True) if out else None


def kept_cos(split, num1, num23):
    """cosine of the kept pairs (dense_cos_existing) -> (sorted local keys, cos)."""
    f = f"{WORK_DIR}/dense/out/dense_cos_existing_{split}.parquet"
    t = pq.read_table(f)
    a, b = _id_num(t["s1_id"]), _id_num(t["cand_id"])
    s1_sorted, o1 = np.sort(num1), np.argsort(num1)
    c_sorted, o23 = np.sort(num23), np.argsort(num23)
    i1 = np.minimum(np.searchsorted(s1_sorted, a), len(s1_sorted) - 1)
    i2 = np.minimum(np.searchsorted(c_sorted, b), len(c_sorted) - 1)
    m = (s1_sorted[i1] == a) & (c_sorted[i2] == b)
    k = o1[i1[m]].astype(np.int64) * len(num23) + o23[i2[m]]
    o = np.argsort(k)
    return k[o], t["dense_cos"].to_numpy()[m][o]


def main():
    split, country = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[3]) if split == "train" else None
    K, R = opt("--fwd", 10), opt("--rev", 3)
    K2, R2 = opt("--nl-fwd", 0), opt("--nl-rev", 0)
    R3 = opt("--en40", 0)
    t0 = time.time()
    if split == "train":
        src_pairs = f"{WORK_DIR}/train_pairs_{country}_{seed}.parquet"
        out_pairs = f"{WORK_DIR}/train_pairs_{country}_{seed + 10}.parquet"
    else:
        src_pairs = f"{WORK_DIR}/test_cands_{country}.parquet"
        out_pairs = f"{WORK_DIR}/test_cands_{country}_d.parquet"
    assert cache.valid(src_pairs), src_pairs
    s1, s23 = load_country(split, country, sorted(set(BLOCKER_COLS) | {"entity_id", "business_name", "src"}))
    n1, n23 = len(s1), len(s23)
    num1, num23 = _id_num(list(s1.entity_id.to_numpy())), _id_num(list(s23.entity_id.to_numpy()))
    nl23 = ~s23.business_name.fillna("").str.contains("[A-Za-z]", regex=True).to_numpy()
    src23 = s23.src.to_numpy().astype(np.int8)
    # ---- extra pairs
    D = dense_tables(split, num1, num23)
    sel_d = (((D.rf >= 1) & (D.rf <= np.where(D.nlpass, K2, K))) | ((D.rr >= 1) & (D.rr <= np.where(D.nlpass, R2, R)))).values
    dkey = D.s1_idx.values.astype(np.int64) * n23 + D.c_idx.values  # ALL dense pairs: rank features of any pair
    # per pair: dense cos, best fwd / rev rank (non-Latin pass ranks > 10 / > 3 by construction)
    dd = pd.DataFrame({"key": dkey, "cos": D.cos.values, "rf": np.where(D.rf.values > 0, D.rf.values, 999),
                       "rr": np.where(D.rr.values > 0, D.rr.values, 999)}).groupby("key").agg(
        cos=("cos", "max"), rf=("rf", "min"), rr=("rr", "min"))
    dk = dd.index.values
    extra_keys = [np.unique(dkey[sel_d])]  # new candidates: only the pairs within the cut-offs
    en = None
    if R3:
        en = pd.read_parquet(f"{WORK_DIR}/empty_name40_{split}_{country}.parquet")
        en = en[en.en40_rank <= R3]
        en["key"] = en.s1_idx.values.astype(np.int64) * n23 + en.c_idx.values
        en = en.groupby("key").en40_rank.min()
        extra_keys.append(en.index.values)
    kk, kcos = kept_cos(split, num1, num23)
    # ---- old pairs: keys + per-candidate rev1/rev2
    pf = pq.ParquetFile(src_pairs)
    old_keys, revc = [], {}
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["s1_idx", "c_idx", "rev1_full", "rev2_full", "rev1_name", "rev2_name"])
        old_keys.append(t["s1_idx"].to_numpy().astype(np.int64) * n23 + t["c_idx"].to_numpy())
        c = t["c_idx"].to_numpy()
        for col in ("rev1_full", "rev2_full", "rev1_name", "rev2_name"):
            revc.setdefault(col, np.full(n23, np.nan, dtype=np.float32))[c] = t[col].to_numpy()
    old_keys = np.sort(np.concatenate(old_keys))
    if split == "train":  # only the S1 sampled in this seed's file
        sel = pd.read_parquet(src_pairs.replace(".parquet", "_s1.parquet"))["s1_idx"].to_numpy()
        is_sel = np.zeros(n1, dtype=bool)
        is_sel[sel] = True
    else:
        is_sel = np.ones(n1, dtype=bool)
    new = np.unique(np.concatenate(extra_keys))
    new = new[is_sel[new // n23] & ~isin_sorted(new, old_keys)]
    ns, nc = (new // n23).astype(np.int32), (new % n23).astype(np.int32)
    log(f"[{split} {country}{'' if seed is None else ' seed %d' % seed}] old pairs {len(old_keys)}, dense-new {len(new)} "
        f"(+{len(new) / max(1, is_sel.sum()):.2f}/S1; fwd<={K} rev<={R} nl {K2}/{R2} en40 {R3})")
    # ---- TF-IDF cosines + missing rev1/rev2 for the new pairs
    mats, _ = build_matrices(s1, s23, log=lambda m: None)
    NEW = pd.DataFrame({"s1_idx": ns, "c_idx": nc})
    for k in KINDS:
        X1, X23 = mats[k]
        NEW[f"sc_{k}"] = pair_cosine(X1, X23, ns, nc)
    miss = np.unique(nc[np.isnan(revc["rev1_full"][nc])]).astype(np.int32)
    for k in ("full", "name"):
        if len(miss):
            X1, X23 = mats[k]
            c, s, sc, rk = reverse_topr(X1, X23, miss, 2)
            revc[f"rev1_{k}"][c[rk == 0]] = sc[rk == 0]
            revc[f"rev2_{k}"][c[rk == 1]] = sc[rk == 1]
            revc[f"rev1_{k}"][miss] = np.nan_to_num(revc[f"rev1_{k}"][miss])
            revc[f"rev2_{k}"][miss] = np.nan_to_num(revc[f"rev2_{k}"][miss])
        NEW[f"rev1_{k}"], NEW[f"rev2_{k}"] = revc[f"rev1_{k}"][nc], revc[f"rev2_{k}"][nc]
    del mats
    log(f"  cosines for new pairs; rev1/rev2 computed for {len(miss)} candidates without blocking pairs")
    for h in [c for c in BLOCK_COLS if c.startswith("hit_")]:
        NEW[h] = np.int8(0)
    NEW["src"] = src23[nc]
    if split == "train":
        gt = parse_gt(pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False))
        pos23 = pd.Index(s23.entity_id.to_numpy())
        ids1 = s1.entity_id.to_numpy()
        ti = np.repeat(sel, [len(gt[e]) for e in ids1[sel]])
        tc = pos23.get_indexer([m for e in ids1[sel] for m in gt[e]])
        truth = np.unique(ti.astype(np.int64) * n23 + tc)
        NEW["label"] = isin_sorted(new, truth).astype(np.int8)
        log(f"  new positives {int(NEW.label.sum())} (blocking misses recovered)")
        del gt
    del s1, s23
    a1, a23 = load_country(split, country, FIELDS)
    s1_tbl, s23_tbl = pa.Table.from_pandas(a1[FIELDS], preserve_index=False), pa.Table.from_pandas(a23[FIELDS], preserve_index=False)
    del a1, a23

    def dense_cols(df, is_new):
        key = df.s1_idx.values.astype(np.int64) * n23 + df.c_idx.values
        pos = np.minimum(np.searchsorted(dk, key), max(len(dk) - 1, 0))
        hit = (dk[pos] == key) if len(dk) else np.zeros(len(df), bool)
        pk = np.minimum(np.searchsorted(kk, key), len(kk) - 1)
        khit = kk[pk] == key
        df["dense_cos"] = np.where(hit, dd.cos.values[pos], np.where(khit, kcos[pk], np.nan)).astype(np.float32)
        rf, rr = dd.rf.values[pos], dd.rr.values[pos]
        big_f, big_r = 51, 51  # not in any dense top-k (same value in every file)
        df["dense_rank_fwd"] = np.where(hit & (rf < 999), rf, big_f).astype(np.float32)
        df["dense_rank_rev"] = np.where(hit & (rr < 999), rr, big_r).astype(np.float32)
        df["is_dense_new"] = np.float32(is_new)
        df["cand_nonlatin"] = nl23[df.c_idx.values].astype(np.float32)
        if en is not None:
            e = en.reindex(key).values
            df["en40_rank"] = np.where(np.isfinite(e), e, 41).astype(np.float32)
        else:
            df["en40_rank"] = np.float32(41)
        return df

    # ---- write the union chunk by chunk (row groups of complete S1 groups)
    writer = fwriter = None
    feats_src = pq.ParquetFile(cache.group_path(src_pairs, "base", "test")) if split == "test" else None
    out_feats = cache.group_path(out_pairs, "base", "test") if split == "test" else None
    lows = [int(pq.ParquetFile(src_pairs).read_row_group(i, columns=["s1_idx"])["s1_idx"].to_numpy().min())
            for i in range(pf.num_row_groups)] if split == "train" else [i * TEST_CHUNK for i in range(pf.num_row_groups)]
    bounds = lows[1:] + [n1 + 1]
    n_rows = n_new = 0
    for i in range(pf.num_row_groups):
        old = pf.read_row_group(i).to_pandas()
        if split == "test":
            old = pd.concat([old, feats_src.read_row_group(i).to_pandas()], axis=1)
        lo, hi = (lows[i] if i else -1), bounds[i]
        m = (ns >= lo) & (ns < hi)
        part = NEW[m].reset_index(drop=True)
        if len(part):
            F = compute_features(s1_tbl, s23_tbl, part.s1_idx.values, part.c_idx.values)
            part = pd.concat([part, pd.DataFrame(F, columns=FEATURE_NAMES, copy=False)], axis=1)
        dtypes = old.dtypes
        old = dense_cols(old, 0)
        part = dense_cols(part, 1)
        df = pd.concat([old, part], ignore_index=True, sort=False).sort_values(["s1_idx", "c_idx"], kind="stable")
        df = df.reset_index(drop=True)
        for c, t in dtypes.items():  # identical schema in every row group
            if c in df.columns and df[c].dtype != t and not (t.kind in "iub" and df[c].isna().any()):
                df[c] = df[c].astype(t)
        for k in KINDS:
            df[f"rk_{k}"] = df.groupby("s1_idx")[f"sc_{k}"].rank(ascending=False, method="first").astype(np.int16)
        if split == "train":
            df = add_string_group_features(add_block_group_features(df))
        for c in df.columns:
            if df[c].dtype == bool:
                df[c] = df[c].astype(np.int8)
        n_rows += len(df)
        n_new += len(part)
        if split == "train":
            tbl = pa.Table.from_pandas(df, preserve_index=False)
            writer = writer or pq.ParquetWriter(out_pairs, tbl.schema)
            writer.write_table(tbl, row_group_size=max(1, tbl.num_rows))
        else:
            ccols = [c for c in pf.schema_arrow.names] + DENSE_INFILE
            tbl = pa.Table.from_pandas(df[ccols], preserve_index=False)
            ftbl = pa.Table.from_pandas(df[FEATURE_NAMES].astype(np.float32), preserve_index=False)
            writer = writer or pq.ParquetWriter(out_pairs, tbl.schema)
            fwriter = fwriter or pq.ParquetWriter(out_feats, ftbl.schema)
            writer.write_table(tbl, row_group_size=max(1, tbl.num_rows))
            fwriter.write_table(ftbl, row_group_size=max(1, ftbl.num_rows))
        log(f"  row group {i + 1}/{pf.num_row_groups}: {len(df)} rows ({len(part)} new), peak RSS {rss():.1f} GB")
        del old, part, df, tbl
    writer.close()
    if fwriter:
        fwriter.close()
    assert n_new == len(NEW), (n_new, len(NEW))
    if split == "train":
        cache.write_meta(out_pairs, n_s1=int(is_sel.sum()), seed=seed + 10, dense=dict(fwd=K, rev=R, nl=[K2, R2], en40=R3))
        pd.read_parquet(src_pairs.replace(".parquet", "_s1.parquet")).to_parquet(
            out_pairs.replace(".parquet", "_s1.parquet"), index=False)
    else:
        cache.write_meta(out_pairs, n_s1=n1, chunk_s1=TEST_CHUNK, dense=dict(fwd=K, rev=R, nl=[K2, R2], en40=R3))
        cache.write_meta(out_feats, group="base")
    log(f"wrote {out_pairs}: {n_rows} rows ({n_new} dense-new), {time.time() - t0:.0f}s, peak RSS {rss():.1f} GB")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
