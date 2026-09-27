"""Append a feature group (features.GROUPS) to the cached pairs of one split, without touching existing
columns. Usage: python append_features.py <group> <train|test> [--countries A,B] [--force] [--version N]
       [--keep-from MODELS_PKL --prune SETTING]  (compute only rows that pruner setting keeps; others NaN)

train: work/train_pairs_<country>_0.parquet -> work/train_pairs_<country>_0.<group>.parquet
test : work/test_cands_<country>.parquet    -> work/test_feats_<country>.<group>.parquet
The sidecar has the same rows and row groups as the pairs file. A group's optional "prep" step sees the
whole country's S1 and S2/S3 tables of that split (unlabeled), e.g. for token frequency vocabularies."""
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import cache
import pruner
from model import add_block_group_features
from blocking import load_country
from features import GROUPS, _large
from paths import WORK_DIR


def log(m):
    print(m, flush=True)


def _columns(df, fields):
    """numeric columns -> numpy, string columns -> pyarrow large_string."""
    return {k: df[k].to_numpy() if pd.api.types.is_numeric_dtype(df[k]) else _large(pa.array(df[k].to_numpy(), pa.large_string()))
            for k in fields}


def pairs_files(split, countries):
    if split == "train":  # every sample file: train_pairs_<country>_<seed>.parquet
        import glob
        import re
        out = {}
        for f in sorted(glob.glob(f"{WORK_DIR}/train_pairs_*_*.parquet")):
            m = re.search(r"train_pairs_([A-Za-z]+)_(\d+)\.parquet$", f)
            if m and (not countries or m.group(1) in countries):
                out[f"{m.group(1)}_{m.group(2)}"] = f
        return out
    sfx = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else ""  # "_d": dense-augmented caches
    return {c: f"{WORK_DIR}/test_cands_{c}{sfx}.parquet" for c in countries or ("France", "India", "US")}


def main():
    args = sys.argv[1:]
    group, split = args[0], args[1]
    countries = args[args.index("--countries") + 1].split(",") if "--countries" in args else None
    G = dict(GROUPS[group])
    keep_pruner, keep_setting, keep_feats = None, None, pruner.PRUNE_FEATS
    if "--keep-from" in args:  # e.g. --keep-from work/models_final.pkl --prune th:0.005:14
        import pickle
        with open(args[args.index("--keep-from") + 1], "rb") as f:
            _m = pickle.load(f)
            keep_pruner, keep_feats = _m["pruner"], _m.get("prune_feats", pruner.PRUNE_FEATS)
        keep_setting = args[args.index("--prune") + 1]
    if "--version" in args:  # recompute an older group version (group B: 1 = models v2, 3 = v3b)
        G["version"] = int(args[args.index("--version") + 1])
    for country, path in pairs_files(split, countries).items():
        t0 = time.time()
        if not cache.valid(path):
            sys.exit(f"{path} missing or stale for code hash {cache.code_hash()}")
        out = cache.group_path(path, group, split)
        rows = cache.read_meta(path)["rows"]
        version = G.get("version", 1)
        if cache.group_valid(out, rows, version) and "--force" not in args:
            log(f"[{split} {country}] group {group} v{version} already cached: {out}")
            continue
        if cache.read_meta(out):
            log(f"[{split} {country}] replacing stale group {group} sidecar (v{cache.read_meta(out).get('version', 1)} -> v{version})")
        s1, s23 = load_country(split, country.split("_")[0], G["fields"])
        t1, t23 = _columns(s1, G["fields"]), _columns(s23, G["fields"])
        del s1, s23
        prep = G.get("prep")
        if prep is None:
            ctx = None
        elif "split" in __import__("inspect").signature(prep).parameters:
            ctx = prep(t1, t23, log, split=split)
        else:
            ctx = prep(t1, t23, log)
        if isinstance(ctx, dict):
            ctx["b_version"] = version
        pf = pq.ParquetFile(path)
        writer = None
        n_done = 0
        for i in range(pf.num_row_groups):
            rg = pf.read_row_group(i, columns=["s1_idx", "c_idx"])
            a, b = rg["s1_idx"].to_numpy(), rg["c_idx"].to_numpy()
            sub = np.arange(len(a))
            if keep_pruner is not None:  # only rows a pruner setting at least this loose can keep; others NaN
                cands = add_block_group_features(pf.read_row_group(i).to_pandas())
                score = keep_pruner.predict(cands[keep_feats].to_numpy(np.float32))
                sub = np.flatnonzero(pruner.keep_mask(cands, keep_setting, score))
                del cands
            n_done += len(sub)
            A = {k: (v.take(pa.array(a[sub])) if isinstance(v, pa.Array) else v[a[sub]]) for k, v in t1.items()}
            B = {k: (v.take(pa.array(b[sub])) if isinstance(v, pa.Array) else v[b[sub]]) for k, v in t23.items()}
            cols = G["fn"](A, B, ctx) if len(sub) else {k: np.zeros(0) for k in G["names"]}
            full = {}
            for k in G["names"]:
                x = np.full(len(a), np.nan, dtype=np.float32)
                x[sub] = np.asarray(cols[k], dtype=np.float32)
                full[k] = x
            tbl = pa.table(full)
            writer = writer or pq.ParquetWriter(out, tbl.schema)
            writer.write_table(tbl, row_group_size=max(1, tbl.num_rows))
        writer.close()
        cache.write_meta(out, group=group, pairs=path, version=G.get("version", 1),
                         computed_rows=int(n_done), mask=keep_setting if keep_pruner is not None else None)
        if isinstance(ctx, dict) and ctx.get("_pool") is not None:
            ctx["_pool"].close()
        log(f"[{split} {country}] group {group}: {len(G['names'])} columns x {rows} rows ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
