"""Append a feature group (features.GROUPS) to the cached pairs of one split, without touching existing
columns. Usage: python append_features.py <group> <train|test> [--countries A,B] [--force] [--version N]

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
    if split == "train":
        return {c: f"{WORK_DIR}/train_pairs_{c}_0.parquet" for c in countries or ("India", "US")}
    return {c: f"{WORK_DIR}/test_cands_{c}.parquet" for c in countries or ("France", "India", "US")}


def main():
    args = sys.argv[1:]
    group, split = args[0], args[1]
    countries = args[args.index("--countries") + 1].split(",") if "--countries" in args else None
    G = dict(GROUPS[group])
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
        s1, s23 = load_country(split, country, G["fields"])
        t1, t23 = _columns(s1, G["fields"]), _columns(s23, G["fields"])
        del s1, s23
        ctx = G["prep"](t1, t23, log) if G.get("prep") else None
        if isinstance(ctx, dict):
            ctx["b_version"] = version
        pf = pq.ParquetFile(path)
        writer = None
        for i in range(pf.num_row_groups):
            rg = pf.read_row_group(i, columns=["s1_idx", "c_idx"])
            a, b = rg["s1_idx"].to_numpy(), rg["c_idx"].to_numpy()
            A = {k: (v.take(pa.array(a)) if isinstance(v, pa.Array) else v[a]) for k, v in t1.items()}
            B = {k: (v.take(pa.array(b)) if isinstance(v, pa.Array) else v[b]) for k, v in t23.items()}
            cols = G["fn"](A, B, ctx)
            tbl = pa.table({k: np.asarray(cols[k], dtype=np.float32) for k in G["names"]})
            writer = writer or pq.ParquetWriter(out, tbl.schema)
            writer.write_table(tbl, row_group_size=max(1, tbl.num_rows))
        writer.close()
        cache.write_meta(out, group=group, pairs=path, version=G.get("version", 1))
        log(f"[{split} {country}] group {group}: {len(G['names'])} columns x {rows} rows ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
