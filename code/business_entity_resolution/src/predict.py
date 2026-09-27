"""Inference on the test set, per country, from caches:
  work/test_cands_<country>.parquet : candidate pairs + blocking columns (one row group per chunk of S1)
  work/test_feats_<country>.parquet : base pair features, same rows / row groups
  work/test_feats_<country>.<g>.parquet : appended feature groups (append_features.py)
Caches are reused while cache.code_hash() (blocking.py + normalize.py + translit.py) is unchanged.

Scoring: blocking-stage group features on the full candidate list (as in training) -> optional pruner
(models.pkl["prune"], see pruner.py) -> per row group, ONLY the kept pairs: string group features,
stage 1, stage 2, calibration -> after all chunks of a country: one S1 per candidate, then the
expected-F0.5 decoder. candidate_pairs.tsv is exactly the kept (scored) set.

Usage: python predict.py [--rescore] [--countries India,US,France] [--miss-rate 0.0] [--extra-miss-rate 0.02]
                         [--models PKL] [--out DIR] [--tag T] [--smoke]
  --extra-miss-rate : a second decoding of the same scores -> work/<tag>matching_results_mr<rate>.tsv
  --rescore : caches must exist and be valid; never blocks or computes features.
  --out/--tag : write DIR/<tag>matching_results.tsv etc. (default output/, no tag)."""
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

import cache
import pruner
import siblings
from blocking import BLOCKER_COLS, block_country, load_country
from features import compute_features, FEATURE_NAMES, FIELDS, GROUPS
from model import add_block_group_features, add_string_group_features, add_stage2_features, assign_unique, \
    decode_sets, STAGE2_CE, STAGE2_EXTRA, stage2_ce_features
from paths import WORK_DIR, OUT_DIR

CHUNK_S1 = 50_000


def log(m):
    print(m, flush=True)


def rss():
    mi = psutil.Process().memory_info()
    return mi.rss / 1e9, mi.peak_wset / 1e9


def _join_ids(ids, owner, n_owner, order_key):
    """ids (pa.Array) grouped by owner (0..n_owner-1), ordered by order_key -> one comma-joined string per owner."""
    order = np.lexsort((order_key, owner))
    offsets = np.zeros(n_owner + 1, dtype=np.int64)
    np.cumsum(np.bincount(owner, minlength=n_owner), out=offsets[1:])
    lists = pa.LargeListArray.from_arrays(pa.array(offsets), ids.take(pa.array(order)))
    return pc.binary_join(lists, pa.scalar(",", pa.large_string()))


def _smoke_rows(n1, n23):
    rng = np.random.default_rng(0)
    return np.sort(rng.choice(n1, min(3000, n1), replace=False)), np.sort(rng.choice(n23, min(60000, n23), replace=False))


def _load(country, cols, smoke):
    s1, s23 = load_country("test", country, cols)
    if smoke:
        r1, r23 = _smoke_rows(len(s1), len(s23))
        s1, s23 = s1.iloc[r1].reset_index(drop=True), s23.iloc[r23].reset_index(drop=True)
    return s1, s23


def ensure_cache(country, smoke, rescore, cands_suffix=""):
    """Blocking + base features, computed only when the cache is missing or stale. cands_suffix "_d": the
    dense-augmented caches of build_dense.py (never built here)."""
    sfx = ("_smoke" if smoke else "") + cands_suffix
    cands_path = f"{WORK_DIR}/test_cands_{country}{sfx}.parquet"
    feats_path = cache.group_path(cands_path, "base", "test")
    if cache.valid(cands_path):
        log(f"[{country}] cached candidates {cands_path} (hash {cache.code_hash()})")
    else:
        if rescore or cands_suffix:
            sys.exit(f"--rescore: {cands_path} is missing or stale (code hash {cache.code_hash()})")
        t = time.time()
        s1, s23 = _load(country, BLOCKER_COLS, smoke)
        n1 = len(s1)
        pairs = block_country(s1, s23, log=log)
        del s1, s23
        _, src = _load(country, ["src"], smoke)
        pairs["src"] = src["src"].values[pairs["c_idx"].values].astype(np.int8)
        for c in pairs.columns:
            if pairs[c].dtype == bool:
                pairs[c] = pairs[c].astype(np.int8)
        bounds = np.searchsorted(pairs["s1_idx"].values, np.arange(0, n1 + CHUNK_S1, CHUNK_S1))
        tbl = pa.Table.from_pandas(pairs, preserve_index=False)
        del pairs
        with pq.ParquetWriter(cands_path, tbl.schema) as w:
            for a, b in zip(bounds[:-1], bounds[1:]):
                w.write_table(tbl.slice(a, b - a), row_group_size=max(1, b - a))
        cache.write_meta(cands_path, n_s1=n1, chunk_s1=CHUNK_S1)
        log(f"[{country}] blocking cached: {tbl.num_rows} pairs ({tbl.num_rows / n1:.1f}/S1) {time.time() - t:.0f}s, "
            f"peak RSS {rss()[1]:.1f} GB")
        del tbl
    n_rows = cache.read_meta(cands_path)["rows"]
    if cache.valid(feats_path, rows=n_rows):
        log(f"[{country}] cached base features {feats_path}")
    else:
        if rescore:
            sys.exit(f"--rescore: {feats_path} is missing or stale")
        t = time.time()
        s1, s23 = _load(country, FIELDS, smoke)
        s1_tbl = pa.Table.from_pandas(s1[FIELDS], preserve_index=False)
        s23_tbl = pa.Table.from_pandas(s23[FIELDS], preserve_index=False)
        del s1, s23
        pf = pq.ParquetFile(cands_path)
        writer = None
        for i in range(pf.num_row_groups):
            rg = pf.read_row_group(i, columns=["s1_idx", "c_idx"])
            F = compute_features(s1_tbl, s23_tbl, rg["s1_idx"].to_numpy(), rg["c_idx"].to_numpy())
            ft = pa.table({k: F[:, j] for j, k in enumerate(FEATURE_NAMES)})
            writer = writer or pq.ParquetWriter(feats_path, ft.schema)
            writer.write_table(ft, row_group_size=max(1, ft.num_rows))
            if (i + 1) % 5 == 0:
                log(f"[{country}] base features row group {i + 1}/{pf.num_row_groups} ({time.time() - t:.0f}s)")
        writer.close()
        cache.write_meta(feats_path, group="base")
        log(f"[{country}] base features cached ({time.time() - t:.0f}s), peak RSS {rss()[1]:.1f} GB")
    return cands_path


def score_rows(sub, F, models, t23=None):
    """sub: blocking + block-group columns of the kept pairs of complete S1 groups; F: DataFrame of pair
    features (base + appended groups) for the same rows -> calibrated p."""
    feats1, feats2 = models["feats1"], models["feats2"]
    k1 = len(feats1)
    g = add_string_group_features(pd.DataFrame({"s1_idx": sub["s1_idx"].values, "n_tsr": F["n_tsr"].values,
                                                "a_tsr": F["a_tsr"].values}))
    X = np.empty((len(sub), len(feats2)), dtype=np.float32, order="F")
    for j, c in enumerate(feats1):
        src = F if c in F.columns else (g if c in g.columns else sub)
        X[:, j] = src[c].values
    p1 = models["m1"].predict(X[:, :k1])
    st2 = add_stage2_features(pd.DataFrame({"s1_idx": sub["s1_idx"].values}), p1)
    for j, c in enumerate(STAGE2_EXTRA):
        X[:, k1 + j] = st2[c].values
    o = k1 + len(STAGE2_EXTRA)
    if models.get("sib"):
        S = siblings.sib_core(sub["s1_idx"].values, sub["c_idx"].values, p1, t23)
        for j, c in enumerate(siblings.SIB_NAMES):
            X[:, o + j] = S[c].values
        o += len(siblings.SIB_NAMES)
    if models.get("ce2"):
        S = stage2_ce_features(sub["s1_idx"].values, p1, F["ce_score"].values)
        for j, c in enumerate(STAGE2_CE):
            X[:, o + j] = S[c].values
        o += len(STAGE2_CE)
    assert o == len(feats2), (o, len(feats2))
    p2 = models["m2"].predict(X)
    return models["cal"].predict(p2).astype(np.float32)


def run_country(country, models, miss_rate, smoke, rescore, extra_mr=None):
    t0 = time.time()
    cands_path = ensure_cache(country, smoke, rescore, models.get("cands_suffix", ""))
    # base features always; "infile" groups (DI) are columns of the candidate file itself
    groups = ["base"] + [g for g in models.get("groups", []) if g != "base" and not GROUPS[g].get("infile")]
    paths = {g: cache.group_path(cands_path, g, "test") for g in groups}
    versions = models.get("group_versions", {})  # models trained before versioning used v1 groups
    for g, p in paths.items():
        rows = cache.read_meta(cands_path)["rows"]
        ok = cache.valid(p, rows=rows) if g == "base" else cache.group_valid(p, rows, versions.get(g, 1))
        if not ok:
            sys.exit(f"feature group {g} (version {versions.get(g, 1)}) not cached for {country}: "
                     f"run append_features.py {g} test")
    t_score = time.time()
    n1 = cache.read_meta(cands_path)["n_s1"]
    prune = models.get("prune")
    pm = models.get("pruner")
    need = set(models["feats1"]) | {"s1_idx", "c_idx"}
    pfc = pq.ParquetFile(cands_path)
    pfs = {g: pq.ParquetFile(path) for g, path in paths.items()}
    t23 = None
    if models.get("sib"):
        _, s23 = _load(country, siblings.SIB_FIELDS, smoke)
        t23 = {k: (pa.array(s23[k].to_numpy(), pa.large_string()) if k != "src" else s23[k].to_numpy())
               for k in siblings.SIB_FIELDS}
        del s23
    # one row group = complete S1 groups: block-group features, pruner, features and models per row group
    s1_parts, c_parts, p_parts = [], [], []
    n_block = 0
    for i in range(pfc.num_row_groups):
        cands = add_block_group_features(pfc.read_row_group(i).to_pandas())
        n_block += len(cands)
        if prune:
            score = (pm.predict(cands[models.get("prune_feats", pruner.PRUNE_FEATS)].to_numpy(np.float32))
                     if pm is not None else None)
            km = pruner.keep_mask(cands, prune, score)
        else:
            km = np.ones(len(cands), dtype=bool)
        if km.any():
            F = pd.concat([pfs[g].read_row_group(i).to_pandas() for g in groups], axis=1)
            assert len(F) == len(cands)
            masked = [c for g in groups if g != "base" and (cache.read_meta(paths[g]) or {}).get("mask")
                      for c in GROUPS[g]["names"]]
            bad = F.loc[km, masked].isna().any(axis=1).to_numpy() if masked else np.zeros(int(km.sum()), bool)
            if bad.any():  # a masked feature group (append_features --keep-from) did not cover a kept pair
                sys.exit(f"[{country}] {int(bad.sum())} kept pairs have NaN features: recompute the masked group "
                         f"with a looser --prune setting")
            sub = cands[[c for c in cands.columns if c in need]][km]
            p_parts.append(score_rows(sub, F[km].reset_index(drop=True), models, t23))
            s1_parts.append(sub["s1_idx"].values)
            c_parts.append(sub["c_idx"].values)
            del F, sub
        del cands
    s1_k, c_k = np.concatenate(s1_parts), np.concatenate(c_parts)
    p_k = np.concatenate(p_parts).astype(np.float64)
    pq.write_table(pa.table({"s1_idx": s1_k, "c_idx": c_k, "p": p_k.astype(np.float32)}),
                   f"{WORK_DIR}/test_scored_{country}{'_smoke' if smoke else ''}.parquet")
    ku = assign_unique(s1_k, c_k, p_k)
    ui = np.flatnonzero(ku)

    def decode_mr(mr):
        m = np.zeros(len(p_k), dtype=bool)
        m[ui[decode_sets(s1_k[ui], p_k[ui], mr)]] = True
        return m

    sel = decode_mr(miss_rate)
    t_dec = time.time()
    ids1, ids23 = _load(country, ["entity_id"], smoke)
    ids1 = pa.array(ids1["entity_id"].to_numpy(), pa.large_string())
    ids23 = pa.array(ids23["entity_id"].to_numpy(), pa.large_string())
    cand_str = _join_ids(ids23.take(pa.array(c_k)), s1_k, n1, -p_k)
    match_str = _join_ids(ids23.take(pa.array(c_k[sel])), s1_k[sel], n1, -p_k[sel])
    n_match = np.bincount(s1_k[sel], minlength=n1)
    n_cand = np.bincount(s1_k, minlength=n1)
    st = dict(country=country, n_s1=n1, block_cands_per_s1=n_block / n1, cands_per_s1=len(p_k) / n1,
              cands_p99=float(np.percentile(n_cand, 99)), zero_cand_s1=int((n_cand == 0).sum()),
              matches_per_s1=float(n_match.mean()), empty_pct=float((n_match == 0).mean() * 100),
              score_seconds=t_dec - t_score, seconds=time.time() - t0, peak_rss_gb=rss()[1])
    log(f"[{country}] kept {len(p_k)} of {n_block} pairs ({st['cands_per_s1']:.2f}/S1, prune={prune}); "
        f"{st['matches_per_s1']:.2f} matches/S1, empty {st['empty_pct']:.2f}%; {st['seconds']:.0f}s, peak {st['peak_rss_gb']:.1f} GB")
    extra = None
    if extra_mr is not None:
        sx = decode_mr(extra_mr)
        nx = np.bincount(s1_k[sx], minlength=n1)
        st.update({f"matches_per_s1_mr{extra_mr}": float(nx.mean()), f"empty_pct_mr{extra_mr}": float((nx == 0).mean() * 100)})
        extra = pa.table({"source1_entity_id": ids1,
                          "matched_entity_ids": _join_ids(ids23.take(pa.array(c_k[sx])), s1_k[sx], n1, -p_k[sx])})
    return (pa.table({"source1_entity_id": ids1, "candidate_entity_ids": cand_str}),
            pa.table({"source1_entity_id": ids1, "matched_entity_ids": match_str}), st, extra)


def write_tsv(tables, path, header):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\t".join(header) + "\n")
        for t in tables:
            for a in range(0, t.num_rows, 100_000):
                s = t.slice(a, 100_000)
                f.writelines(f"{x}\t{y}\n" for x, y in zip(s.column(0).to_pylist(), s.column(1).to_pylist()))


def main():
    args = sys.argv[1:]
    smoke, rescore = "--smoke" in args, "--rescore" in args
    opt = lambda k, d: args[args.index(k) + 1] if k in args else d
    miss_rate = float(opt("--miss-rate", 0.0))
    extra_mr = float(opt("--extra-miss-rate", "nan"))
    extra_mr = None if extra_mr != extra_mr else extra_mr
    models_path = opt("--models", f"{WORK_DIR}/models.pkl")
    with open(models_path, "rb") as f:
        models = pickle.load(f)
    all_c = pd.read_parquet(f"{WORK_DIR}/test_s1.parquet", columns=["country"])["country"].unique().tolist()
    countries = opt("--countries", ",".join(sorted(all_c))).split(",")
    out_dir = opt("--out", WORK_DIR if smoke else OUT_DIR)
    tag = opt("--tag", "smoke_" if smoke else "")
    t0 = time.time()
    cand_t, match_t, extra_t, stats = [], [], [], []
    for c in countries:
        ct, mt, st, xt = run_country(c, models, miss_rate, smoke, rescore, extra_mr)
        cand_t.append(ct)
        match_t.append(mt)
        extra_t.append(xt)
        stats.append(st)
    os.makedirs(out_dir, exist_ok=True)
    if smoke or set(countries) == set(all_c):
        write_tsv(cand_t, f"{out_dir}/{tag}candidate_pairs.tsv", ["source1_entity_id", "candidate_entity_ids"])
        write_tsv(match_t, f"{out_dir}/{tag}matching_results.tsv", ["source1_entity_id", "matched_entity_ids"])
        log(f"wrote {out_dir}/{tag}candidate_pairs.tsv and {tag}matching_results.tsv")
        if extra_mr is not None:
            xp = f"{WORK_DIR}/{tag}matching_results_mr{str(extra_mr).replace('0.', '0')}.tsv"
            write_tsv(extra_t, xp, ["source1_entity_id", "matched_entity_ids"])
            log(f"wrote {xp} (miss_rate {extra_mr})")
    pd.DataFrame(stats).to_csv(f"{WORK_DIR}/{tag}predict_stats.tsv", sep="\t", index=False)
    log(pd.DataFrame(stats).to_string(index=False))
    log(f"total {time.time() - t0:.0f}s, peak RSS {rss()[1]:.1f} GB")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
