"""Equality + speed of the vectorised features.py against the previous per-pair Python version.
Usage: python bench_features.py [country=India] [n_pairs=200000]
Pairs are real candidate pairs sampled from work/block_pool_<country>_20000.parquet (block_eval)."""
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import pyarrow as pa
from rapidfuzz import fuzz
from rapidfuzz.distance import JaroWinkler, Levenshtein

import features
from blocking import load_country
from normalize import phon_key
from paths import WORK_DIR


# ---------------------------------------------------------------- previous implementation (reference)
def _toks(s):
    return s.split() if s else []


def _acronym(toks):
    return "".join(t[0] for t in toks if t)


def old_pair_features(a, b):
    f = []
    na, nb = a["name_core"], b["name_core"]
    ta, tb = _toks(na), _toks(nb)
    sa, sb = set(ta), set(tb)
    inter = len(sa & sb)
    f += [JaroWinkler.normalized_similarity(na, nb), fuzz.ratio(na, nb) / 100, fuzz.token_set_ratio(na, nb) / 100,
          fuzz.token_sort_ratio(na, nb) / 100, fuzz.partial_ratio(na, nb) / 100,
          fuzz.ratio(a["name_sq"], b["name_sq"]) / 100, fuzz.ratio(a["name_full"], b["name_full"]) / 100,
          Levenshtein.normalized_similarity(na, nb),
          inter / max(1, len(sa | sb)), inter / max(1, min(len(sa), len(sb))), len(ta), len(tb),
          abs(len(ta) - len(tb)), float(bool(ta) and bool(tb) and ta[0] == tb[0])]
    acro = 0.0
    if len(ta) >= 2 and len(tb) == 1 and _acronym(ta) == tb[0]:
        acro = 1.0
    elif len(tb) >= 2 and len(ta) == 1 and _acronym(tb) == ta[0]:
        acro = 1.0
    f.append(acro)
    numa = {t for t in ta if any(c.isdigit() for c in t)}
    numb = {t for t in tb if any(c.isdigit() for c in t)}
    f += [len(numa), len(numb), float(bool(numa) and bool(numb) and not (numa & numb)),
          float(bool(numa & numb))]
    pl = 0
    for x, y in zip(na, nb):
        if x != y:
            break
        pl += 1
    f += [pl / max(1, min(len(na), len(nb))), len(na), len(nb),
          float(bool(na) and bool(nb) and (na in nb or nb in na))]
    xa, xb = a["name_sfx"], b["name_sfx"]
    f += [float(bool(xa)), float(bool(xb)), float(bool(xa) and xa == xb), float(bool(xa) and bool(xb) and xa != xb)]
    aa, ab = a["addr_full"], b["addr_full"]
    ata, atb = _toks(aa), _toks(ab)
    asa, asb = set(ata), set(atb)
    ainter = len(asa & asb)
    f += [float(bool(aa)), float(bool(ab)),
          fuzz.token_set_ratio(aa, ab) / 100 if aa and ab else 0.0,
          fuzz.partial_ratio(aa, ab) / 100 if aa and ab else 0.0,
          ainter / max(1, len(asa | asb)), ainter / max(1, min(len(asa), len(asb))), len(ata), len(atb),
          Levenshtein.normalized_similarity(aa, ab) if aa and ab else 0.0]
    ha, hb = a["addr_hnum"], b["addr_hnum"]
    f += [float(bool(ha)), float(bool(hb)), float(bool(ha) and ha == hb), float(bool(ha) and bool(hb) and ha != hb),
          fuzz.ratio(ha, hb) / 100 if ha and hb else 0.0]
    nsa, nsb = set(_toks(a["addr_nums"])), set(_toks(b["addr_nums"]))
    f += [len(nsa & nsb) / max(1, len(nsa | nsb)), float(bool(nsa) and bool(nsb) and not (nsa & nsb)),
          len(nsa), len(nsb)]
    sta, stb = a["addr_state"], b["addr_state"]
    f += [float(bool(sta)), float(bool(stb)), float(bool(sta) and sta == stb), float(bool(sta) and bool(stb) and sta != stb)]
    ra, rb = a["addr_street"], b["addr_street"]
    f += [float(bool(ra)), float(bool(rb)), fuzz.ratio(ra, rb) / 100 if ra and rb else 0.0,
          float(bool(ra) and ra == rb)]
    ca = {t for t in asa if not any(c.isdigit() for c in t)} - set(_toks(ra))
    cb = {t for t in asb if not any(c.isdigit() for c in t)} - set(_toks(rb))
    f.append(len(ca & cb) / max(1, min(len(ca), len(cb))) if ca and cb else 0.0)
    pa_, pb_ = phon_key(na), phon_key(nb)
    spa, spb = set(pa_.split()), set(pb_.split())
    f += [fuzz.ratio(pa_, pb_) / 100, len(spa & spb) / max(1, len(spa | spb)), fuzz.token_set_ratio(pa_, pb_) / 100]
    return f


def _old_chunk(args):
    A, B = args
    n = len(A["name_core"])
    out = np.empty((n, len(features.FEATURE_NAMES)), dtype=np.float32)
    keys = list(A.keys())
    for i in range(n):
        out[i] = old_pair_features({k: A[k][i] for k in keys}, {k: B[k][i] for k in keys})
    return out


def old_compute_features(s1_tbl, s23_tbl, s1_idx, c_idx, workers, chunk):
    n = len(s1_idx)

    def gen():
        for a in range(0, n, chunk):
            b = min(a + chunk, n)
            ia, ib = pa.array(s1_idx[a:b]), pa.array(c_idx[a:b])
            yield ({k: s1_tbl[k].take(ia).to_pylist() for k in features.FIELDS},
                   {k: s23_tbl[k].take(ib).to_pylist() for k in features.FIELDS})

    with Pool(workers) as pool:
        return np.vstack(list(pool.imap(_old_chunk, gen(), chunksize=1)))


# ---------------------------------------------------------------- benchmark
def main():
    country = sys.argv[1] if len(sys.argv) > 1 else "India"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200_000
    t0 = time.time()
    s1, s23 = load_country("train", country, features.FIELDS)
    s1_tbl = pa.Table.from_pandas(s1, preserve_index=False)
    s23_tbl = pa.Table.from_pandas(s23, preserve_index=False)
    del s1, s23
    pool = pd.read_parquet(f"{WORK_DIR}/block_pool_{country}_20000.parquet", columns=["s1_idx", "c_idx"])
    pick = np.sort(np.random.default_rng(0).choice(len(pool), min(n, len(pool)), replace=False))
    s1_idx, c_idx = pool["s1_idx"].values[pick], pool["c_idx"].values[pick]
    n = len(pick)
    print(f"{country}: {n} real candidate pairs, tables loaded {time.time() - t0:.0f}s", flush=True)

    workers = max(1, (os.cpu_count() or 4) - 1)
    t = time.time()
    old = old_compute_features(s1_tbl, s23_tbl, s1_idx, c_idx, workers, chunk=-(-n // (workers * 4)))
    t_old = time.time() - t
    print(f"OLD per-pair Python, {workers} processes: {t_old:.1f}s = {n / t_old:,.0f} pairs/s", flush=True)
    t = time.time()
    new = features.compute_features(s1_tbl, s23_tbl, s1_idx, c_idx)
    t_new = time.time() - t
    print(f"NEW vectorised (cpdist workers=-1): {t_new:.1f}s = {n / t_new:,.0f} pairs/s  "
          f"(x{t_old / t_new:.1f})", flush=True)

    assert old.shape == new.shape, (old.shape, new.shape)
    diff = np.abs(old.astype(np.float64) - new.astype(np.float64)).max(axis=0)
    bad = [(k, d) for k, d in zip(features.FEATURE_NAMES, diff) if not d <= 1e-6]
    print("| feature | max abs diff | mean value |")
    print("|---|---|---|")
    for k, d, m in zip(features.FEATURE_NAMES, diff, old.mean(axis=0)):
        print(f"| {k} | {d:.1e} | {m:.4f} |")
    assert not bad, f"columns differ by > 1e-6: {bad}"
    print(f"ALL {len(features.FEATURE_NAMES)} columns equal within 1e-6 on {n} pairs "
          f"(overall max diff {diff.max():.1e}); FEATURE_NAMES order unchanged")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
