"""Honest blocking evaluation on a training sample. Usage: python block_eval.py <country> <n_s1> [seed=0]

Index = ALL S1 records of the country. Sample = n S1 records (seed 0 unless given). Queries = every S2/S3
record linked to a sampled S1, plus every other S2/S3 record of the country with probability
p = n / N_S1 (their natural proportion relative to the sampled S1).

Candidates per S1 (full-run estimate, per sampled S1): a pair counts 1 if its candidate is linked
to a sampled S1 (always queried) or the pair was found by a selected forward blocker (which scans
all S2/S3), and 1/p otherwise (that candidate stands for 1/p unqueried records). Recall = share of
the sampled S1's true links present. Times are extrapolated to the whole country.

Every blocker is run at its most generous setting (forward K up to FWD_KMAX, reverse / stname R up
to R_MAX) and the pooled pairs of the sampled S1 are saved with their per-blocker ranks to
work/block_pool_<country>_<n>[_s<seed>].parquet (+ .json), so block_select.py can choose cut-offs without
re-running. Reports: each blocker alone, forward vs reverse vs reverse + new blockers, reverse R
sweep, and the marginal table with backward elimination (repeatedly drop the blocker with the
lowest links-found-only-by-it per 5 added cands/S1 while that is under 0.3%).
"""
import json
import sys
import time

import numpy as np
import pandas as pd
import psutil
import pyarrow.dataset as ds

from blocking import (uniq, admin_area, BLOCKER_COLS, CONFIG, FWD_K, KINDS, REV_R, build_matrices, city_tokens, forward_topk, hnum_keys,
                      key_pairs, load_country, pair_cosine, phcity_keys, reverse_topr, state_name_topr, _arr)
from metric import parse_gt
from paths import WORK_DIR, DATA_DIR

R_MAX = 10
FWD_KMAX = {"full": 50, "name": 20, "addr": 20}
MIN_GAIN = 0.003  # links found only by the blocker, per 5 candidates/S1 it adds
NEW = ("hnum", "phcity", "stname")
REV = tuple(f"rev_{k}" for k in KINDS)
FWD = tuple(f"fwd_{k}" for k in KINDS)
RANKED = FWD + REV + ("stname",)


def log(m):
    print(m, flush=True)


def rss_gb():
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 1e9


class CandPool:
    """Pooled candidate pairs of the sampled S1 with per-blocker ranks (1 = best, 0 = not found)."""

    def __init__(self, df, meta):
        self.df, self.meta = df, meta
        self.n, self.p, self.n_truth = meta["n"], meta["p"], meta["n_truth"]
        self.label = df["label"].values
        self.linked = df["linked"].values

    def comp(self, b, cut=None):
        """Mask of pairs found by blocker b (ranked blockers: rank <= cut, default setting)."""
        if b in RANKED:
            r = self.df[f"r_{b}"].values
            cut = cut or (FWD_K[b[4:]] if b.startswith("fwd_") else REV_R)
            return (r > 0) & (r <= cut)
        return self.df[f"r_{b}"].values > 0

    def stats(self, mask, fwd_mask=None):
        w = np.where(self.linked, 1.0, 1.0 / self.p)
        if fwd_mask is not None:
            w[fwd_mask] = 1.0
        return self.label[mask].sum() / self.n_truth, w[mask].sum() / self.n


def build_pool(country, n, seed=0):
    t0 = time.time()
    s1, s23 = load_country("train", country, ["entity_id"] + BLOCKER_COLS)
    N1, N23 = len(s1), len(s23)
    gt = parse_gt(pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False))
    log(f"{country}: S1={N1} S23={N23} loaded {time.time() - t0:.0f}s  peak RSS {rss_gb():.1f} GB")
    rng = np.random.default_rng(seed)
    sel = np.sort(rng.choice(N1, n, replace=False)).astype(np.int32)
    e1 = s1["entity_id"].to_numpy()[sel]
    ti = np.repeat(sel, [len(gt[e]) for e in e1])
    idx23 = pd.Index(s23["entity_id"].to_numpy())
    tc = idx23.get_indexer([m for e in e1 for m in gt[e]])
    assert (tc >= 0).all()
    truth = uniq(ti.astype(np.int64) * N23 + tc)
    linked = np.zeros(N23, dtype=bool)
    linked[tc] = True
    # rows linked to ANY S1 of the country (for the Horvitz-Thompson global check)
    any_linked = np.zeros(N23, dtype=bool)
    ai = idx23.get_indexer([m for e in s1["entity_id"].to_numpy() for m in gt.get(e, ())])
    any_linked[ai[ai >= 0]] = True
    del idx23, gt
    p = n / N1
    q_mask = linked | (np.random.default_rng(seed + 1).random(N23) < p)
    q_rows = np.flatnonzero(q_mask).astype(np.int32)
    log(f"true links {len(truth)} (S1 with >=1 link {len(np.unique(ti))}); queries: {linked.sum()} linked + "
        f"{len(q_rows) - linked.sum()} others (p={p:.4f}) = {len(q_rows)}")
    selmask = np.zeros(N1, dtype=bool)
    selmask[sel] = True
    full_min, found, glob = {}, {}, {}

    def keep(name, s, c, rk):
        m = selmask[s]
        found[name] = (s[m].astype(np.int64) * N23 + c[m], rk[m].astype(np.int16) + 1)

    mats, tt = build_matrices(s1, s23, log)
    tfidf_min = sum(tt.values()) / 60
    log(f"TF-IDF (full size) {tfidf_min:.1f} min  peak RSS {rss_gb():.1f} GB")
    for kind in KINDS:
        X1, X23 = mats[kind]
        t = time.time()
        s, c, rk = forward_topk(X1, X23, sel, FWD_KMAX[kind])
        full_min[f"fwd_{kind}"] = (time.time() - t) * N1 / n / 60
        keep(f"fwd_{kind}", s, c, rk)
        t = time.time()
        c, s, _, rk = reverse_topr(X1, X23, q_rows, R_MAX)
        full_min[f"rev_{kind}"] = (time.time() - t) * N23 / len(q_rows) / 60
        keep(f"rev_{kind}", s, c, rk)
        glob[f"rev_{kind}"] = (s[rk < REV_R], c[rk < REV_R])
        log(f"  [{kind}] forward top{FWD_KMAX[kind]} est {full_min[f'fwd_{kind}']:.1f} min; reverse top{R_MAX} "
            f"{len(s)} pairs est {full_min[f'rev_{kind}']:.1f} min")
    for name in ("hnum", "phcity"):  # exact keys: run on ALL S2/S3 (timing + global count), keep the queried ones
        t = time.time()
        if name == "hnum":
            k1, k23 = hnum_keys(s1), hnum_keys(s23)
            extra = ""
        else:
            cities = city_tokens(s1)
            k1, k23 = phcity_keys(s1, cities), phcity_keys(s23, cities)
            extra = f", {len(cities)} city-like tokens"
        s, c = key_pairs(k1, k23, np.arange(N23, dtype=np.int32))
        full_min[name] = (time.time() - t) / 60
        log(f"  [{name}] full country: {len(s)} pairs = {len(s) / N1:.1f}/S1 ({full_min[name] * 60:.0f}s{extra})")
        m = q_mask[c]
        keep(name, s[m], c[m], np.zeros(m.sum(), np.int16))
        glob[name] = (s[m], c[m])
    t = time.time()
    X1, X23 = mats["name"]
    s, c, rk = state_name_topr(X1, X23, admin_area(s1), admin_area(s23), q_rows, R_MAX)
    full_min["stname"] = (time.time() - t) * N23 / len(q_rows) / 60
    keep("stname", s, c, rk)
    glob["stname"] = (s[rk < REV_R], c[rk < REV_R])
    log(f"  [stname] top{R_MAX} {len(s)} pairs est {full_min['stname']:.1f} min")

    # Horvitz-Thompson check of the per-S1 estimate over ALL S1 of the index (reverse + new, defaults)
    g = uniq(np.concatenate([s.astype(np.int64) * N23 + c for s, c in glob.values()]))
    pi = np.where(any_linked[g % N23], 2 * p - p * p, p)
    ht = (1.0 / pi).sum() / N1

    keys = uniq(np.concatenate([k for k, _ in found.values()] + [truth]))  # every true link is in the pool
    df = pd.DataFrame({"s1_idx": (keys // N23).astype(np.int32), "c_idx": (keys % N23).astype(np.int32)})
    for name, (k, rk) in found.items():
        col = np.zeros(len(keys), dtype=np.int16)
        col[np.searchsorted(keys, k)] = rk
        df[f"r_{name}"] = col
    df["label"] = np.isin(keys, truth)
    df["linked"] = linked[df["c_idx"].values]
    t = time.time()
    for kind in KINDS:
        X1, X23 = mats[kind]
        df[f"sc_{kind}"] = pair_cosine(X1, X23, df["s1_idx"].values, df["c_idx"].values)
    pair_rate = len(df) / max(time.time() - t, 1e-6)  # pairs/s, all three cosines
    meta = dict(country=country, n=n, seed=seed, N1=N1, N23=N23, p=p, n_truth=int(len(truth)), n_queries=int(len(q_rows)),
                tfidf_min=tfidf_min, full_min=full_min, pair_cos_rate=pair_rate, ht_cands_per_s1=ht,
                peak_rss_gb=rss_gb())
    tag = f"{country}_{n}" + (f"_s{seed}" if seed else "")
    df.to_parquet(f"{WORK_DIR}/block_pool_{tag}.parquet", index=False)
    with open(f"{WORK_DIR}/block_pool_{tag}.json", "w") as f:
        json.dump(meta, f, indent=1)
    log(f"pool {len(df)} pairs saved; pair cosines {pair_rate:,.0f} pairs/s (3 kinds); total {time.time() - t0:.0f}s; "
        f"peak RSS {rss_gb():.1f} GB")
    return CandPool(df, meta), s1, s23


def report(P):
    m, fm = P.meta, P.meta["full_min"]
    country = m["country"]

    def row(label, comps, cuts=None):
        mask = np.zeros(len(P.df), dtype=bool)
        fmask = np.zeros(len(P.df), dtype=bool)
        for b in comps:
            cm = P.comp(b, (cuts or {}).get(b))
            mask |= cm
            if b.startswith("fwd_"):
                fmask |= cm
        rec, cand = P.stats(mask, fmask)
        log(f"| {label} | {rec:.4f} | {cand:.1f} | {sum(fm[b] for b in comps):.1f} |")
        return mask, fmask

    log(f"\n### {country} {m['n']} S1: recall and candidates per S1 (TF-IDF shared cost {m['tfidf_min']:.1f} min "
        f"not included; {m['n_truth']} true links)")
    log("| blocker set | link recall | cands/S1 (est.) | full-country min |")
    log("|---|---|---|---|")
    for b in FWD + REV + NEW:
        row(f"{b} alone", (b,))
    row("**forward (current: full30 + name10 + addr10)**", FWD)
    row(f"**reverse-only (full+name+addr, R={REV_R})**", REV)
    for b in NEW:
        row(f"reverse + {b}", REV + (b,))
    row("**reverse + all three new**", REV + NEW)
    row("forward + reverse + all three new", FWD + REV + NEW)
    row(f"**production CONFIG** ({', '.join(f'{b}={c}' for b, c in CONFIG.items())})", tuple(CONFIG), CONFIG)
    log(f"Horvitz-Thompson check over all S1 of the index, reverse + all three new: {m['ht_cands_per_s1']:.1f} cands/S1")

    log(f"\n### {country}: reverse R sweep (union of full/name/addr)")
    log("| R | link recall | cands/S1 (est.) | + all three new: recall | cands/S1 |")
    log("|---|---|---|---|---|")
    for r in (1, 2, 3, 5, 8, 10):
        mask = np.zeros(len(P.df), dtype=bool)
        for b in REV:
            mask |= P.comp(b, r)
        rec, cand = P.stats(mask)
        for b in NEW:
            mask |= P.comp(b)
        rec2, cand2 = P.stats(mask)
        log(f"| {r} | {rec:.4f} | {cand:.1f} | {rec2:.4f} | {cand2:.1f} |")

    log(f"\n### {country}: marginal recall, backward elimination (drop if < {MIN_GAIN:.1%} recall per 5 cands/S1)")
    comps = {b: P.comp(b) for b in REV + NEW}
    comps["fwd"] = P.comp("fwd_full") | P.comp("fwd_name") | P.comp("fwd_addr")
    fm = dict(fm, fwd=sum(fm[b] for b in FWD))
    current = list(REV + NEW) + ["fwd"]
    rnd = 0
    while True:
        rnd += 1
        cover = sum(comps[b].astype(np.int8) for b in current)
        fwd_mask = comps["fwd"] if "fwd" in current else None
        rec, cand = P.stats(cover > 0, fwd_mask)
        log(f"round {rnd}: {' + '.join(current)} -> recall {rec:.4f}, cands/S1 {cand:.1f}")
        log("| blocker | links only by it | cands/S1 only by it | recall per 5 cands | full-country min |")
        log("|---|---|---|---|---|")
        mg = {}
        for b in current:
            only = comps[b] & (cover == 1)
            r_, c_ = P.stats(only, fwd_mask)
            mg[b] = r_ / max(c_ / 5, 1e-9)
            log(f"| {b} | {r_:.3%} | {c_:.2f} | {mg[b]:.3%} | {fm[b]:.1f} |")
        worst = min(current, key=mg.get)
        if mg[worst] >= MIN_GAIN or len(current) == 1:
            break
        log(f"-> DROP {worst}: {mg[worst]:.3%} recall per 5 cands/S1 < {MIN_GAIN:.1%}")
        current.remove(worst)
    log(f"KEPT after elimination: {' + '.join(current)}")


def print_misses(P, s1, s23, cuts, k=20):
    mask = np.zeros(len(P.df), dtype=bool)
    for b, c in cuts.items():
        mask |= P.comp(b, c)
    comps = [f"{b}={c}" for b, c in cuts.items()]
    log(f"\n=== sample misses of {' + '.join(comps)} (true links not retrieved) ===")
    m = P.df[P.label & ~mask]
    sub = m.sample(min(k, len(m)), random_state=0) if len(m) else m
    cols = ["entity_id", "business_name", "business_address", "name_core", "addr_full", "addr_state", "addr_hnum_digits"]
    ids1 = s1["entity_id"].to_numpy()[sub["s1_idx"].values]
    ids23 = s23["entity_id"].to_numpy()[sub["c_idx"].values]
    raw1 = ds.dataset(f"{WORK_DIR}/train_s1.parquet").to_table(
        columns=cols, filter=ds.field("entity_id").isin(list(ids1))).to_pandas().set_index("entity_id")
    raw23 = ds.dataset(f"{WORK_DIR}/train_s23.parquet").to_table(
        columns=cols, filter=ds.field("entity_id").isin(list(ids23))).to_pandas().set_index("entity_id")
    rcols = [c for c in P.df.columns if c.startswith("r_")]
    for (_, r), a, b in zip(sub.iterrows(), ids1, ids23):
        x, y = raw1.loc[a], raw23.loc[b]
        ranks = " ".join(f"{c[2:]}={int(r[c])}" for c in rcols if r[c] > 0)
        log(f"S1 : {x.business_name} || {x.business_address}\n     [{x.name_core} || {x.addr_full} | {x.addr_state} {x.addr_hnum_digits}]")
        log(f"MISS {b}: {y.business_name} || {y.business_address}\n     [{y.name_core} || {y.addr_full} | {y.addr_state} {y.addr_hnum_digits}]"
            f"\n     pool ranks: {ranks or '-'}  sc full/name/addr {r.sc_full:.2f}/{r.sc_name:.2f}/{r.sc_addr:.2f}\n")
    rc = [c for c in P.df.columns if c.startswith("r_")]
    n_out = int((P.label & (P.df[rc].values.max(axis=1) == 0)).sum())
    log(f"({n_out} of {P.n_truth} true links ({n_out / P.n_truth:.2%}) are found by no blocker even at the generous settings)")


def main():
    country, n = sys.argv[1], int(sys.argv[2])
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    P, s1, s23 = build_pool(country, n, seed)
    report(P)
    print_misses(P, s1, s23, CONFIG)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
