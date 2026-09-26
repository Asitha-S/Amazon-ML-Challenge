"""Test-density correction on the decoder only (cached v2 test scores + cached features; no retraining).
Usage: python dens.py diag            -> pattern rates: v2 test predictions vs v2 train OOF predictions vs train truth
       python dens.py correct P1[,P2]  -> dens1 (pattern penalty) and dens2 (+ global shift) submissions

Patterns (pair features): hn_conf (both house numbers present and different), hd_none (hd_eq = 0 and
hd_contain = 0), name_exact_addr_lo (name_core equal, address containment a_ovl < 0.5), st_conf, sfx_conf,
a_in_b_lo (a_in_b < 0.5), cand_addr_empty (a_has_b = 0).
dens1: logit(p) - d on pattern pairs, d per country (India, US) by bisection so that the pattern rate among test
predictions equals its rate among train OOF predictions; France uses the India/US mean d.
dens2: dens1 + one global logit shift g per country so that test matches/S1 stays at the v2 level (France: mean g).
Decoding = one S1 per candidate + expected-F0.5 (model.assign_unique / decode_sets)."""
import json
import os
import shutil
import sys
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from blocking import load_country
from model import assign_unique, decode_sets
from paths import WORK_DIR

BASE = ["hn_conf", "st_conf", "sfx_conf", "a_has_b", "n_ratio", "a_ovl"]
CGRP = ["hd_eq", "hd_contain", "a_in_b"]
PATTERNS = ["hn_conf", "hd_none", "name_exact_addr_lo", "st_conf", "sfx_conf", "a_in_b_lo", "cand_addr_empty"]
ROOT = os.path.dirname(WORK_DIR)


def log(m):
    print(m, flush=True)


def flags(F):
    return pd.DataFrame({
        "hn_conf": F["hn_conf"] > 0.5,
        "hd_none": (F["hd_eq"] < 0.5) & (F["hd_contain"] < 0.5),
        "name_exact_addr_lo": (F["n_ratio"] >= 0.9999) & (F["a_ovl"] < 0.5),
        "st_conf": F["st_conf"] > 0.5,
        "sfx_conf": F["sfx_conf"] > 0.5,
        "a_in_b_lo": F["a_in_b"] < 0.5,
        "cand_addr_empty": F["a_has_b"] < 0.5})


def take_rows(path, cols, pos):
    t = pq.read_table(path, columns=cols)
    return pd.DataFrame({c: t[c].to_numpy()[pos] for c in cols})


def test_table(country):
    sc = pd.read_parquet(f"{WORK_DIR}/test_scored_{country}.parquet")
    cand = pd.read_parquet(f"{WORK_DIR}/test_cands_{country}.parquet", columns=["s1_idx", "c_idx"])
    cand["pos"] = np.arange(len(cand))
    sc = sc.merge(cand, on=["s1_idx", "c_idx"], how="left")
    pos = sc["pos"].values
    F = pd.concat([take_rows(f"{WORK_DIR}/test_feats_{country}.parquet", BASE, pos),
                   take_rows(f"{WORK_DIR}/test_feats_{country}.C.parquet", CGRP, pos)], axis=1)
    return pd.concat([sc[["s1_idx", "c_idx", "p"]].reset_index(drop=True), flags(F)], axis=1)


def train_table(country, oof):
    o = oof[oof.country == country][["s1_idx", "c_idx", "p", "label"]].reset_index(drop=True)
    tp = pd.read_parquet(f"{WORK_DIR}/train_pairs_{country}_0.parquet", columns=["s1_idx", "c_idx"])
    tp["pos"] = np.arange(len(tp))
    pos = o.merge(tp, on=["s1_idx", "c_idx"], how="left")["pos"].values
    F = pd.concat([take_rows(f"{WORK_DIR}/train_pairs_{country}_0.parquet", BASE, pos),
                   take_rows(f"{WORK_DIR}/train_pairs_{country}_0.C.parquet", CGRP, pos)], axis=1)
    return pd.concat([o, flags(F)], axis=1)


class Decoder:
    """Decode with changes: only S1 whose pairs changed probability or candidate ownership are re-decoded."""

    def __init__(self, s1, c, p):
        self.s1, self.c, self.p0 = s1, c, p.astype(np.float64)
        self.keep0 = assign_unique(s1, c, self.p0)
        self.sel0 = self._decode(self.p0, self.keep0, np.ones(len(p), bool))

    def _decode(self, p, keep, rows_mask):
        sel = np.zeros(len(p), dtype=bool)
        ui = np.flatnonzero(keep & rows_mask)
        sel[ui[decode_sets(self.s1[ui], p[ui])]] = True
        return sel

    def __call__(self, p):
        keep = assign_unique(self.s1, self.c, p)
        changed = (p != self.p0) | (keep != self.keep0)
        s1c = np.zeros(self.s1.max() + 1, dtype=bool)
        s1c[self.s1[changed]] = True
        rows = s1c[self.s1]
        sel = self.sel0.copy()
        sel[rows] = False
        sel |= self._decode(p, keep, rows)
        return sel


def logit_shift(p, d):
    q = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return 1.0 / (1.0 + np.exp(-(np.log(q / (1 - q)) + d)))


def rates(df, mask):
    return {k: float(df[k].values[mask].mean()) for k in PATTERNS}


def diag():
    oof = pd.read_parquet(f"{WORK_DIR}/oof_final.parquet")
    from model import decode
    out = {}
    for c in ("India", "US"):
        t0 = time.time()
        te = test_table(c)
        tr = train_table(c, oof)
        te_sel = Decoder(te.s1_idx.values, te.c_idx.values, te.p.values).sel0
        tr_sel = decode(tr, "p")
        r_te, r_tr, r_true = rates(te, te_sel), rates(tr, tr_sel), rates(tr, tr.label.values == 1)
        n_pred = int(te_sel.sum())
        out[c] = dict(test=r_te, train_pred=r_tr, train_true=r_true, n_pred_test=n_pred)
        log(f"\n## {c}: test predictions {n_pred}, train OOF predictions {int(tr_sel.sum())} ({time.time() - t0:.0f}s)")
        log("| pattern | test v2 predicted | train OOF predicted | train TRUE matches | excess (test - train pred) | implied excess pairs |")
        log("|---|---|---|---|---|---|")
        for k in PATTERNS:
            ex = r_te[k] - r_tr[k]
            log(f"| {k} | {r_te[k]:.2%} | {r_tr[k]:.2%} | {r_true[k]:.2%} | {ex:+.2%} | {ex * n_pred:+,.0f} |")
    with open(f"{WORK_DIR}/dens_diag.json", "w") as f:
        json.dump(out, f, indent=1)


def bisect(fn, target, lo, hi, it=7, increasing=True):
    """Find x in [lo, hi] with fn(x) ~ target (fn monotone)."""
    for _ in range(it):
        mid = (lo + hi) / 2
        v = fn(mid)
        if (v > target) == increasing:
            hi = mid
        else:
            lo = mid
    return (lo + hi) / 2


def correct(pats):
    diagj = json.load(open(f"{WORK_DIR}/dens_diag.json"))
    res, sels, tabs = {}, {}, {}
    for c in ("India", "US"):
        t0 = time.time()
        te = test_table(c)
        D = Decoder(te.s1_idx.values, te.c_idx.values, te.p.values)
        pm = np.zeros(len(te), bool)
        for k in pats:
            pm |= te[k].values
        target = np.mean([diagj[c]["train_pred"][k] for k in pats])
        rate = lambda sel: pm[sel].mean()
        n1 = te.s1_idx.max() + 1
        mps = lambda sel: sel.sum() / n1

        def p_of(d, g=0.0):
            p = te.p.values.astype(np.float64)
            p = np.where(pm, logit_shift(p, -d), p)
            return logit_shift(p, g) if g else p

        base_rate, base_m = rate(D.sel0), mps(D.sel0)
        d = bisect(lambda d: rate(D(p_of(d))), target, 0.0, 6.0, it=5, increasing=False)
        sel1 = D(p_of(d))
        g = bisect(lambda g: mps(D(p_of(d, g))), base_m, 0.0, 4.0, it=4, increasing=True)
        sel2 = D(p_of(d, g))
        res[c] = dict(d=d, g=g, target=target, base_rate=base_rate, base_m=base_m)
        sels[c] = (D.sel0, sel1, sel2, p_of(d), p_of(d, g))
        tabs[c] = te
        log(f"[{c}] pattern {pats}: v2 rate {base_rate:.2%} -> target (train OOF) {target:.2%}; d={d:.2f}, g={g:.2f} "
            f"({time.time() - t0:.0f}s)")
    d_fr = float(np.mean([res[c]["d"] for c in ("India", "US")]))
    g_fr = float(np.mean([res[c]["g"] for c in ("India", "US")]))
    te = test_table("France")
    D = Decoder(te.s1_idx.values, te.c_idx.values, te.p.values)
    pm = np.zeros(len(te), bool)
    for k in pats:
        pm |= te[k].values
    p1 = np.where(pm, logit_shift(te.p.values, -d_fr), te.p.values.astype(np.float64))
    p2 = logit_shift(p1, g_fr)
    sels["France"] = (D.sel0, D(p1), D(p2), p1, p2)
    tabs["France"] = te
    res["France"] = dict(d=d_fr, g=g_fr)
    # report + write
    log("\n| variant | country | d | g | matches/S1 | empty % | pattern rate | v2 matches removed | new matches added |")
    log("|---|---|---|---|---|---|---|---|---|")
    for vi, name in ((1, "dens1"), (2, "dens2")):
        out_dir = f"{WORK_DIR}/submission_{name}"
        os.makedirs(out_dir, exist_ok=True)
        rows = {}
        for c in ("France", "India", "US"):
            te = tabs[c]
            sel0, sel = sels[c][0], sels[c][vi]
            p = sels[c][2 + vi]
            pm = np.zeros(len(te), bool)
            for k in pats:
                pm |= te[k].values
            n1 = te.s1_idx.max() + 1
            k = np.bincount(te.s1_idx.values[sel], minlength=n1)
            log(f"| {name} | {c} | {res[c]['d']:.2f} | {res[c]['g'] if vi == 2 else 0:.2f} | {k.mean():.3f} | "
                f"{(k == 0).mean() * 100:.2f} | {pm[sel].mean():.2%} (v2 {pm[sel0].mean():.2%}) | "
                f"{int((sel0 & ~sel).sum())} | {int((sel & ~sel0).sum())} |")
            ids1, ids23 = load_country("test", c, ["entity_id"])
            ids1, ids23 = ids1["entity_id"].to_numpy(), ids23["entity_id"].to_numpy()
            s, cc, pp = te.s1_idx.values[sel], te.c_idx.values[sel], p[sel]
            order = np.lexsort((-pp, s))
            for a, b in zip(s[order], cc[order]):
                rows.setdefault(ids1[a], []).append(ids23[b])
        with open(f"{WORK_DIR}/submission_v2/matching_results.tsv", encoding="utf-8", newline="") as fi, \
                open(f"{out_dir}/matching_results.tsv", "w", encoding="utf-8", newline="") as fo:
            fo.write(fi.readline())
            for line in fi:
                key = line.split("\t", 1)[0]
                fo.write(f"{key}\t{','.join(rows.get(key, []))}\n")
        shutil.copyfile(f"{WORK_DIR}/submission_v2/candidate_pairs.tsv", f"{out_dir}/candidate_pairs.tsv")
    with open(f"{WORK_DIR}/dens_correct.json", "w") as f:
        json.dump({"patterns": pats, **res}, f, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1] == "diag":
        diag()
    else:
        correct(sys.argv[2].split(","))
