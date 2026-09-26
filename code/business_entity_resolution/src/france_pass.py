"""France-only decoder variants and error review, from cached data only (no blocking, no features, no training).
Usage: python france_pass.py shift    -> step 1: logit shift of the calibrated France probabilities
       python france_pass.py review   -> step 2: work/france_review.tsv + token table

shift: p' = sigmoid(logit(p) + delta) on work/test_scored_France.parquet (the v2 kept pairs), then one S1 per
candidate + the expected-F0.5 decoder (model.assign_unique / decode_sets, as predict.py). Variant files replace
ONLY the France rows of output/matching_results.tsv (India / US lines are copied byte for byte)."""
import os
import shutil
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from blocking import load_country
from model import assign_unique, decode_sets
from paths import WORK_DIR, OUT_DIR

ROOT = os.path.dirname(OUT_DIR)
DELTAS = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5)
TARGET_M, TARGET_E = 3.25, 5.9


def shifted(p, d):
    q = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    return 1.0 / (1.0 + np.exp(-(np.log(q / (1 - q)) + d)))


def decode(s1, c, p):
    keep = assign_unique(s1, c, p)
    ui = np.flatnonzero(keep)
    sel = np.zeros(len(p), dtype=bool)
    sel[ui[decode_sets(s1[ui], p[ui])]] = True
    return sel


def france_ids():
    s1, s23 = load_country("test", "France", ["entity_id"])
    return s1["entity_id"].to_numpy(), s23["entity_id"].to_numpy()


def shift():
    sc = pd.read_parquet(f"{WORK_DIR}/test_scored_France.parquet")
    s1, c, p0 = sc["s1_idx"].values, sc["c_idx"].values, sc["p"].values
    ids1, ids23 = france_ids()
    n1 = len(ids1)
    res = {}
    print("| delta | France matches/S1 | empty % |\n|---|---|---|")
    for d in DELTAS:
        p = shifted(p0, d) if d else p0.astype(np.float64)
        sel = decode(s1, c, p)
        k = np.bincount(s1[sel], minlength=n1)
        res[d] = (sel, p, k.mean(), (k == 0).mean() * 100)
        print(f"| {d} | {k.mean():.3f} | {(k == 0).mean() * 100:.2f} |", flush=True)
    # closest to the India/US v2 behaviour on both targets (relative distance)
    best = min(DELTAS, key=lambda d: abs(res[d][2] - TARGET_M) / TARGET_M + abs(res[d][3] - TARGET_E) / TARGET_E)
    i = DELTAS.index(best)
    chosen = [DELTAS[j] for j in (i - 1, i, i + 1) if 0 <= j < len(DELTAS)]
    print(f"closest to {TARGET_M}/S1 and {TARGET_E}% empty: delta={best}; writing variants {chosen}")
    base = f"{OUT_DIR}/matching_results.tsv"
    fr_set = set(ids1)
    for d in chosen:
        sel, p, m, e = res[d]
        rows = {}
        order = np.lexsort((-p[sel], s1[sel]))
        for a, b in zip(s1[sel][order], c[sel][order]):
            rows.setdefault(a, []).append(ids23[b])
        fr_line = {ids1[a]: ",".join(v) for a, v in rows.items()}
        out_dir = f"{ROOT}/output_fr_delta{d}"
        os.makedirs(out_dir, exist_ok=True)
        n_fr = 0
        with open(base, encoding="utf-8", newline="") as fi, \
                open(f"{out_dir}/matching_results.tsv", "w", encoding="utf-8", newline="") as fo:
            fo.write(fi.readline())
            for line in fi:
                key = line.split("\t", 1)[0]
                if key in fr_set:
                    fo.write(f"{key}\t{fr_line.get(key, '')}\n")
                    n_fr += 1
                else:
                    fo.write(line)  # India / US: byte-identical
        shutil.copyfile(f"{OUT_DIR}/candidate_pairs.tsv", f"{out_dir}/candidate_pairs.tsv")
        print(f"  wrote {out_dir}: France rows {n_fr}, matches/S1 {m:.3f}, empty {e:.2f}%")


def review():
    rng = np.random.default_rng(0)
    sc = pd.read_parquet(f"{WORK_DIR}/test_scored_France.parquet")
    cand = pd.read_parquet(f"{WORK_DIR}/test_cands_France.parquet", columns=["s1_idx", "c_idx", "sc_full", "sc_addr"])
    base = pq.read_table(f"{WORK_DIR}/test_feats_France.parquet", columns=["st_eq", "hn_eq"]).to_pandas()
    grp = pq.read_table(f"{WORK_DIR}/test_feats_France.C.parquet", columns=["a_in_b", "b_in_a"]).to_pandas()
    cand = pd.concat([cand, base, grp], axis=1)
    df = sc.merge(cand, on=["s1_idx", "c_idx"], how="left")
    assert df["sc_full"].notna().all()
    df["sel"] = decode(df["s1_idx"].values, df["c_idx"].values, df["p"].values.astype(np.float64))
    g = df.groupby("s1_idx")
    n_pred = g["sel"].sum()
    n_hi = df[df.sc_full >= 0.6].groupby("s1_idx").size()
    elig = n_pred[(n_pred <= 1)].index.intersection(n_hi[n_hi >= 2].index)
    print(f"France S1 with 0-1 predicted matches and >= 2 kept candidates with sc_full >= 0.6: {len(elig)} "
          f"of {df.s1_idx.nunique()} ({len(elig) / df.s1_idx.nunique():.1%})")
    pick = np.sort(rng.choice(np.asarray(elig), min(60, len(elig)), replace=False))
    cols = ["entity_id", "business_name", "business_address", "name_core", "addr_full"]
    s1t, s23t = load_country("test", "France", cols)
    rows = []
    for a in pick:
        sub = df[df.s1_idx == a].sort_values("p", ascending=False).head(5)
        x = s1t.iloc[a]
        rows.append(dict(kind="S1", s1_id=x.entity_id, id=x.entity_id, name=x.business_name, address=x.business_address,
                         norm_name=x.name_core, norm_addr=x.addr_full, n_pred=int(n_pred[a])))
        for _, r in sub.iterrows():
            y = s23t.iloc[int(r.c_idx)]
            rows.append(dict(kind="cand", s1_id=x.entity_id, id=y.entity_id, name=y.business_name,
                             address=y.business_address, norm_name=y.name_core, norm_addr=y.addr_full,
                             selected=int(r.sel), p=round(float(r.p), 4), sc_full=round(float(r.sc_full), 3),
                             sc_addr=round(float(r.sc_addr), 3), st_eq=int(r.st_eq), hn_eq=int(r.hn_eq),
                             a_in_b=round(float(r.a_in_b), 3), b_in_a=round(float(r.b_in_a), 3)))
    out = pd.DataFrame(rows)
    out.to_csv(f"{WORK_DIR}/france_review.tsv", sep="\t", index=False)
    print(f"wrote {WORK_DIR}/france_review.tsv ({len(pick)} S1, {len(out)} rows)")
    # tokens that differ between the two sides for high-cosine, low-probability pairs
    hard = df[(df.sc_full >= 0.8) & (df.p < 0.3)]
    print(f"pairs with sc_full >= 0.8 and p < 0.3: {len(hard)} ({len(hard) / len(df):.2%} of kept pairs)")
    for field, raw in (("addr_full", "business_address"), ("name_core", "business_name")):
        c1, c2, ex = Counter(), Counter(), {}
        a_norm = s1t[field].to_numpy()[hard.s1_idx.values]
        b_norm = s23t[field].to_numpy()[hard.c_idx.values]
        a_raw = s1t[raw].to_numpy()[hard.s1_idx.values]
        b_raw = s23t[raw].to_numpy()[hard.c_idx.values]
        for na, nb, ra, rb in zip(a_norm, b_norm, a_raw, b_raw):
            ta, tb = set(na.split()), set(nb.split())
            for t in ta - tb:
                c1[t] += 1
                ex.setdefault(("S1", t), (ra, rb))
            for t in tb - ta:
                c2[t] += 1
                ex.setdefault(("S23", t), (ra, rb))
        tot = c1 + c2
        print(f"\n### {field}: 30 most frequent tokens present on one side only (normalized), hard pairs")
        print("| token | only in S1 | only in S2/S3 | example (S1 raw -> candidate raw) |\n|---|---|---|---|")
        for t, n in tot.most_common(30):
            side = "S1" if c1[t] >= c2[t] else "S23"
            ra, rb = ex[(side, t)]
            print(f"| {t} | {c1[t]} | {c2[t]} | {str(ra)[:60]} -> {str(rb)[:60]} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"shift": shift, "review": review}[sys.argv[1]]()
