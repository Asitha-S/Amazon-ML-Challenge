"""Fixed house-number-group decoding penalties on the cached v7 test scores (decoding only).
Usage: python dec.py <name> <pen_different> <pen_cand_empty> [pen_sib pen_sameaddr] [--fr-mult 1.5]
Extra multi-label groups (penalties add up): G_sib = house number different AND the names differ by a real word
(B: nd_oth_a + nd_oth_b >= 1); G_sameaddr = a_in_b >= 0.9 AND b_in_a >= 0.9 AND n_tsr < 0.6 AND pw_b == 0 AND
alias_b == 0 (a different real name at the same address). All penalties x the country multiplier (France: --fr-mult).
Groups (cached features): cand_addr_empty (a_has_b = 0) > equal (hd_eq) > contains (hd_contain) > edit1 (hd_edit1)
> both_missing (no house number on either side) > different (both have one, none of the above) > one_missing.
p' = sigmoid(logit(p) - penalty[group]); then one S1 per candidate + expected-F0.5 decoder.
Writes work/<name>/matching_results.tsv (v7 row order) + v7's candidate_pairs.tsv."""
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

GROUPS = ["cand_addr_empty", "equal", "contains", "edit1", "both_missing", "different", "one_missing"]


def table(country, shift=0.0, scored_tag=None):
    """Scored test pairs of the last rescore (or of test_scored_<country>_<scored_tag>) + decoding groups.
    DEC_CANDS_SUFFIX=_d: dense-augmented caches. shift: added to logit(p) (France probe / --fr-shift)."""
    sfx = os.environ.get("DEC_CANDS_SUFFIX", "")
    sc = pd.read_parquet(f"{WORK_DIR}/test_scored_{country}{'_' + scored_tag if scored_tag else ''}.parquet")
    if shift:
        q = np.clip(sc.p.values.astype(np.float64), 1e-7, 1 - 1e-7)
        sc["p"] = (1.0 / (1.0 + np.exp(-(np.log(q / (1 - q)) + shift)))).astype(np.float32)
    cand = pd.read_parquet(f"{WORK_DIR}/test_cands_{country}{sfx}.parquet", columns=["s1_idx", "c_idx"])
    cand["pos"] = np.arange(len(cand))
    pos = sc.merge(cand, on=["s1_idx", "c_idx"], how="left")["pos"].values
    assert not np.isnan(pos.astype(np.float64)).any(), "scored pairs missing from the candidate cache (DEC_CANDS_SUFFIX?)"
    b = pq.read_table(f"{WORK_DIR}/test_feats_{country}{sfx}.parquet", columns=["hn_a", "hn_b", "a_has_b", "n_tsr"])
    c = pq.read_table(f"{WORK_DIR}/test_feats_{country}{sfx}.C.parquet",
                      columns=["hd_eq", "hd_contain", "hd_edit1", "a_in_b", "b_in_a", "pw_b", "alias_b"])
    bb = pq.read_table(f"{WORK_DIR}/test_feats_{country}{sfx}.B.parquet", columns=["nd_oth_a", "nd_oth_b"])
    F = {k: t[k].to_numpy()[pos] for t in (b, c, bb) for k in t.column_names}
    g = np.full(len(sc), "one_missing", dtype=object)
    both = (F["hn_a"] > 0.5) & (F["hn_b"] > 0.5)
    g[both] = "different"
    g[(F["hn_a"] < 0.5) & (F["hn_b"] < 0.5)] = "both_missing"
    g[F["hd_edit1"] > 0.5] = "edit1"
    g[F["hd_contain"] > 0.5] = "contains"
    g[F["hd_eq"] > 0.5] = "equal"
    g[F["a_has_b"] < 0.5] = "cand_addr_empty"
    sc["group"] = g
    sc["g_sib"] = (g == "different") & (F["nd_oth_a"] + F["nd_oth_b"] >= 1)
    sc["g_sameaddr"] = ((F["a_in_b"] >= 0.9) & (F["b_in_a"] >= 0.9) & (F["n_tsr"] < 0.6) & (F["pw_b"] < 0.5)
                        & (F["alias_b"] < 0.5))
    return sc


def decode(s1, c, p):
    keep = assign_unique(s1, c, p)
    ui = np.flatnonzero(keep)
    sel = np.zeros(len(p), dtype=bool)
    sel[ui[decode_sets(s1[ui], p[ui])]] = True
    return sel


def v7_keys(country, ids1, ids23, sub="submission_v7"):
    """(S1 row * n23 + candidate row) keys of a submission's matches for one country (default: v7)."""
    p1, p23 = pd.Index(ids1), pd.Index(ids23)
    fr = set(ids1)
    ks = []
    with open(f"{WORK_DIR}/{sub}/matching_results.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            a, _, b = line.rstrip("\n").partition("\t")
            if a in fr and b:
                i = p1.get_loc(a)
                ks += [i * len(ids23) + p23.get_loc(x) for x in b.split(",")]
    return np.array(ks, dtype=np.int64)


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    name, pen_diff, pen_empty = args[0], float(args[1]), float(args[2])
    pen_sib = float(args[3]) if len(args) > 3 else 0.0
    pen_same = float(args[4]) if len(args) > 4 else 0.0
    fr_mult = float(sys.argv[sys.argv.index("--fr-mult") + 1]) if "--fr-mult" in sys.argv else 1.0
    pen = {"different": pen_diff, "cand_addr_empty": pen_empty}
    rows, t0 = {}, time.time()
    print(f"### {name}: penalty different {pen_diff}, candidate address empty {pen_empty}, G_sib +{pen_sib}, "
          f"G_sameaddr +{pen_same}; France x{fr_mult}")
    print("| country | v7 matches/S1 | new matches/S1 | v7 empty % | new empty % | v7 matches removed by group | new matches added |")
    print("|---|---|---|---|---|---|---|")
    for country in ("France", "India", "US"):
        t = table(country)
        ids1, ids23 = load_country("test", country, ["entity_id"])
        ids1, ids23 = ids1["entity_id"].to_numpy(), ids23["entity_id"].to_numpy()
        s1, c, p0 = t.s1_idx.values, t.c_idx.values, t.p.values.astype(np.float64)
        q = np.clip(p0, 1e-7, 1 - 1e-7)
        mult = fr_mult if country == "France" else 1.0
        penalty = (t["group"].map(pen).fillna(0.0).to_numpy() + pen_sib * t.g_sib.values + pen_same * t.g_sameaddr.values)
        lg = np.log(q / (1 - q)) - mult * penalty
        p = 1.0 / (1.0 + np.exp(-lg))
        sel = decode(s1, c, p)
        key = s1.astype(np.int64) * len(ids23) + c
        in7 = np.isin(key, v7_keys(country, ids1, ids23))
        n1 = len(ids1)
        k7, kn = np.bincount(s1[in7], minlength=n1), np.bincount(s1[sel], minlength=n1)
        removed = in7 & ~sel
        rem = t.loc[removed, "group"].value_counts().to_dict()
        rem["G_sib"] = int(t.g_sib.values[removed].sum())
        rem["G_sameaddr"] = int(t.g_sameaddr.values[removed].sum())
        print(f"| {country} | {k7.mean():.3f} | {kn.mean():.3f} | {(k7 == 0).mean() * 100:.2f} | {(kn == 0).mean() * 100:.2f} | "
              f"{', '.join(f'{g} {rem[g]}' for g in GROUPS + ['G_sib', 'G_sameaddr'] if rem.get(g))} | "
              f"{int((sel & ~in7).sum())} |", flush=True)
        order = np.lexsort((-p[sel], s1[sel]))
        for a, b in zip(s1[sel][order], c[sel][order]):
            rows.setdefault(ids1[a], []).append(ids23[b])
    out = f"{WORK_DIR}/{name}"
    os.makedirs(out, exist_ok=True)
    with open(f"{WORK_DIR}/submission_v7/matching_results.tsv", encoding="utf-8", newline="") as fi, \
            open(f"{out}/matching_results.tsv", "w", encoding="utf-8", newline="") as fo:
        fo.write(fi.readline())
        for line in fi:
            k = line.split("\t", 1)[0]
            fo.write(f"{k}\t{','.join(rows.get(k, []))}\n")
    shutil.copyfile(f"{WORK_DIR}/submission_v7/candidate_pairs.tsv", f"{out}/candidate_pairs.tsv")
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
