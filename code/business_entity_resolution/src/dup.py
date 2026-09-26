"""Exact-duplicate propagation (decoding only). Usage: python dup.py check | apply
key = (country, name_full, addr_full), addr_full non-empty. For S1 s and each selected match X with p >= 0.9, add every
unselected candidate Y of s with the same key as X, unless Y is selected for another S1.
check: on v7 train OOF -> pairs added, share true, macro-F0.5 before / after (gate: precision >= 0.9 and F improves).
apply: on the v7 test scores, base selection = work/sub_fr_sib_v7; plus conflict fix (same-key records matched to
different S1: the lower-p one moves to the higher-p one's S1 if it is among its candidates, else is dropped)."""
import glob
import os
import re
import shutil
import sys

import numpy as np
import pandas as pd

from blocking import load_country
from metric import macro_f05_counts
from model import decode
from paths import WORK_DIR

P_MIN = 0.9


def propagate(s1, cand, key, p, sel):
    """-> boolean 'add' mask over rows."""
    valid = key >= 0
    anchor = pd.DataFrame({"s1": s1[sel & (p >= P_MIN) & valid], "key": key[sel & (p >= P_MIN) & valid]}).drop_duplicates()
    rows = pd.DataFrame({"s1": s1, "key": key, "i": np.arange(len(s1))})[~sel & valid]
    hit = rows.merge(anchor, on=["s1", "key"])["i"].values
    taken = set(cand[sel].tolist())
    add = np.zeros(len(s1), dtype=bool)
    add[hit] = True
    add &= ~np.isin(cand, list(taken))
    # one S1 per candidate among the added rows too: keep the highest p
    if add.any():
        idx = np.flatnonzero(add)
        d = pd.DataFrame({"i": idx, "c": cand[idx], "p": p[idx]}).sort_values("p", ascending=False).drop_duplicates("c")
        add[:] = False
        add[d["i"].values] = True
    return add


def keys_for(split, country, local_c):
    _, s23 = load_country(split, country, ["name_full", "addr_full"])
    nf, af = s23["name_full"].to_numpy(), s23["addr_full"].to_numpy()
    k = pd.Series(nf, dtype=object) + "\x1f" + pd.Series(af, dtype=object)
    code, _ = pd.factorize(k)
    code = np.where(af == "", -1, code)
    return code[local_c]


def check():
    o = pd.read_parquet(f"{WORK_DIR}/oof_v7.parquet")
    key = np.full(len(o), -1, dtype=np.int64)
    base = 0
    for c in ("India", "US"):
        m = (o.country == c).values
        k = keys_for("train", c, o.c_idx.values[m])
        key[m] = np.where(k >= 0, k + base, -1)
        base += int(k.max()) + 1
    sel = decode(pd.DataFrame({"s1_idx": o.s1.values, "c_idx": o.cand.values, "p": o.p.values}), "p")
    add = propagate(o.s1.values, o.cand.values, key, o.p.values, sel)
    T = pd.concat([pd.read_parquet(f).assign(country=re.search(r"train_pairs_([A-Za-z]+)_", f).group(1))
                   for f in sorted(glob.glob(f"{WORK_DIR}/train_pairs_*_[01]_s1.parquet"))], ignore_index=True)
    pos = pd.Index(T.country + "|" + T.s1_idx.astype(str))
    i = pos.get_indexer(o.country + "|" + o.s1_idx.astype(str))
    y = o.label.values == 1

    def F(s):
        k = np.bincount(i[s], minlength=len(T))
        tp = np.bincount(i[s & y], minlength=len(T))
        return macro_f05_counts(k, tp, T.n_truth.values)
    f0, f1 = F(sel), F(sel | add)
    prec = y[add].mean() if add.any() else float("nan")
    print(f"train OOF: pairs added {int(add.sum())}, true {int(y[add].sum())} ({prec:.2%}); macro-F0.5 {f0:.4f} -> {f1:.4f} "
          f"({f1 - f0:+.4f})")
    ok = add.any() and prec >= 0.9 and f1 > f0
    print("GATE:", "PASS" if ok else "FAIL -> fallback (submit work/sub_fr_sib_v7)")
    return ok


def apply():
    base = f"{WORK_DIR}/sub_fr_sib_v7"
    rows_out, stats = {}, []
    for c in ("France", "India", "US"):
        sc = pd.read_parquet(f"{WORK_DIR}/test_scored_{c}.parquet")
        ids1, ids23 = load_country("test", c, ["entity_id"])
        ids1, ids23 = ids1["entity_id"].to_numpy(), ids23["entity_id"].to_numpy()
        s1, cc, p = sc.s1_idx.values, sc.c_idx.values, sc.p.values.astype(np.float64)
        # base selection = sub_fr_sib_v7's matches
        p1, p23 = pd.Index(ids1), pd.Index(ids23)
        fr = set(ids1)
        ks = []
        with open(f"{base}/matching_results.tsv", encoding="utf-8") as f:
            next(f)
            for line in f:
                a, _, b = line.rstrip("\n").partition("\t")
                if a in fr and b:
                    ks += [p1.get_loc(a) * len(ids23) + p23.get_loc(x) for x in b.split(",")]
        key_rows = s1.astype(np.int64) * len(ids23) + cc
        sel = np.isin(key_rows, np.array(ks, dtype=np.int64))
        key = keys_for("test", c, cc)
        add = propagate(s1, cc, key, p, sel)
        sel2 = sel | add
        # conflict fix: same-key records matched to different S1
        d = pd.DataFrame({"i": np.flatnonzero(sel2 & (key >= 0))})
        d["key"], d["s1"], d["p"] = key[d.i], s1[d.i], p[d.i]
        moved = dropped = 0
        cand_rows = pd.DataFrame({"s1": s1, "key": key, "i": np.arange(len(s1))})
        for k_, g in d.groupby("key"):
            if g.s1.nunique() < 2:
                continue
            top = g.loc[g.p.idxmax()]
            for _, r in g[g.s1 != top.s1].iterrows():
                sel2[int(r.i)] = False
                alt = cand_rows[(cand_rows.s1 == top.s1) & (cand_rows.i != int(r.i))]
                j = np.flatnonzero((s1 == top.s1) & (cc == cc[int(r.i)]))
                if len(j):
                    sel2[j[0]] = True
                    moved += 1
                else:
                    dropped += 1
        n1 = len(ids1)
        k0, k1 = np.bincount(s1[sel], minlength=n1), np.bincount(s1[sel2], minlength=n1)
        stats.append((c, int(add.sum()), moved, dropped, k0.mean(), k1.mean(), (k0 == 0).mean() * 100, (k1 == 0).mean() * 100))
        order = np.lexsort((-p[sel2], s1[sel2]))
        for a, b in zip(s1[sel2][order], cc[sel2][order]):
            rows_out.setdefault(ids1[a], []).append(ids23[b])
    out = f"{WORK_DIR}/sub_dup"
    os.makedirs(out, exist_ok=True)
    with open(f"{base}/matching_results.tsv", encoding="utf-8", newline="") as fi, \
            open(f"{out}/matching_results.tsv", "w", encoding="utf-8", newline="") as fo:
        fo.write(fi.readline())
        for line in fi:
            k_ = line.split("\t", 1)[0]
            fo.write(f"{k_}\t{','.join(rows_out.get(k_, []))}\n")
    shutil.copyfile(f"{WORK_DIR}/submission_v7/candidate_pairs.tsv", f"{out}/candidate_pairs.tsv")
    print("| country | pairs added | moved | dropped | matches/S1 before -> after | empty % before -> after |")
    print("|---|---|---|---|---|---|")
    for c, a, mv, dr, m0, m1, e0, e1 in stats:
        print(f"| {c} | {a} | {mv} | {dr} | {m0:.3f} -> {m1:.3f} | {e0:.2f} -> {e1:.2f} |")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ok = check() if sys.argv[1] in ("check", "all") else True
    if sys.argv[1] == "apply" or (sys.argv[1] == "all" and ok):
        apply()
