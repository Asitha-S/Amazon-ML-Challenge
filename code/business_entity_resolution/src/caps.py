"""Per-source match caps: no S1 has more than CAP_S2 S2 matches or CAP_S3 S3 matches (train ground truth).
Usage: python caps.py TAG[,TAG2] SUB [--out NAME]
  1. verifies the caps on the train ground truth;
  2. OOF (work/oof_<TAG>.parquet): decoded as train.py, counts S1 over a cap, F0.5 before / after trimming each
     over-cap S1 to the cap (dropping its lowest-p matches of that source);
  3. test: counts S1 over a cap in work/<SUB>/matching_results.tsv per country; with --out, writes work/<NAME>/ =
     SUB with the same trim (p from work/test_scored_<country>_<TAG>.parquet), candidate_pairs.tsv copied."""
import os
import shutil
import sys

import numpy as np
import pandas as pd

from blocking import load_country
from metric import macro_f05_counts, parse_gt
from model import decode
from oofeval import s1_table
from paths import DATA_DIR, WORK_DIR

CAP = {"S2": 5, "S3": 6}


def trim(s1, src, p, sel):
    """sel -> sel with, per S1 and source, at most CAP[source] selected (highest p kept)."""
    out = sel.copy()
    idx = np.flatnonzero(sel)
    df = pd.DataFrame({"i": idx, "s1": s1[idx], "src": src[idx], "p": p[idx]})
    df["rk"] = df.groupby(["s1", "src"]).p.rank(ascending=False, method="first")
    cap = df.src.map(CAP).values
    out[df.i.values[df.rk.values > cap]] = False
    return out


def main():
    tags = sys.argv[1].split(",")  # score sources for the test trim, first found wins
    sub = sys.argv[2]
    if "--oof-tag" in sys.argv:  # OOF check source (default: the first tag with an OOF file)
        tag = sys.argv[sys.argv.index("--oof-tag") + 1]
    else:
        tag = next((t for t in tags if os.path.exists(f"{WORK_DIR}/oof_{t}.parquet")), tags[-1])
    out_name = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else None
    gt = parse_gt(pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False))
    n2 = np.array([sum(x.startswith("S2") for x in v) for v in gt.values()])
    n3 = np.array([sum(x.startswith("S3") for x in v) for v in gt.values()])
    print(f"train ground truth: max S2 matches per S1 {n2.max()}, max S3 {n3.max()} (caps S2 {CAP['S2']}, S3 {CAP['S3']}); "
          f"S1 over a cap: {int(((n2 > CAP['S2']) | (n3 > CAP['S3'])).sum())}")
    del gt
    # OOF
    o = pd.read_parquet(f"{WORK_DIR}/oof_{tag}.parquet", columns=["s1", "cand", "c_idx", "country", "label", "p"])
    o = o[o.country.isin(s1_table().country.unique())].reset_index(drop=True)  # labelled train countries only
    src = np.empty(len(o), dtype=object)
    for c in o.country.unique():
        ids23 = load_country("train", c, ["entity_id"])[1].entity_id.to_numpy()
        m = o.country.values == c
        src[m] = [x[:2] for x in ids23[o.c_idx.values[m]]]
    sel = decode(pd.DataFrame({"s1_idx": o.s1.values, "c_idx": o.cand.values, "p": o.p.values.astype(np.float64)}), "p")
    tab = s1_table()
    pos = pd.Index(tab.s1.values)

    def f05(s):
        k = np.bincount(pos.get_indexer(o.s1.values[s]), minlength=len(pos))
        tp = np.bincount(pos.get_indexer(o.s1.values[s & (o.label.values == 1)]), minlength=len(pos))
        return {c: macro_f05_counts(k[m], tp[m], tab.n_truth.values[m])
                for c, m in [(c, tab.country.values == c) for c in tab.country.unique()] + [("ALL", np.ones(len(pos), bool))]}
    sel2 = trim(o.s1.values, src, o.p.values, sel)
    d = pd.DataFrame({"s1": o.s1.values[sel], "src": src[sel]}).groupby(["s1", "src"]).size().unstack(fill_value=0)
    over = ((d.get("S2", 0) > CAP["S2"]) | (d.get("S3", 0) > CAP["S3"])).sum()
    a, b = f05(sel), f05(sel2)
    print(f"OOF {tag}: {int(over)} S1 predicted over a cap; trim drops {int(sel.sum() - sel2.sum())} matches; F0.5 "
          + ", ".join(f"{c} {a[c]:.5f} -> {b[c]:.5f}" for c in a))
    # test
    fr = {}
    for c in ("France", "India", "US"):
        for e in load_country("test", c, ["entity_id"])[0].entity_id.to_numpy():
            fr[e] = c
    over_rows, counts = {}, {"France": 0, "India": 0, "US": 0}
    with open(f"{WORK_DIR}/{sub}/matching_results.tsv", encoding="utf-8") as f:
        next(f)
        for line in f:
            k, _, v = line.rstrip("\n").partition("\t")
            ids = [x for x in v.split(",") if x]
            if sum(x.startswith("S2") for x in ids) > CAP["S2"] or sum(x.startswith("S3") for x in ids) > CAP["S3"]:
                over_rows[k] = ids
                counts[fr[k]] += 1
    print(f"test {sub}: S1 over a cap: {counts} (total {len(over_rows)})")
    if out_name and over_rows:
        pmap = {}
        for c in ("France", "India", "US"):
            need = [k for k in over_rows if fr[k] == c]
            if not need:
                continue
            s1t, s23t = load_country("test", c, ["entity_id"])
            ids1, ids23 = s1t.entity_id.to_numpy(), s23t.entity_id.to_numpy()
            want = set(pd.Index(ids1).get_indexer(need))
            for tg in tags:
                f = f"{WORK_DIR}/test_scored_{c}_{tg}.parquet"
                if not os.path.exists(f):
                    continue
                sc = pd.read_parquet(f)
                sc = sc[sc.s1_idx.isin(want)]
                for a_, b_, p_ in zip(ids1[sc.s1_idx.values], ids23[sc.c_idx.values], sc.p.values):
                    pmap.setdefault((a_, b_), float(p_))
        dropped, new_rows = 0, {}
        for k, ids in over_rows.items():
            keep = []
            for s in ("S2", "S3"):
                g = sorted([x for x in ids if x.startswith(s)], key=lambda x: -pmap.get((k, x), 0.0))
                keep += g[:CAP[s]]
                dropped += max(0, len(g) - CAP[s])
            new_rows[k] = [x for x in ids if x in set(keep)]
        os.makedirs(f"{WORK_DIR}/{out_name}", exist_ok=True)
        with open(f"{WORK_DIR}/{sub}/matching_results.tsv", encoding="utf-8", newline="") as fi, \
                open(f"{WORK_DIR}/{out_name}/matching_results.tsv", "w", encoding="utf-8", newline="") as fo:
            fo.write(fi.readline())
            for line in fi:
                k = line.split("\t", 1)[0]
                fo.write(f"{k}\t{','.join(new_rows[k])}\n" if k in new_rows else line)
        shutil.copyfile(f"{WORK_DIR}/{sub}/candidate_pairs.tsv", f"{WORK_DIR}/{out_name}/candidate_pairs.tsv")
        print(f"wrote work/{out_name}: {dropped} matches dropped from {len(new_rows)} S1")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]) or len(sys.argv) < 3:
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
