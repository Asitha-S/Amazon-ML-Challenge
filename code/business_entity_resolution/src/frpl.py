"""France pseudo-labels (gated by train.py --pseudo-loco).
  python frpl.py build --scored-tag TAG --groups C,B,CE[,...] [--cands-suffix _d] [--hi 0.99 --lo 0.01 --weight 0.5]
      Confident France test pairs of model TAG (work/test_scored_France_<TAG>.parquet: p >= hi -> label 1, p <= lo ->
      label 0) -> work/train_pairs_France_20.parquet (+ _s1.parquet, + one sidecar per appended group), with the same
      columns as a training cache (blocking columns and block-group features over the FULL candidate list, base
      features, dense columns) and pl_weight = weight. train.py then trains on it with that sample weight and fits the
      calibration on the true-label pairs only.
  python frpl.py compose --base submission_<best> --out submission_frpl_base
      After `predict.py --rescore --models <frpl models> --countries France`: decodes work/test_scored_France.parquet
      (one S1 per candidate, expected-F0.5) and writes work/<out>/ with the new France rows; the India / US rows of
      both files are copied byte for byte from work/<base>/. Then run the France rules on <out>."""
import os
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

import cache
from blocking import load_country
from features import GROUPS
from model import add_block_group_features, add_string_group_features, assign_unique, decode_sets
from paths import WORK_DIR


def opt(k, d):
    return type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d


def build():
    tag, groups = opt("--scored-tag", ""), [g for g in opt("--groups", "C,B,CE").split(",") if g]
    sfx, hi, lo, wt = opt("--cands-suffix", "_d"), opt("--hi", 0.99), opt("--lo", 0.01), opt("--weight", 0.5)
    sc = pd.read_parquet(f"{WORK_DIR}/test_scored_France_{tag}.parquet")
    conf = sc[(sc.p >= hi) | (sc.p <= lo)].copy()
    conf["label"] = (conf.p >= hi).astype(np.int8)
    cp = f"{WORK_DIR}/test_cands_France{sfx}.parquet"
    cands = add_block_group_features(pq.read_table(cp).to_pandas())  # group features over the full candidate list
    cands["pos"] = np.arange(len(cands))
    sel = cands.merge(conf[["s1_idx", "c_idx", "label"]], on=["s1_idx", "c_idx"], how="inner")
    pos = sel.pos.values
    order = np.argsort(pos)
    sel, pos = sel.iloc[order].reset_index(drop=True), pos[order]
    feats = pq.read_table(cache.group_path(cp, "base", "test")).take(pa.array(pos)).to_pandas()
    df = pd.concat([sel.drop(columns=["pos"]), feats], axis=1)
    df = add_string_group_features(df)
    df["pl_weight"] = np.float32(wt)
    for c in df.columns:
        if df[c].dtype == bool:
            df[c] = df[c].astype(np.int8)
    out = f"{WORK_DIR}/train_pairs_France_20.parquet"
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), out)
    cache.write_meta(out, n_s1=int(df.s1_idx.nunique()), seed=20, pseudo=dict(tag=tag, hi=hi, lo=lo, weight=wt))
    st = df.groupby("s1_idx").label.sum().astype(np.int16).rename("n_truth").reset_index()
    st.to_parquet(out.replace(".parquet", "_s1.parquet"), index=False)
    for g in groups:
        if GROUPS[g].get("infile"):
            continue
        side = pq.read_table(cache.group_path(cp, g, "test")).take(pa.array(pos))
        gp = cache.group_path(out, g, "train")
        pq.write_table(side, gp)
        cache.write_meta(gp, group=g, pairs=out, version=GROUPS[g].get("version", 1), computed_rows=side.num_rows)
    print(f"France pseudo-labels from {tag}: {len(conf)} confident of {len(sc)} scored pairs "
          f"({int(conf.label.sum())} positive, {len(conf) - int(conf.label.sum())} negative) -> {len(df)} rows in {out} "
          f"for {df.s1_idx.nunique()} S1; sidecars {', '.join(g for g in groups if not GROUPS[g].get('infile'))}")


def compose():
    base, out = opt("--base", ""), opt("--out", "submission_frpl_base")
    sc = pd.read_parquet(f"{WORK_DIR}/test_scored_France.parquet")
    s1, cc, p = sc.s1_idx.values, sc.c_idx.values, sc.p.values.astype(np.float64)
    keep = assign_unique(s1, cc, p)
    ui = np.flatnonzero(keep)
    sel = np.zeros(len(p), dtype=bool)
    sel[ui[decode_sets(s1[ui], p[ui])]] = True
    ids1, ids23 = (x.entity_id.to_numpy() for x in load_country("test", "France", ["entity_id"]))
    order = np.lexsort((-p, s1))
    cand, match = {}, {}
    for i in order:
        cand.setdefault(ids1[s1[i]], []).append(ids23[cc[i]])
        if sel[i]:
            match.setdefault(ids1[s1[i]], []).append(ids23[cc[i]])
    fr = set(ids1)
    os.makedirs(f"{WORK_DIR}/{out}", exist_ok=True)
    for name, rows in (("candidate_pairs.tsv", cand), ("matching_results.tsv", match)):
        with open(f"{WORK_DIR}/{base}/{name}", encoding="utf-8", newline="") as fi, \
                open(f"{WORK_DIR}/{out}/{name}", "w", encoding="utf-8", newline="") as fo:
            fo.write(fi.readline())
            for line in fi:
                k = line.split("\t", 1)[0]
                fo.write(f"{k}\t{','.join(rows.get(k, []))}\n" if k in fr else line)
    n = len(ids1)
    print(f"France: {len(sc)} scored pairs ({len(sc) / n:.2f}/S1), matches/S1 {sel.sum() / n:.3f}, empty "
          f"{(np.bincount(s1[sel], minlength=n) == 0).mean() * 100:.2f}%; India/US rows copied from {base} -> work/{out}")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]) or len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    {"build": build, "compose": compose}[sys.argv[1]]()
