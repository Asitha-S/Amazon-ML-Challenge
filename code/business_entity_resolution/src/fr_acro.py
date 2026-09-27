"""France acronym-conflict penalty stacked on sub_fr_sib_v7 (v7 scores + clean-vocabulary sibling_conflict -3.0).
acronym token: 2-4 letters, not in the org vocabulary / LEGAL_SUFFIX / FR_LEGAL / honorifics, in >= 20 France S1 names.
acro_conflict: both names have an acronym token, no acronym token shared, and orgA & orgB non-empty. Penalty 3.0.
Gate: stop ("fallback") if acro_conflict removes more than 3,000 v7 France matches. -> work/sub_fr_acro/
Usage: python fr_acro.py [--base submission_v7] [--sib-sub sub_fr_sib_v7] [--out sub_fr_acro] [--fr-shift S]
       [--scored-tag TAG]
  (scores: work/test_scored_France.parquet; "v7" in the log = --base)"""
import os
import shutil
import sys
from collections import Counter

import numpy as np

from blocking import load_country
from dec import decode, table, v7_keys
from features import FR_LEGAL
from fr_sib import CLEAN_EXCLUDE, N_PLACE, N_VOCAB, SIB_PEN
from normalize import LEGAL_SUFFIX, HONORIFIC
from paths import WORK_DIR

ACRO_PEN, ACRO_MIN_DF, GATE = 3.0, 20, 3000


def main():
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    base, sib_sub, out_name = opt("--base", "submission_v7"), opt("--sib-sub", "sub_fr_sib_v7"), opt("--out", "sub_fr_acro")
    s1n, s23n = load_country("test", "France", ["entity_id", "name_core", "addr_full"])
    df = Counter()
    for n in s1n["name_core"].to_numpy():
        df.update(set(n.split()))
    adf = Counter()
    for col in (s1n["addr_full"].to_numpy(), s23n["addr_full"].to_numpy()):
        for x in col:
            adf.update(set(x.split()))
    excl = set(LEGAL_SUFFIX) | FR_LEGAL | set(HONORIFIC) | CLEAN_EXCLUDE | {w for w, _ in adf.most_common(N_PLACE)}
    V = set([w for w, _ in df.most_common() if w not in excl and not any(ch.isdigit() for ch in w)][:N_VOCAB])
    acro = {w for w, c in df.items() if c >= ACRO_MIN_DF and 2 <= len(w) <= 4 and w.isalpha() and w not in V
            and w not in set(LEGAL_SUFFIX) and w not in FR_LEGAL and w not in set(HONORIFIC)}
    print(f"acronym tokens: {len(acro)} (e.g. {', '.join(sorted(acro, key=lambda w: -df[w])[:25])})")
    fr_shift = float(sys.argv[sys.argv.index("--fr-shift") + 1]) if "--fr-shift" in sys.argv else 0.0
    scored_tag = sys.argv[sys.argv.index("--scored-tag") + 1] if "--scored-tag" in sys.argv else None
    t = table("France", fr_shift, scored_tag)
    print(f"France scores: {scored_tag or 'last rescore'}, logit shift {fr_shift:+.2f}")
    s1, c, p0 = t.s1_idx.values, t.c_idx.values, t.p.values.astype(np.float64)
    na, nb = s1n["name_core"].to_numpy()[s1], s23n["name_core"].to_numpy()[c]
    sib = np.zeros(len(t), bool)
    ac = np.zeros(len(t), bool)
    for i, (x, y) in enumerate(zip(na, nb)):
        A, B = set(x.split()), set(y.split())
        oa, ob = A & V, B & V
        if oa and ob and not (oa & ob) and ((A - V) & (B - V)):
            sib[i] = True
        aa, ab = A & acro, B & acro
        if aa and ab and not (aa & ab) and (oa & ob):
            ac[i] = True
    q = np.clip(p0, 1e-7, 1 - 1e-7)
    lg = np.log(q / (1 - q)) - SIB_PEN * sib
    sel_base = decode(s1, c, 1 / (1 + np.exp(-lg)))
    p = 1 / (1 + np.exp(-(lg - ACRO_PEN * ac)))
    sel = decode(s1, c, p)
    ids1, ids23 = s1n["entity_id"].to_numpy(), s23n["entity_id"].to_numpy()
    in7 = np.isin(s1.astype(np.int64) * len(ids23) + c, v7_keys("France", ids1, ids23, base))
    removed_by_acro = int((in7 & sel_base & ~sel).sum())
    n1 = len(ids1)
    print(f"acro_conflict flagged {int(ac.sum())} pairs ({int((ac & in7).sum())} are v7 matches); v7 France matches "
          f"removed by acro_conflict (vs {sib_sub}): {removed_by_acro}")
    print(f"France matches/S1: v7 {np.bincount(s1[in7], minlength=n1).mean():.3f} | {sib_sub} "
          f"{np.bincount(s1[sel_base], minlength=n1).mean():.3f} | sub_fr_acro {np.bincount(s1[sel], minlength=n1).mean():.3f}; "
          f"empty % {(np.bincount(s1[sel], minlength=n1) == 0).mean() * 100:.2f}")
    if removed_by_acro > GATE:
        print(f"GATE FAIL: {removed_by_acro} > {GATE} -> fallback (submit work/{sib_sub})")
        return
    rows = {}
    order = np.lexsort((-p[sel], s1[sel]))
    for a, b in zip(s1[sel][order], c[sel][order]):
        rows.setdefault(ids1[a], []).append(ids23[b])
    fr = set(ids1)
    out = f"{WORK_DIR}/{out_name}"
    os.makedirs(out, exist_ok=True)
    with open(f"{WORK_DIR}/{sib_sub}/matching_results.tsv", encoding="utf-8", newline="") as fi, \
            open(f"{out}/matching_results.tsv", "w", encoding="utf-8", newline="") as fo:
        fo.write(fi.readline())
        for line in fi:
            k = line.split("\t", 1)[0]
            fo.write(f"{k}\t{','.join(rows.get(k, []))}\n" if k in fr else line)
    shutil.copyfile(f"{WORK_DIR}/{base}/candidate_pairs.tsv", f"{out}/candidate_pairs.tsv")
    print(f"GATE PASS; wrote {out}")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
