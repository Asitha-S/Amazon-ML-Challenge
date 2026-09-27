"""France-only sibling-conflict penalty on top of a DEC variant (decoding only, cached v7 test scores).
Usage: python fr_sib.py [base=sub_dec3|sub_dec4|submission_v7|submission_v8] [--clean] [--out NAME]
       [--fr-shift S] [--scored-tag TAG]  (S added to France logit(p); TAG: test_scored_France_<TAG>)
  (scores: work/test_scored_France.parquet, i.e. the model that was rescored last; "v7" in the log = the base)
  --clean : also exclude function words, appended-word noise, common name parts (CLEAN_EXCLUDE) and place names (the
            200 most frequent tokens of test France addr_full, S1 + S2/S3); refill to 60 -> work/sub_fr_sib2/

France org-type vocabulary (unsupervised): the 60 most frequent test France S1 name_core tokens, excluding
LEGAL_SUFFIX, FR_LEGAL, honorifics and tokens with digits. For a France pair: org = name tokens in the vocabulary,
rest = the other tokens; sibling_conflict = orgA and orgB non-empty, disjoint, and restA, restB share a token
(same base name, different organisation type: "Amicale X" vs "Club X"). Penalty 3.0 (flat) on top of the base
variant's France penalties (DEC3: different 3.0, empty 1.5, G_sib +2.0, G_sameaddr +2.5, all x1.5).
India / US rows are copied byte for byte from the base variant. -> work/sub_fr_sib/"""
import os
import shutil
import sys
from collections import Counter

import numpy as np
import pandas as pd

from blocking import load_country
from dec import decode, table, v7_keys
from features import FR_LEGAL
from normalize import LEGAL_SUFFIX, HONORIFIC
from paths import WORK_DIR

BASE_PEN = {"sub_dec3": dict(different=3.0, cand_addr_empty=1.5, sib=2.0, same=2.5, fr_mult=1.5),
            "sub_dec4": dict(different=1.5, cand_addr_empty=0.75, sib=1.0, same=1.25, fr_mult=1.5),
            "submission_v7": dict(different=0.0, cand_addr_empty=0.0, sib=0.0, same=0.0, fr_mult=1.0),
            "submission_v8": dict(different=0.0, cand_addr_empty=0.0, sib=0.0, same=0.0, fr_mult=1.0)}
SIB_PEN, N_VOCAB, N_PLACE = 3.0, 60, 200
CLEAN_EXCLUDE = {"de", "du", "des", "la", "le", "les", "l", "d", "and", "et", "en", "au", "aux",
                 "france", "groupe", "fils", "freres", "associes", "holding", "international", "distribution",
                 "developpement", "participations", "compagnie", "societe", "service",
                 "saint", "sainte", "jean"}


def main():
    args = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in ("--out", "--fr-shift", "--scored-tag")]
    base = args[0] if args else "sub_dec3"
    clean = "--clean" in sys.argv
    out_name = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else ("sub_fr_sib2" if clean else "sub_fr_sib")
    P = BASE_PEN.get(base, BASE_PEN["submission_v8"])  # any plain submission_<tag>: no base penalties
    s1n, s23n = load_country("test", "France", ["entity_id", "name_core"])
    df = Counter()
    for n in s1n["name_core"].to_numpy():
        df.update(set(n.split()))
    excl = set(LEGAL_SUFFIX) | FR_LEGAL | set(HONORIFIC)
    if clean:
        a1, a23 = load_country("test", "France", ["addr_full"])
        adf = Counter()
        for col in (a1["addr_full"].to_numpy(), a23["addr_full"].to_numpy()):
            for x in col:
                adf.update(set(x.split()))
        places = {w for w, _ in adf.most_common(N_PLACE)}
        del a1, a23
        dropped = sorted((places | CLEAN_EXCLUDE) & {w for w, _ in df.most_common(120)})
        print(f"cleaning: excluded {len(CLEAN_EXCLUDE)} hand-listed words + {len(places)} top address tokens; "
              f"of the 120 most frequent name tokens this removes: {', '.join(dropped)}")
        excl |= places | CLEAN_EXCLUDE
    vocab = [w for w, _ in df.most_common() if w not in excl and not any(ch.isdigit() for ch in w)][:N_VOCAB]
    print(f"France org-type vocabulary (top {N_VOCAB} S1 name tokens by document frequency):")
    print(", ".join(f"{w} ({df[w]})" for w in vocab))
    V = set(vocab)
    fr_shift = float(sys.argv[sys.argv.index("--fr-shift") + 1]) if "--fr-shift" in sys.argv else 0.0
    scored_tag = sys.argv[sys.argv.index("--scored-tag") + 1] if "--scored-tag" in sys.argv else None
    t = table("France", fr_shift, scored_tag)
    print(f"France scores: {scored_tag or 'last rescore'}, logit shift {fr_shift:+.2f}")
    s1, c, p0 = t.s1_idx.values, t.c_idx.values, t.p.values.astype(np.float64)
    na, nb = s1n["name_core"].to_numpy()[s1], s23n["name_core"].to_numpy()[c]
    conf = np.zeros(len(t), dtype=bool)
    for i, (x, y) in enumerate(zip(na, nb)):
        A, B = set(x.split()), set(y.split())
        oa, ob = A & V, B & V
        if oa and ob and not (oa & ob) and ((A - V) & (B - V)):
            conf[i] = True
    base_pen = (t["group"].map({"different": P["different"], "cand_addr_empty": P["cand_addr_empty"]}).fillna(0.0).to_numpy()
                + P["sib"] * t.g_sib.values + P["same"] * t.g_sameaddr.values) * P["fr_mult"]
    q = np.clip(p0, 1e-7, 1 - 1e-7)
    lg = np.log(q / (1 - q)) - base_pen
    sel_base = decode(s1, c, 1 / (1 + np.exp(-lg)))
    p = 1 / (1 + np.exp(-(lg - SIB_PEN * conf)))
    sel = decode(s1, c, p)
    ids1, ids23 = s1n["entity_id"].to_numpy(), s23n["entity_id"].to_numpy()
    key = s1.astype(np.int64) * len(ids23) + c
    in7 = np.isin(key, v7_keys("France", ids1, ids23, base if base.startswith("submission_") else "submission_v7"))
    n1 = len(ids1)
    k = np.bincount(s1[sel], minlength=n1)
    kb = np.bincount(s1[sel_base], minlength=n1)
    print(f"\nkept France pairs {len(t)}; sibling_conflict flagged {int(conf.sum())} ({conf.mean():.2%}); "
          f"among v7 France matches {int((conf & in7).sum())} ({(conf & in7).sum() / in7.sum():.2%})")
    print(f"France matches/S1: v7 {np.bincount(s1[in7], minlength=n1).mean():.3f} | {base} {kb.mean():.3f} | "
          f"{out_name} {k.mean():.3f}")
    print(f"France empty %:    v7 {(np.bincount(s1[in7], minlength=n1) == 0).mean() * 100:.2f} | {base} "
          f"{(kb == 0).mean() * 100:.2f} | {out_name} {(k == 0).mean() * 100:.2f}")
    print(f"v7 France matches removed: {int((in7 & ~sel).sum())} in total ({int((in7 & ~sel & conf).sum())} flagged "
          f"sibling_conflict); vs {base}: {int((sel_base & ~sel).sum())} removed, {int((sel & ~sel_base).sum())} added")
    rows = {}
    order = np.lexsort((-p[sel], s1[sel]))
    for a, b in zip(s1[sel][order], c[sel][order]):
        rows.setdefault(ids1[a], []).append(ids23[b])
    fr = set(ids1)
    out = f"{WORK_DIR}/{out_name}"
    os.makedirs(out, exist_ok=True)
    with open(f"{WORK_DIR}/{base}/matching_results.tsv", encoding="utf-8", newline="") as fi, \
            open(f"{out}/matching_results.tsv", "w", encoding="utf-8", newline="") as fo:
        fo.write(fi.readline())
        for line in fi:
            key_ = line.split("\t", 1)[0]
            fo.write(f"{key_}\t{','.join(rows.get(key_, []))}\n" if key_ in fr else line)
    shutil.copyfile(f"{WORK_DIR}/{base}/candidate_pairs.tsv", f"{out}/candidate_pairs.tsv")
    print(f"wrote {out} (base {base}; India/US rows copied)")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
