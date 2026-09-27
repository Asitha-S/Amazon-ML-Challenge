"""Subset check of a submission folder: every matched id must also be a candidate of the same S1, and both files
must list the same S1 rows. Also prints per-country matches/S1, empty % and cands/S1.
Usage: python check_subset.py work/submission_v8 [work/submission_v8_fr ...]"""
import sys

import numpy as np

from blocking import load_country


def read(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            a, _, b = line.rstrip("\n").partition("\t")
            out[a] = [x for x in b.split(",") if x]
    return out


def main():
    country = {}
    for c in ("France", "India", "US"):
        for e in load_country("test", c, ["entity_id"])[0]["entity_id"].to_numpy():
            country[e] = c
    for d in sys.argv[1:]:
        m, cand = read(f"{d}/matching_results.tsv"), read(f"{d}/candidate_pairs.tsv")
        bad = sum(len(set(v) - set(cand.get(k, ()))) for k, v in m.items())
        print(f"{d}: {len(m)} S1 rows (candidates {len(cand)}, same set {set(m) == set(cand)}); "
              f"subset violations {bad}")
        for c in ("France", "India", "US"):
            ks = [k for k in m if country.get(k) == c]
            nm = np.array([len(m[k]) for k in ks])
            nc = np.array([len(cand.get(k, ())) for k in ks])
            print(f"  {c:6s}: matches/S1 {nm.mean():.3f} | empty {np.mean(nm == 0) * 100:.2f}% | cands/S1 {nc.mean():.2f}")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
