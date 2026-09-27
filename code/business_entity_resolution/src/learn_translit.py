"""Learn a transliterated-token -> Latin-token dictionary from the training ground truth.

Takes (S1 name, matched S2/S3 name) pairs where the S2/S3 name is in an Indic script,
transliterates the Indic side with the rule-based transliterator only (no FIXUPS),
normalises both sides, and where the token counts agree aligns tokens positionally.
A mapping is kept when it was seen >= MIN_COUNT times, covers >= MIN_FRAC of that
source token's occurrences and both tokens share their first phonetic-key letter, or,
regardless of the first letter, when seen >= STRONG_COUNT times with >= STRONG_FRAC coverage.

The S1 entities used by block_eval.py's India 20k sample (same seed / sampling logic)
are excluded so the blocking recall evaluation stays clean.
Writes work/translit_dict.json.
"""
import json
import random
import sys
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import translit
from normalize import norm_name, phon_token
from paths import DATA_DIR, WORK_DIR

MIN_COUNT = 5
MIN_FRAC = 0.6
# strong evidence overrides the first-phonetic-letter check (e.g. van -> one)
STRONG_COUNT = 50
STRONG_FRAC = 0.9
EVAL_N = 20000
EVAL_SEED = 0


def eval_exclusion():
    s1 = pd.read_parquet(f"{WORK_DIR}/train_s1.parquet", columns=["entity_id", "country"],
                         filters=[("country", "==", "India")]).reset_index(drop=True)
    rng = np.random.default_rng(EVAL_SEED)
    sel = np.sort(rng.choice(len(s1), EVAL_N, replace=False))
    return set(s1["entity_id"].values[sel])


def raw_translit(s):
    return " ".join(translit.transliterate(t) if translit.has_indic(t) else t for t in s.split())


def main():
    translit.LEARNED = {}  # make sure no previous dictionary influences the learning
    excl = eval_exclusion()
    gt = pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False)
    gt = gt[~gt["source1_entity_id"].isin(excl)]
    gt = gt[gt["matched_entity_ids"] != ""]
    gt["m"] = gt["matched_entity_ids"].str.split(",")
    links = gt[["source1_entity_id", "m"]].explode("m")
    del gt
    s23 = pd.read_parquet(f"{WORK_DIR}/train_s23.parquet", columns=["entity_id", "business_name", "country"],
                          filters=[("country", "==", "India")])
    s23 = s23[s23["business_name"].map(translit.has_indic)]
    links = links.merge(s23.rename(columns={"entity_id": "m", "business_name": "name23"}), on="m")
    del s23
    s1 = pd.read_parquet(f"{WORK_DIR}/train_s1.parquet", columns=["entity_id", "business_name", "country"],
                         filters=[("country", "==", "India")])
    links = links.merge(s1.rename(columns={"entity_id": "source1_entity_id", "business_name": "name1"}),
                        on="source1_entity_id")
    del s1
    print(f"indic-script link pairs: {len(links)} (after excluding {len(excl)} eval S1 entities)", flush=True)
    pair_counts = Counter()
    src_counts = Counter()
    for n1, n23 in zip(links["name1"].tolist(), links["name23"].tolist()):
        t1 = norm_name(n1)[0].split()
        t2 = norm_name(raw_translit(n23))[0].split()
        if len(t1) != len(t2) or not t1:
            continue
        for a, b in zip(t2, t1):
            src_counts[a] += 1
            if a != b:
                pair_counts[(a, b)] += 1
    best = {}
    strong_only = set()
    for (a, b), c in pair_counts.items():
        frac = c / src_counts[a]
        if c < MIN_COUNT or frac < MIN_FRAC:
            continue
        pa, pb = phon_token(a), phon_token(b)
        same_first = bool(pa) and bool(pb) and pa[0] == pb[0]
        strong = c >= STRONG_COUNT and frac >= STRONG_FRAC
        if not same_first and not strong:
            continue
        if a not in best or c > best[a][1]:
            best[a] = (b, c)
            if same_first:
                strong_only.discard(a)
            else:
                strong_only.add(a)
    mapping = {a: b for a, (b, c) in best.items()}
    with open(f"{WORK_DIR}/translit_dict.json", "w", encoding="utf-8") as f:
        json.dump(mapping, f, ensure_ascii=False, indent=0, sort_keys=True)
    print(f"learned {len(mapping)} mappings -> {WORK_DIR}/translit_dict.json")
    print(f"accepted only by the strong rule (first phonetic letter differs): {len(strong_only)}")
    for a in sorted(strong_only, key=lambda a: -best[a][1]):
        print(f"  {a:20s} -> {mapping[a]:20s} (n={best[a][1]}, of {src_counts[a]})")
    random.seed(0)
    for a in random.sample(sorted(mapping), min(30, len(mapping))):
        print(f"  {a:20s} -> {mapping[a]:20s} (n={best[a][1]}, of {src_counts[a]})")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
