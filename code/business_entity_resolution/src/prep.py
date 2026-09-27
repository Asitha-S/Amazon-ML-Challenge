"""Load the raw TSVs, normalise every record once, cache as parquet.

Usage: python prep.py <train|test>
Writes work/<split>_s1.parquet, work/<split>_s23.parquet (S2 and S3 concatenated,
column `src` = 2 or 3).
"""
import os
import sys
import time
from collections import Counter
from multiprocessing import Pool

import numpy as np
import pandas as pd

from normalize import norm_name_ex, norm_addr, phon_key2, set_name_vocab, name_vocab_tokens
from paths import DATA_DIR, WORK_DIR

FLAG_COLS = ("name_alias_flag", "name_had_domain")


def _norm_chunk(args):
    names, addrs, countries = args
    out = {k: [] for k in ("name_full", "name_core", "name_sq", "name_sfx", "name_sq_full", "name_alias_flag",
                           "name_had_domain", "name_ph2", "addr_full", "addr_nums",
                           "addr_aux_nums", "addr_hnum", "addr_hnum_digits", "addr_state", "addr_region",
                           "addr_street")}
    for n, a, ctry in zip(names, addrs, countries):
        nm = norm_name_ex(n)
        d = norm_addr(a, ctry)
        out["name_full"].append(nm["full"])
        out["name_core"].append(nm["core"])
        out["name_sq"].append(nm["sq"])
        out["name_sfx"].append(nm["sfx"])
        out["name_sq_full"].append(nm["sq_full"])
        out["name_alias_flag"].append(nm["alias"])
        out["name_had_domain"].append(nm["domain"])
        out["name_ph2"].append(phon_key2(nm["core"]))
        out["addr_full"].append(d["full"])
        out["addr_nums"].append(" ".join(d["nums"]))
        out["addr_aux_nums"].append(" ".join(d["aux_nums"]))
        out["addr_hnum"].append(d["hnum"])
        out["addr_hnum_digits"].append(d["hnum_digits"])
        out["addr_state"].append(d["state"])
        out["addr_region"].append(d["region"])
        out["addr_street"].append(d["street"])
    return out


def build_name_vocab(s1_names):
    """Token counts of this split's raw S1 names (no labels): the l -> i lookalike repair only
    rewrites tokens that are not S1 words into tokens that are."""
    c = Counter()
    for n in s1_names:
        c.update(name_vocab_tokens(n))
    return dict(c)


def normalise_df(df, vocab, workers=None, chunk=50_000):
    names = df["business_name"].tolist()
    addrs = df["business_address"].tolist()
    countries = df["country"].tolist()
    jobs = [(names[i:i + chunk], addrs[i:i + chunk], countries[i:i + chunk]) for i in range(0, len(names), chunk)]
    workers = workers or max(1, (os.cpu_count() or 4) - 1)
    with Pool(workers, initializer=set_name_vocab, initargs=(vocab,)) as pool:
        parts = pool.map(_norm_chunk, jobs, chunksize=1)
    cols = {}
    for k in parts[0]:
        cols[k] = [v for p in parts for v in p[k]]
    for k, v in cols.items():
        df[k] = np.array(v, dtype=np.int8) if k in FLAG_COLS else pd.array(v, dtype="string[pyarrow]")
    return df


def read_tsv(path):
    return pd.read_csv(path, sep="\t", dtype="string[pyarrow]", keep_default_na=False, quoting=3, engine="c")


def main(split):
    t0 = time.time()
    os.makedirs(WORK_DIR, exist_ok=True)
    s1 = read_tsv(os.path.join(DATA_DIR, split, f"{split}_source1.tsv"))
    print(f"[{split}] S1 rows {len(s1)} loaded {time.time() - t0:.0f}s", flush=True)
    vocab = build_name_vocab(s1["business_name"].tolist())
    print(f"[{split}] S1 name vocabulary: {len(vocab)} tokens {time.time() - t0:.0f}s", flush=True)
    s1 = normalise_df(s1, vocab)
    s1.to_parquet(os.path.join(WORK_DIR, f"{split}_s1.parquet"), index=False)
    print(f"[{split}] S1 normalised+saved {time.time() - t0:.0f}s", flush=True)
    del s1
    parts = []
    for src in (2, 3):
        d = read_tsv(os.path.join(DATA_DIR, split, f"{split}_source{src}.tsv"))
        d["src"] = np.int8(src)
        parts.append(d)
    s23 = pd.concat(parts, ignore_index=True)
    del parts
    print(f"[{split}] S23 rows {len(s23)} loaded {time.time() - t0:.0f}s", flush=True)
    s23 = normalise_df(s23, vocab)
    s23.to_parquet(os.path.join(WORK_DIR, f"{split}_s23.parquet"), index=False)
    print(f"[{split}] S23 normalised+saved {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    main(sys.argv[1])
