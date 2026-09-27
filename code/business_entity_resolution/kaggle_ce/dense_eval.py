"""What dense retrieval (work/dense/out/dense_pairs_train.parquet) adds to our blocking, on the sampled train S1
(train_pairs_<country>_{0,1}: 400k S1 per country). Usage: python dense_eval.py
Base sets: blocking = every blocking candidate (train_pairs files, ~40/S1); kept = the v7 kept pairs (th:0.01:12).
Dense subsets: rank_fwd <= K or rank_rev <= R (K in 3/5/10, R in 1/2/3; 0 = off). Added cands/S1 = dense pairs not
in the base set / sampled S1. Blocking misses that dense finds are split by error category (first match wins):
  addr_empty   : either address has < 10 characters
  name_nomatch : the two names share no token (lowercased alphanumeric tokens of length >= 2)
  addr_nomatch : the two addresses share no such token
  overlap      : names and addresses share tokens (lost to top-k truncation / generic names)
GO if the union raises blocking recall by >= 0.8 pt in India OR >= 0.5 pt in US (any K/R up to 10/3)."""
import os
import re
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))  # zip layout: src/kaggle_ce/
from features import _id_num  # noqa: E402
from paths import DATA_DIR, WORK_DIR  # noqa: E402

DENSE = os.environ.get("DENSE_OUT") or os.path.join(WORK_DIR, "dense", "out")
COMBOS = [(k, r) for k in (0, 3, 5, 10) for r in (0, 1, 2, 3) if k or r]
TOK = re.compile(r"[a-z0-9]{2,}")


def log(m):
    print(m, flush=True)


def isin_sorted(x, s):
    """Membership of x in a sorted s, via searchsorted (no large temporary copies)."""
    if len(s) == 0:
        return np.zeros(len(x), dtype=bool)
    return s[np.minimum(np.searchsorted(s, x), len(s) - 1)] == x


def keys(a, b):
    return (_id_num(a) << 32) | _id_num(b)


def fetch(path, ids):
    """entity_id -> (name, address) for the given ids, streaming row groups (peak RAM ~ one row group)."""
    want = pa.array(list(set(ids)), pa.large_string())
    f = pq.ParquetFile(path)
    out = {}
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["entity_id", "business_name", "business_address"])
        t = t.filter(pc.is_in(pc.cast(t["entity_id"], pa.large_string()), value_set=want))
        for e, n, a in zip(*(t[c].to_pylist() for c in ("entity_id", "business_name", "business_address"))):
            out[e] = (n or "", a or "")
    return out


def category(n1, a1, n2, a2):
    if len(a1.strip()) < 10 or len(a2.strip()) < 10:
        return "addr_empty"
    if not set(TOK.findall(n1.lower())) & set(TOK.findall(n2.lower())):
        return "name_nomatch"
    if not set(TOK.findall(a1.lower())) & set(TOK.findall(a2.lower())):
        return "addr_nomatch"
    return "overlap"


def ids_of(name, c):
    """entity ids of one country in file order (= load_country order), as one arrow array."""
    f = pq.ParquetFile(f"{WORK_DIR}/dense/data/{name}")
    parts = []
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["entity_id", "country"])
        parts.append(t.filter(pc.equal(t["country"], c))["entity_id"])
    return pa.chunked_array([x for p in parts for x in p.chunks]).combine_chunks()


def stream_keys(path, extra=()):
    f = pq.ParquetFile(path)
    ks, ex = [], {e: [] for e in extra}
    for i in range(f.num_row_groups):
        t = f.read_row_group(i, columns=["s1_id", "cand_id", *extra])
        ks.append(keys(t["s1_id"], t["cand_id"]))
        for e in extra:
            col = t[e]
            ex[e].append(pc.equal(col, "India").to_numpy(zero_copy_only=False) if e == "country" else col.to_numpy())
    return np.concatenate(ks), {e: np.concatenate(v) for e, v in ex.items()}


def main():
    import pyarrow.csv as pcsv
    gt = pcsv.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", parse_options=pcsv.ParseOptions(delimiter="	"),
                       convert_options=pcsv.ConvertOptions(column_types={"source1_entity_id": pa.string(),
                                                                         "matched_entity_ids": pa.string()},
                                                           strings_can_be_null=False))
    dk, ex = stream_keys(f"{DENSE}/dense_pairs_train.parquet", ("rank_fwd", "rank_rev"))
    rf, rr = ex["rank_fwd"], ex["rank_rev"]
    kept_k, ex = stream_keys(f"{WORK_DIR}/kaggle_ce/data/train_pairs.parquet", ("country",))
    kept_india = ex["country"]
    rows, cat_rows = [], []
    for c in ("India", "US"):
        ids1, ids23 = ids_of("train_s1.parquet", c), ids_of("train_s23.parquet", c)
        num1, num23 = _id_num(ids1), _id_num(ids23)
        blk, sel = [], []
        for seed in (0, 1):
            f = f"{WORK_DIR}/train_pairs_{c}_{seed}.parquet"
            t = pq.read_table(f, columns=["s1_idx", "c_idx"])
            blk.append((num1[t["s1_idx"].to_numpy()] << 32) | num23[t["c_idx"].to_numpy()])
            sel.append(pd.read_parquet(f.replace(".parquet", "_s1.parquet"))["s1_idx"].to_numpy())
            del t
        blk, sel = np.concatenate(blk), np.concatenate(sel)  # seeds have disjoint S1 -> no duplicate pairs
        blk.sort()
        n_s1 = len(sel)
        g = gt.filter(pc.is_in(gt["source1_entity_id"], value_set=ids1.take(pa.array(sel))))
        lst = pc.split_pattern(g["matched_entity_ids"], ",")
        flat, parent = pc.list_flatten(lst), pc.list_parent_indices(lst)
        ok = pc.not_equal(flat, "")
        flat, parent = flat.filter(ok), parent.filter(ok)
        tnum = _id_num(flat)
        assert isin_sorted(tnum, np.sort(num23)).all()
        truth = np.unique((_id_num(g["source1_entity_id"].take(parent)) << 32) | tnum)
        del g, lst, flat, parent
        kk = np.sort(kept_k[kept_india == (c == "India")])
        in_s1 = isin_sorted(dk >> 32, np.sort(num1[sel]))  # dense pairs of this country's sampled S1
        d_k, d_f, d_r = dk[in_s1], rf[in_s1], rr[in_s1]
        base = {"blocking": blk, "kept": kk}
        for bname, B in base.items():
            hitB = isin_sorted(truth, B)
            rows.append(dict(country=c, base=bname, dense="-", recall=hitB.mean(), cands=len(B) / n_s1, added=0.0,
                             found_misses=0, misses=int((~hitB).sum())))
            dense_in_B = isin_sorted(d_k, B)
            for k, r in COMBOS:
                m = ((d_f >= 1) & (d_f <= k)) | ((d_r >= 1) & (d_r <= r))
                new = d_k[m & ~dense_in_B]
                hitU = hitB | isin_sorted(truth, np.sort(new))
                rows.append(dict(country=c, base=bname, dense=f"fwd<={k} rev<={r}", recall=hitU.mean(),
                                 cands=(len(B) + len(new)) / n_s1, added=len(new) / n_s1,
                                 found_misses=int((hitU & ~hitB).sum()), misses=int((~hitB).sum())))
        # error categories of the blocking misses (and which dense finds at fwd<=10 / rev<=3)
        miss = truth[~isin_sorted(truth, blk)]
        found = isin_sorted(miss, np.sort(d_k))
        i1 = pd.Index(num1).get_indexer(miss >> 32)
        i2 = pd.Index(num23).get_indexer(miss & ((1 << 32) - 1))
        m1, m2 = ids1.take(pa.array(i1)).to_pylist(), ids23.take(pa.array(i2)).to_pylist()
        r1 = fetch(f"{WORK_DIR}/dense/data/train_s1.parquet", m1)
        r2 = fetch(f"{WORK_DIR}/dense/data/train_s23.parquet", m2)
        cats = np.array([category(*r1[x], *r2[y]) for x, y in zip(m1, m2)], dtype=object)
        for cat in ("addr_empty", "name_nomatch", "addr_nomatch", "overlap"):
            m = cats == cat
            cat_rows.append(dict(country=c, category=cat, blocking_misses=int(m.sum()), dense_finds=int((m & found).sum()),
                                 share_found=float((m & found).sum() / max(1, m.sum()))))
        log(f"[{c}] {n_s1} sampled S1, {len(truth)} true links, blocking {len(blk)} pairs, kept {len(kk)}, "
            f"dense pairs {len(d_k)}")
        import psutil
        mi = psutil.Process().memory_info()
        log(f"    peak RSS {getattr(mi, 'peak_wset', mi.rss) / 1e9:.2f} GB")
    R = pd.DataFrame(rows)
    C = pd.DataFrame(cat_rows)
    R.to_csv(f"{DENSE}/dense_eval.tsv", sep="\t", index=False)
    C.to_csv(f"{DENSE}/dense_eval_categories.tsv", sep="\t", index=False)
    pd.set_option("display.width", 200)
    for bname in ("blocking", "kept"):
        w = R[R.base == bname].pivot_table(index="dense", columns="country", values=["recall", "added", "found_misses"],
                                           aggfunc="first", sort=False)
        log(f"\n== base: {bname} ==\n{w.round(4).to_string()}")
    log(f"\n== blocking misses by category (dense = fwd<=10 or rev<=3) ==\n{C.round(3).to_string(index=False)}")
    # GO rule (updated): the union raises train blocking recall by >= 0.8 pt in India OR >= 0.5 pt in US at some
    # cut-off up to fwd<=10 / rev<=3 (candidate count controlled afterwards by the pruner)
    blk_only = R[(R.base == "blocking") & (R.dense == "-")].set_index("country").recall
    u = R[(R.base == "blocking") & (R.dense != "-")].pivot_table(index="dense", columns="country", values="recall", aggfunc="first")
    gain = (u - blk_only) * 100
    add = R[(R.base == "blocking") & (R.dense != "-")].pivot_table(index="dense", columns="country", values="added", aggfunc="first")
    log("\n== recall gain over blocking (pt) and added cands/S1 ==\n"
        + pd.concat({"gain_pt": gain, "added": add}, axis=1).round(3).to_string())
    best_in, best_us = gain["India"].max(), gain["US"].max()
    go = best_in >= 0.8 or best_us >= 0.5
    log(f"\nGO/NO-GO (gain >= 0.8 pt India OR >= 0.5 pt US, up to fwd<=10 / rev<=3): {'GO' if go else 'NO-GO'}; "
        f"best gain India {best_in:.2f} pt ({gain['India'].idxmax()}), US {best_us:.2f} pt ({gain['US'].idxmax()})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
