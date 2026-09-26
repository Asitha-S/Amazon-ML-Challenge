"""Recoverable-links diagnostic on the cached training pairs + the v2 OOF predictions (work/oof_final.parquet).
No pipeline changes. Usage: python recover_diag.py [countries=India,US]

For every true link of the sampled S1 that v2 does NOT predict:
  category a1 = not in the blocking candidates; a2 = blocked but removed by the pruner; b = kept but rejected.
For missed link m of S1 s with P(s) = v2's correctly predicted links of s: max similarity between m and P(s)
(name_core exact, name token_set_ratio, addr_full exact, address containment, hnum_digits equal).
Rule "recoverable": exact name_core match OR (address containment >= 0.8 AND hnum equal) with some r in P(s).
Precision cost: for every r in P(s), its top-10 full-text TF-IDF neighbours among the country's S2/S3 (the blocking
vectorizer, S2/S3 vs S2/S3); neighbours satisfying the rule with r that are not true links of s (and not predicted
for any sampled S1) are false links. Neighbours satisfying the rule that ARE missed links of s are "reachable".
Macro-F0.5 over all sampled S1: v2, upper bound (+ reachable recoverable, no false links), realistic (+ reachable
recoverable + false links), and the rule-only ceiling (+ every recoverable link, however it would be found)."""
import sys
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
from rapidfuzz import fuzz
from sparse_dot_topn import sp_matmul_topn

from blocking import BLOCKER_COLS, add_phonetic, load_country, tfidf
from features import _Tokens, _cp
from metric import macro_f05_counts, parse_gt
from model import decode
from paths import WORK_DIR, DATA_DIR

TEXT = ["entity_id", "name_core", "addr_full", "addr_hnum_digits"]
K_NEIGH = 10


def log(m):
    print(m, flush=True)


def pair_sims(t23, i, j):
    """Similarities between S2/S3 rows i and j (aligned arrays) -> dict of arrays."""
    ai, aj = pa.array(i), pa.array(j)
    na, nb = t23["name_core"].take(ai), t23["name_core"].take(aj)
    aa, ab = t23["addr_full"].take(ai), t23["addr_full"].take(aj)
    ha, hb = t23["addr_hnum_digits"].take(ai), t23["addr_hnum_digits"].take(aj)
    nz = lambda x: np.asarray(pc.greater(pc.utf8_length(x), 0), dtype=bool)
    T = _Tokens({"a": aa, "b": ab}, len(i))
    ka, kb = T.keys("a"), T.keys("b")
    sa, sb, it = T.size(ka), T.size(kb), T.inter(ka, kb)
    out = dict(name_exact=np.asarray(pc.equal(na, nb), dtype=bool) & nz(na),
               addr_exact=np.asarray(pc.equal(aa, ab), dtype=bool) & nz(aa),
               addr_cont=np.where((sa > 0) & (sb > 0), it / np.maximum(np.minimum(sa, sb), 1), 0.0),
               hn_eq=np.asarray(pc.equal(ha, hb), dtype=bool) & nz(ha))
    out["rule"] = out["name_exact"] | ((out["addr_cont"] >= 0.8) & out["hn_eq"])
    return out


def run_country(country, oof, gt):
    t0 = time.time()
    s1, s23 = load_country("train", country, list(dict.fromkeys(["entity_id"] + BLOCKER_COLS)))
    pos23 = pd.Index(s23["entity_id"].to_numpy())
    st = pd.read_parquet(f"{WORK_DIR}/train_pairs_{country}_0_s1.parquet")
    sel = st["s1_idx"].values
    ids1 = s1["entity_id"].to_numpy()
    ti = np.repeat(sel, [len(gt[e]) for e in ids1[sel]]).astype(np.int64)
    tc = pos23.get_indexer([m for e in ids1[sel] for m in gt[e]]).astype(np.int64)
    n23 = len(s23)
    truth = pd.DataFrame({"s1_idx": ti, "c_idx": tc, "key": ti * n23 + tc})
    # candidate sets
    bp = pd.read_parquet(f"{WORK_DIR}/train_pairs_{country}_0.parquet", columns=["s1_idx", "c_idx"])
    block_keys = bp["s1_idx"].values.astype(np.int64) * n23 + bp["c_idx"].values
    o = oof[oof["country"] == country].reset_index(drop=True)
    kept_keys = o["s1_idx"].values.astype(np.int64) * n23 + o["c_idx"].values
    selm = decode(o, "p")  # one S1 per candidate + expected-F0.5, as in train.py evaluation
    pred_keys = kept_keys[selm]
    truth["pred"] = np.isin(truth["key"].values, pred_keys)
    truth["blocked"] = np.isin(truth["key"].values, block_keys)
    truth["kept"] = np.isin(truth["key"].values, kept_keys)
    truth["cat"] = np.where(truth.pred, "hit", np.where(~truth.blocked, "a1 not blocked",
                                                        np.where(~truth.kept, "a2 pruned", "b rejected")))
    # text for similarities and the neighbour search
    add_phonetic(s1)
    add_phonetic(s23)
    t23 = {k: pa.array(s23[k].to_numpy(), pa.large_string()) for k in TEXT[1:]}
    P = truth[truth.pred][["s1_idx", "c_idx"]].rename(columns={"c_idx": "r"})
    miss = truth[~truth.pred].copy()
    # b. missed link vs P(s)
    M = miss[["s1_idx", "c_idx", "key"]].merge(P, on="s1_idx")
    S = pair_sims(t23, M["c_idx"].values, M["r"].values)
    M["tsr"] = _cp(fuzz.token_set_ratio, t23["name_core"].take(pa.array(M["c_idx"].values)).to_pylist(),
                   t23["name_core"].take(pa.array(M["r"].values)).to_pylist()) / 100
    for k, v in S.items():
        M[k] = v
    agg = M.groupby("key").agg(name_exact=("name_exact", "max"), tsr=("tsr", "max"), addr_exact=("addr_exact", "max"),
                               addr_cont=("addr_cont", "max"), hn_eq=("hn_eq", "max"), rule=("rule", "max"))
    miss = miss.merge(agg, left_on="key", right_index=True, how="left")
    miss["has_P"] = miss["s1_idx"].isin(P["s1_idx"].values)
    miss["recoverable"] = miss["rule"].fillna(False).astype(bool)
    # c. precision cost: top-10 S2/S3 neighbours of every r in P(s)
    X1, X23, _ = tfidf(s1.iloc[:1], s23, "full")
    del X1
    q = np.unique(P["r"].values)
    X23T = X23.T.tocsr()
    nbr = []
    for a in range(0, len(q), 100_000):
        qq = q[a:a + 100_000]
        C = sp_matmul_topn(X23[qq], X23T, top_n=K_NEIGH + 1, threshold=0.05, sort=True, n_threads=-1)
        cnt = np.diff(C.indptr)
        nbr.append(pd.DataFrame({"r": np.repeat(qq, cnt), "n": C.indices.astype(np.int64)}))
    del X23, X23T
    N = pd.concat(nbr, ignore_index=True)
    N = N[N["r"].values != N["n"].values]
    N = N.groupby("r").head(K_NEIGH)
    E = P.merge(N, on="r")  # (s, r, n)
    E["key"] = E["s1_idx"].values.astype(np.int64) * n23 + E["n"].values
    all_pred_c = set(o["c_idx"].values[selm].tolist())
    in_P = np.isin(E["key"].values, truth[truth.pred]["key"].values)
    E = E[~in_P]
    S = pair_sims(t23, E["n"].values, E["r"].values)
    E = E[S["rule"]].drop_duplicates("key")
    is_true = np.isin(E["key"].values, truth["key"].values)
    reach = set(E["key"].values[is_true].tolist())
    false = E[~is_true & ~E["n"].isin(all_pred_c).values]
    miss["reachable"] = miss["key"].isin(reach) & miss["recoverable"]
    # d. macro-F0.5 variants over all sampled S1
    idx = pd.Index(sel)
    n_s1 = len(sel)
    nt = st["n_truth"].values
    k = np.bincount(idx.get_indexer(o["s1_idx"].values[selm]), minlength=n_s1)
    tp = np.bincount(idx.get_indexer(truth[truth.pred]["s1_idx"].values), minlength=n_s1)
    add_r = np.bincount(idx.get_indexer(miss[miss.reachable]["s1_idx"].values), minlength=n_s1)
    add_all = np.bincount(idx.get_indexer(miss[miss.recoverable]["s1_idx"].values), minlength=n_s1)
    add_f = np.bincount(idx.get_indexer(false["s1_idx"].values), minlength=n_s1)
    F = dict(v2=macro_f05_counts(k, tp, nt), upper=macro_f05_counts(k + add_r, tp + add_r, nt),
             realistic=macro_f05_counts(k + add_r + add_f, tp + add_r, nt),
             ceiling=macro_f05_counts(k + add_all, tp + add_all, nt))
    log(f"\n## {country}: {n_s1} sampled S1, {len(truth)} true links, v2 predicts {int(truth.pred.sum())} "
        f"({truth.pred.mean():.2%}); missed {len(miss)} ({time.time() - t0:.0f}s)")
    log("| category | missed links | share of missed | S1 has P(s) | recoverable (rule) | reachable via top-10 | "
        "max tsr (median) | addr cont >= 0.8 | hnum eq |")
    log("|---|---|---|---|---|---|---|---|---|")
    for cat, g in miss.groupby("cat"):
        log(f"| {cat} | {len(g)} | {len(g) / len(miss):.1%} | {g.has_P.mean():.1%} | {g.recoverable.mean():.1%} | "
            f"{g.reachable.mean():.1%} | {g.tsr.median():.2f} | {(g.addr_cont >= 0.8).mean():.1%} | {g.hn_eq.fillna(False).astype(bool).mean():.1%} |")
    log(f"| all missed | {len(miss)} | 100% | {miss.has_P.mean():.1%} | {miss.recoverable.mean():.1%} | "
        f"{miss.reachable.mean():.1%} | {miss.tsr.median():.2f} | {(miss.addr_cont >= 0.8).mean():.1%} | "
        f"{miss.hn_eq.fillna(False).astype(bool).mean():.1%} |")
    log(f"rule parts among recoverable: exact name {miss[miss.recoverable].name_exact.mean():.1%}, "
        f"addr>=0.8 & hnum {((miss.addr_cont >= 0.8) & miss.hn_eq.fillna(False).astype(bool))[miss.recoverable].mean():.1%}")
    log(f"precision cost: {len(E)} rule-passing neighbour links outside P(s): {len(reach)} true (reachable missed), "
        f"{len(false)} false (not true links, not predicted elsewhere)")
    log(f"macro-F0.5: v2 {F['v2']:.4f} | upper bound (+{int(add_r.sum())} reachable, 0 false) {F['upper']:.4f} "
        f"(+{F['upper'] - F['v2']:.4f}) | realistic (+{int(add_r.sum())} true, +{int(add_f.sum())} false) "
        f"{F['realistic']:.4f} ({F['realistic'] - F['v2']:+.4f}) | rule-only ceiling (+{int(add_all.sum())} "
        f"recoverable however found) {F['ceiling']:.4f}")
    return F, n_s1


def main():
    countries = sys.argv[1].split(",") if len(sys.argv) > 1 else ["India", "US"]
    oof = pd.read_parquet(f"{WORK_DIR}/oof_final.parquet")
    gt = parse_gt(pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False))
    res = {c: run_country(c, oof, gt) for c in countries}
    w = np.array([n for _, n in res.values()], dtype=float)
    for key in ("v2", "upper", "realistic", "ceiling"):
        log(f"ALL {key}: {np.dot([f[key] for f, _ in res.values()], w) / w.sum():.4f}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
