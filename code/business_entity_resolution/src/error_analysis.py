"""Phase A error analysis on the v2 OOF predictions (work/oof_final.parquet) and the cached 100k-S1 train pairs.
Usage: python error_analysis.py [countries=India,US]

Stage of every MISSED true link: never blocked / pruned / rejected by the model (kept but not selected).
False positives: v2 OOF selections with label 0.
Each pair (S1 record vs S2/S3 record) gets multi-label EDA noise-operator detectors (work/noise_operators.md):
  empty address, truncated address, pseudo-word or alias name, name replaced, transliteration, typo, lookalike,
  suffix change, appended word, name token dropped, house-number change, reordered components; "none detected".
Writes work/error_analysis_<country>.tsv (every analysed pair with its stage and operators) and prints the
operator x stage table (counts and % of all true links; false positives as % of predictions) and the top-20
examples of the biggest missed cell."""
import sys
import time

import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein

from append_features import _columns
from blocking import load_country
from features import _is_pseudo, prep_vocab
from metric import parse_gt
from model import decode
from paths import WORK_DIR, DATA_DIR

COLS = ["entity_id", "business_name", "business_address", "name_core", "name_sfx", "addr_full", "addr_hnum_digits",
        "name_alias_flag"]
OPS = ["empty address", "truncated address", "pseudo-word or alias name", "name replaced", "transliteration", "typo",
       "lookalike", "suffix change", "appended word", "name token dropped", "house-number change",
       "reordered components"]
LOOK = str.maketrans({"0": "o", "1": "l", "5": "s", "6": "g", "8": "b"})


def log(m):
    print(m, flush=True)


def native(s):
    return any(ord(ch) > 0x24F and ch.isalpha() for ch in s)


def operators(a, b, ctx):
    """a, b: dicts of one S1 / one S2S3 record -> list of detected operators."""
    ops = []
    na, nb = a["name_core"].split(), b["name_core"].split()
    sa, sb = set(na), set(nb)
    aa, ab = a["addr_full"].split(), b["addr_full"].split()
    saa, sab = set(aa), set(ab)
    if not ab:
        ops.append("empty address")
    elif aa and len(sab & saa) >= 0.8 * len(sab) and len(ab) <= 0.7 * len(aa):
        ops.append("truncated address")
    pseudo = b["name_alias_flag"] == 1 or (nb and all(_is_pseudo(t, ctx) for t in nb))
    if pseudo:
        ops.append("pseudo-word or alias name")
    trans = native(b["business_name"])
    if trans:
        ops.append("transliteration")
    if nb and na and not (sa & sb) and not pseudo and not trans:
        ops.append("name replaced")
    extra_b, extra_a = sb - sa, sa - sb
    look = [t for t in extra_b if any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t)
            and any(Levenshtein.distance(t.translate(LOOK), u) <= 1 for u in extra_a)]
    if look:
        ops.append("lookalike")
    typo = [t for t in extra_b if len(t) >= 3 and t not in look and not any(ch.isdigit() for ch in t)
            and any(len(u) >= 3 and 0 < Levenshtein.distance(t, u) <= 2 for u in extra_a)]
    if typo:
        ops.append("typo")
    if a["name_sfx"] != b["name_sfx"]:
        ops.append("suffix change")
    matched_b = {t for t in extra_b if t in look or t in typo}
    if sa and sa <= sb | matched_b and len(extra_b - matched_b) > 0:
        ops.append("appended word")
    fixed_a = {u for u in extra_a if any(Levenshtein.distance(t.translate(LOOK), u) <= 2 for t in extra_b)}
    if sb and (extra_a - fixed_a) and not pseudo and (sa & sb):
        ops.append("name token dropped")
    ha, hb = a["addr_hnum_digits"], b["addr_hnum_digits"]
    if ha and hb and ha != hb:
        ops.append("house-number change")
    if (aa and ab and saa == sab and aa != ab) or (len(na) > 1 and sa == sb and na != nb):
        ops.append("reordered components")
    return ops or ["none detected"]


TAG = sys.argv[2] if len(sys.argv) > 2 else "final"


def run(country, oof, gt):
    t0 = time.time()
    s1, s23 = load_country("train", country, COLS)
    n23 = len(s23)
    pos23 = pd.Index(s23["entity_id"].to_numpy())
    st = pd.read_parquet(f"{WORK_DIR}/train_pairs_{country}_0_s1.parquet")
    sel = st["s1_idx"].values
    ids1 = s1["entity_id"].to_numpy()
    ti = np.repeat(sel, [len(gt[e]) for e in ids1[sel]]).astype(np.int64)
    tc = pos23.get_indexer([m for e in ids1[sel] for m in gt[e]]).astype(np.int64)
    truth = pd.DataFrame({"s1_idx": ti, "c_idx": tc, "key": ti * n23 + tc})
    bp = pd.read_parquet(f"{WORK_DIR}/train_pairs_{country}_0.parquet", columns=["s1_idx", "c_idx"])
    o = oof[oof.country == country].reset_index(drop=True)
    kept_keys = o["s1_idx"].values.astype(np.int64) * n23 + o["c_idx"].values
    selm = decode(o, "p")
    pred = kept_keys[selm]
    truth["stage"] = np.where(np.isin(truth.key, pred), "hit",
                              np.where(~np.isin(truth.key, bp["s1_idx"].values.astype(np.int64) * n23 + bp["c_idx"].values),
                                       "never blocked", np.where(~np.isin(truth.key, kept_keys), "pruned", "rejected")))
    fp = o[selm & (o["label"].values == 0)][["s1_idx", "c_idx"]].assign(stage="false positive")
    pairs = pd.concat([truth[truth.stage != "hit"][["s1_idx", "c_idx", "stage"]], fp], ignore_index=True)
    ctx = prep_vocab(_columns(s1, ["name_core", "business_name", "name_alias_flag"]),
                     _columns(s23, ["name_core", "business_name", "name_alias_flag"]), log=lambda m: None)
    A = s1.iloc[pairs.s1_idx.values].to_dict("records")
    B = s23.iloc[pairs.c_idx.values].to_dict("records")
    pairs["ops"] = ["|".join(operators(a, b, ctx)) for a, b in zip(A, B)]
    for side, R in (("s1", A), ("cand", B)):
        pairs[f"{side}_name"] = [r["business_name"] for r in R]
        pairs[f"{side}_address"] = [r["business_address"] for r in R]
    suffix = "" if TAG == "final" else f"_{TAG}"
    pairs.to_csv(f"{WORK_DIR}/error_analysis_{country}{suffix}.tsv", sep="\t", index=False)
    n_true, n_pred = len(truth), int(selm.sum())
    log(f"\n## {country}: {len(sel)} S1, {n_true} true links; predicted {n_pred}; missed "
        f"{int((truth.stage != 'hit').sum())} ({(truth.stage != 'hit').mean():.2%}); false positives {len(fp)} "
        f"({len(fp) / n_pred:.2%} of predictions) ({time.time() - t0:.0f}s)")
    stages = ["never blocked", "pruned", "rejected"]
    cnt = pairs.groupby("stage").size()
    log("| operator | " + " | ".join(f"{s} n (% of true links)" for s in stages) + " | all missed | false positives (% of FP) |")
    log("|---|" + "---|" * (len(stages) + 2))
    ex = pairs.assign(op=pairs.ops.str.split("|")).explode("op")
    tab = ex.groupby(["op", "stage"]).size().unstack(fill_value=0)
    for op in OPS + ["none detected"]:
        r = tab.loc[op] if op in tab.index else pd.Series(dtype=int)
        cells = [f"{int(r.get(s, 0))} ({r.get(s, 0) / n_true:.2%})" for s in stages]
        miss = sum(int(r.get(s, 0)) for s in stages)
        f = int(r.get("false positive", 0))
        log(f"| {op} | " + " | ".join(cells) + f" | {miss} ({miss / n_true:.2%}) | {f} ({f / max(1, len(fp)):.1%}) |")
    log("| **total pairs** | " + " | ".join(f"{int(cnt.get(s, 0))} ({cnt.get(s, 0) / n_true:.2%})" for s in stages)
        + f" | {int(sum(cnt.get(s, 0) for s in stages))} | {len(fp)} |")
    return pairs, tab, n_true


def main():
    countries = sys.argv[1].split(",") if len(sys.argv) > 1 else ["India", "US"]
    tag = sys.argv[2] if len(sys.argv) > 2 else "final"
    oof = pd.read_parquet(f"{WORK_DIR}/oof_{tag}.parquet")
    gt = parse_gt(pd.read_csv(f"{DATA_DIR}/train/train_ground_truth.tsv", sep="\t", dtype=str, keep_default_na=False))
    allp = []
    for c in countries:
        pairs, tab, n_true = run(c, oof, gt)
        allp.append(pairs.assign(country=c))
    P = pd.concat(allp, ignore_index=True)
    ex = P[P.stage != "false positive"].assign(op=lambda d: d.ops.str.split("|")).explode("op")
    top = ex.groupby(["op", "stage"]).size().sort_values(ascending=False)
    (op, stage), n = top.index[0], top.iloc[0]
    log(f"\n### biggest missed cell: {op} x {stage} ({n} pairs, India + US) -- 20 random examples")
    sub = ex[(ex.op == op) & (ex.stage == stage)].sample(20, random_state=0)
    for _, r in sub.iterrows():
        log(f"- [{r.country}] S1: {r.s1_name} || {r.s1_address}\n  cand: {r.cand_name} || {r.cand_address}   ({r.ops})")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
