"""Two-model ensemble of calibrated probabilities.
Usage: python ensemble.py TAG_A TAG_B [--apply --out submission_ens] [--cands-suffix _d]

OOF (always): work/oof_<tag>.parquet of both models (train.py --cv). Pairs are keyed by (s1, cand) (train.py ids,
offset per country, identical across sample files). p = mean of the two calibrated p where both models kept the pair,
otherwise the p of the model that kept it. Re-decoded exactly as train.py (one S1 per candidate, then expected-F0.5);
reports macro-F0.5 of A, B and the ensemble over all sampled S1 (oofeval.score).
--apply: the same on test with work/test_scored_<country>_<tag>.parquet (backups written right after each model's
rescore): union of both kept sets, mean p where shared -> work/<out>/candidate_pairs.tsv (= that union, ordered by p)
and matching_results.tsv; writes the ensemble scores to work/test_scored_<country>.parquet (so fr_sib / fr_acro use
them; DEC_CANDS_SUFFIX = --cands-suffix, default _d, whose cache must contain both kept sets), then France rules ->
work/<out>_fr, validate_submission --check-ids and check_subset.py."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from blocking import load_country
from model import assign_unique, decode_sets
from oofeval import s1_table, score
from paths import WORK_DIR

ROOT = os.path.dirname(WORK_DIR)


def combine(a, b, keys):
    """a, b: DataFrames with keys + p -> union with p_a, p_b, p (mean where both)."""
    m = a[keys + ["p"]].rename(columns={"p": "p_a"}).merge(b[keys + ["p"]].rename(columns={"p": "p_b"}), on=keys, how="outer")
    m["p"] = m[["p_a", "p_b"]].mean(axis=1)  # NaN-skipping mean: the single model's p where only one kept the pair
    return m


def oof(tag_a, tag_b):
    cols = ["s1", "cand", "label", "p"]
    A = pd.read_parquet(f"{WORK_DIR}/oof_{tag_a}.parquet", columns=cols)
    B = pd.read_parquet(f"{WORK_DIR}/oof_{tag_b}.parquet", columns=cols)
    lab = pd.concat([A[["s1", "cand", "label"]], B[["s1", "cand", "label"]]]).drop_duplicates(["s1", "cand"])
    m = combine(A, B, ["s1", "cand"]).merge(lab, on=["s1", "cand"], how="left")
    tab = s1_table()
    ra, rb, re_ = score(A, A.p.values, tab), score(B, B.p.values, tab), score(m, m.p.values, tab)
    both = int((m.p_a.notna() & m.p_b.notna()).sum())
    print(f"pairs: {tag_a} {len(A)}, {tag_b} {len(B)}, union {len(m)} (shared {both})")
    for c in ra:
        print(f"  {c:6s}: {tag_a} {ra[c]:.4f} | {tag_b} {rb[c]:.4f} | ensemble {re_[c]:.4f}")
    best = max(ra["ALL"], rb["ALL"])
    print(f"ensemble vs best single: {re_['ALL'] - best:+.4f} -> {'USE' if re_['ALL'] > best else 'do not use'}")
    return re_["ALL"] > best


def apply(tag_a, tag_b, out, sfx):
    os.makedirs(f"{WORK_DIR}/{out}", exist_ok=True)
    cand_lines, match_lines = [], []
    for c in ("France", "India", "US"):  # predict.py order (sorted countries), every S1 in cache order
        A = pd.read_parquet(f"{WORK_DIR}/test_scored_{c}_{tag_a}.parquet")
        B = pd.read_parquet(f"{WORK_DIR}/test_scored_{c}_{tag_b}.parquet")
        m = combine(A, B, ["s1_idx", "c_idx"])
        s1, cc, p = m.s1_idx.values, m.c_idx.values, m.p.values.astype(np.float64)
        keep = assign_unique(s1, cc, p)
        ui = np.flatnonzero(keep)
        sel = np.zeros(len(p), dtype=bool)
        sel[ui[decode_sets(s1[ui], p[ui])]] = True
        m[["s1_idx", "c_idx"]].assign(p=p.astype(np.float32)).to_parquet(f"{WORK_DIR}/test_scored_{c}.parquet", index=False)
        ids1, ids23 = (x.entity_id.to_numpy() for x in load_country("test", c, ["entity_id"]))
        order = np.lexsort((-p, s1))
        cand, match = {}, {}
        for i in order:
            cand.setdefault(s1[i], []).append(ids23[cc[i]])
            if sel[i]:
                match.setdefault(s1[i], []).append(ids23[cc[i]])
        for k in range(len(ids1)):
            cand_lines.append(f"{ids1[k]}\t{','.join(cand.get(k, []))}\n")
            match_lines.append(f"{ids1[k]}\t{','.join(match.get(k, []))}\n")
        n = len(ids1)
        print(f"[{c}] union {len(m)} pairs ({len(m) / n:.2f}/S1), shared {int((m.p_a.notna() & m.p_b.notna()).sum())}; "
              f"matches/S1 {sel.sum() / n:.3f}, empty {(np.bincount(s1[sel], minlength=n) == 0).mean() * 100:.2f}%")
    for name, lines, head in (("candidate_pairs.tsv", cand_lines, "source1_entity_id\tcandidate_entity_ids\n"),
                              ("matching_results.tsv", match_lines, "source1_entity_id\tmatched_entity_ids\n")):
        with open(f"{WORK_DIR}/{out}/{name}", "w", encoding="utf-8", newline="\n") as f:
            f.write(head)
            f.writelines(lines)
    print(f"wrote work/{out}")
    env = dict(os.environ, DEC_CANDS_SUFFIX=sfx)
    src = os.path.dirname(os.path.abspath(__file__))
    run = lambda args, cwd=src: subprocess.run([sys.executable] + args, cwd=cwd, env=env, check=True)
    run(["fr_sib.py", out, "--clean", "--out", f"sub_fr_sib_{out}"])
    run(["fr_acro.py", "--base", out, "--sib-sub", f"sub_fr_sib_{out}", "--out", f"{out}_fr"])
    for d in (out, f"{out}_fr"):
        run(["utils/validate_submission.py", "-m", f"work/{d}/matching_results.tsv", "-c", f"work/{d}/candidate_pairs.tsv",
             "--check-ids"], cwd=ROOT)
    run(["check_subset.py", f"{WORK_DIR}/{out}", f"{WORK_DIR}/{out}_fr"])


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    tag_a, tag_b = args[0], args[1]
    use = oof(tag_a, tag_b)
    if "--apply" in sys.argv:
        out = opt("--out", "submission_ens")
        if not use:
            print("ensemble OOF does not beat the best single model: --apply anyway (for inspection only)")
        apply(tag_a, tag_b, out, opt("--cands-suffix", "_d"))


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]):  # usage only, no work
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
