"""Moonshot: blend a France-adapted cross-encoder (kernel amazon-ml-ce-fr, self-trained on France pseudo-labels) into
the France decoding only. Usage: python moon.py BASE [--out sub_moon_fr]
p_blend = sigmoid((logit(p_model) + logit(ce_fr)) / 2) for France pairs (p_model = work/test_scored_France_<BASE>.parquet;
pairs without a ce_fr score keep p_model) -> work/test_scored_France_<BASE>moon.parquet; then the France rules
(fr_sib --clean, fr_acro; shift 0) on submission_<BASE> (India / US rows and the candidate file copied byte for byte),
per-source caps, validate --check-ids, check_subset."""
import os
import subprocess
import sys

import numpy as np
import pandas as pd

from blocking import load_country
from features import _pair_key
from paths import WORK_DIR

ROOT = os.path.dirname(WORK_DIR)


def logit(p):
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def main():
    base = sys.argv[1]
    out = sys.argv[sys.argv.index("--out") + 1] if "--out" in sys.argv else "sub_moon_fr"
    tag = f"{base}moon"
    sc = pd.read_parquet(f"{WORK_DIR}/test_scored_France_{base}.parquet")
    ids1, ids23 = (x.entity_id.to_numpy() for x in load_country("test", "France", ["entity_id"]))
    key = _pair_key(list(ids1[sc.s1_idx.values]), list(ids23[sc.c_idx.values]))
    ce = pd.read_parquet(f"{WORK_DIR}/kaggle_ce/out/ce_fr_test.parquet", columns=["s1_id", "cand_id", "score"])
    ck = _pair_key(ce.s1_id.tolist(), ce.cand_id.tolist())
    o = np.argsort(ck)
    ck, cs = ck[o], ce.score.values[o]
    pos = np.minimum(np.searchsorted(ck, key), len(ck) - 1)
    hit = ck[pos] == key
    p = sc.p.values.astype(np.float64)
    blend = np.where(hit, 1 / (1 + np.exp(-(logit(p) + logit(np.where(hit, cs[pos], 0.5))) / 2)), p)
    print(f"France pairs {len(sc)}: {int(hit.sum())} with a ce_fr score; mean p {p.mean():.4f} -> blend {blend.mean():.4f}; "
          f"corr(p, ce_fr) {np.corrcoef(p[hit], cs[pos][hit])[0, 1]:.3f}")
    sc = sc.assign(p=blend.astype(np.float32))
    sc.to_parquet(f"{WORK_DIR}/test_scored_France_{tag}.parquet", index=False)
    env = dict(os.environ, DEC_CANDS_SUFFIX=os.environ.get("DEC_CANDS_SUFFIX", "_d"))
    src = os.path.dirname(os.path.abspath(__file__))
    run = lambda args, cwd=src: subprocess.run([sys.executable] + args, cwd=cwd, env=env, check=True)
    run(["fr_sib.py", f"submission_{base}", "--clean", "--out", f"sub_fr_sib_{tag}", "--scored-tag", tag, "--fr-shift", "0"])
    run(["fr_acro.py", "--base", f"submission_{base}", "--sib-sub", f"sub_fr_sib_{tag}", "--out", f"{out}_nocaps",
         "--scored-tag", tag, "--fr-shift", "0"])
    run(["caps.py", f"{tag},{base}", f"{out}_nocaps", "--out", out])
    if not os.path.exists(f"{WORK_DIR}/{out}/matching_results.tsv"):  # no S1 over a cap: the uncapped file is final
        import shutil
        shutil.copytree(f"{WORK_DIR}/{out}_nocaps", f"{WORK_DIR}/{out}", dirs_exist_ok=True)
    run(["utils/validate_submission.py", "-m", f"work/{out}/matching_results.tsv", "-c", f"work/{out}/candidate_pairs.tsv",
         "--check-ids"], cwd=ROOT)
    run(["check_subset.py", f"{WORK_DIR}/submission_{base}_fr", f"{WORK_DIR}/{out}"])


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]) or len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
