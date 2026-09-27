"""France-only logit blend of two models (decoding only). Usage: python blend_fr.py TAG_A TAG_B OUT [--w W]   (W = weight of TAG_B, default 0.5)
Over TAG_A's kept France pairs (work/test_scored_France_<TAG_A>.parquet; candidate file = submission_<TAG_A>'s):
p = sigmoid((1 - W) * logit(p_A) + W * logit(p_B)), p_B from work/test_scored_France_<TAG_B>.parquet (pairs TAG_B did not keep use
p_A) -> work/test_scored_France_<OUT>.parquet; then France rules (fr_sib --clean, fr_acro; shift 0) on submission_<TAG_A>
(India / US rows and the candidate file copied byte for byte) -> work/<OUT>/, per-source caps -> work/<OUT>_caps/,
validate --check-ids and check_subset."""
import os
import shutil
import subprocess
import sys

import numpy as np
import pandas as pd

from paths import WORK_DIR

ROOT = os.path.dirname(WORK_DIR)


def logit(p):
    q = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1 - 1e-6)
    return np.log(q / (1 - q))


def main():
    a, b, out = sys.argv[1:4]
    w = float(sys.argv[sys.argv.index("--w") + 1]) if "--w" in sys.argv else 0.5
    A = pd.read_parquet(f"{WORK_DIR}/test_scored_France_{a}.parquet")
    B = pd.read_parquet(f"{WORK_DIR}/test_scored_France_{b}.parquet").rename(columns={"p": "pb"})
    m = A.merge(B, on=["s1_idx", "c_idx"], how="left")
    hit = m.pb.notna().values
    pb = np.where(hit, m.pb.values, m.p.values)
    m["p"] = (1 / (1 + np.exp(-((1 - w) * logit(m.p.values) + w * logit(pb))))).astype(np.float32)
    print(f"weight {b} {w:.2f}; France {a} pairs {len(A)}: {int(hit.sum())} also kept by {b}; corr {np.corrcoef(A.p.values[hit], pb[hit])[0, 1]:.4f}")
    m[["s1_idx", "c_idx", "p"]].to_parquet(f"{WORK_DIR}/test_scored_France_{out}.parquet", index=False)
    env = dict(os.environ, DEC_CANDS_SUFFIX=os.environ.get("DEC_CANDS_SUFFIX", "_d"))
    src = os.path.dirname(os.path.abspath(__file__))
    run = lambda args, cwd=src: subprocess.run([sys.executable] + args, cwd=cwd, env=env, check=True)
    run(["fr_sib.py", f"submission_{a}", "--clean", "--out", f"sub_fr_sib_{out}", "--scored-tag", out, "--fr-shift", "0"])
    run(["fr_acro.py", "--base", f"submission_{a}", "--sib-sub", f"sub_fr_sib_{out}", "--out", out, "--scored-tag", out,
         "--fr-shift", "0"])
    run(["caps.py", f"{out},{a}", out, "--out", f"{out}_caps"])
    if not os.path.exists(f"{WORK_DIR}/{out}_caps/matching_results.tsv"):
        shutil.copytree(f"{WORK_DIR}/{out}", f"{WORK_DIR}/{out}_caps", dirs_exist_ok=True)
    run(["utils/validate_submission.py", "-m", f"work/{out}_caps/matching_results.tsv", "-c",
         f"work/{out}_caps/candidate_pairs.tsv", "--check-ids"], cwd=ROOT)
    run(["check_subset.py", f"{WORK_DIR}/{out}_caps"])


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]) or len(sys.argv) < 4:
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
