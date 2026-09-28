"""Build the final submission zip in the required layout from ONE submission folder, and check that the candidate
file and the model files come from the same run.

Usage (from student_resource/):
    python code/business_entity_resolution/packaging/make_zip.py --sub work/submission_v9_fr --models work/models_v9.pkl
        --scored-tag v9 --team <team_name> [--base-sub work/submission_v9] [--out work/<team>_submission.zip]
        [--extra-models work/models_v11pl.pkl]

Layout written:
    <team>_submission.zip
    |-- output/matching_results.tsv, output/candidate_pairs.tsv      (from --sub)
    |-- code/business_entity_resolution/
    |     |-- src/ (all .py of src/ and tests/, kaggle_ce/ -> src/kaggle_ce/, analysis/ -> src/analysis/,
    |     |         the final models + MANIFEST.json -> src/models/)
    |     |-- README.md, requirements.txt   (from packaging/)
    `-- Documentation_template.md                                   (from packaging/)

Checks (the zip is not written if one fails):
  1. both TSVs exist, same S1 rows, every matched id is also a candidate of that S1 (subset);
  2. same run: the candidate pairs are exactly the pairs scored by the rescore that used --models, i.e. the rows of
     work/test_scored_<country>_<scored-tag>.parquet (saved right after that rescore), per country and in total;
  3. France-rule variants (--base-sub): candidate_pairs.tsv is byte-identical to the base submission's;
  4. the models file loads and records the pruning setting / groups printed in MANIFEST.json.
"""
import argparse
import glob
import hashlib
import json
import os
import pickle
import sys
import zipfile

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CODE = os.path.dirname(HERE)                      # code/business_entity_resolution
ROOT = os.path.dirname(os.path.dirname(CODE))     # student_resource
sys.path.insert(0, os.path.join(CODE, "src"))


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def tsv_keys(path):
    """Streams a submission TSV -> (set of S1 ids, sorted int64 pair keys (S1 num << 32 | candidate num), n pairs)."""
    from features import _id_num
    s1s, keys, buf1, buf2 = set(), [], [], []

    def flush():
        if buf1:
            keys.append((_id_num(buf1) << 32) | _id_num(buf2))
            buf1.clear()
            buf2.clear()
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            a, _, b = line.rstrip("\n").partition("\t")
            s1s.add(a)
            for x in b.split(","):
                if x:
                    buf1.append(a)
                    buf2.append(x)
            if len(buf1) >= 2_000_000:
                flush()
    flush()
    k = np.sort(np.concatenate(keys)) if keys else np.zeros(0, np.int64)
    return s1s, k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sub", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--scored-tag", required=True)
    ap.add_argument("--team", required=True)
    ap.add_argument("--base-sub", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--extra-models", default="", help="comma list of further model files the submission depends on")
    a = ap.parse_args()
    sub = os.path.join(ROOT, a.sub) if not os.path.isabs(a.sub) else a.sub
    models = os.path.join(ROOT, a.models) if not os.path.isabs(a.models) else a.models
    work = os.path.join(ROOT, "work")
    out = a.out or os.path.join(work, f"{a.team}_submission.zip")
    mr, cp = os.path.join(sub, "matching_results.tsv"), os.path.join(sub, "candidate_pairs.tsv")
    fail = []
    # 1. files, S1 rows, subset (streamed; int64 pair keys)
    m_s1, mk = tsv_keys(mr)
    c_s1, ck = tsv_keys(cp)
    if m_s1 != c_s1:
        fail.append(f"matching and candidate files list different S1 ({len(m_s1)} vs {len(c_s1)})")
    pos = np.minimum(np.searchsorted(ck, mk), max(len(ck) - 1, 0))
    viol = int((ck[pos] != mk).sum()) if len(ck) else len(mk)
    if viol:
        fail.append(f"{viol} matched ids are not candidates")
    if len(np.unique(ck)) != len(ck):
        fail.append("duplicate candidate pairs")
    print(f"[1] {len(m_s1)} S1 rows, {len(mk)} matches, {len(ck)} candidates, subset violations {viol}")
    # 2. same run: candidates == scored pairs of the rescore with these models
    from features import _id_num
    from blocking import load_country
    scored = sorted(glob.glob(os.path.join(work, f"test_scored_*_{a.scored_tag}.parquet")))
    if not scored:
        fail.append(f"no work/test_scored_<country>_{a.scored_tag}.parquet (back them up right after the rescore)")
    sk = []
    for f in scored:
        country = os.path.basename(f)[len("test_scored_"):-len(f"_{a.scored_tag}.parquet")]
        t = pd.read_parquet(f, columns=["s1_idx", "c_idx"])
        s1, s23 = load_country("test", country, ["entity_id"])
        n1, n23 = _id_num(list(s1.entity_id.to_numpy())), _id_num(list(s23.entity_id.to_numpy()))
        sk.append((n1[t.s1_idx.values] << 32) | n23[t.c_idx.values])
        print(f"[2] {country}: {len(t)} scored pairs")
        del s1, s23, t
    if scored:
        sk = np.sort(np.concatenate(sk))
        same = len(sk) == len(ck) and bool(np.array_equal(sk, ck))
        print(f"[2] scored pairs {len(sk)} vs candidate pairs {len(ck)}: {'same set' if same else 'DIFFERENT'}")
        if not same:
            fail.append(f"candidate pairs differ from the pairs scored with {os.path.basename(models)}")
    # 3. France-rule variant keeps the base candidates
    if a.base_sub:
        base_cp = os.path.join(ROOT, a.base_sub, "candidate_pairs.tsv")
        same = sha(base_cp) == sha(cp)
        print(f"[3] candidate_pairs.tsv identical to {a.base_sub}: {same}")
        if not same:
            fail.append("candidate_pairs.tsv differs from the base submission's")
    # 4. models
    with open(models, "rb") as f:
        M = pickle.load(f)
    manifest = dict(models=os.path.basename(models), sha256=sha(models), prune=M.get("prune"), groups=M.get("groups"),
                    group_versions=M.get("group_versions"), sib=M.get("sib"), ce2=M.get("ce2"),
                    prune_feats=M.get("prune_feats"), cands_suffix=M.get("cands_suffix", ""), cv=M.get("cv"),
                    submission=a.sub, candidate_sha256=sha(cp), matching_sha256=sha(mr))
    extra = [os.path.join(ROOT, x) if not os.path.isabs(x) else x for x in a.extra_models.split(",") if x]
    manifest["extra_models"] = []
    for x in extra:
        with open(x, "rb") as f:
            X = pickle.load(f)
        manifest["extra_models"].append(dict(models=os.path.basename(x), sha256=sha(x), prune=X.get("prune"),
                                             groups=X.get("groups"), group_versions=X.get("group_versions"),
                                             sib=X.get("sib"), cv=X.get("cv")))
        print(f"[4] extra models {os.path.basename(x)}: prune {X.get('prune')}, groups {X.get('groups')}")
    print(f"[4] models: prune {manifest['prune']}, groups {manifest['groups']}, sib {manifest['sib']}")
    if fail:
        print("NOT WRITTEN:\n  " + "\n  ".join(fail))
        sys.exit(1)
    # write the zip (exact challenge layout; explicit directory entries for every folder)
    base = "code/business_entity_resolution"
    files = [(mr, "output/matching_results.tsv"), (cp, "output/candidate_pairs.tsv")]
    for sub_dir, dst in (("src", "src"), ("kaggle_ce", "src/kaggle_ce"), ("analysis", "src/analysis")):
        for p in sorted(glob.glob(os.path.join(CODE, sub_dir, "**", "*.py"), recursive=True)):
            if "__pycache__" not in p:
                files.append((p, f"{base}/{dst}/{os.path.relpath(p, os.path.join(CODE, sub_dir)).replace(os.sep, '/')}"))
    for x in [models] + extra:  # the final models live with the code: src/models/
        files.append((x, f"{base}/src/models/{os.path.basename(x)}"))
    files += [(os.path.join(HERE, "README.md"), f"{base}/README.md"),
              (os.path.join(HERE, "requirements.txt"), f"{base}/requirements.txt"),
              (os.path.join(HERE, "Documentation_template.md"), "Documentation_template.md")]
    dirs = sorted({"/".join(d.split("/")[:i]) + "/" for _, d in files for i in range(1, d.count("/") + 1)})
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for d in dirs:
            z.writestr(zipfile.ZipInfo(d), "")
        for src_path, dst in files:
            z.write(src_path, dst)
        z.writestr(f"{base}/src/models/MANIFEST.json", json.dumps(manifest, indent=1, default=str))
    print(f"wrote {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
