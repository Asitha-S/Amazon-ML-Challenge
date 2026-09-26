"""Cache validity and feature-group sidecars.

A cached pairs file (work/test_cands_<country>.parquet, work/train_pairs_<country>_<seed>.parquet) is valid
while the hash of the code that defines its candidate pairs is unchanged: blocking.py + normalize.py
(+ translit.py, which normalize.py uses). The hash is stored beside the file in <file>.meta.json.

Feature columns live in groups. A group's columns are stored in a sidecar parquet row-aligned with the
pairs file (same row order, same row groups), so NEW feature columns can be appended without rewriting
or recomputing existing ones:
    test : work/test_feats_<country>.parquet            (group "base" = features.FEATURE_NAMES)
           work/test_feats_<country>.<group>.parquet    (appended groups)
    train: base features are inside train_pairs_<country>_<seed>.parquet;
           work/train_pairs_<country>_<seed>.<group>.parquet (appended groups)
"""
import hashlib
import json
import os
import time

import pyarrow.parquet as pq

SRC = os.path.dirname(os.path.abspath(__file__))
HASHED = ("blocking.py", "normalize.py", "translit.py")


def code_hash(files=HASHED):
    h = hashlib.sha256()
    for f in files:
        with open(os.path.join(SRC, f), "rb") as fh:
            h.update(fh.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:16]


def meta_path(path):
    return path + ".meta.json"


def write_meta(path, **extra):
    meta = dict(hash=code_hash(), rows=pq.ParquetFile(path).metadata.num_rows, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                **extra)
    with open(meta_path(path), "w") as f:
        json.dump(meta, f, indent=1)
    return meta


def read_meta(path):
    try:
        with open(meta_path(path)) as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def valid(path, rows=None):
    """True if path exists, its meta hash equals the current code hash, and (optionally) the row count matches."""
    m = read_meta(path)
    if not (m and os.path.exists(path) and m.get("hash") == code_hash()):
        return False
    return rows is None or m.get("rows") == rows


def group_valid(path, rows, version):
    """A feature-group sidecar is usable if valid() and written by the same group version (legacy files: 1)."""
    m = read_meta(path)
    return valid(path, rows=rows) and (m or {}).get("version", 1) == version


def group_path(pairs_path, group, split):
    """Sidecar parquet of a feature group for a cached pairs file."""
    stem = pairs_path[:-len(".parquet")]
    if split == "test":
        stem = stem.replace("test_cands_", "test_feats_")
        return stem + ".parquet" if group == "base" else f"{stem}.{group}.parquet"
    return pairs_path if group == "base" else f"{stem}.{group}.parquet"
