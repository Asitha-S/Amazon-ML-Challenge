"""Merge two submission folders: India / US rows from A, France rows from B, for both candidate_pairs.tsv and
matching_results.tsv (row order of A). Usage: python merge_france.py A B OUT   (folder names under work/)"""
import os
import sys

from blocking import load_country
from paths import WORK_DIR


def main():
    a, b, out = sys.argv[1:4]
    fr = set(load_country("test", "France", ["entity_id"])[0]["entity_id"].to_numpy())
    os.makedirs(f"{WORK_DIR}/{out}", exist_ok=True)
    for name in ("candidate_pairs.tsv", "matching_results.tsv"):
        rows = {}
        with open(f"{WORK_DIR}/{b}/{name}", encoding="utf-8", newline="") as f:
            next(f)
            for line in f:
                k = line.split("\t", 1)[0]
                if k in fr:
                    rows[k] = line
        with open(f"{WORK_DIR}/{a}/{name}", encoding="utf-8", newline="") as fi, \
                open(f"{WORK_DIR}/{out}/{name}", "w", encoding="utf-8", newline="") as fo:
            fo.write(fi.readline())
            for line in fi:
                k = line.split("\t", 1)[0]
                fo.write(rows[k] if k in fr else line)
    print(f"{out}: India/US rows from {a}, France rows from {b}")


if __name__ == "__main__":
    if {"-h", "--help"} & set(sys.argv[1:]) or len(sys.argv) < 4:
        print(__doc__)
        sys.exit(0)
    sys.stdout.reconfigure(encoding="utf-8")
    main()
