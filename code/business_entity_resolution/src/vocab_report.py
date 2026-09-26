"""Report the unlabeled vocabularies of features.prep_vocab. Usage: python vocab_report.py
train India / US: which of the EDA's known distractor-only tokens (work/noise_operators.md, derived WITH labels)
the label-free rule (S2/S3 document frequency >= 100, S1 frequency 0) recovers, and what else it flags;
test France: the tokens it finds (no labels exist there)."""
import re

from append_features import _columns
from blocking import load_country
from features import prep_vocab
from paths import WORK_DIR

FIELDS = ["name_core", "business_name", "name_alias_flag"]


def known_lists():
    txt = open(f"{WORK_DIR}/noise_operators.md", encoding="utf-8").read()
    sec = txt[txt.index("## Distractor-only vocabulary (train)"):]
    out = {}
    for c in ("US", "India"):
        part = sec[sec.index(f"### {c}"):]
        part = part[:part.index("###", 5)] if "###" in part[5:] else part
        out[c] = set(re.findall(r"^\| ([a-z0-9]+) \| \d+ \|", part, flags=re.M))
    return out


def main():
    known = known_lists()
    for split, country in (("train", "India"), ("train", "US"), ("test", "France")):
        s1, s23 = load_country(split, country, FIELDS)
        v = prep_vocab(_columns(s1, FIELDS), _columns(s23, FIELDS), log=lambda m: None)
        d = v["distract"]
        del s1, s23
        if split == "train":
            k = known[country]
            print(f"[{split} {country}] flagged {len(d)} tokens; known list {len(k)}: recovered {len(k & d)} "
                  f"({len(k & d) / max(1, len(k)):.0%}); missed {sorted(k - d)}; extra {len(d - k)} e.g. {sorted(d - k)[:25]}")
        else:
            print(f"[{split} {country}] flagged {len(d)} tokens: {sorted(d)}")
        print(f"    pseudo-words from aliases: {len(v['pw_words'])}, learned endings: {len(v['endings'])}")


if __name__ == "__main__":
    main()
