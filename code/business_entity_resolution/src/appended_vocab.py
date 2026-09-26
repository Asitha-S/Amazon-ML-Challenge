"""Unsupervised appended-word vocabulary (no labels): name_full tokens that are much more frequent in S2/S3 names
than in S1 names of the same split and country. Usage: python appended_vocab.py [R]

rate23 = df23 / n23, rate1 = df1 / n1 (document frequencies over records); candidate if rate23 / (rate1 + EPS) >= R,
df23 >= MIN_DF23, not purely digits. Reports, per split/country, the ratio of the known India/US appended words,
the list at R, precision against the known set, and the top-30 by ratio."""
import sys

import numpy as np

from append_features import _columns
from blocking import load_country
from features import _doc_freq, APPENDED_EPS, APPENDED_MIN_DF23, APPENDED_R, appended_words

KNOWN_INUS = {"center", "services", "service", "partners"}
EXPECT_FR = {"developpement", "groupe", "holding", "international", "participations", "distribution", "france",
             "associes", "fils"}


def main():
    R = float(sys.argv[1]) if len(sys.argv) > 1 else APPENDED_R
    for split, country in (("train", "India"), ("train", "US"), ("test", "France"), ("test", "India"), ("test", "US")):
        s1, s23 = load_country(split, country, ["name_full"])
        t1, t23 = _columns(s1, ["name_full"]), _columns(s23, ["name_full"])
        n1, n23 = len(s1), len(s23)
        del s1, s23
        df1, df23 = _doc_freq(t1["name_full"]), _doc_freq(t23["name_full"])
        ratio = {w: (c / n23) / (df1.get(w, 0) / n1 + APPENDED_EPS) for w, c in df23.items()
                 if c >= APPENDED_MIN_DF23 and not w.isdigit()}
        words = appended_words(t1["name_full"], t23["name_full"], R)
        top = sorted(ratio, key=ratio.get, reverse=True)[:30]
        known = KNOWN_INUS if country != "France" else EXPECT_FR
        print(f"\n[{split} {country}] n1={n1} n23={n23}; list at R={R}: {len(words)} words")
        print("  known words ratio: " + ", ".join(f"{w} {ratio.get(w, float('nan')):.1f}" for w in sorted(known)))
        print(f"  known recovered {len(known & words)}/{len(known)}; precision vs known set "
              f"{len(known & words) / max(1, len(words)):.2f}; missing {sorted(known - words)}")
        print("  top-30 by ratio: " + ", ".join(f"{w} {ratio[w]:.1f}" for w in top))
        print(f"  list: {sorted(words)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
