"""Unsupervised appended-word vocabulary report (no labels). Usage: python appended_vocab.py

Uses features.prep_vocab exactly as group B does: candidates = name_full tokens with
(df23/n23) / (df1/n1 + EPS) >= APPENDED_R and df23 >= 100, then the v3 exclusion filter (digits, learned pseudo-words
and endings, learned distractor tokens, honorifics, length <= 2, French / legal-suffix-like forms, alias keywords).
Reports per split and country: candidate / kept sizes, the top 40 kept words by ratio, exclusion reasons, and
whether the expected words survive."""
import sys
from collections import Counter

from append_features import _columns
from blocking import load_country
from features import APPENDED_R, prep_vocab

FIELDS = ["name_core", "name_full", "business_name", "name_alias_flag"]
EXPECT = {"India": {"center", "services", "service", "partners"},
          "US": {"center", "services", "service", "partners"},
          "France": {"holding", "participations", "groupe", "developpement", "international", "distribution",
                     "associes", "france", "fils"}}


def main():
    for split, country in (("train", "India"), ("train", "US"), ("test", "France")):
        s1, s23 = load_country(split, country, FIELDS)
        ctx = prep_vocab(_columns(s1, FIELDS), _columns(s23, FIELDS), log=lambda m: None)
        del s1, s23
        kept, ratio, dropped = ctx["appended"], ctx["appended_ratio"], ctx["appended_dropped"]
        exp = EXPECT[country]
        print(f"\n[{split} {country}] R={APPENDED_R}: {len(kept) + len(dropped)} candidates -> {len(kept)} kept; "
              f"excluded by reason {dict(Counter(dropped.values()).most_common())}")
        print(f"  expected survive: {len(exp & kept)}/{len(exp)}"
              + ("" if exp <= kept else f"; NOT kept: {', '.join(f'{w} ({dropped.get(w, "not a candidate")})' for w in sorted(exp - kept))}"))
        top = sorted(kept, key=ratio.get, reverse=True)[:40]
        print("  top 40 kept: " + ", ".join(f"{w} {ratio[w]:.1f}" for w in top))
        print(f"  all kept: {sorted(kept)}")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
