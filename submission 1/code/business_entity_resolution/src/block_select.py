"""Choose blocker cut-offs from a saved block_eval pool (no re-blocking).
Usage: python block_select.py <country> <n_s1> [budget=50] [--fixed name=cut,...]

Greedy frontier: every blocker has nested cut-off steps (forward K, reverse / stname R, key
blockers on/off). Each round extends the one blocker whose next step adds the most recall per
added candidate/S1 (the estimator of block_eval.Pool: weight 1 for linked or forward-found pairs,
1/p otherwise). Prints the frontier and the configuration at each budget."""
import json
import sys

import numpy as np
import pandas as pd

from paths import WORK_DIR

STEPS = {
    "fwd_full": [5, 10, 15, 20, 30, 40, 50],
    "fwd_name": [3, 5, 10, 15, 20],
    "fwd_addr": [3, 5, 10, 15, 20],
    "rev_full": [1, 2, 3, 5, 8, 10],
    "rev_name": [1, 2, 3, 5, 8, 10],
    "rev_addr": [1, 2, 3, 5, 8, 10],
    "stname": [1, 2, 3, 5, 8, 10],
    "hnum": [1],
    "phcity": [1],
}


def load(country, n):
    df = pd.read_parquet(f"{WORK_DIR}/block_pool_{country}_{n}.parquet")
    with open(f"{WORK_DIR}/block_pool_{country}_{n}.json") as f:
        meta = json.load(f)
    return df, meta


class Sel:
    def __init__(self, df, meta):
        self.r = {b: df[f"r_{b}"].values for b in STEPS}
        self.label = df["label"].values
        self.base_w = np.where(df["linked"].values, 1.0, 1.0 / meta["p"])
        self.n, self.n_truth = meta["n"], meta["n_truth"]
        self.full_min = meta["full_min"]

    def mask(self, b, cut):
        r = self.r[b]
        return (r > 0) & (r <= cut)

    def stats(self, cuts):
        m = np.zeros(len(self.label), dtype=bool)
        f = np.zeros(len(self.label), dtype=bool)
        for b, c in cuts.items():
            if c:
                mb = self.mask(b, c)
                m |= mb
                if b.startswith("fwd_"):
                    f |= mb
        w = np.where(f, 1.0, self.base_w)
        return self.label[m].sum() / self.n_truth, w[m].sum() / self.n

    def minutes(self, cuts):
        return sum(self.full_min[b] for b, c in cuts.items() if c)


def fmt(cuts):
    return ", ".join(f"{b}={c}" for b, c in cuts.items() if c) or "-"


def greedy(S, start, budget, log=print):
    cuts = dict(start)
    rec, cand = S.stats(cuts)
    frontier = [(rec, cand, dict(cuts))]
    while True:
        best = None
        for b, steps in STEPS.items():
            cur = cuts.get(b, 0)
            nxt = [s for s in steps if s > cur]
            if not nxt:
                continue
            trial = dict(cuts, **{b: nxt[0]})
            r2, c2 = S.stats(trial)
            gain = (r2 - rec) / max(c2 - cand, 1e-3)
            if best is None or gain > best[0]:
                best = (gain, b, trial, r2, c2)
        if best is None or best[4] > budget * 1.6:
            break
        gain, b, cuts, r_new, c_new = best
        log(f"  + {b}={cuts[b]:<3d} recall {r_new:.4f} (+{r_new - rec:.4f})  cands/S1 {c_new:5.1f} (+{c_new - cand:4.1f})"
            f"  gain/5 cands {gain * 5:.3%}")
        rec, cand = r_new, c_new
        frontier.append((rec, cand, dict(cuts)))
    return frontier


class Joint:
    """Several countries' pools under one configuration: mean recall, mean cands/S1."""

    def __init__(self, sels):
        self.sels = sels
        self.full_min = {b: sum(S.full_min[b] for S in sels.values()) for b in STEPS}

    def per_country(self, cuts):
        return {c: S.stats(cuts) for c, S in self.sels.items()}

    def stats(self, cuts):
        v = list(self.per_country(cuts).values())
        return float(np.mean([r for r, _ in v])), float(np.mean([c for _, c in v]))

    def minutes(self, cuts):
        return sum(S.minutes(cuts) for S in self.sels.values())


def run(S, title, steps_filter, budget):
    saved = dict(STEPS)
    for b in list(STEPS):
        if not steps_filter(b):
            del STEPS[b]
    print(f"\n### greedy frontier, {title}")
    fr = greedy(S, {}, budget)
    STEPS.clear()
    STEPS.update(saved)
    joint = isinstance(S, Joint)
    head = " | ".join(f"{c} recall | {c} cands" for c in S.sels) if joint else "recall | cands/S1"
    print(f"| budget | {head} | blocker min | cut-offs |")
    print("|---|" + "---|" * (2 * len(S.sels) if joint else 2) + "---|---|")
    for b in (20, 30, 40, 50, 60, 80):
        ok = [x for x in fr if x[1] <= b]
        if not ok:
            continue
        rec, cand, cuts = ok[-1]
        if joint:
            pc = S.per_country(cuts)
            vals = " | ".join(f"{pc[c][0]:.4f} | {pc[c][1]:.1f}" for c in S.sels)
        else:
            vals = f"{rec:.4f} | {cand:.1f}"
        print(f"| {b} | {vals} | {S.minutes(cuts):.1f} | {fmt(cuts)} |")
    return fr


def marginal_table(sels, cuts, min_gain=0.003):
    """Links found only by each blocker of the configuration and cands/S1 only it adds, per
    country; backward elimination on the mean over countries (drop while < min_gain per 5 cands)."""
    cuts = dict(cuts)
    rnd = 0
    while True:
        rnd += 1
        head = " | ".join(f"{c} only-links | {c} only-cands" for c in sels)
        tot = " ; ".join(f"{c} recall {S.stats(cuts)[0]:.4f} cands {S.stats(cuts)[1]:.1f}" for c, S in sels.items())
        print(f"\nround {rnd}: {fmt(cuts)} -> {tot}")
        print(f"| blocker | {head} | mean recall per 5 cands | keep? |")
        print("|---|" + "---|" * (2 * len(sels)) + "---|---|")
        gains = {}
        for b in [b for b, c in cuts.items() if c]:
            rest = dict(cuts, **{b: 0})
            vals, g = [], []
            for S in sels.values():
                r1, c1 = S.stats(cuts)
                r0, c0 = S.stats(rest)
                vals.append(f"{r1 - r0:.3%} | {c1 - c0:.2f}")
                g.append((r1 - r0) / max((c1 - c0) / 5, 1e-9))
            gains[b] = float(np.mean(g))
            print(f"| {b}={cuts[b]} | {' | '.join(vals)} | {gains[b]:.3%} | {'yes' if gains[b] >= min_gain else 'DROP'} |")
        worst = min(gains, key=gains.get)
        if gains[worst] >= min_gain:
            break
        print(f"-> DROP {worst}={cuts[worst]}: {gains[worst]:.3%} recall per 5 cands/S1 < {min_gain:.1%}")
        cuts[worst] = 0
    return cuts


SEARCH = {"rev_full": [2, 3, 5, 8], "rev_addr": [0, 1, 2], "rev_name": [0, 1], "stname": [0, 1, 2, 3],
          "fwd_full": [0, 10, 15, 20, 30, 40], "fwd_addr": [0, 3, 5, 10]}


def search(sels, budget=50, target=0.975, min_gain=0.003):
    """Exhaustive search over SEARCH: configurations where every country has recall >= target at
    <= budget cands/S1, and whether every blocker passes the marginal rule (mean over countries,
    and in at least one country)."""
    import itertools
    names = list(SEARCH)
    rows = []
    for combo in itertools.product(*SEARCH.values()):
        cuts = dict(zip(names, combo))
        st = {c: S.stats(cuts) for c, S in sels.items()}
        if all(r >= target and k <= budget for r, k in st.values()):
            rows.append((cuts, st))
    print(f"\n### {len(rows)} configurations reach recall >= {target} at <= {budget} cands/S1 in every country")
    out = []
    for cuts, st in rows:
        g_mean, g_any = {}, {}
        for b in [b for b, c in cuts.items() if c]:
            rest = dict(cuts, **{b: 0})
            g = []
            for c, S in sels.items():
                r0, k0 = S.stats(rest)
                g.append((st[c][0] - r0) / max((st[c][1] - k0) / 5, 1e-9))
            g_mean[b], g_any[b] = float(np.mean(g)), max(g)
        out.append((cuts, st, min(g_mean.values()), min(g_any.values())))
    for tag, idx in (("mean over countries", 2), ("in at least one country", 3)):
        ok = [x for x in out if x[idx] >= min_gain]
        print(f"rule '{tag}': {len(ok)} of them have every blocker >= {min_gain:.1%} recall per 5 cands/S1")
        for cuts, st, gm, ga in sorted(ok, key=lambda x: -min(r for r, _ in x[1].values()))[:5]:
            print(f"  {fmt(cuts)} | " + " | ".join(f"{c} {r:.4f} @ {k:.1f}" for c, (r, k) in st.items())
                  + f" | weakest blocker {gm if idx == 2 else ga:.3%}")
    best = sorted(out, key=lambda x: -x[idx])[:5]
    print("best weakest-blocker gain among target-meeting configurations (mean rule):")
    for cuts, st, gm, ga in sorted(out, key=lambda x: -x[2])[:5]:
        print(f"  {fmt(cuts)} | " + " | ".join(f"{c} {r:.4f} @ {k:.1f}" for c, (r, k) in st.items())
              + f" | weakest mean {gm:.3%}, weakest any {ga:.3%}")


def main():
    countries, n = sys.argv[1].split(","), sys.argv[2]  # n: "20000" or "20000_s1" (seed-1 pool)
    if "--search" in sys.argv:
        search({c: Sel(*load(c, n)) for c in countries})
        return
    budget = float(sys.argv[3]) if len(sys.argv) > 3 and "=" not in sys.argv[3] else 50
    if len(sys.argv) > 3 and "=" in sys.argv[-1]:  # marginal table of a given configuration
        cuts = {k: int(v) for k, v in (x.split("=") for x in sys.argv[-1].split(","))}
        sels = {c: Sel(*load(c, n)) for c in countries}
        print(f"### marginal recall of {fmt(cuts)} ({', '.join(countries)}, {n} S1 each)")
        kept = marginal_table(sels, cuts)
        print(f"\nKEPT: {fmt(kept)}")
        for c, S in sels.items():
            r, k = S.stats(kept)
            print(f"  {c}: recall {r:.4f}, cands/S1 {k:.1f}")
        return
    sels = {}
    for c in countries:
        df, meta = load(c, n)
        sels[c] = Sel(df, meta)
        print(f"{c} {n} S1: pool {len(df)} pairs, {meta['n_truth']} true links; "
              f"{(sels[c].label & (df[[f'r_{b}' for b in STEPS]].values.max(axis=1) == 0)).sum() / meta['n_truth']:.2%}"
              f" of links in no pool")
    S = sels[countries[0]] if len(countries) == 1 else Joint(sels)
    tag = " + ".join(countries) + (" (mean recall / mean cands)" if len(countries) > 1 else "")
    run(S, f"{tag}, all blockers", lambda b: True, budget)
    run(S, f"{tag}, reverse + new only (no forward)", lambda b: not b.startswith("fwd_"), budget)


if __name__ == "__main__":
    main()
