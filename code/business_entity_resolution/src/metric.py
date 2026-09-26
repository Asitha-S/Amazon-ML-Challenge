"""Exact replica of the challenge metric: macro-averaged F0.5 over Source-1 entities,
singletons included (empty prediction on a singleton scores 1.0, anything else 0.0),
plus the expected-F0.5 set decoder used at inference."""
import numpy as np


def f05(pred, truth):
    pred = set(pred)
    truth = set(truth)
    if not truth:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    tp = len(pred & truth)
    if tp == 0:
        return 0.0
    p = tp / len(pred)
    r = tp / len(truth)
    return 1.25 * p * r / (0.25 * p + r)


def macro_f05(pred_map, truth_map):
    """pred_map / truth_map: dict s1_id -> iterable of matched ids. Every key of truth_map is
    scored; a missing prediction counts as an empty prediction."""
    return float(np.mean([f05(pred_map.get(k, ()), v) for k, v in truth_map.items()]))


def parse_gt(df):
    return {a: [x for x in b.split(",") if x] for a, b in zip(df["source1_entity_id"], df["matched_entity_ids"])}


def _pb(ps):
    """Poisson-binomial pmf of sum of independent Bernoulli(ps)."""
    d = np.zeros(len(ps) + 1)
    d[0] = 1.0
    for i, q in enumerate(ps):
        d[1:i + 2] = d[1:i + 2] * (1 - q) + d[:i + 1] * q
        d[0] *= (1 - q)
    return d


def f05_expected_set(probs, max_n=40, miss_rate=0.0):
    """Given calibrated match probabilities for one S1 entity's candidates, return k such that
    outputting the top-k (by probability) maximises expected F0.5, together with that value.

    Assumes candidates are independent. `miss_rate` is the expected fraction of true matches
    that blocking failed to retrieve; it is modelled as extra true matches outside the set
    (lowers recall of every non-empty choice and the chance that k=0 is correct)."""
    p = np.sort(np.asarray(probs, dtype=np.float64))[::-1][:max_n]
    n = len(p)
    if n == 0:
        return 0, 1.0
    # suffix distributions: rest[k] = pmf of number of true matches among candidates k..n-1
    rest = [None] * (n + 1)
    rest[n] = np.array([1.0])
    for k in range(n - 1, -1, -1):
        r = rest[k + 1]
        nr = np.zeros(len(r) + 1)
        nr[:-1] += r * (1 - p[k])
        nr[1:] += r * p[k]
        rest[k] = nr
    # expected number of unretrieved true matches, folded in as a shift of T
    extra = miss_rate * p.sum() / max(1e-9, 1 - miss_rate)
    best_k, best_v = 0, float(rest[0][0])
    top = np.array([1.0])
    for k in range(1, n + 1):
        nt = np.zeros(len(top) + 1)
        nt[:-1] += top * (1 - p[k - 1])
        nt[1:] += top * p[k - 1]
        top = nt
        a = np.arange(k + 1)[:, None]
        b = np.arange(len(rest[k]))[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            f = np.where(a + b > 0, 1.25 * a / (k + 0.25 * (a + b + extra)), 0.0)
        v = float(top @ f @ rest[k])
        if v > best_v:
            best_k, best_v = k, v
    return best_k, best_v


def macro_f05_counts(k, tp, n_truth):
    """Exact macro-F0.5 from per-S1 counts: k predicted, tp correct, n_truth true matches
    (n_truth == 0: 1.0 for an empty prediction, else 0.0)."""
    k, tp, nt = (np.asarray(x, dtype=np.float64) for x in (k, tp, n_truth))
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(k > 0, tp / k, 0.0)
        r = np.where(nt > 0, tp / nt, 0.0)
        f = np.where(tp > 0, 1.25 * p * r / (0.25 * p + r), 0.0)
    f = np.where(nt == 0, (k == 0).astype(np.float64), f)
    return float(f.mean())
