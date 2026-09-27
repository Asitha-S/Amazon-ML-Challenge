"""v11 gate (called by the v11 chain): CV of work/train_results_v11.json vs the base model (env BASE), on India + US
only (France pseudo-labelled S1 excluded). Prints '# ...' details and PASS / FAIL (needs +0.0005)."""
import json
import os

from paths import WORK_DIR

base = os.environ.get("BASE", "v9")
a = json.load(open(f"{WORK_DIR}/train_results_v11.json"))["cv"]
b = json.load(open(f"{WORK_DIR}/train_results_{base}.json"))["cv"]


def m(r):
    return (r["India"]["f"] + r["US"]["f"]) / 2


print(f"# GATE v11: CV (India+US) {m(a):.4f} vs {base} {m(b):.4f} ({m(a) - m(b):+.4f}) | India {a['India']['f']:.4f} "
      f"vs {b['India']['f']:.4f}, US {a['US']['f']:.4f} vs {b['US']['f']:.4f}")
print("PASS" if m(a) >= m(b) + 0.0005 else "FAIL")
