"""Which Delhi differences are real? Writes results/delhi_significance.json.

Methods are compared day by day on the same 10 test days. For each pair: the mean
difference in error with a 95% bootstrap interval, and an exact Wilcoxon signed-rank test.
P-values are Holm-corrected over every comparison in the table, because testing many pairs
makes a lucky result likely.

With 10 days the smallest possible p-value is 0.002, so once there are more than 25
comparisons nothing can pass the correction, however consistent it is. The "overall" test
therefore asks one question per pair of methods: each day's error is first averaged over the
history lengths. It was added after the first full table had shown this limit.

Caution: neighbouring test days share training days, so they are not fully independent and
true uncertainty is somewhat larger than shown.

The same tests are then repeated on the wide area, on the 1,000 random roads that every
method was run on.
"""

import json
from pathlib import Path

import numpy as np

from trafficflow.stats import holm, paired_comparison

COMPARISONS = [
    ("california_only", "boosting"),
    ("california_only", "hourly_profile"),
    ("california_then_delhi", "delhi_only"),
    ("california_then_delhi", "boosting"),
    ("california_then_delhi_graph", "california_then_delhi_no_graph"),
    ("chronos", "california_only"),
    ("chronos", "california_then_delhi"),
    ("chronos", "boosting"),
]


def compare(by_history):
    """Tests for every history length, and overall. Prints both tables."""
    rows, overall = [], []
    for days, methods in by_history.items():
        for first, second in COMPARISONS:
            if first in methods and second in methods:
                a, b = (np.array(methods[m]["wape_by_day"]) for m in (first, second))
                row = {"history_days": int(days), "first": first, "second": second}
                rows.append(row | paired_comparison(a, b))
    for first, second in COMPARISONS:
        shared = [m for m in by_history.values() if first in m and second in m]
        if shared:
            a, b = (np.mean([m[k]["wape_by_day"] for m in shared], 0) for k in (first, second))
            row = {"first": first, "second": second, "history_lengths": len(shared)}
            overall.append(row | paired_comparison(a, b))
    for table, title in ((rows, "By history length"), (overall, "Averaged over history lengths")):
        print(f"\n{title}: difference in error, points (negative: first method is better)")
        for r, adjusted in zip(table, holm([r["p_value"] for r in table])):
            r["p_adjusted"] = adjusted
            days = f"{r['history_days']:2d} days  " if "history_days" in r else ""
            print(
                f"{days}{r['first']:28s} vs {r['second']:31s}{r['mean_difference']:+6.2f} "
                f"[{r['low']:+6.2f}, {r['high']:+6.2f}]  wins {r['days_won']:2d}/{r['days']}  "
                f"adjusted p={adjusted:.3f} {'significant' if adjusted < 0.05 else ''}"
            )
    return {"overall": overall, "by_history": rows}


def read(name):
    path = Path("results") / name
    return json.loads(path.read_text())["history"] if path.exists() else {}


def main():
    central = read("delhi.json")
    for extra in ("delhi_graph.json", "delhi_chronos.json"):
        for days, row in read(extra).items():
            central[days].update(row)
    print("CENTRAL DELHI, 988 roads")
    results = compare(central)

    wide = {days: groups["sample"] for days, groups in read("delhi_wide.json").items()}
    for days, row in read("delhi_wide_chronos.json").items():
        wide[days].update(row)
    if wide:
        print("\nWIDE AREA, 1,000 random roads")
        results["wide"] = compare(wide)

    out = Path("results/delhi_significance.json")
    out.write_text(json.dumps(results, indent=1))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
