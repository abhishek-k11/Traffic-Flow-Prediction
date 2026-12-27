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


def main():
    by_history = json.loads(Path("results/delhi.json").read_text())["history"]
    for extra in ("results/delhi_graph.json", "results/delhi_chronos.json"):
        if Path(extra).exists():
            for days, row in json.loads(Path(extra).read_text())["history"].items():
                by_history[days].update(row)

    rows = []
    for days, methods in by_history.items():
        for first, second in COMPARISONS:
            if first in methods and second in methods:
                a, b = (np.array(methods[m]["wape_by_day"]) for m in (first, second))
                rows.append(
                    {
                        "history_days": int(days),
                        "first": first,
                        "second": second,
                        **paired_comparison(a, b),
                    }
                )
    for row, adjusted in zip(rows, holm([r["p_value"] for r in rows])):
        row["p_adjusted"] = adjusted

    print("Difference in error, percentage points (negative: first method is better)")
    for r in rows:
        mark = "significant" if r["p_adjusted"] < 0.05 else ""
        print(
            f"{r['history_days']:2d} days  {r['first']:28s} vs {r['second']:31s}"
            f"{r['mean_difference']:+6.2f} [{r['low']:+6.2f}, {r['high']:+6.2f}]  "
            f"wins {r['days_won']:2d}/{r['days']}  p={r['p_value']:.3f}  "
            f"adjusted={r['p_adjusted']:.3f} {mark}"
        )
    overall = []
    for first, second in COMPARISONS:
        shared = [m for m in by_history.values() if first in m and second in m]
        if shared:
            a, b = (np.mean([m[k]["wape_by_day"] for m in shared], 0) for k in (first, second))
            overall.append(
                {
                    "first": first,
                    "second": second,
                    "history_lengths": len(shared),
                    **paired_comparison(a, b),
                }
            )
    print("\nOverall, averaged over history lengths")
    for r, adjusted in zip(overall, holm([r["p_value"] for r in overall])):
        r["p_adjusted"] = adjusted
        print(
            f"{r['first']:28s} vs {r['second']:31s}{r['mean_difference']:+6.2f} "
            f"[{r['low']:+6.2f}, {r['high']:+6.2f}]  wins {r['days_won']:2d}/{r['days']}  "
            f"adjusted p={adjusted:.3f} {'significant' if adjusted < 0.05 else ''}"
        )

    out = Path("results/delhi_significance.json")
    out.write_text(json.dumps({"overall": overall, "by_history": rows}, indent=1))
    print(f"saved {out}")


if __name__ == "__main__":
    main()
