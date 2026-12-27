"""Send steady requests to the API and count which copy answered each one.

    python scripts/check_cluster.py --seconds 60

While it runs, delete a copy in another window to see the others take over:
    kubectl delete pod --wait=false POD_NAME
"""

import argparse
import json
import time
import urllib.request
from collections import Counter

QUERY = "/bengaluru/travel-time?origin=Hudi&destination=Jayanagar&hour=18"


def ask(url: str) -> str:
    """One new connection per call, so the cluster chooses a copy each time."""
    with urllib.request.urlopen(url + QUERY, timeout=5) as response:
        if json.load(response)["minutes"] <= 0:
            raise ValueError("the answer makes no sense")
        return response.headers["X-Served-By"]


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--seconds", type=float, default=30)
    parser.add_argument("--min-copies", type=int, default=2, help="fail if fewer copies answer")
    parser.add_argument("--max-failures", type=int, default=0)
    args = parser.parse_args()

    answered, failures, start, shown = Counter(), 0, time.monotonic(), 0
    while (elapsed := time.monotonic() - start) < args.seconds:
        try:
            copy = ask(args.url)
            if copy not in answered:
                print(f"{elapsed:5.1f}s  new copy answering: {copy}", flush=True)
            answered[copy] += 1
        except (OSError, ValueError) as error:
            failures += 1
            print(f"{elapsed:5.1f}s  request failed: {error}", flush=True)
        if elapsed - shown >= 10:
            shown = elapsed
            print(f"{elapsed:5.1f}s  {answered.total()} answered, {failures} failed", flush=True)
        time.sleep(0.05)

    print("\nanswers per copy")
    for copy, count in answered.most_common():
        print(f"  {copy}: {count}")
    print(f"{answered.total()} answered, {failures} failed")
    if len(answered) < args.min_copies or failures > args.max_failures:
        raise SystemExit("check failed")


if __name__ == "__main__":
    main()
