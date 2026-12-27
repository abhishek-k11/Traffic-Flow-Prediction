"""Rebuild datasets/delhi_wide.npz from the original data. Only needed to check the file.

1. Download the zip (free Kaggle account needed) from
   https://www.kaggle.com/datasets/rawsi18/new-delhi-traffic-probe-and-analytics-2024
2. python scripts/prepare_delhi_wide.py path/to/the.zip
"""

import argparse
from pathlib import Path

import numpy as np

from trafficflow.delhi import WIDE_FILE, parse_wide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip", type=Path)
    parser.add_argument("--out", type=Path, default=WIDE_FILE)
    args = parser.parse_args()
    arrays = parse_wide(args.zip)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, **arrays)
    hours, roads = arrays["counts"].shape
    print(f"saved {args.out}: {hours} hours, {roads} road segments")


if __name__ == "__main__":
    main()
