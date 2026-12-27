"""Download the datasets: python scripts/download_data.py

PEMS08 (California, 18 MB), Uber Movement (Bengaluru, 360 MB), probe counts (Delhi, 56 MB)
and hourly rain in Delhi. Use --only to fetch just one.
"""

import argparse
from pathlib import Path

from trafficflow.download import SOURCES

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--only", choices=SOURCES)
    args = parser.parse_args()
    for name, download in SOURCES.items():
        if args.only in (None, name):
            download(args.data_dir)
    print("done")
