"""Download the datasets: python scripts/download_data.py

PEMS08 (California, 18 MB), Uber Movement (Bengaluru, 360 MB), probe counts (Delhi, 56 MB)
and hourly rain in Delhi. Use --only to fetch just one. The five-city Uber archive (1 GB) is
downloaded only with --only india.
"""

import argparse
from pathlib import Path

from trafficflow.download import LARGE_SOURCES, SOURCES, download_raw_bengaluru

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--only", choices=[*SOURCES, *LARGE_SOURCES])
    parser.add_argument("--raw", action="store_true", help="also keep Bengaluru's CSV files")
    parser.add_argument("--quarters", nargs="+", help="with --raw: only these, such as 2018-4")
    args = parser.parse_args()
    for name, download in SOURCES.items():
        if args.only in (None, name):
            download(args.data_dir)
    if args.only in LARGE_SOURCES:
        LARGE_SOURCES[args.only](args.data_dir)
    if args.raw:
        download_raw_bengaluru(args.data_dir, args.quarters)
    print("done")
