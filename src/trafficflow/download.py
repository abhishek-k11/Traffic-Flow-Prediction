"""Download the datasets and verify checksums.

The large CSV files are converted to compact arrays and then discarded.
"""

from __future__ import annotations

import hashlib
import http.client
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np

from .bengaluru import parse_quarter
from .delhi import parse_delhi, parse_links, parse_roads
from .events import RAIN_URL, parse_rain

PEMS_BASE = (
    "https://raw.githubusercontent.com/guoshnBJTU/ASTGNN/"
    "9c2e19b98c4cedf1f35214d8789685b6381b3aad/data/PEMS08/"
)
PEMS_FILES = {
    "PEMS08.npz": "e1d03ce74e9fb79149e6e7c37c680214822c4a285baa2f42278cacabcd25c075",
    "PEMS08.csv": "859d68e7583ed4e6016588eaaca494d3ece286dae361614c5c1833017f87eaa7",
}
UBER_BASE = (
    "https://raw.githubusercontent.com/syedmisbah/Uber-movement-bangalore-dataset/"
    "5514ed68bb8432e5ee76d62242ace0d42744077b/"
    "Uber%20Movement%20-%20Bangalore%20-%202016%20to%202018/Raw/"
)
WARDS_SHA256 = "7695fa935be6595281cdd28fae46e7d4b77efccf33c593f775b870b1e627f0c4"
QUARTER_SHA256 = {
    "2016-1": "6f7479069ea229ff4064b08b4367fc338cc0e4b759df5b7a2e902827a0956a31",
    "2016-2": "c8ce695f161b6be3cb376982d91564f883f89c2a98a4d91ac28b7a2b763f2df2",
    "2016-3": "a7b8c172aef4464df2a960884b5fb47566ee31ed8c339aec9f4810c610fea766",
    "2016-4": "f9df30595e996fd928e7403bd316e94f442cb74bf6a292e5d16408aacdee7a15",
    "2017-1": "553f35e4a0832959ca4e6be8f47fccf78b0416762e96f32cc412d163a0c02c2c",
    "2017-2": "6825b948e9021a50c630fa26822c04d0d944908d0ee1ff65cb357d496ec702f9",
    "2017-3": "0f7b7b4f1aab02b62cd1624067c76c9ad2f5746e44f64094f78561efd2a696d6",
    "2017-4": "5681c0e993fb1ba6501a4662c75d27b9ec6b72cb081510de2fa43395bc96c386",
    "2018-1": "6c76e0f051d852e6dd11bc973146d602d3620919a9c00d3efbc7ce0c74b040b7",
    "2018-2": "3661d038369f4e9e064cc346c4290678f141761eb00374383c6734dab4d4011b",
    "2018-3": "42a2c19304c139e20dad7abcaa5c346eeaa4846c7721b4882b1469f9d3722ff6",
    "2018-4": "73fb88e6b0eef8a3888738a75d5af3c2a4ced0a549885860b4b2c7aa23f7d176",
}

INDIA_URL = "https://zenodo.org/api/records/10479336/files/uber.zip/content"
INDIA_SHA256 = "97701bfc02db0f3fd6526e694f42baa78de3a5eebfd477a40a17af44b7622818"

DELHI_BASE = (
    "https://raw.githubusercontent.com/mehulCU/ml-pso-traffic-route-optimization/"
    "0e75accf9df267ae59b5c9c0936e66e150bb8b79/ml/"
)
DELHI_JUNCTIONS_SHA256 = "67dc21d34da6d6d866ee1d11b4ff48c7ae8e2db346ad7e9d2b8cb571ba84fd77"
DELHI_ROADS_SHA256 = "b55c5819b608305cb131addec291960309ddf99e295730067946b45e037adfc0"
DELHI_SHA256 = "91166cedcbd2594d0d304365683b6834b329238d6ccdfc0ef0c6a7286c6fb987"


def read_url(url: str, waits: tuple[int, ...] = (2, 5, 15, 30)) -> bytes:
    """Download, and try again after a pause if the server is busy or the connection drops."""
    for wait in (*waits, None):
        try:
            with urllib.request.urlopen(url, timeout=300) as response:
                return response.read()
        except (OSError, http.client.IncompleteRead) as error:
            code = getattr(error, "code", None)  # a missing page will not appear by waiting
            if wait is None or (code is not None and code < 500 and code != 429):
                raise
            print(f"  {error}. Trying again in {wait} seconds.", flush=True)
            time.sleep(wait)
    raise AssertionError("unreachable")


def fetch(url: str, sha256: str) -> bytes:
    print(f"downloading {url.rsplit('/', 1)[1]} ...", flush=True)
    content = read_url(url)
    if hashlib.sha256(content).hexdigest() != sha256:
        raise RuntimeError(f"checksum mismatch for {url}")
    return content


def download_pems(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, sha256 in PEMS_FILES.items():
        if not (data_dir / name).exists():
            (data_dir / name).write_bytes(fetch(PEMS_BASE + name, sha256))


def download_bengaluru(data_dir: Path, quarters: list[str] | None = None) -> None:
    folder = data_dir / "bengaluru"
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "wards.json").exists():
        (folder / "wards.json").write_bytes(fetch(UBER_BASE + "bangalore_wards.json", WARDS_SHA256))
    for quarter, sha256 in QUARTER_SHA256.items():
        if quarters and quarter not in quarters:
            continue
        if (folder / f"{quarter}.npz").exists():
            continue
        name = f"bangalore-wards-{quarter}-All-HourlyAggregate.csv"
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / name
            csv_path.write_bytes(fetch(UBER_BASE + name, sha256))
            np.savez_compressed(folder / f"{quarter}.npz", minutes=parse_quarter(csv_path))


def download_raw_bengaluru(data_dir: Path, quarters: list[str] | None = None) -> None:
    """Keep the original CSV files (360 MB in all) for the Spark job."""
    folder = data_dir / "bengaluru" / "raw"
    folder.mkdir(parents=True, exist_ok=True)
    for quarter, sha256 in QUARTER_SHA256.items():
        path = folder / f"bangalore-wards-{quarter}-All-HourlyAggregate.csv"
        if (not quarters or quarter in quarters) and not path.exists():
            path.write_bytes(fetch(UBER_BASE + path.name, sha256))


def download_india(data_dir: Path) -> None:
    """Uber travel times in five cities, kept as one 1 GB archive that is read in place."""
    path = data_dir / "india" / "uber.zip"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("downloading five Indian cities from Zenodo (1 GB) ...", flush=True)
    partial, digest = path.with_suffix(".part"), hashlib.sha256()
    with urllib.request.urlopen(INDIA_URL, timeout=300) as response, open(partial, "wb") as f:
        while block := response.read(1 << 20):
            digest.update(block)
            f.write(block)
    if digest.hexdigest() != INDIA_SHA256:
        raise RuntimeError(f"checksum mismatch for {INDIA_URL}")
    partial.replace(path)


def download_delhi(data_dir: Path) -> None:
    folder = data_dir / "delhi"
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        csv_path = Path(tmp) / "delhi.csv"
        if not (folder / "counts.npz").exists():
            url = DELHI_BASE + "regional_data/regional_traffic.csv"
            csv_path.write_bytes(fetch(url, DELHI_SHA256))
            counts, segments = parse_delhi(csv_path)
            np.savez_compressed(folder / "counts.npz", counts=counts, segments=np.array(segments))
        if not ((folder / "links.npy").exists() and (folder / "roads.npz").exists()):
            nodes_path = Path(tmp) / "nodes.csv"
            csv_path.write_bytes(
                fetch(DELHI_BASE + "candidate_region_edges.csv", DELHI_ROADS_SHA256)
            )
            nodes_path.write_bytes(
                fetch(DELHI_BASE + "full_graph_nodes.csv", DELHI_JUNCTIONS_SHA256)
            )
            with np.load(folder / "counts.npz") as archive:
                segments = archive["segments"].tolist()
            np.save(folder / "links.npy", parse_links(csv_path, segments))
            names, lines = parse_roads(csv_path, nodes_path, segments)
            np.savez_compressed(folder / "roads.npz", names=names, lines=lines)


def download_rain(data_dir: Path) -> None:
    """Weather archives are revised now and then, so this is checked by hours, not checksum."""
    path = data_dir / "delhi" / "rain.json"
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    print("downloading Delhi rain from Open-Meteo ...", flush=True)
    partial = path.with_suffix(".part")
    partial.write_bytes(read_url(RAIN_URL))
    parse_rain(partial)
    partial.replace(path)


SOURCES = {
    "pems08": download_pems,
    "bengaluru": download_bengaluru,
    "delhi": download_delhi,
    "rain": download_rain,
}
LARGE_SOURCES = {"india": download_india}  # only on request
