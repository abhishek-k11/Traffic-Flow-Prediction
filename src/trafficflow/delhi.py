"""Delhi hourly probe counts, and forecasting models that can move between cities.

A probe count is the number of GPS-equipped vehicles seen on a road segment in an hour: a
sample of the traffic, not all of it. The data covers 11 to 30 August 2024 in two areas:
988 segments in central Delhi, and all 24,938 segments of the source, which reach across
central, south and inner east Delhi (about 330 square kilometres, not the whole city).

Models here know nothing about individual roads. They see a road's last 24 hours divided
by its own average, plus the calendar, so weights learned in California run in Delhi.
"""

from __future__ import annotations

import copy
import csv
import json
import re
import zipfile
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.ensemble import HistGradientBoostingRegressor
from torch import nn

from .data import START as PEMS_START
from .data import TrafficData

DELHI_START = date(2024, 8, 11)  # a Sunday
DELHI_DAYS, DELHI_SEGMENTS = 20, 988
HOLIDAYS = {date(2024, 8, 15): "Independence Day", date(2024, 8, 26): "Janmashtami"}
LAGS, HORIZON = 24, 3  # read one day, predict the next three hours


@dataclass
class HourlyCounts:
    counts: np.ndarray  # (hours, roads)
    weekend: np.ndarray  # (hours,) bool

    @property
    def hours(self) -> int:
        return len(self.counts)


def parse_delhi(csv_path: str | Path) -> tuple[np.ndarray, list[str]]:
    """Read the long CSV into (hours, segments), with segments in sorted id order."""
    readings = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            day = (datetime.strptime(row["date"], "%Y-%m-%d").date() - DELHI_START).days
            key = day * 24 + int(row["hour"]), row["segment_id"]
            if key in readings:
                raise ValueError(f"duplicate reading for {key}")
            readings[key] = float(row["probe_count"])
    segments = sorted({segment for _, segment in readings})
    index = {segment: i for i, segment in enumerate(segments)}
    counts = np.full((max(h for h, _ in readings) + 1, len(segments)), np.nan, dtype=np.float32)
    for (hour, segment), value in readings.items():
        counts[hour, index[segment]] = value
    if np.isnan(counts).any():
        raise ValueError("some segments are missing hours")
    return counts, segments


def load_delhi(data_dir: str | Path = "data") -> HourlyCounts:
    path = Path(data_dir) / "delhi" / "counts.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    with np.load(path) as archive:
        counts = archive["counts"]
    return HourlyCounts(counts, _weekend(len(counts), DELHI_START.weekday()))


def parse_links(csv_path: str | Path, segments: list[str]) -> np.ndarray:
    """Pairs (i, j) where traffic leaving segment i can enter segment j.

    That is every pair where i ends at the junction where j starts, except a U-turn onto the
    opposite carriageway of the same road.
    """
    with open(csv_path, newline="", encoding="utf-8") as f:
        ends = {r["segment_id"]: (r["start_node"], r["end_node"]) for r in csv.DictReader(f)}
    leaving = {}
    for j, segment in enumerate(segments):
        leaving.setdefault(ends[segment][0], []).append(j)
    links = [
        (i, j)
        for i, segment in enumerate(segments)
        for j in leaving.get(ends[segment][1], [])
        if i != j and ends[segments[j]][1] != ends[segment][0]
    ]
    return np.array(links)


def parse_roads(
    edges_path: str | Path, nodes_path: str | Path, segments: list[str]
) -> tuple[np.ndarray, np.ndarray]:
    """Street names, and lines as (start lon, start lat, end lon, end lat) per segment."""
    with open(nodes_path, newline="", encoding="utf-8") as f:
        place = {
            r["node_id"]: (float(r["longitude"]), float(r["latitude"])) for r in csv.DictReader(f)
        }
    with open(edges_path, newline="", encoding="utf-8") as f:
        edges = {r["segment_id"]: r for r in csv.DictReader(f)}
    rows = [edges[segment] for segment in segments]
    names = np.array([r["street_name"] or "Unnamed road" for r in rows])
    return names, np.array([place[r["start_node"]] + place[r["end_node"]] for r in rows])


def load_roads(data_dir: str | Path = "data") -> tuple[np.ndarray, np.ndarray]:
    path = Path(data_dir) / "delhi" / "roads.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    with np.load(path) as archive:
        return archive["names"], archive["lines"]


def load_links(data_dir: str | Path = "data") -> np.ndarray:
    path = Path(data_dir) / "delhi" / "links.npy"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run: python scripts/download_data.py")
    return np.load(path)


# ---- the wide area ---------------------------------------------------------------------

WIDE_FILE = Path(__file__).parents[2] / "datasets" / "delhi_wide.npz"


@dataclass
class WideDelhi:
    data: HourlyCounts
    segments: np.ndarray  # ids, sorted
    names: np.ndarray
    lines: np.ndarray  # start lon, start lat, end lon, end lat

    def index_of(self, segments) -> np.ndarray:
        found = np.searchsorted(self.segments, segments)
        if not np.array_equal(self.segments[found], segments):
            raise ValueError("some segments are not in the wide area")
        return found


def parse_wide(zip_path: str | Path) -> dict[str, np.ndarray]:
    """Read the published archive: one GeoJSON file per day, 24 hourly counts per segment."""
    days = {}
    with zipfile.ZipFile(zip_path) as archive:
        for name in archive.namelist():
            match = re.search(r"probe_counts/.*__(\d{4}-\d\d-\d\d)_to_.*\.geojson$", name)
            if not match:
                continue
            roads = {}
            for feature in json.loads(archive.read(name))["features"]:
                p = feature["properties"]
                if "segmentProbeCounts" in p:  # the first feature only describes the file
                    ends = feature["geometry"]["coordinates"]
                    hours = {c["timeSet"] - 2: c["probeCount"] for c in p["segmentProbeCounts"]}
                    if sorted(hours) != list(range(24)):
                        raise ValueError(f"{name}: segment {p['segmentId']} is missing hours")
                    roads[str(p["segmentId"])] = (
                        [hours[h] for h in range(24)],
                        p.get("streetName") or "Unnamed road",
                        (*ends[0][:2], *ends[-1][:2]),
                    )
            days[date.fromisoformat(match[1])] = roads
    first = min(days)
    if first != DELHI_START or sorted((d - first).days for d in days) != list(range(len(days))):
        raise ValueError("days are missing")
    segments = sorted(days[first])
    if any(sorted(roads) != segments for roads in days.values()):
        raise ValueError("the segments differ between days")
    counts = np.array([[days[d][s][0] for s in segments] for d in sorted(days)])
    return {
        "counts": counts.transpose(0, 2, 1).reshape(-1, len(segments)).astype(np.uint16),
        "segments": np.array(segments),
        "names": np.array([days[first][s][1] for s in segments]),
        "lines": np.array([days[first][s][2] for s in segments]),
    }


def load_wide(path: str | Path = WIDE_FILE) -> WideDelhi:
    with np.load(path) as archive:
        counts = archive["counts"].astype(np.float32)
        return WideDelhi(
            HourlyCounts(counts, _weekend(len(counts), DELHI_START.weekday())),
            archive["segments"],
            archive["names"],
            archive["lines"],
        )


def links_from_lines(lines: np.ndarray) -> np.ndarray:
    """Like ``parse_links``, but two segments meet where their end points are identical."""
    leaving = {}
    for j, line in enumerate(lines):
        leaving.setdefault(tuple(line[:2]), []).append(j)
    return np.array(
        [
            (i, j)
            for i, line in enumerate(lines)
            for j in leaving.get(tuple(line[2:]), [])
            if i != j and tuple(lines[j, 2:]) != tuple(line[:2])
        ]
    )


def streams(links: np.ndarray, roads: int) -> np.ndarray:
    """Label chains of segments with no turning in between: they carry the same traffic."""
    out, into = (np.bincount(links[:, side], minlength=roads) for side in (0, 1))
    plain = links[(out[links[:, 0]] == 1) & (into[links[:, 1]] == 1)]
    graph = coo_matrix((np.ones(len(plain)), plain.T), shape=(roads, roads))
    return connected_components(graph, directed=False)[1]


def california_hourly(data: TrafficData) -> HourlyCounts:
    """PEMS08 summed to hourly totals, to match the Delhi resolution."""
    hours = len(data.flow) // 12
    counts = data.flow[: hours * 12].reshape(hours, 12, -1).sum(1)
    return HourlyCounts(counts, _weekend(hours, PEMS_START.weekday()))


def _weekend(hours: int, first_weekday: int) -> np.ndarray:
    return (np.arange(hours) // 24 + first_weekday) % 7 >= 5


def road_scale(counts: np.ndarray) -> np.ndarray:
    """Average count per road over the hours given. Floor of 1 protects near-empty roads."""
    return np.maximum(counts.mean(0), 1.0)


def make_samples(data: HourlyCounts, origins: np.ndarray, scale: np.ndarray):
    """Inputs (samples, 24 lags + 7 calendar values) and scaled targets (samples, 3).

    Origin ``t`` reads hours ``t-23 .. t`` and predicts ``t+1 .. t+3``. Rows are ordered by
    origin, then road.
    """
    past = data.counts[origins[:, None] + np.arange(-LAGS + 1, 1)] / scale
    future = data.counts[origins[:, None] + np.arange(1, HORIZON + 1)] / scale
    angle = 2 * np.pi * (origins % 24) / 24
    calendar = np.column_stack(
        [np.sin(angle), np.cos(angle), np.sin(2 * angle), np.cos(2 * angle)]
        + [data.weekend[origins + h] for h in range(1, HORIZON + 1)]
    ).astype(np.float32)
    roads = data.counts.shape[1]
    x = np.concatenate(
        [
            past.transpose(0, 2, 1).reshape(-1, LAGS),
            np.repeat(calendar, roads, axis=0),
        ],
        axis=1,
    )
    return x.astype(np.float32), future.transpose(0, 2, 1).reshape(-1, HORIZON).astype(np.float32)


# ---- baselines -----------------------------------------------------------------------


def same_hour_yesterday(data: HourlyCounts, origins: np.ndarray) -> np.ndarray:
    return data.counts[origins[:, None] + np.arange(1, HORIZON + 1) - 24]


def last_hour(data: HourlyCounts, origins: np.ndarray) -> np.ndarray:
    return np.repeat(data.counts[origins][:, None], HORIZON, axis=1)


def hourly_profile(data: HourlyCounts, observed: np.ndarray, origins: np.ndarray) -> np.ndarray:
    """Average of the observed days, by hour and weekday/weekend.

    If the observed days include no weekend (or only weekend), all observed days are used.
    """
    profile = np.empty((2, 24, data.counts.shape[1]), dtype=np.float32)
    for weekend in (0, 1):
        for hour in range(24):
            same_hour = observed[observed % 24 == hour]
            same_type = same_hour[data.weekend[same_hour] == bool(weekend)]
            chosen = same_type if len(same_type) else same_hour
            profile[weekend, hour] = data.counts[chosen].mean(0)
    target = origins[:, None] + np.arange(1, HORIZON + 1)
    return profile[data.weekend[target].astype(int), target % 24]


# ---- learned models ------------------------------------------------------------------


class RoadNet(nn.Module):
    """Small network that corrects a "same hour yesterday" forecast."""

    def __init__(self, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(LAGS + 7, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, hidden), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(hidden, HORIZON),
        )  # fmt: skip

    def forward(self, x):
        return x[:, :HORIZON] + self.net(x)  # lags 0..2 are the target hours one day before


def fit_network(
    x: np.ndarray,
    y: np.ndarray,
    scale: np.ndarray,
    seed: int,
    pretrained: RoadNet | None = None,
    max_steps: int = 4000,
    lr: float = 2e-3,
    batch: int = 1024,
    patience: int = 8,
) -> RoadNet:
    """Train from scratch, or fine-tune a copy of ``pretrained``.

    15% of roads are held out to decide when to stop. Holding out roads and not days keeps
    this possible with only two days of data. Errors are weighted by road size, so the loss
    matches the error in vehicles that is reported.
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    roads = len(scale)
    is_val_road = np.zeros(roads, dtype=bool)
    is_val_road[rng.permutation(roads)[: max(1, roads * 15 // 100)]] = True
    road = np.tile(np.arange(roads), len(x) // roads)
    weight = torch.from_numpy((scale / scale.mean()).astype(np.float32))[road, None]
    x, y = torch.tensor(x), torch.tensor(y)  # copies: joblib shares read-only arrays
    train = torch.from_numpy(np.flatnonzero(~is_val_road[road]))
    val = torch.from_numpy(np.flatnonzero(is_val_road[road]))
    if len(val) > 100_000:  # plenty to decide when to stop
        val = val[torch.randperm(len(val))[:100_000]]

    model = copy.deepcopy(pretrained) if pretrained is not None else RoadNet()
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max_steps, lr / 20)

    @torch.no_grad()
    def validate():
        model.eval()
        return ((model(x[val]) - y[val]).abs() * weight[val]).mean().item()

    best, best_state, stale = validate(), copy.deepcopy(model.state_dict()), 0
    for step in range(1, max_steps + 1):
        model.train()
        index = train[torch.randint(len(train), (batch,))]
        loss = ((model(x[index]) - y[index]).abs() * weight[index]).mean()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        if step % 100 == 0:
            score = validate()
            if score < best:
                best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= patience:
                    break
    model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def network_forecast(model: RoadNet, x: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Forecast in vehicles, shaped (origins, horizon, roads)."""
    return _to_counts(model(torch.from_numpy(x)).numpy(), scale)


class RoadGraphNet(nn.Module):
    """RoadNet plus two rounds of messages from the roads just upstream and downstream.

    Weights are shared by all roads, so the same network runs on any road network. With
    ``use_graph=False`` the messages are switched off and everything else is unchanged.
    """

    def __init__(self, hidden: int = 128, use_graph: bool = True):
        super().__init__()
        self.use_graph = use_graph
        self.encode = nn.Linear(LAGS + 7, hidden)
        self.upstream = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(2))
        self.downstream = nn.ModuleList(nn.Linear(hidden, hidden, bias=False) for _ in range(2))
        self.own = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(2))
        self.dropout = nn.Dropout(0.1)
        self.head = nn.Linear(hidden, HORIZON)

    def forward(self, x, from_up, from_down):
        """``x`` is (times, roads, inputs); see ``neighbour_lists`` for the other two."""
        h = torch.relu(self.encode(x))
        for own, up, down in zip(self.own, self.upstream, self.downstream):
            message = own(h)
            if self.use_graph:
                message = message + up(_average(h, *from_up)) + down(_average(h, *from_down))
            h = h + self.dropout(torch.relu(message))
        return x[..., :HORIZON] + self.head(h)


def _average(h, receiver, sender, weight):
    return torch.zeros_like(h).index_add(1, receiver, h[:, sender] * weight)


def neighbour_lists(links: np.ndarray, roads: int):
    """(receiver, sender, weight) for upstream and for downstream averages."""

    def build(receiver, sender):
        weight = (1 / np.bincount(receiver, minlength=roads)[receiver]).astype(np.float32)
        return tuple(torch.from_numpy(v.copy()) for v in (receiver, sender, weight[:, None]))

    return build(links[:, 1], links[:, 0]), build(links[:, 0], links[:, 1])


def fit_graph_network(
    x: np.ndarray,
    y: np.ndarray,
    scale: np.ndarray,
    links: np.ndarray,
    seed: int,
    use_graph: bool = True,
    pretrained: RoadGraphNet | None = None,
    max_steps: int = 1000,
    lr: float = 2e-3,
    batch: int = 2,
    patience: int = 6,
) -> RoadGraphNet:
    """Like ``fit_network``, but each batch is the whole road network at a few times."""
    torch.manual_seed(seed)
    roads = len(scale)
    held_out = np.random.default_rng(seed).permutation(roads)[: max(1, roads * 15 // 100)]
    is_val = torch.zeros(roads, dtype=torch.bool)
    is_val[torch.from_numpy(held_out)] = True
    weight = torch.from_numpy((scale / scale.mean()).astype(np.float32))[:, None]
    x = torch.tensor(x).view(-1, roads, x.shape[1])
    y = torch.tensor(y).view(-1, roads, HORIZON)
    neighbours = neighbour_lists(links, roads)

    model = copy.deepcopy(pretrained) if pretrained is not None else RoadGraphNet(128, use_graph)
    optimiser = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max_steps, lr / 20)

    def loss_on(index, mask):
        error = (model(x[index], *neighbours) - y[index]).abs() * weight
        return error[:, mask].mean()

    @torch.no_grad()
    def validate():
        model.eval()
        return loss_on(checkpoints, is_val).item()

    checkpoints = torch.randperm(len(x))[:64]  # times used for validation
    best, best_state, stale = validate(), copy.deepcopy(model.state_dict()), 0
    for step in range(1, max_steps + 1):
        model.train()
        optimiser.zero_grad()
        loss_on(torch.randint(len(x), (batch,)), ~is_val).backward()
        optimiser.step()
        schedule.step()
        if step % 100 == 0:
            score = validate()
            if score < best:
                best, best_state, stale = score, copy.deepcopy(model.state_dict()), 0
            else:
                stale += 1
                if stale >= patience:
                    break
    model.load_state_dict(best_state)
    return model.eval()


@torch.no_grad()
def graph_forecast(model: RoadGraphNet, x, scale, links) -> np.ndarray:
    grid = torch.tensor(x).view(-1, len(scale), x.shape[1])
    return _to_counts(model(grid, *neighbour_lists(links, len(scale))).numpy(), scale)


def boosting_forecast(x, y, scale, x_test, seed: int = 0, test_scale=None) -> np.ndarray:
    """Boosted trees with the same inputs, target and weighting as the network.

    ``test_scale`` is needed only when the test roads are not the training roads.
    """
    weight = np.tile(scale / scale.mean(), len(x) // len(scale))
    if len(x) > 100_000:  # absolute-error boosting is slow, and more rows change little
        keep = np.random.default_rng(seed).choice(len(x), 100_000, replace=False)
        x, y, weight = x[keep], y[keep], weight[keep]
    columns = []
    for h in range(HORIZON):
        model = HistGradientBoostingRegressor(
            loss="absolute_error", max_iter=200, learning_rate=0.08, random_state=seed
        ).fit(x, y[:, h] - x[:, h], sample_weight=weight)
        columns.append(model.predict(x_test) + x_test[:, h])
    return _to_counts(np.stack(columns, axis=1), scale if test_scale is None else test_scale)


def _to_counts(scaled: np.ndarray, scale: np.ndarray) -> np.ndarray:
    by_road = scaled.reshape(-1, len(scale), HORIZON).transpose(0, 2, 1)
    return np.maximum(by_road * scale, 0)
