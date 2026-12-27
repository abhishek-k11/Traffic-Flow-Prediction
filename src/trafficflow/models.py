"""Neural forecasters.

All models share one interface::

    model(history, time_of_day, day_of_week) -> forecast
    (batch, 12, sensors), (batch,), (batch,) -> (batch, 12, sensors)

Inputs and outputs are vehicle counts; normalisation happens inside the model.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

from .data import HISTORY, HORIZON, STEPS_PER_DAY


class _Normalised(nn.Module):
    """Stores training mean and std so a checkpoint is self-contained."""

    def __init__(self, mean: float, std: float):
        super().__init__()
        self.register_buffer("mean", torch.tensor(float(mean)))
        self.register_buffer("std", torch.tensor(float(std)))


class GRUForecaster(_Normalised):
    """A GRU shared by all sensors. Sees only each sensor's own last hour."""

    def __init__(self, mean, std, hidden: int = 64, horizon: int = HORIZON):
        super().__init__(mean, std)
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.head = nn.Linear(hidden, horizon)

    def forward(self, x, tod, dow):
        batch, steps, sensors = x.shape
        z = ((x - self.mean) / self.std).transpose(1, 2).reshape(batch * sensors, steps, 1)
        _, last = self.gru(z)
        out = self.head(last[-1]).view(batch, sensors, -1).transpose(1, 2)
        return out * self.std + self.mean


def transition_matrix(adjacency: torch.Tensor) -> torch.Tensor:
    """Row-normalise, so each sensor takes a weighted average of its neighbours."""
    return adjacency / adjacency.sum(1, keepdim=True).clamp(min=1e-6)


class GraphMixing(nn.Module):
    """Passes information between sensors along three graphs.

    * upstream and downstream: the physical road network, in both directions
    * learned: similarity between trainable sensor embeddings, which can link sensors
      that behave alike without being neighbours
    """

    def __init__(self, dim: int, adjacency: torch.Tensor, embed_dim: int, dropout: float):
        super().__init__()
        self.register_buffer("downstream", transition_matrix(adjacency))
        self.register_buffer("upstream", transition_matrix(adjacency.T))
        sensors = adjacency.shape[0]
        self.source = nn.Parameter(torch.randn(sensors, embed_dim) * 0.1)
        self.target = nn.Parameter(torch.randn(sensors, embed_dim) * 0.1)
        self.project = nn.Linear(3 * dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def learned_graph(self) -> torch.Tensor:
        return torch.softmax(torch.relu(self.source @ self.target.T), dim=1)

    def forward(self, h):  # (batch, sensors, dim)
        graphs = (self.downstream, self.upstream, self.learned_graph())
        messages = torch.cat([torch.matmul(g, h) for g in graphs], dim=-1)
        return self.norm(h + self.dropout(torch.relu(self.project(messages))))


class ResidualMLP(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim, dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )

    def forward(self, h):
        return h + self.net(h)


class STGraphNet(_Normalised):
    """Spatio-temporal graph network.

    Each sensor's last hour is encoded together with learned embeddings for *which*
    sensor it is, the time of day and the day of week. Blocks of graph mixing plus an
    MLP follow, then a linear layer emits all 12 future steps at once.

    ``use_graph=False`` removes graph mixing and nothing else. That is the ablation
    showing what the road network contributes.
    """

    def __init__(
        self,
        mean: float,
        std: float,
        adjacency: np.ndarray | torch.Tensor,
        dim: int = 32,
        blocks: int = 3,
        embed_dim: int = 10,
        dropout: float = 0.1,
        use_graph: bool = True,
        history: int = HISTORY,
        horizon: int = HORIZON,
    ):
        super().__init__(mean, std)
        adjacency = torch.as_tensor(adjacency, dtype=torch.float32)
        width = 4 * dim
        self.encode_history = nn.Linear(history, dim)
        self.sensor_embedding = nn.Parameter(torch.empty(adjacency.shape[0], dim))
        nn.init.xavier_uniform_(self.sensor_embedding)
        self.tod_embedding = nn.Embedding(STEPS_PER_DAY, dim)
        self.dow_embedding = nn.Embedding(7, dim)
        self.mixers = nn.ModuleList(
            GraphMixing(width, adjacency, embed_dim, dropout) if use_graph else nn.Identity()
            for _ in range(blocks)
        )
        self.mlps = nn.ModuleList(ResidualMLP(width, dropout) for _ in range(blocks))
        self.head = nn.Linear(width, horizon)

    def forward(self, x, tod, dow):
        batch, _, sensors = x.shape
        z = ((x - self.mean) / self.std).transpose(1, 2)
        h = torch.cat(
            [
                self.encode_history(z),
                self.sensor_embedding.expand(batch, -1, -1),
                self.tod_embedding(tod)[:, None].expand(-1, sensors, -1),
                self.dow_embedding(dow)[:, None].expand(-1, sensors, -1),
            ],
            dim=-1,
        )
        for mix, mlp in zip(self.mixers, self.mlps):
            h = mlp(mix(h))
        return self.head(h).transpose(1, 2) * self.std + self.mean


MODEL_NAMES = ("gru", "stnet_nograph", "stgraphnet")


def build_model(name: str, mean: float, std: float, adjacency) -> nn.Module:
    if name == "gru":
        return GRUForecaster(mean, std)
    if name == "stnet_nograph":
        return STGraphNet(mean, std, adjacency, use_graph=False)
    if name == "stgraphnet":
        return STGraphNet(mean, std, adjacency)
    raise ValueError(f"unknown model {name!r}, choose from {MODEL_NAMES}")


def load_checkpoint(path) -> nn.Module:
    """Rebuild a trained model from a file written by ``training.fit``."""
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(ckpt["name"], 0.0, 1.0, torch.zeros(ckpt["sensors"], ckpt["sensors"]))
    model.load_state_dict(ckpt["state"])
    return model.eval()
