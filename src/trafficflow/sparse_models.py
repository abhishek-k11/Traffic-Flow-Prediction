"""Estimators that fill in missing Bengaluru travel times.

Shared interface: ``fit(pairs, minutes)`` then ``predict(pairs) -> (pairs, 24)`` minutes.
Every learned model predicts a correction to ``DistanceModel`` in log space, so all of
them start from the same simple physical estimate.
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import KNeighborsRegressor
from torch import nn

from .bengaluru import NUM_WARDS, Wards, both_directions, pair_features


def _lookup(minutes: np.ndarray, pairs: np.ndarray) -> np.ndarray:
    return np.log(minutes[pairs[:, 0], pairs[:, 1]])


class DistanceModel:
    """Travel time as a power of straight-line distance, fitted separately per hour."""

    def __init__(self, wards: Wards, seed: int = 0):
        self.xy = wards.xy

    def _log_distance(self, pairs):
        return np.log(np.linalg.norm(self.xy[pairs[:, 0]] - self.xy[pairs[:, 1]], axis=1))

    def fit(self, pairs, minutes):
        x, y = self._log_distance(pairs), _lookup(minutes, pairs)
        self.coefs = np.empty((24, 2))
        for hour in range(24):
            ok = np.isfinite(y[:, hour])
            self.coefs[hour] = np.polyfit(x[ok], y[ok, hour], 1)
        return self

    def predict_log(self, pairs):
        return self._log_distance(pairs)[:, None] * self.coefs[:, 0] + self.coefs[:, 1]

    def predict(self, pairs):
        return np.exp(self.predict_log(pairs))


class _Corrected:
    """Base class: fits the distance model, then learns what it gets wrong."""

    def __init__(self, wards: Wards, seed: int = 0):
        self.wards, self.seed = wards, seed

    def fit(self, pairs, minutes):
        self.base = DistanceModel(self.wards).fit(pairs, minutes)
        self._fit_residual(pairs, _lookup(minutes, pairs) - self.base.predict_log(pairs))
        return self

    def predict(self, pairs):
        return np.exp(self.base.predict_log(pairs) + self._predict_residual(pairs))


class NearestTrips(_Corrected):
    """Average the corrections of the 5 observed trips with the closest endpoints."""

    def _coords(self, pairs):
        return np.concatenate([self.wards.xy[pairs[:, 0]], self.wards.xy[pairs[:, 1]]], axis=1)

    def _fit_residual(self, pairs, residual):
        self.models = []
        for hour in range(24):
            ok = np.isfinite(residual[:, hour])
            knn = KNeighborsRegressor(min(5, int(ok.sum())), weights="distance")
            self.models.append(knn.fit(self._coords(pairs[ok]), residual[ok, hour]))

    def _predict_residual(self, pairs):
        coords = self._coords(pairs)
        return np.stack([m.predict(coords) for m in self.models], axis=1)


class GradientBoosting(_Corrected):
    """Boosted trees on trip geometry and hour of day."""

    def _rows(self, pairs):
        geometry = np.repeat(pair_features(self.wards.xy, pairs), 24, axis=0)
        hour = np.tile(np.arange(24, dtype=np.float32), len(pairs))[:, None]
        return np.concatenate([geometry, hour], axis=1)

    def _fit_residual(self, pairs, residual):
        y = residual.reshape(-1)
        ok = np.isfinite(y)
        self.model = HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.08, max_leaf_nodes=31, random_state=self.seed
        ).fit(self._rows(pairs)[ok], y[ok])

    def _predict_residual(self, pairs):
        return self.model.predict(self._rows(pairs)).reshape(-1, 24)


class _WardNet(nn.Module):
    def __init__(self, adjacency, features, use_graph, embed=16, dim=64, hidden=128):
        super().__init__()
        self.use_graph = use_graph
        self.embedding = nn.Parameter(torch.randn(NUM_WARDS, embed) * 0.05)
        self.lift = nn.Linear(embed, dim)
        self.message1, self.message2 = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.head = nn.Sequential(
            nn.Linear(2 * dim + features, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, 24),
        )
        self.register_buffer("neighbours", adjacency / adjacency.sum(1, keepdim=True).clamp(min=1))
        self.register_buffer("seen", torch.ones(NUM_WARDS, 1))

    def forward(self, pairs, features):
        keep = self.seen
        if self.training:  # hide some wards, so the network learns to cope without them
            keep = keep * (torch.rand_like(keep) > 0.1)
        h = self.lift(self.embedding * keep)
        if self.use_graph:
            h = h + torch.relu(self.message1(self.neighbours @ h))
            h = h + torch.relu(self.message2(self.neighbours @ h))
        return self.head(torch.cat([h[pairs[:, 0]], h[pairs[:, 1]], features], dim=1))


class WardNetwork(_Corrected):
    """Neural network with one learned vector per ward.

    With ``use_graph`` the vectors are shared between bordering wards, so a ward with no
    data can borrow from its neighbours. Without it, such a ward has geometry only.
    """

    use_graph = False

    def _inputs(self, pairs):
        x = (pair_features(self.wards.xy, pairs) - self.x_mean) / self.x_std
        return torch.from_numpy(pairs.copy()), torch.from_numpy(x)

    def _fit_residual(self, pairs, residual, max_steps=4000, batch=512, patience=8):
        rng = np.random.default_rng(self.seed)
        torch.manual_seed(self.seed)
        x = pair_features(self.wards.xy, pairs)
        self.x_mean, self.x_std = x.mean(0), x.std(0) + 1e-6
        self.scale = float(np.nanstd(residual))

        # Validation pairs come out of the observed ones, both directions together.
        keys = np.unique(np.sort(pairs, axis=1), axis=0)
        val_keys = keys[rng.permutation(len(keys))[: max(1, len(keys) * 15 // 100)]]
        is_val = np.isin(np.sort(pairs, 1) @ [1000, 1], val_keys @ [1000, 1])
        ids, feats = self._inputs(pairs)
        target = torch.from_numpy((residual / self.scale).astype(np.float32))
        mask = torch.isfinite(target)
        target = torch.nan_to_num(target)
        train = torch.from_numpy(np.flatnonzero(~is_val))
        val = torch.from_numpy(np.flatnonzero(is_val))

        net = _WardNet(torch.from_numpy(self.wards.adjacency), x.shape[1], self.use_graph)
        net.seen.zero_()
        net.seen[torch.unique(ids[train])] = 1

        def loss_on(index):
            error = (net(ids[index], feats[index]) - target[index]).abs()
            return (error * mask[index]).sum() / mask[index].sum().clamp(min=1)

        optimiser = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-2)
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, max_steps, 1e-4)
        best, best_state, stale = float("inf"), None, 0
        for step in range(1, max_steps + 1):
            net.train()
            index = train[torch.randint(len(train), (min(batch, len(train)),))]
            optimiser.zero_grad()
            loss_on(index).backward()
            optimiser.step()
            schedule.step()
            if step % 100 == 0:
                net.eval()
                with torch.no_grad():
                    score = loss_on(val).item()
                if score < best:
                    best, best_state, stale = score, copy.deepcopy(net.state_dict()), 0
                else:
                    stale += 1
                    if stale >= patience:
                        break
        net.load_state_dict(best_state)
        self.net = net.eval()

    @torch.no_grad()
    def _predict_residual(self, pairs):
        return self.net(*self._inputs(pairs)).numpy() * self.scale


class WardGraphNetwork(WardNetwork):
    use_graph = True


class ConformalRange:
    """Adds a range to any estimator, using split conformal prediction.

    A fifth of the observed pairs is kept out of training, and the errors on them set the
    range. Relative errors are much larger on short trips, so the range first gets a typical
    size from the distance and from whether the wards touch, then a factor per hour. Without
    that step the ranges are right on average but far too narrow for short trips.

    The range should contain the true value for about ``level`` of new pairs, provided those
    resemble the observed ones.
    """

    def _typical_error(self, pairs):
        return np.exp(self._error_inputs(pairs) @ self.error_coefs)[:, None]

    def _error_inputs(self, pairs):
        wards = self.model.wards
        distance = np.linalg.norm(wards.xy[pairs[:, 0]] - wards.xy[pairs[:, 1]], axis=1)
        x = np.log(np.clip(distance, *self.distance_limits))
        touching = wards.adjacency[pairs[:, 0], pairs[:, 1]] > 0
        return np.column_stack([np.ones(len(x)), x, x**2, touching])

    def __init__(self, model, level: float = 0.9, seed: int = 0):
        self.model, self.level, self.seed = model, level, seed

    def fit(self, pairs, minutes):
        """``pairs`` are unordered; both directions are added here."""
        order = np.random.default_rng(self.seed).permutation(len(pairs))
        held_out = len(pairs) // 5
        calibration = both_directions(pairs[order[:held_out]])
        self.model.fit(both_directions(pairs[order[held_out:]]), minutes)
        error = np.abs(_lookup(minutes, calibration) - np.log(self.model.predict(calibration)))
        xy = self.model.wards.xy
        distance = np.linalg.norm(xy[calibration[:, 0]] - xy[calibration[:, 1]], axis=1)
        self.distance_limits = (float(distance.min()), float(distance.max()))
        rows, _ = np.nonzero(np.isfinite(error))
        self.error_coefs = np.linalg.lstsq(
            self._error_inputs(calibration)[rows],
            np.log(error[np.isfinite(error)] + 0.005),  # 0.5%, so tiny errors do not dominate
            rcond=None,
        )[0]
        error = error / self._typical_error(calibration)
        self.margin = np.empty(24)
        for hour in range(24):
            e = np.sort(error[np.isfinite(error[:, hour]), hour])
            rank = int(np.ceil((len(e) + 1) * self.level))
            self.margin[hour] = e[min(rank, len(e)) - 1]
        return self

    def predict(self, pairs):
        return self.model.predict(pairs)

    def predict_range(self, pairs):
        """Lower and upper bound in minutes, each (pairs, 24)."""
        estimate, margin = self.model.predict(pairs), self._typical_error(pairs) * self.margin
        return estimate * np.exp(-margin), estimate * np.exp(margin)


SPARSE_MODELS = {
    "distance": DistanceModel,
    "nearest_trips": NearestTrips,
    "gradient_boosting": GradientBoosting,
    "ward_network": WardNetwork,
    "ward_graph_network": WardGraphNetwork,
}
