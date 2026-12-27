"""Run the Bengaluru experiments and write results/bengaluru.json.

RQ1  How accurate are estimates for unseen ward pairs when only a few are observed?
RQ2  Do they carry over to wards with no data at all?
RQ3  How quickly do old measurements lose value?
RQ4  Which ward pairs should a city measure first?
RQ5  Can the estimates come with a trustworthy range?
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from trafficflow.bengaluru import (
    QUARTERS,
    both_directions,
    choose_survey,
    load_quarter,
    load_wards,
    split_by_pair,
    split_by_ward,
    usable_pairs,
)
from trafficflow.sparse_models import SPARSE_MODELS, ConformalRange, WardGraphNetwork

TARGET = "2018-4"
DISTANCE_BANDS = ((0, 2), (2, 4), (4, 8), (8, 15), (15, 40))
OBSERVED = (0.01, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80)


def score(pred, true):
    ok = np.isfinite(true) & np.isfinite(pred)
    error = np.abs(pred[ok] - true[ok])
    return {"mae": float(error.mean()), "mape": float((error / true[ok]).mean() * 100)}


def summarise(runs):
    return {
        key: {
            "mean": float(np.mean([r[key] for r in runs])),
            "std": float(np.std([r[key] for r in runs], ddof=1)) if len(runs) > 1 else 0.0,
        }
        for key in runs[0]
    }


def run_models(train, test_sets, minutes, wards, seed):
    out = {}
    for name, cls in SPARSE_MODELS.items():
        model = cls(wards, seed=seed).fit(both_directions(train), minutes)
        out[name] = {}
        for label, pairs in test_sets.items():
            pairs = both_directions(pairs)
            out[name][label] = score(model.predict(pairs), minutes[pairs[:, 0], pairs[:, 1]])
    return out


def scarcity(minutes, wards, seeds):
    pairs, results = usable_pairs(minutes), {name: {} for name in SPARSE_MODELS}
    for observed in OBSERVED:
        start, runs = time.time(), []
        for seed in range(seeds):
            train, test = split_by_pair(pairs, observed, np.random.default_rng(seed))
            runs.append(run_models(train, {"test": test}, minutes, wards, seed))
        for name in SPARSE_MODELS:
            results[name][str(observed)] = summarise([r[name]["test"] for r in runs])
        line = "  ".join(f"{n} {results[n][str(observed)]['mae']['mean']:.2f}" for n in results)
        print(f"observed {observed:4.0%}: {line}  ({time.time() - start:.0f}s)", flush=True)
    return {"num_pairs": len(pairs), "seeds": seeds, "models": results}


def unseen_wards(minutes, wards, seeds, hidden_share=0.2):
    pairs, runs = usable_pairs(minutes), []
    for seed in range(seeds):
        train, test = split_by_ward(pairs, hidden_share, np.random.default_rng(seed))
        known = np.isin(test, np.unique(train))
        sets = {"one_end_unseen": test[known.any(1)], "both_ends_unseen": test[~known.any(1)]}
        runs.append(run_models(train, sets, minutes, wards, seed))
    results = {
        name: {label: summarise([r[name][label] for r in runs]) for label in runs[0][name]}
        for name in SPARSE_MODELS
    }
    print(
        "unseen wards:",
        {n: round(r["one_end_unseen"]["mae"]["mean"], 2) for n, r in results.items()},
        flush=True,
    )
    return {"hidden_share": hidden_share, "seeds": seeds, "models": results}


def staleness(data_dir, wards, seeds, refresh_share=0.01):
    """Use an old quarter's reading as the estimate for the target quarter.

    "adjusted" also rescales each hour by the median change seen on 1% of pairs that
    were re-measured. "fresh_model" is the ward graph network trained on target-quarter
    data only. All of them are scored on the same pair-hours: test pairs, limited to hours
    that have a reading in all 12 quarters.
    """
    cube = {q: load_quarter(q, data_dir) for q in QUARTERS}
    common = np.all([np.isfinite(c) for c in cube.values()], axis=0)
    now, pairs = np.where(common, cube[TARGET], np.nan), usable_pairs(cube[TARGET])
    rows = []
    for lag, quarter in enumerate(reversed(QUARTERS)):
        if lag == 0:
            continue
        old, raw, adjusted = np.where(common, cube[quarter], np.nan), [], []
        for seed in range(seeds):
            train, test = split_by_pair(pairs, refresh_share, np.random.default_rng(seed))
            tr, te = both_directions(train), both_directions(test)
            y, x = now[te[:, 0], te[:, 1]], old[te[:, 0], te[:, 1]]
            factor = np.nanmedian(now[tr[:, 0], tr[:, 1]] / old[tr[:, 0], tr[:, 1]], axis=0)
            raw.append(score(x, y))
            adjusted.append(score(x * factor, y))
        rows.append(
            {
                "quarter": quarter,
                "quarters_old": lag,
                "raw": summarise(raw),
                "adjusted": summarise(adjusted),
            }
        )
    print("staleness MAE:", [round(r["raw"]["mae"]["mean"], 2) for r in rows], flush=True)

    fresh = {}
    for observed in (0.10, 0.20, 0.40, 0.80):
        runs = []
        for seed in range(seeds):
            train, test = split_by_pair(pairs, observed, np.random.default_rng(seed))
            test = both_directions(test)
            model = SPARSE_MODELS["ward_graph_network"](wards, seed=seed)
            model.fit(both_directions(train), cube[TARGET])
            runs.append(score(model.predict(test), now[test[:, 0], test[:, 1]]))
        fresh[str(observed)] = summarise(runs)
    print("fresh model MAE:", {k: round(r["mae"]["mean"], 2) for k, r in fresh.items()}, flush=True)
    return {
        "refresh_share": refresh_share,
        "common_share": float(common.mean()),
        "rows": rows,
        "fresh_model": fresh,
    }


def survey(minutes, wards, seeds):
    pairs, results = usable_pairs(minutes), {}
    for model_name in ("nearest_trips", "ward_graph_network"):
        results[model_name] = {}
        for strategy in ("random", "spread", "hubs"):
            results[model_name][strategy] = {}
            for share in (0.01, 0.02, 0.05, 0.10):
                runs = []
                for seed in range(seeds):
                    pool, test = split_by_pair(pairs, 0.8, np.random.default_rng(seed))
                    budget = round(share * len(pairs))
                    chosen = both_directions(choose_survey(pool, budget, wards.xy, strategy, seed))
                    test = both_directions(test)
                    model = SPARSE_MODELS[model_name](wards, seed=seed).fit(chosen, minutes)
                    runs.append(score(model.predict(test), minutes[test[:, 0], test[:, 1]]))
                results[model_name][strategy][str(share)] = summarise(runs)
            maes = [round(r["mae"]["mean"], 2) for r in results[model_name][strategy].values()]
            print(f"survey {model_name} {strategy}: {maes}", flush=True)
    return {"seeds": seeds, "models": results}


def uncertainty(minutes, wards, seeds, level=0.9):
    pairs, results = usable_pairs(minutes), {}

    def check(train, test, seed):
        test = both_directions(test)
        model = ConformalRange(WardGraphNetwork(wards, seed=seed), level, seed).fit(train, minutes)
        low, high = model.predict_range(test)
        true = minutes[test[:, 0], test[:, 1]]
        ok = np.isfinite(true)
        inside = (true >= low) & (true <= high)
        km = np.linalg.norm(wards.xy[test[:, 0]] - wards.xy[test[:, 1]], axis=1)
        out = {
            "coverage": float(inside[ok].mean() * 100),
            "width_minutes": float((high - low)[ok].mean()),
        }
        groups = {f"coverage_{a}_to_{b}_km": (km >= a) & (km < b) for a, b in DISTANCE_BANDS}
        groups["coverage_touching_wards"] = wards.adjacency[test[:, 0], test[:, 1]] > 0
        for name, chosen in groups.items():
            out[name] = float(inside[chosen][ok[chosen]].mean() * 100)
        return out

    for share in (0.05, 0.10, 0.20, 0.80):
        results[f"random_{share}"] = summarise(
            [check(*split_by_pair(pairs, share, np.random.default_rng(s)), s) for s in range(seeds)]
        )
    results["unseen_wards"] = summarise(
        [check(*split_by_ward(pairs, 0.2, np.random.default_rng(s)), s) for s in range(seeds)]
    )
    for name, r in results.items():
        print(
            f"range {name}: {r['coverage']['mean']:.1f}% inside, "
            f"{r['width_minutes']['mean']:.1f} min wide",
            flush=True,
        )
    return {"level": level, "seeds": seeds, "results": results}


def congestion(minutes, wards):
    """Ratio of travel time at each hour to the 2-4 am level, for trips with all hours."""
    night = minutes[..., 2:5].mean(-1)
    off_diagonal = ~np.eye(len(minutes), dtype=bool)
    complete = np.isfinite(minutes).all(-1) & off_diagonal
    ratio = np.where(complete[..., None], minutes / night[..., None], np.nan)
    km = np.linalg.norm(wards.xy[:, None] - wards.xy[None], axis=-1)
    speed = km[..., None] / (minutes / 60)
    counts = complete.sum(1)
    evening = [
        float(np.nanmedian(ratio[o, :, 18])) if counts[o] >= 10 else None
        for o in range(len(minutes))
    ]
    return {
        "trips": int(complete.sum()),
        "ratio_by_hour": np.nanmedian(ratio[complete], axis=0).tolist(),
        "straight_line_kmh_by_hour": np.nanmedian(speed[complete], axis=0).tolist(),
        "evening_ratio_by_ward": evening,
        "ward_names": wards.names,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/bengaluru.json"))
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument(
        "--only",
        choices=["congestion", "staleness", "unseen_wards", "scarcity", "survey", "uncertainty"],
        help="rerun one experiment and keep the other saved results",
    )
    args = parser.parse_args()

    wards = load_wards(args.data_dir / "bengaluru" / "wards.json")
    minutes = load_quarter(TARGET, args.data_dir)
    experiments = {
        "congestion": lambda: congestion(minutes, wards),
        "staleness": lambda: staleness(args.data_dir, wards, args.seeds),
        "unseen_wards": lambda: unseen_wards(minutes, wards, args.seeds),
        "scarcity": lambda: scarcity(minutes, wards, args.seeds),
        "survey": lambda: survey(minutes, wards, args.seeds),
        "uncertainty": lambda: uncertainty(minutes, wards, args.seeds),
    }
    results = json.loads(args.out.read_text()) if args.only and args.out.exists() else {}
    results["target_quarter"] = TARGET
    for name in [args.only] if args.only else experiments:
        results[name] = experiments[name]()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"saved {args.out}")
