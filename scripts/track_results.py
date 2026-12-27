"""Load every saved result into MLflow, one run per method.

    python scripts/track_results.py
    mlflow ui --backend-store-uri sqlite:///mlflow.db

Safe to repeat: results that are already recorded are skipped.
"""

import json
from pathlib import Path

from trafficflow.tracking import log_run

RESULTS = Path("results")


def read(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def delhi_runs():
    """Error by days of history. Same rolling 10-day test for every method."""
    for file in ("delhi.json", "delhi_graph.json", "delhi_chronos.json", "delhi_events.json"):
        history = (read(file) or {}).get("history", {})
        for method in next(iter(history.values()), {}):
            curve = {int(days): row[method]["wape"] for days, row in history.items()}
            source = file.removesuffix(".json")
            # delhi_events.json repeats gradient boosting with extra inputs.
            name = f"boosting_{method}" if file == "delhi_events.json" else method
            summary = {f"error_{days}_days": value for days, value in curve.items()}
            params = {"method": name, "source": source, "test_days": 10}
            yield "Delhi flow", name, params, summary, {"error_percent": curve}, RESULTS / file


def delhi_wide_runs():
    """The same test on the wide area: all roads, and Chronos-3 on a random 1,000."""
    history = (read("delhi_wide.json") or {}).get("history", {})
    all_roads = {days: groups["all"] for days, groups in history.items()}
    chronos = (read("delhi_wide_chronos.json") or {}).get("history", {})
    for rows, file, roads in (
        (all_roads, "delhi_wide.json", 24_938),
        (chronos, "delhi_wide_chronos.json", 1_000),
    ):
        for method in next(iter(rows.values()), {}):
            curve = {int(days): row[method]["wape"] for days, row in rows.items()}
            summary = {f"error_{days}_days": value for days, value in curve.items()}
            params = {"method": method, "roads": roads, "test_days": 10}
            yield "Delhi wide", method, params, summary, {"error_percent": curve}, RESULTS / file


def bengaluru_runs():
    """Error by share of ward pairs observed, averaged over random splits."""
    results = read("bengaluru.json")
    if not results:
        return
    for method, row in results["scarcity"]["models"].items():
        curve = {round(float(share) * 100): r["mae"]["mean"] for share, r in row.items()}
        summary = {f"minutes_off_{share}_percent": value for share, value in curve.items()}
        unseen = results["unseen_wards"]["models"][method]["one_end_unseen"]["mae"]["mean"]
        summary["minutes_off_unseen_wards"] = unseen
        params = {"method": method, "splits": results["scarcity"]["seeds"]}
        yield (
            "Bengaluru travel time",
            method,
            params,
            summary,
            {"minutes_off": curve},
            RESULTS / "bengaluru.json",
        )


def california_runs():
    """Error by minutes ahead, with training curves for the neural networks."""
    for method, row in (read("pems08.json") or {}).items():
        summary = {f"test_{key}": value for key, value in row["average"].items()}
        curves = {
            "test_mae_by_minutes_ahead": {
                (i + 1) * 5: step["mae"] for i, step in enumerate(row["by_step"])
            }
        }
        for epoch in read(f"logs/{method}_seed0.json") or []:
            for key in ("train_mae", "val_mae"):
                curves.setdefault(key, {})[epoch["epoch"]] = epoch[key]
        yield (
            "California benchmark",
            method,
            {"method": method, "seed": 0},
            summary,
            curves,
            RESULTS / "pems08.json",
        )


if __name__ == "__main__":
    added = skipped = 0
    for runs in (delhi_runs, delhi_wide_runs, bengaluru_runs, california_runs):
        for experiment, name, params, summary, curves, file in runs():
            if log_run(experiment, name, params, summary, curves, [file]):
                added += 1
            else:
                skipped += 1
    print(f"{added} runs added, {skipped} already recorded")
    print("Open the dashboard: mlflow ui --backend-store-uri sqlite:///mlflow.db")
