"""Record runs in MLflow. The database and files stay on this computer.

MLflow is optional: pip install -e ".[tracking]"
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


def _connect(folder: str | Path):
    os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")  # no usage statistics
    import mlflow

    folder = Path(folder).resolve()
    mlflow.set_tracking_uri(f"sqlite:///{(folder / 'mlflow.db').as_posix()}")
    return mlflow, folder


def log_run(
    experiment: str,
    name: str,
    params: dict,
    metrics: dict[str, float] | None = None,
    curves: dict[str, dict[int, float]] | None = None,
    files: list[str | Path] = (),
    folder: str | Path = ".",
) -> bool:
    """Save one run. Returns False if an identical run is already recorded.

    ``curves`` maps a metric name to {step: value}, for example error by days of history.
    """
    mlflow, folder = _connect(folder)
    if mlflow.get_experiment_by_name(experiment) is None:
        mlflow.create_experiment(experiment, (folder / "mlruns").as_uri())
    mlflow.set_experiment(experiment)

    content = json.dumps([name, params, metrics, curves], sort_keys=True, default=str)
    digest = hashlib.sha256(content.encode()).hexdigest()
    found = mlflow.search_runs(
        experiment_names=[experiment],
        filter_string=f"tags.content = '{digest}' and attributes.status = 'FINISHED'",
        output_format="list",
        max_results=1,
    )
    if found:
        return False

    with mlflow.start_run(run_name=name, tags={"content": digest}):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics or {})
        for metric, curve in (curves or {}).items():
            for step, value in curve.items():
                mlflow.log_metric(metric, value, step=int(step))
        for path in files:
            mlflow.log_artifact(str(path))
    return True
