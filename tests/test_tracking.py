import pytest

mlflow = pytest.importorskip("mlflow")

from trafficflow.tracking import log_run  # noqa: E402


def test_run_is_stored_once_with_its_curve(tmp_path):
    file = tmp_path / "result.json"
    file.write_text("{}")
    run = {
        "experiment": "Delhi",
        "name": "boosting",
        "params": {"method": "boosting"},
        "metrics": {"error_10_days": 17.7},
        "curves": {"error_percent": {2: 23.6, 10: 17.7}},
        "files": [file],
        "folder": tmp_path,
    }
    assert log_run(**run)
    assert not log_run(**run)
    assert log_run(**run | {"metrics": {"error_10_days": 17.6}})  # a changed result is new

    runs = mlflow.search_runs(experiment_names=["Delhi"], output_format="list")
    assert len(runs) == 2 and runs[0].data.params == {"method": "boosting"}
    client = mlflow.MlflowClient()
    history = client.get_metric_history(runs[0].info.run_id, "error_percent")
    assert {m.step: m.value for m in history} == {2: 23.6, 10: 17.7}
    assert [f.path for f in client.list_artifacts(runs[0].info.run_id)] == ["result.json"]
