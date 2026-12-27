"""Needs PySpark and Java. Runs on Linux and macOS; on Windows use the Docker container."""

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyspark")
if sys.platform == "win32" or not shutil.which("java"):
    pytest.skip("Spark needs Java, and is run in Docker on Windows", allow_module_level=True)

SCRIPT = Path(__file__).parent.parent / "scripts" / "bengaluru_spark.py"
spec = importlib.util.spec_from_file_location("bengaluru_spark", SCRIPT)
job = importlib.util.module_from_spec(spec)
spec.loader.exec_module(job)


@pytest.fixture(scope="module")
def spark():
    session = (
        job.SparkSession.builder.master("local[2]")
        .config("spark.sql.shuffle.partitions", 2)
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


@pytest.fixture
def raw(tmp_path):
    """Two quarters. Trip 1 to 2 is in both; trip 1 to 3 only in the later one."""

    def write(quarter, rows):
        lines = ["sourceid,dstid,hod,mean_travel_time,a,b,c"]
        lines += [",".join(map(str, [*row, 1, 1, 1])) for row in rows]
        name = f"bangalore-wards-{quarter}-All-HourlyAggregate.csv"
        (tmp_path / name).write_text("\n".join(lines) + "\n")

    hours = [(2, 600), (3, 600), (4, 600)]
    write("2016-4", [(1, 2, h, t) for h, t in [*hours, (18, 1200)]])
    write(
        "2018-4",
        [(1, 2, h, t) for h, t in [*hours, (18, 1500)]]
        + [(1, 2, 18, 1500)]  # repeated row
        + [(1, 1, 18, 300)]  # a trip within one ward
        + [(1, 3, h, 9000) for h in (2, 3, 4, 18)],  # long trip, new in this quarter
    )
    return tmp_path


def test_cleaning_removes_repeats_and_trips_within_a_ward(spark, raw):
    table = job.read_raw(spark, raw)
    assert table.count() == 14
    kept = job.clean(table)
    assert {r["quarter"]: r["count"] for r in kept.groupBy("quarter").count().collect()} == {
        "2016-4": 4,
        "2018-4": 8,
    }


def test_new_trips_do_not_change_the_comparison(spark, raw):
    result = job.analyse(job.clean(job.read_raw(spark, raw)), {1: "Hudi"}, minimum_trips=1)
    assert result["trip_hours_in_every_quarter"] == 4
    assert result["evening_ratio"] == pytest.approx({"2016-4": 2.0, "2018-4": 2.5})
    assert result["compared"] == ["2016-4", "2018-4"]
    assert result["change_percent_by_hour"] == pytest.approx({2: 0, 3: 0, 4: 0, 18: 25})
    assert result["ward_change_percent"] == pytest.approx({"Hudi": 25})
    expected = 100 * (1.25**0.25 - 1)
    assert result["same_season_change_percent"] == pytest.approx({"2016-4 to 2018-4": expected})


def test_unexpected_values_stop_the_job(spark, tmp_path):
    path = tmp_path / "bangalore-wards-2016-1-All-HourlyAggregate.csv"
    path.write_text("sourceid,dstid,hod,mean_travel_time,a,b,c\n1,2,oops,600,1,1,1\n")
    with pytest.raises(Exception, match="(?i)malformed|parse"):
        job.clean(job.read_raw(spark, tmp_path)).collect()
