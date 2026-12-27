"""How did Bengaluru travel times change from 2016 to 2018? A Spark job over the raw files.

    python scripts/download_data.py --only bengaluru --raw
    docker compose run --build --rm spark

Reads every quarterly CSV (9.8 million rows), checks and cleans it, saves it as Parquet
split by quarter, and writes results/bengaluru_trend.json.

Uber covered more trips over time, so plain averages would mix real change with a changing
set of trips. Every comparison here uses only trips and hours present in all quarters.
"""

import argparse
import json
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

SCHEMA = (
    "sourceid INT, dstid INT, hod INT, mean_travel_time DOUBLE, "
    "standard_deviation_travel_time DOUBLE, geometric_mean_travel_time DOUBLE, "
    "geometric_standard_deviation_travel_time DOUBLE"
)
EVENING, NIGHT = 18, (2, 3, 4)


def read_raw(spark: SparkSession, folder: Path) -> DataFrame:
    """All quarters in one table. The quarter comes from the file name, such as 2018-4."""
    files = [str(path) for path in sorted(folder.glob("*-All-HourlyAggregate.csv"))]
    if not files:
        raise SystemExit(
            f"No CSV files in {folder}. Run: python scripts/download_data.py --only bengaluru --raw"
        )
    quarter = F.regexp_extract(F.input_file_name(), r"wards-(\d{4}-\d)-All", 1)
    return spark.read.csv(files, header=True, schema=SCHEMA, mode="FAILFAST").select(
        quarter.alias("quarter"),
        F.col("sourceid").alias("origin"),
        F.col("dstid").alias("destination"),
        F.col("hod").alias("hour"),
        (F.col("mean_travel_time") / 60).alias("minutes"),
    )


def clean(raw: DataFrame) -> DataFrame:
    valid = F.col("hour").between(0, 23) & (F.col("minutes") > 0)
    different = F.col("origin") != F.col("destination")
    return raw.where(valid & different).dropDuplicates(["quarter", "origin", "destination", "hour"])


def in_every_quarter(trips: DataFrame) -> DataFrame:
    """Keep trip-hours that were measured in all quarters."""
    keys = ["origin", "destination", "hour"]
    quarters = trips.select("quarter").distinct().count()
    everywhere = trips.groupBy(keys).count().where(F.col("count") == quarters).select(keys)
    return trips.join(everywhere, keys)


def typical_minutes(basket: DataFrame, *by: str) -> DataFrame:
    """Geometric mean, so a 10% rise counts the same on short and long trips."""
    return basket.groupBy(*by).agg(F.exp(F.avg(F.log("minutes"))).alias("minutes"))


def evening_ratio(basket: DataFrame) -> DataFrame:
    """Median of 6 pm travel time over 2-4 am travel time, per quarter, for the same trips."""
    keys = ["quarter", "origin", "destination"]
    hours = (EVENING, *NIGHT)
    wide = basket.where(F.col("hour").isin(*hours)).groupBy(keys).pivot("hour", hours)
    wide = wide.agg(F.first("minutes")).na.drop()
    night = sum(F.col(str(h)) for h in NIGHT) / len(NIGHT)
    ratio = (F.col(str(EVENING)) / night).alias("ratio")
    return (
        wide.select("quarter", ratio)
        .groupBy("quarter")
        .agg(F.median("ratio").alias("ratio"), F.count("*").alias("trips"))
    )


def ward_change(basket: DataFrame, first: str, last: str, minimum: int) -> DataFrame:
    """Change in 6 pm travel time for trips leaving each ward, between two quarters."""
    evening = basket.where((F.col("hour") == EVENING) & F.col("quarter").isin(first, last))
    log = F.log("minutes")
    change = F.avg(F.when(F.col("quarter") == last, log)) - F.avg(
        F.when(F.col("quarter") == first, log)
    )
    return (
        evening.groupBy("origin")
        .agg(
            ((F.exp(change) - 1) * 100).alias("percent"),
            F.countDistinct("destination").alias("trips"),
        )
        .where(F.col("trips") >= minimum)
    )


def analyse(trips: DataFrame, names: dict[int, str], minimum_trips: int = 20) -> dict:
    basket = in_every_quarter(trips).cache()
    quarters = [r["quarter"] for r in trips.select("quarter").distinct().sort("quarter").collect()]
    last = quarters[-1]
    year_ago = f"{int(last[:4]) - 2}{last[4:]}"  # same season two years earlier
    first = year_ago if year_ago in quarters else quarters[0]

    rows = trips.groupBy("quarter").count().collect()
    minutes = {r["quarter"]: r["minutes"] for r in typical_minutes(basket, "quarter").collect()}
    by_hour = typical_minutes(basket, "quarter", "hour").collect()
    hourly = {(r["quarter"], r["hour"]): r["minutes"] for r in by_hour}
    ratios = {r["quarter"]: r.asDict() for r in evening_ratio(basket).collect()}
    wards = ward_change(basket, first, last, minimum_trips).collect()
    result = {
        "rows": {r["quarter"]: r["count"] for r in sorted(rows)},
        "trip_hours_in_every_quarter": basket.count() // len(quarters),
        "typical_minutes": {q: minutes[q] for q in quarters},
        "same_season_change_percent": {
            f"{q} to {later}": 100 * (minutes[later] / minutes[q] - 1)
            for q in quarters
            if (later := f"{int(q[:4]) + 2}{q[4:]}") in minutes
        },
        "evening_ratio": {q: ratios[q]["ratio"] for q in quarters if q in ratios},
        "evening_ratio_trips": ratios[last]["trips"] if last in ratios else 0,
        "compared": [first, last],
        "change_percent_by_hour": {
            h: 100 * (hourly[last, h] / hourly[first, h] - 1)
            for h in range(24)
            if (first, h) in hourly and (last, h) in hourly
        },
        "ward_change_percent": {
            names.get(r["origin"], str(r["origin"])): r["percent"]
            for r in sorted(wards, key=lambda r: -r["percent"])
        },
    }
    basket.unpersist()
    return result


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/bengaluru"))
    parser.add_argument("--out", type=Path, default=Path("results/bengaluru_trend.json"))
    parser.add_argument("--memory", default="3g", help="memory for Spark")
    args = parser.parse_args()

    spark = (
        SparkSession.builder.appName("bengaluru-trend")
        .master("local[*]")
        .config("spark.driver.memory", args.memory)
        .config("spark.sql.shuffle.partitions", 16)
        .config("spark.ui.showConsoleProgress", "false")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    raw = read_raw(spark, args.data_dir / "raw")
    parquet = str(args.data_dir / "trips.parquet")
    clean(raw).repartition("quarter").write.mode("overwrite").partitionBy("quarter").parquet(
        parquet
    )
    trips = spark.read.schema(
        "origin INT, destination INT, hour INT, minutes DOUBLE, quarter STRING"
    ).parquet(parquet)

    features = json.loads((args.data_dir / "wards.json").read_text(encoding="utf-8"))["features"]
    names = {int(f["properties"]["MOVEMENT_ID"]): f["properties"]["WARD_NAME"] for f in features}
    raw_rows = raw.count()
    result = {"raw_rows": raw_rows, **analyse(trips, names)}
    spark.stop()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1, ensure_ascii=False), encoding="utf-8")
    kept = sum(result["rows"].values())
    first, last = result["compared"]
    print(f"{raw_rows:,} rows read, {kept:,} kept")
    print(f"{result['trip_hours_in_every_quarter']:,} trip-hours are present in every quarter\n")
    print("quarter   typical trip   6 pm against night")
    for quarter, minutes in result["typical_minutes"].items():
        ratio = result["evening_ratio"].get(quarter)
        print(f"{quarter}   {minutes:8.1f} min   {f'{ratio:.2f} times' if ratio else 'no data'}")
    print("\nSame season, two years apart")
    for pair, percent in result["same_season_change_percent"].items():
        print(f"{pair}: {percent:+.1f}%")
    wards = list(result["ward_change_percent"].items())
    if wards:
        print(f"\n6 pm trips by starting ward, {first} to {last}")
        print("largest rise: " + ", ".join(f"{name} {p:+.1f}%" for name, p in wards[:3]))
        print("largest fall: " + ", ".join(f"{name} {p:+.1f}%" for name, p in wards[:-4:-1]))
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
