"""Replay Delhi traffic through Kafka and forecast it as it arrives.

    python scripts/stream.py replay      sends counts, one road and hour per message
    python scripts/stream.py forecast    reads counts, sends the next three hours
    python scripts/stream.py watch       reads both and shows how good the forecasts are

docker compose starts all three together with Kafka.
"""

import argparse
import json
import os
import time
import uuid
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from confluent_kafka import Consumer, KafkaException, Producer
from confluent_kafka.admin import AdminClient, NewTopic

from trafficflow.delhi import DELHI_START
from trafficflow.streaming import (
    COUNTS_TOPIC,
    FORECASTS_TOPIC,
    Scoreboard,
    StreamForecaster,
    count_message,
    load_stream_model,
)

FIRST_DAY = 9  # one day to fill the 24-hour history, then the 10 days the model never saw
MODEL = Path("checkpoints/stream_delhi.pt")


def create_topics(server: str) -> None:
    """Three partitions, so up to three forecasters can share the work."""
    admin = AdminClient({"bootstrap.servers": server})
    topics = [NewTopic(name, num_partitions=3) for name in (COUNTS_TOPIC, FORECASTS_TOPIC)]
    for future in admin.create_topics(topics, request_timeout=30).values():
        try:
            future.result()
        except KafkaException as error:
            if error.args[0].name() != "TOPIC_ALREADY_EXISTS":
                raise


def wait_for_topics(server: str, seconds: float = 30) -> None:
    """A reader that joins before a topic exists never notices it later, so check first."""
    admin, deadline = AdminClient({"bootstrap.servers": server}), time.monotonic() + seconds
    for name in (COUNTS_TOPIC, FORECASTS_TOPIC):
        while True:
            topic = admin.list_topics(name, timeout=10).topics[name]
            if topic.error is None and topic.partitions:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"topic {name} is not available: {topic.error}")
            time.sleep(0.5)


def reader(server: str, group: str, topics: list[str]) -> Consumer:
    """Always reads from the start: the 24-hour memory is rebuilt by re-reading.

    So a restarted forecaster may send some forecasts twice. Readers match forecasts by road
    and hour, which makes a repeat harmless.
    """
    consumer = Consumer(
        {
            "bootstrap.servers": server,
            "group.id": group,
            "auto.offset.reset": "earliest",
            "enable.auto.commit": False,
        }
    )
    consumer.subscribe(topics)
    return consumer


def read_batch(consumer: Consumer) -> list:
    messages = consumer.consume(num_messages=1000, timeout=0.2)
    for message in messages:
        if message.error() and not message.error().retriable():
            raise KafkaException(message.error())
    return [m for m in messages if not m.error()]


def send(producer: Producer, topic: str, road: str, value: bytes) -> None:
    """The road is the key, so one road's messages stay in order on one partition."""
    while True:
        try:
            producer.produce(topic, value, key=road)
            return
        except BufferError:  # local queue is full: let it drain
            producer.poll(0.1)


def replay(server: str, data_dir: Path, hour_seconds: float, hours: int | None) -> None:
    with np.load(data_dir / "delhi" / "counts.npz") as archive:
        counts, segments = archive["counts"], archive["segments"].tolist()
    producer = Producer({"bootstrap.servers": server, "enable.idempotence": True})
    start = datetime(DELHI_START.year, DELHI_START.month, DELHI_START.day)
    first = FIRST_DAY * 24
    last = min(len(counts), first + hours) if hours else len(counts)
    for index in range(first, last):
        began, hour = time.monotonic(), start + timedelta(hours=index)
        for road, count in zip(segments, counts[index]):
            send(producer, COUNTS_TOPIC, road, count_message(road, hour, count))
        if producer.flush(30):
            raise RuntimeError("Kafka did not accept all messages in time")
        if hour.hour == 0:
            print(f"replaying {hour:%A %d %B %Y}", flush=True)
        time.sleep(max(0.0, hour_seconds - (time.monotonic() - began)))
    print(f"replay finished: {last - first} hours, {(last - first) * len(segments):,} messages")


def forecast(server: str, keep_going=lambda: True) -> None:
    consumer = reader(server, "forecaster", [COUNTS_TOPIC])
    producer = Producer({"bootstrap.servers": server, "enable.idempotence": True})
    forecaster = StreamForecaster(*load_stream_model(MODEL))
    print("forecaster ready", flush=True)
    try:
        while keep_going():
            for made in forecaster.add([m.value() for m in read_batch(consumer)]):
                send(producer, FORECASTS_TOPIC, made["road"], json.dumps(made).encode())
            producer.poll(0)
    finally:
        producer.flush(10)
        consumer.close()


def watch(server: str, stop_after: int | None, timeout: float | None) -> Scoreboard:
    """Print one line per hour. Fails if ``stop_after`` hours are not scored in time."""
    # A group of its own: two watchers sharing one would each see only part of the roads.
    board = Scoreboard(roads=len(load_stream_model(MODEL)[1]))
    consumer = reader(server, f"watcher-{uuid.uuid4()}", [COUNTS_TOPIC, FORECASTS_TOPIC])
    deadline = time.monotonic() + timeout if timeout else float("inf")
    print("hour              forecast     actual   error   error so far", flush=True)
    try:
        while not stop_after or len(board.scored) < stop_after:
            if time.monotonic() > deadline:
                raise SystemExit(f"only {len(board.scored)} hours scored within the time limit")
            for message in read_batch(consumer):
                add = board.add_count if message.topic() == COUNTS_TOPIC else board.add_forecast
                score = add(message.value())
                if score:
                    print(
                        f"{score['hour']:%a %d %b %H:%M} {score['forecast']:11,.0f}"
                        f"{score['actual']:11,.0f}{score['error_percent']:7.1f}%"
                        f"{score['running_error_percent']:13.1f}%",
                        flush=True,
                    )
    finally:
        consumer.close()
    return board


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("role", choices=["replay", "forecast", "watch"])
    parser.add_argument("--server", default=os.environ.get("KAFKA_SERVER", "localhost:9092"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--hour-seconds",
        type=float,
        default=float(os.environ.get("HOUR_SECONDS") or 1),
        help="real seconds per replayed hour",
    )
    parser.add_argument("--hours", type=int, help="replay only this many hours")
    parser.add_argument("--stop-after", type=int, help="watch: finish after this many hours")
    parser.add_argument("--timeout", type=float, help="watch: give up after this many seconds")
    args = parser.parse_args()

    create_topics(args.server)
    wait_for_topics(args.server)
    try:
        if args.role == "replay":
            replay(args.server, args.data_dir, args.hour_seconds, args.hours)
        elif args.role == "forecast":
            forecast(args.server)
        else:
            watch(args.server, args.stop_after, args.timeout)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
