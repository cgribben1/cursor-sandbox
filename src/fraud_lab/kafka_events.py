from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import asdict, dataclass
from typing import Iterator, Protocol

DEFAULT_TOPIC = "fraud.transactions"


@dataclass(frozen=True)
class TransactionEvent:
    transaction_id: int
    card1: int
    transaction_dt: int
    transaction_amt: float

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    @classmethod
    def from_json(cls, raw: str | bytes) -> TransactionEvent:
        data = json.loads(raw)
        return cls(
            transaction_id=int(data["transaction_id"]),
            card1=int(data["card1"]),
            transaction_dt=int(data["transaction_dt"]),
            transaction_amt=float(data["transaction_amt"]),
        )

    @classmethod
    def from_row(cls, row) -> TransactionEvent:
        return cls(
            transaction_id=int(row.TransactionID),
            card1=int(row.card1),
            transaction_dt=int(row.TransactionDT),
            transaction_amt=float(row.TransactionAmt),
        )


class EventBus(Protocol):
    def publish(self, topic: str, event: TransactionEvent) -> None: ...

    def consume(
        self,
        topic: str,
        *,
        group_id: str = "fraud-stream-consumer",
        timeout_s: float = 1.0,
    ) -> Iterator[TransactionEvent]: ...


class InMemoryEventBus:
    """Kafka stand-in for tests and local dev without a broker."""

    def __init__(self) -> None:
        self._queues: dict[str, queue.Queue[TransactionEvent]] = {}
        self._lock = threading.Lock()

    def _q(self, topic: str) -> queue.Queue[TransactionEvent]:
        with self._lock:
            if topic not in self._queues:
                self._queues[topic] = queue.Queue()
            return self._queues[topic]

    def publish(self, topic: str, event: TransactionEvent) -> None:
        self._q(topic).put(event)

    def consume(
        self,
        topic: str,
        *,
        group_id: str = "fraud-stream-consumer",
        timeout_s: float = 1.0,
    ) -> Iterator[TransactionEvent]:
        q = self._q(topic)
        while True:
            try:
                yield q.get(timeout=timeout_s)
            except queue.Empty:
                return


class KafkaEventBus:
    """Kafka-compatible bus (Redpanda, MSK, etc.) via kafka-python."""

    def __init__(
        self,
        bootstrap_servers: str = "localhost:19092",
        *,
        consumer_timeout_ms: int = 1000,
    ) -> None:
        from kafka import KafkaConsumer, KafkaProducer

        self._bootstrap = bootstrap_servers
        self._consumer_timeout_ms = consumer_timeout_ms
        self._producer = KafkaProducer(
            bootstrap_servers=bootstrap_servers,
            value_serializer=lambda v: v.encode("utf-8"),
        )

    def publish(self, topic: str, event: TransactionEvent) -> None:
        self._producer.send(topic, event.to_json())
        self._producer.flush()

    def consume(
        self,
        topic: str,
        *,
        group_id: str = "fraud-stream-consumer",
        timeout_s: float = 1.0,
    ) -> Iterator[TransactionEvent]:
        from kafka import KafkaConsumer

        consumer = KafkaConsumer(
            topic,
            bootstrap_servers=self._bootstrap,
            group_id=group_id,
            auto_offset_reset="earliest",
            enable_auto_commit=True,
            consumer_timeout_ms=int(timeout_s * 1000),
            value_deserializer=lambda v: v.decode("utf-8"),
        )
        try:
            for message in consumer:
                yield TransactionEvent.from_json(message.value)
        finally:
            consumer.close()


def create_event_bus(
  bootstrap_servers: str | None = None,
  *,
  use_memory: bool = False,
) -> EventBus:
    if use_memory:
        return InMemoryEventBus()
    return KafkaEventBus(bootstrap_servers or "localhost:19092")


def run_stream_consumer(
    bus: EventBus,
    stream_state,
    *,
    topic: str = DEFAULT_TOPIC,
    stop_event: threading.Event | None = None,
    idle_timeout_s: float = 1.0,
) -> None:
    """Process checkout events from the bus → streaming features in Redis."""
    while stop_event is None or not stop_event.is_set():
        for event in bus.consume(topic, timeout_s=idle_timeout_s):
            stream_state.process_event(
                card1=event.card1,
                transaction_dt=event.transaction_dt,
                transaction_id=event.transaction_id,
                amount=event.transaction_amt,
                store=True,
            )


def start_consumer_thread(
    bus: EventBus,
    stream_state,
    *,
    topic: str = DEFAULT_TOPIC,
    stop_event: threading.Event | None = None,
) -> threading.Thread:
    stop = stop_event or threading.Event()

    def _run() -> None:
        run_stream_consumer(bus, stream_state, topic=topic, stop_event=stop)

    thread = threading.Thread(target=_run, name="stream-consumer", daemon=True)
    thread.start()
    return thread
