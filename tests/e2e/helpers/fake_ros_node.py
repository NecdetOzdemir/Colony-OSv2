"""Lightweight fake rclpy.Node stub for pure-Python contract tests."""

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional


class _FakeLogger:
    def __init__(self) -> None:
        self.records: List[tuple] = []

    def info(self, msg: str, **_kwargs: Any) -> None:
        self.records.append(("info", msg))

    def warn(self, msg: str, **_kwargs: Any) -> None:
        self.records.append(("warn", msg))

    def warning(self, msg: str, **_kwargs: Any) -> None:
        self.records.append(("warn", msg))

    def error(self, msg: str, **_kwargs: Any) -> None:
        self.records.append(("error", msg))

    def debug(self, msg: str, **_kwargs: Any) -> None:
        self.records.append(("debug", msg))


class _FakeParamValue:
    def __init__(self, value: Any) -> None:
        self.integer_value = (
            int(value) if isinstance(value, (int, bool)) else 0
        )
        self.double_value = (
            float(value) if isinstance(value, (int, float)) else 0.0
        )
        self.string_value = str(value) if value is not None else ""
        self.bool_value = bool(value)


class _FakeParam:
    def __init__(self, value: Any) -> None:
        self.value = value

    def get_parameter_value(self) -> _FakeParamValue:
        return _FakeParamValue(self.value)


@dataclass
class _FakeTime:
    nanoseconds: int


class _FakeClock:
    def __init__(self) -> None:
        self.sim_time_sec: float = 0.0

    def now(self) -> _FakeTime:
        return _FakeTime(int(self.sim_time_sec * 1e9))


class FakePublisher:
    def __init__(self, msg_type: Any, topic: str) -> None:
        self.msg_type = msg_type
        self.topic = topic
        self.published: List[Any] = []

    def publish(self, msg: Any) -> None:
        self.published.append(msg)


class FakeTimer:
    def __init__(self, period: float, callback: Callable[[], None]) -> None:
        self.period = period
        self.callback = callback
        self.canceled = False

    def cancel(self) -> None:
        self.canceled = True

    def is_canceled(self) -> bool:
        return self.canceled


class FakeRosNode:
    """Minimal rclpy.Node duck-type for BoxDetector / Worker contract tests."""

    def __init__(self, params: Optional[Dict[str, Any]] = None) -> None:
        self._params: Dict[str, Any] = dict(params or {})
        self._logger = _FakeLogger()
        self._clock = _FakeClock()
        self.publishers: Dict[str, FakePublisher] = {}
        self.subscriptions: Dict[str, Callable] = {}
        self.timers: List[FakeTimer] = []

    def declare_parameter(self, name: str, default_value: Any = None):
        if name not in self._params:
            self._params[name] = default_value
        return _FakeParam(self._params[name])

    def has_parameter(self, name: str) -> bool:
        return name in self._params

    def get_parameter(self, name: str) -> _FakeParam:
        return _FakeParam(self._params[name])

    def get_logger(self) -> _FakeLogger:
        return self._logger

    def get_clock(self) -> _FakeClock:
        return self._clock

    def create_publisher(self, msg_type: Any, topic: str, _qos: int = 10):
        pub = FakePublisher(msg_type, topic)
        self.publishers[topic] = pub
        return pub

    def create_subscription(
        self, _msg_type: Any, topic: str, callback: Callable, _qos: int = 10
    ):
        self.subscriptions[topic] = callback
        return callback

    def create_timer(self, period: float, callback: Callable[[], None]):
        timer = FakeTimer(period, callback)
        self.timers.append(timer)
        return timer
