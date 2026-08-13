from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from typing import Any

from framesentinel.models import DetectionSettings, Event


class EventState(Enum):
    IDLE = auto()
    PENDING = auto()
    ACTIVE = auto()
    COOLDOWN = auto()


@dataclass(slots=True)
class FinalizedEvent:
    event: Event
    peak_payload: Any = None


class EventBuilder:
    """Timestamp-based event state machine, independent of OpenCV and Qt."""

    def __init__(self, roi_id: str, settings: DetectionSettings, duration_ms: int = 0):
        self.roi_id = roi_id
        self.settings = settings
        self.duration_ms = duration_ms
        self.state = EventState.IDLE
        self._start_ms = 0
        self._last_active_ms = 0
        self._peak_ratio = 0.0
        self._peak_ms = 0
        self._peak_payload: Any = None

    def update(self, timestamp_ms: int, change_ratio: float, payload: Any = None) -> list[FinalizedEvent]:
        changed = change_ratio >= self.settings.activity_ratio_threshold
        completed: list[FinalizedEvent] = []
        if self.state is EventState.IDLE:
            if changed:
                self._begin(timestamp_ms, change_ratio, payload)
            return completed

        if self.state is EventState.PENDING:
            if not changed:
                self._reset()
            else:
                self._record(timestamp_ms, change_ratio, payload)
                if timestamp_ms - self._start_ms >= self.settings.minimum_activity_duration_ms:
                    self.state = EventState.ACTIVE
            return completed

        if self.state is EventState.ACTIVE:
            if changed:
                self._record(timestamp_ms, change_ratio, payload)
            else:
                self.state = EventState.COOLDOWN
            return completed

        if changed and timestamp_ms - self._last_active_ms <= self.settings.event_gap_ms:
            self.state = EventState.ACTIVE
            self._record(timestamp_ms, change_ratio, payload)
        elif timestamp_ms - self._last_active_ms >= self.settings.event_gap_ms:
            completed.append(self._finalize())
            if changed:
                self._begin(timestamp_ms, change_ratio, payload)
        return completed

    def flush(self) -> list[FinalizedEvent]:
        if self.state in (EventState.ACTIVE, EventState.COOLDOWN):
            return [self._finalize()]
        self._reset()
        return []

    def _begin(self, timestamp_ms: int, ratio: float, payload: Any) -> None:
        self.state = EventState.PENDING
        self._start_ms = self._last_active_ms = self._peak_ms = timestamp_ms
        self._peak_ratio = ratio
        self._peak_payload = payload

    def _record(self, timestamp_ms: int, ratio: float, payload: Any) -> None:
        self._last_active_ms = timestamp_ms
        if ratio > self._peak_ratio:
            self._peak_ratio = ratio
            self._peak_ms = timestamp_ms
            self._peak_payload = payload

    def _finalize(self) -> FinalizedEvent:
        start = max(0, self._start_ms - self.settings.pre_event_padding_ms)
        end = self._last_active_ms + self.settings.post_event_padding_ms
        if self.duration_ms > 0:
            end = min(self.duration_ms, end)
        result = FinalizedEvent(
            Event(0, self.roi_id, start, max(start, end), self._peak_ratio, self._peak_ms),
            self._peak_payload,
        )
        self._reset()
        return result

    def _reset(self) -> None:
        self.state = EventState.IDLE
        self._start_ms = self._last_active_ms = self._peak_ms = 0
        self._peak_ratio = 0.0
        self._peak_payload = None

